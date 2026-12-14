"""Triton JIT integration for linked Gluon device functions."""

import re
from functools import cached_property
from hashlib import sha256
from pathlib import Path

from triton._C.libtriton import ir, passes
from triton.compiler.code_generator import ASTFunction, CodeGenerator, str_to_ty
from triton.compiler.compiler import ASTSource, make_backend
from triton.experimental.gluon._runtime import GluonJITFunction
from triton.language import constexpr, pointer_type
from triton.runtime import driver
from triton.runtime.cache import get_cache_manager
from triton.runtime.jit import JITFunction

from . import linker
from .linker import LinkError


def _language_type(mlir):
    if mlir.startswith("!tt.ptr<"):
        element, *address_space = linker._split(mlir[8:-1])
        space = address_space[0] if address_space else "global"
        space = {"1": "global", "3": "shared", "4": "constant"}.get(space, space)
        return pointer_type(_language_type(element), address_space=space)
    spelling = {"f16": "fp16", "f32": "fp32", "f64": "fp64"}.get(mlir, mlir)
    try:
        return str_to_ty(spelling, None)
    except KeyError as error:
        raise LinkError(f"@gluetron.jit takes scalar or pointer device-function arguments, got {mlir}") from error


def _lower_donor(donor, stub, constants, backend, target, options, codegen_fns, module_map, context):
    builder = ir.builder(context)
    module = builder.create_module()
    module.set_attr("ttg.target", builder.get_string_attr(backend.get_target_name(options)))
    module.set_attr("ttg.num-warps", builder.get_int32_attr(options.num_warps))
    module.set_attr("ttg.num-ctas", builder.get_int32_attr(options.num_ctas))
    module.set_attr("ttg.threads-per-warp", builder.get_int32_attr(options.warp_size))
    if options.maxnreg is not None:
        module.set_attr("ttg.maxnreg", builder.get_int32_attr(options.maxnreg))
    module.context = context

    runtime_types = iter(ty for _, ty in stub.parameters)
    types = []
    for param in donor.params:
        if param.is_constexpr:
            if param.name not in constants:
                raise LinkError(f"donor constexpr {param.name} needs a same-named Triton kernel constexpr")
            types.append(constexpr(constants[param.name]).type)
        else:
            types.append(_language_type(next(runtime_types)))

    # Lower as a device function so tensor returns are legal. Keep the root live
    # during the donor's independent passes, then make it private for linking.
    name = "__gluetron_donor"
    generator = CodeGenerator(
        context, ASTFunction([], types, {}), gscope=donor.get_capture_scope(),
        function_name=name, jit_fn=donor, options=options, codegen_fns=codegen_fns,
        module_map=module_map, is_gluon=True, module=module,
        file_name=donor.file_name, begin_line=donor.def_file_line_number, begin_col=donor.def_file_col_number,
    )
    generator.visit(donor.parse())
    fn = module.get_function(name)
    fn.set_attr("sym_visibility", builder.get_string_attr("public"))
    module = backend.gluon_to_ttgir(module, {}, options, target.arch)
    module.get_function(name).set_attr("sym_visibility", builder.get_string_attr("private"))
    return str(module), name


def _opaque_stubs(module, replacements, context):
    # Preserve the call until linking. SCCP can still propagate a constant
    # result through a noinline call, so hide the body from the host passes.
    text = str(module)
    functions = linker._functions(text)
    edits = []
    for stub, _ in replacements:
        fn = functions[linker._find_symbol(functions, stub.__name__)]
        tensor = re.fullmatch(r"tensor<(?:[0-9]+x)+(.+)>", fn.result)
        element = tensor[1] if tensor else fn.result
        if fn.result == "()":
            element = "i32"
        lines = [
            '%opaque = tt.elementwise_inline_asm "" '
            f'{{constraints = "=r", packed_element = 1 : i32, pure = false}} -> {element}'
        ]
        if tensor:
            lines.append(f"%tile = tt.splat %opaque : {element} -> {fn.result}")
            lines.append(f"tt.return %tile : {fn.result}")
        elif fn.result == "()":
            lines.append("tt.return")
        else:
            lines.append(f"tt.return %opaque : {fn.result}")
        body = "{\n    " + "\n    ".join(lines) + "\n  }"
        header = fn.header.replace("noinline = false", "noinline = true")
        edits.append((fn.start, fn.end, header + body))
    for start, end, replacement in sorted(edits, reverse=True):
        text = text[:start] + replacement + text[end:]
    return _parse_module(text, context)


def _parse_module(text, context):
    cache = get_cache_manager(sha256(text.encode()).hexdigest())
    path = cache.put(text, "gluetron.mlir")
    module = ir.parse_mlir_module(path, context)
    module.context = context
    return module


class LinkedSource(ASTSource):
    def __init__(self, fn, signature, constexprs=None, attrs=None):
        super().__init__(fn, signature, constexprs, attrs)
        self.ext = "llir"

    def hash(self):
        # The plain fallback can compile the same Python function on the same target.
        return super().hash() + "-gluetron-linked"

    def make_ir(self, target, options, codegen_fns, module_map, context):
        if target.backend != "cuda":
            raise LinkError("@gluetron.jit currently supports the NVIDIA backend")
        backend = make_backend(target)
        host = super().make_ir(target, options, codegen_fns, module_map, context)
        host = _opaque_stubs(host, self.fn.replacements, context)
        host = backend.make_ttir(host, {}, options, target.arch)
        combined = str(backend.make_ttgir(host, {}, options, target.arch))
        constants = {self.fn.arg_names[path[0]]: value for path, value in self.constants.items() if len(path) == 1}
        for stub, donor in self.fn.replacements:
            functions = linker._functions(combined)
            symbol = linker._find_symbol(functions, stub.__name__)
            boundary = functions[symbol]
            if len(boundary.parameters) != sum(not param.is_constexpr for param in donor.params):
                raise LinkError(f"stub {stub.__name__} and donor {donor.__name__} have different runtime arity")
            lowered, name = _lower_donor(donor, boundary, constants, backend, target, options,
                                         codegen_fns, module_map, context)
            combined = linker.link_ttgir(combined, lowered, stub=symbol, function=name)

        linked = _parse_module(combined, context)
        pm = ir.pass_manager(context)
        passes.gluon.add_inliner(pm)
        passes.ttgpuir.add_remove_layout_conversions(pm)
        passes.common.add_canonicalizer(pm)
        passes.common.add_cse(pm)
        pm.run(linked, "gluetron_link")
        return linked


class LinkedKernel(JITFunction):
    def __init__(self, fn, replacements, when, linked_options, **options):
        super().__init__(fn, **options)
        self.replacements = replacements
        self.when = when
        self.linked_options = dict(linked_options or {})
        if self.linked_options.keys() & set(self.arg_names):
            raise LinkError("linked_options takes Triton launch options, not kernel arguments")

    def _uses_gluon(self, target):
        return self.when is None or self.when(target)

    def _source_for(self, target):
        return LinkedSource if self._uses_gluon(target) else ASTSource

    def _source_for_active_target(self, *args, **kwargs):
        return self._source_for(driver.active.get_current_target())(*args, **kwargs)

    def create_binder(self):
        result = super().create_binder()
        # This factory is shared across devices, so it reads the active target
        # at compilation instead of retaining the target that created the binder.
        self.ASTSource = LinkedSource if self.when is None else self._source_for_active_target
        return result

    def run(self, *args, **kwargs):
        if self.linked_options and self._uses_gluon(driver.active.get_current_target()):
            kwargs = {**self.linked_options, **kwargs}
        return super().run(*args, **kwargs)

    @cached_property
    def _link_key(self):
        implementation = Path(__file__).read_bytes() + Path(linker.__file__).read_bytes()
        dependencies = "".join(stub.cache_key + donor.cache_key for stub, donor in self.replacements)
        return sha256(implementation + dependencies.encode()).hexdigest()

    @property
    def cache_key(self):
        return super().cache_key + self._link_key


def jit(fn=None, *, replace=None, when=None, linked_options=None, **options):
    replacements = tuple(replace.items()) if replace is not None else ()
    if replace is not None and not replacements:
        raise LinkError("@gluetron.jit requires at least one Triton-to-Gluon replacement")
    for stub, donor in replacements:
        if not isinstance(stub, JITFunction) or stub.is_gluon():
            raise LinkError("each replacement key must be a @triton.jit function")
        if not isinstance(donor, GluonJITFunction):
            raise LinkError("each replacement value must be a @gluon.jit function")

    def decorate(fn):
        host, links = fn, replacements
        if replace is None:
            from ._region import outline

            host, links = outline(fn, needs_fallback=when is not None)
        return LinkedKernel(host, links, when, linked_options, **options)

    return decorate if fn is None else decorate(fn)
