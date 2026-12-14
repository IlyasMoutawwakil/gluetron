"""Triton JIT integration for linked Gluon device functions."""

import re
from collections import namedtuple
from functools import cached_property
from hashlib import sha256
from pathlib import Path

from triton._C.libtriton import gluon_ir, ir, passes
from triton.compiler.code_generator import ASTFunction, CodeGenerator, str_to_ty
from triton.compiler.compiler import ASTSource, compile as triton_compile, make_backend
from triton.experimental.gluon._runtime import GluonJITFunction
from triton.experimental.gluon.language.nvidia.hopper.tma import tensor_descriptor_type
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


def _lower_donor(donor, stub, boundary, source, constants, backend, target, options, codegen_fns, module_map, context):
    builder = ir.builder(context)
    module = builder.create_module()
    module.set_attr("ttg.target", builder.get_string_attr(backend.get_target_name(options)))
    module.set_attr("ttg.num-warps", builder.get_int32_attr(options.num_warps))
    module.set_attr("ttg.num-ctas", builder.get_int32_attr(options.num_ctas))
    module.set_attr("ttg.threads-per-warp", builder.get_int32_attr(options.warp_size))
    if options.maxnreg is not None:
        module.set_attr("ttg.maxnreg", builder.get_int32_attr(options.maxnreg))
    module.context = context

    runtime_types = iter(ty for _, ty in boundary.parameters)
    types = []
    for original, param in zip(stub.params, donor.params, strict=True):
        if param.is_constexpr:
            if param.name not in constants:
                raise LinkError(f"donor constexpr {param.name} needs a same-named Triton kernel constexpr")
            types.append(constexpr(constants[param.name]).type)
        else:
            try:
                ty = next(runtime_types)
                if ty.startswith("!tt.tensordesc"):
                    signature = source.signature.get(original.name, "")
                    if not signature.startswith("tensordesc"):
                        raise LinkError(f"host TMA descriptor {original.name!r} must be a kernel argument")
                    argument = str_to_ty(signature, None)
                    if not isinstance(argument, tensor_descriptor_type):
                        raise LinkError(f"expected a tiled Gluon host TensorDescriptor for {original.name!r}")
                    flattened = []
                    argument._flatten_ir_types(gluon_ir.GluonOpBuilder(context, options.arch), flattened)
                    for _ in flattened[1:]:
                        next(runtime_types)
                    types.append(argument)
                else:
                    types.append(_language_type(ty))
            except StopIteration as exc:
                raise LinkError("stub and donor device-function arguments do not match") from exc
    if next(runtime_types, None) is not None:
        raise LinkError("stub and donor device-function arguments do not match")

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


def _descriptor_abi(host, symbol, donor, donor_name):
    """Keep Gluon layouts on tensor maps forwarded through the Triton entry."""
    functions = linker._functions(host)
    entry, = (fn for fn in functions.values() if fn.visibility == "public ")
    stub = functions[symbol]
    donor_fn = linker._functions(donor)[donor_name]
    aliases = dict(re.findall(r"^#([\w.]+) = (.+)$", donor, re.M))
    desc = {
        i: linker._ALIAS.sub(lambda match: aliases.get(match[1], match[0]), ty)
        for i, (_, ty) in enumerate(donor_fn.parameters)
        if ty.startswith("!tt.tensordesc<")
    }
    if not desc:
        return host

    calls = list(re.finditer(rf"\btt\.call @{re.escape(symbol)}\(", entry.body))
    if len(calls) != 1:
        raise LinkError("host descriptors require one direct call to the Gluon block")
    call, = calls
    end_args = linker._closing(entry.body, call.end() - 1)
    operands = list(linker._split(entry.body[call.end():end_args]))
    input_types = entry.body.index("(", end_args + 1)
    end_types = linker._closing(entry.body, input_types)
    types = list(linker._split(entry.body[input_types + 1:end_types]))
    entry_params = dict(entry.parameters)
    host_header, stub_header = entry.header, stub.header
    for index, ty in desc.items():
        operand = operands[index]
        plain = entry_params.get(operand, "")
        other_uses = entry.body[:call.start()] + entry.body[end_args + 1:]
        if not plain.startswith("!tt.tensordesc<") or re.search(rf"{re.escape(operand)}(?![\w.$])", other_uses):
            raise LinkError("pass host descriptors directly to the Gluon block")
        name, stub_ty = stub.parameters[index]
        host_header = host_header.replace(f"{operand}: {plain}", f"{operand}: {ty}", 1)
        stub_header = stub_header.replace(f"{name}: {stub_ty}", f"{name}: {ty}", 1)
        types[index] = ty
    body = entry.body[:input_types + 1] + ", ".join(types) + entry.body[end_types:]
    edits = [(entry.start, entry.end, host_header + body), (stub.start, stub.end, stub_header + stub.body)]
    for start, end, replacement in sorted(edits, reverse=True):
        host = host[:start] + replacement + host[end:]
    return host


class LinkedSource(ASTSource):
    def __init__(self, fn, signature, constexprs=None, attrs=None):
        super().__init__(fn, signature, constexprs, attrs)
        self.ext = "llir"

    @property
    def has_host_descriptors(self):
        return any(isinstance(ty, str) and ty.startswith("tensordesc") for ty in self.signature.values())

    def hash(self):
        # The plain fallback can compile the same Python function on the same target.
        return super().hash() + "-gluetron-linked"

    def make_ir(self, target, options, codegen_fns, module_map, context):
        if target.backend != "cuda":
            raise LinkError("@gluetron.jit currently supports the NVIDIA backend")
        backend = make_backend(target)
        host_source = self
        if self.has_host_descriptors:
            # The Triton frontend handles the descriptor as an opaque argument.
            # Restore the exact Gluon encoding after Triton's layout planner.
            signature = {
                name: ty.split("]", 1)[0] + "]>" if isinstance(ty, str) and ty.startswith("tensordesc<") else ty
                for name, ty in self.signature.items()
            }
            host_source = ASTSource(self.fn, signature, self.constants, self.attrs)
        host = ASTSource.make_ir(host_source, target, options, codegen_fns, module_map, context)
        host = _opaque_stubs(host, self.fn.replacements, context)
        host = backend.make_ttir(host, {}, options, target.arch)
        combined = str(backend.make_ttgir(host, {}, options, target.arch))
        constants = {self.fn.arg_names[path[0]]: value for path, value in self.constants.items() if len(path) == 1}
        for stub, donor in self.fn.replacements:
            functions = linker._functions(combined)
            symbol = linker._find_symbol(functions, stub.__name__)
            boundary = functions[symbol]
            if len(stub.params) != len(donor.params):
                raise LinkError(f"stub {stub.__name__} and donor {donor.__name__} have different arity")
            lowered, name = _lower_donor(donor, stub, boundary, self, constants, backend, target,
                                         options, codegen_fns, module_map, context)
            if self.has_host_descriptors:
                combined = _descriptor_abi(combined, symbol, lowered, name)
            combined = linker.link_ttgir(combined, lowered, stub=symbol, function=name)

        linked = _parse_module(combined, context)
        pm = ir.pass_manager(context)
        passes.gluon.add_inliner(pm)
        passes.ttgpuir.add_remove_layout_conversions(pm)
        passes.common.add_canonicalizer(pm)
        passes.common.add_cse(pm)
        pm.run(linked, "gluetron_link")
        return linked


def _compile_linked(src, **options):
    kernel = triton_compile(src, **options)
    if isinstance(src, LinkedSource) and src.has_host_descriptors:
        # The linked AST source starts at LLVM lowering, after the standard
        # TTGIR stage that records descriptor metadata for the launch ABI.
        context = ir.context()
        ir.load_dialects(context)
        make_backend(kernel.metadata.target).load_dialects(context)
        module = _parse_module(kernel.asm["source"], context)
        metadata = kernel.metadata._asdict()
        metadata["tensordesc_meta"] = module.get_tensordesc_metadata()
        kernel.metadata = namedtuple("KernelMetadata", metadata)(**metadata)
    return kernel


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
        self.compile = _compile_linked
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
        host, links, predicate, launch_defaults = fn, replacements, when, linked_options
        if replace is None:
            from ._region import outline

            host, links, predicate, launch_defaults = outline(fn, when=when, linked_options=linked_options)
        return LinkedKernel(host, links, predicate, launch_defaults, **options)

    return decorate if fn is None else decorate(fn)
