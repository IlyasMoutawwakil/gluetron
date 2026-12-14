"""Outline a lexical Gluon block for the existing device-function linker."""

import ast
import inspect
import linecache
import textwrap
from copy import deepcopy
from hashlib import sha256

from triton.experimental.gluon._runtime import GluonJITFunction
from triton.runtime.jit import JITFunction

from . import fallback, gluon
from .linker import LinkError


def _names(statements, context):
    return dict.fromkeys(
        node.id
        for statement in statements
        for node in ast.walk(statement)
        if isinstance(node, ast.Name) and isinstance(node.ctx, context)
    )


def _live_after(statements):
    live = set()
    for statement in reversed(statements):
        if isinstance(statement, (ast.Assign, ast.AnnAssign)):
            live.difference_update(_names([statement], ast.Store))
        live.update(_names([statement], ast.Load))
        if isinstance(statement, ast.AugAssign) and isinstance(statement.target, ast.Name):
            live.add(statement.target.id)
    return live


def _marker(node, scope):
    if not isinstance(node, ast.With) or len(node.items) != 1:
        return None
    item = node.items[0]
    call = item.context_expr
    if not isinstance(call, ast.Call):
        return None
    if isinstance(call.func, ast.Name):
        marker = scope.get(call.func.id)
    elif isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name):
        marker = getattr(scope.get(call.func.value.id), call.func.attr, None)
    else:
        return None
    if marker is not gluon and marker is not fallback:
        return None
    if item.optional_vars is not None or call.args:
        raise LinkError("Gluetron blocks take keyword annotations and cannot use 'as'")
    return marker, call.keywords


def _make_function(name, args, body):
    function = ast.parse(f"def {name}():\n    pass").body[0]
    function.args.args = deepcopy(args)
    function.body = deepcopy(body)
    return function


def outline(fn, *, when, linked_options):
    scope = dict(fn.__globals__) | inspect.getclosurevars(fn).nonlocals
    source = textwrap.dedent(inspect.getsource(fn))
    kernel = ast.parse(source).body[0]
    kernel.decorator_list = []
    blocks = [(index, marker) for index, statement in enumerate(kernel.body)
              if (marker := _marker(statement, scope)) is not None]
    if len(blocks) not in (1, 2) or blocks[0][1][0] is not gluon:
        raise LinkError("expected one top-level 'with gluetron.gluon()' block")
    start, (_, keywords) = blocks[0]
    region = kernel.body[start].body
    end = start + 1
    portable = None
    if len(blocks) == 2:
        if blocks[1] != (end, (fallback, [])):
            raise LinkError("'with gluetron.fallback()' must immediately follow the Gluon block")
        portable = kernel.body[end].body
        end += 1

    for statement in region + (portable or []):
        if any(isinstance(node, (ast.Return, ast.With, ast.FunctionDef)) for node in ast.walk(statement)):
            raise LinkError("Gluetron blocks export a named tile and cannot return or nest another block")

    outputs = _names(region, ast.Store).keys() & _live_after(kernel.body[end:])
    if len(outputs) != 1:
        raise LinkError("a Gluon block must define one value used by the following Triton code")
    output, = outputs
    if portable is not None and output not in _names(portable, ast.Store):
        raise LinkError(f"the Triton fallback must define {output!r}")

    annotations = {keyword.arg: keyword.value for keyword in keywords}
    options = {"when": when, "linked_options": linked_options}
    for name in options.keys() & annotations.keys():
        if options[name] is not None:
            raise LinkError(f"{name} can be set on the Gluon block or the decorator once")
        expression = ast.Expression(annotations.pop(name))
        options[name] = eval(compile(expression, fn.__code__.co_filename, "eval"), scope)
    if portable is None:
        if options["when"] is not None:
            raise LinkError("a device predicate requires an adjacent 'with gluetron.fallback()' block")
        if annotations.keys() != {"shape", "dtype"}:
            raise LinkError("provide 'shape' and 'dtype' for a Gluon block without a Triton fallback")
        portable = ast.parse(
            f"{output} = _gluetron_tl.full({ast.unparse(annotations['shape'])}, 0, "
            f"{ast.unparse(annotations['dtype'])})"
        ).body
    elif annotations:
        raise LinkError("the Triton fallback already defines the output shape and dtype")

    from triton import language as tl

    outer_args = {arg.arg: arg for arg in kernel.args.posonlyargs + kernel.args.args + kernel.args.kwonlyargs}
    outer_locals = _names(kernel.body[:start], ast.Store)
    reads = _names(region + portable, ast.Load)
    captures = [name for name in reads if name in outer_args or name in outer_locals]
    args = [outer_args.get(name, ast.arg(arg=name)) for name in captures]
    result = ast.Return(value=ast.Name(id=output, ctx=ast.Load()))

    # Keep generated names in a private copy of the defining scope.
    suffix = sha256(f"{fn.__code__.co_filename}:{fn.__code__.co_firstlineno}{source}".encode()).hexdigest()[:12]
    stub_name = f"_gluetron_stub_{suffix}"
    donor_name = f"_gluetron_donor_{suffix}"
    stub = _make_function(stub_name, args, portable + [result])
    donor = _make_function(donor_name, args, region + [result])
    kernel.body[start:end] = ast.parse(f"{output} = {stub_name}({', '.join(captures)})").body

    generated = ast.unparse(ast.fix_missing_locations(ast.Module(body=[stub, donor, kernel], type_ignores=[]))) + "\n"
    filename = f"<gluetron:{fn.__code__.co_filename}:{fn.__code__.co_firstlineno}:{suffix}>"
    linecache.cache[filename] = (len(generated), None, generated.splitlines(keepends=True), filename)
    scope["_gluetron_tl"] = tl
    exec(compile(generated, filename, "exec"), scope)
    scope[stub_name] = JITFunction(scope[stub_name])
    scope[donor_name] = GluonJITFunction(scope[donor_name])
    host = scope[kernel.name]
    host.__qualname__ = fn.__qualname__
    return host, ((scope[stub_name], scope[donor_name]),), options["when"], options["linked_options"]
