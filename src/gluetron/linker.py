"""Link private functions in canonically printed TTGIR modules."""

import re
from dataclasses import dataclass


class LinkError(ValueError):
    """The selected functions or their modules cannot be linked safely."""


_QUOTED = r'"(?:[^"\\]|\\.)*"'
_NAME = rf'(?:{_QUOTED}|[\w.$-]+)'
_FUNCTION = re.compile(rf"^\s*tt\.func (public |private )?@({_NAME})\(", re.M)
_SYMBOL = re.compile(rf"//[^\n]*|@({_NAME})|{_QUOTED}")
_ALIAS = re.compile(rf"//[^\n]*|#([\w.]+)|{_QUOTED}")
_MODULE = re.compile(r"^module attributes \{([^\n]+)\} \{", re.M)
_MATCHING = {"(": ")", "[": "]", "{": "}", "<": ">"}
_TOKEN = re.compile(rf"{_QUOTED}|//[^\n]*|->|[()\[\]{{}}<>,]")


def _closing(text, start):
    stack = []
    for match in _TOKEN.finditer(text, start):
        token = match[0]
        if token in _MATCHING:
            stack.append(_MATCHING[token])
        elif token in _MATCHING.values():
            if not stack or stack.pop() != token:
                raise LinkError("unbalanced TTGIR delimiters")
            if not stack:
                return match.start()
    raise LinkError("unterminated TTGIR region or type")


def _split(text):
    stack = []
    start = 0
    for match in _TOKEN.finditer(text):
        token = match[0]
        if token in _MATCHING:
            stack.append(_MATCHING[token])
        elif token in _MATCHING.values():
            if not stack or stack.pop() != token:
                raise LinkError(f"unbalanced TTGIR list {text}")
        elif token == "," and not stack:
            yield text[start:match.start()].strip()
            start = match.end()
    if stack:
        raise LinkError(f"unterminated TTGIR list {text}")
    if text[start:].strip():
        yield text[start:].strip()


@dataclass(frozen=True)
class _Function:
    start: int
    end: int
    header: str
    body: str
    visibility: str
    parameters: tuple
    result: str


def _parameter(text):
    arg, ty = text.split(":", 1)
    # Location and specialization attributes follow the complete type.
    ty = re.sub(r"\s+(?:\{|loc\().*$", "", ty.strip())
    return arg.strip(), ty


def _functions(text):
    functions = {}
    for match in _FUNCTION.finditer(text):
        visibility, name = match.groups()
        args_end = _closing(text, match.end() - 1)
        body_start = text.find("{\n", args_end)
        if body_start == -1:
            raise LinkError(f"missing body for {name}")
        end = _closing(text, body_start) + 1
        trailing = text[args_end + 1:body_start].strip()
        result = trailing[2:].strip() if trailing.startswith("->") else "()"
        result = result.split(" attributes ", 1)[0].strip()
        if result.startswith("(") and result != "()":
            raise LinkError("multiple results are outside the current linker ABI")
        params = tuple(_parameter(part) for part in _split(text[match.end():args_end]))
        if name in functions:
            raise LinkError(f"duplicate TTGIR symbol {name}")
        functions[name] = _Function(
            match.start(), end, text[match.start():body_start], text[body_start:end],
            visibility or "", params, result,
        )
    return functions


def _find_symbol(functions, name):
    if name in functions:
        return name
    matches = [symbol for symbol in functions if symbol.strip('"').rsplit(".", 1)[-1].split("__", 1)[0] == name]
    if len(matches) != 1:
        raise LinkError(f"expected one function named {name}, found {len(matches)}")
    return matches[0]


def _rename_aliases(text, prefix):
    names = re.findall(r"^#([\w.]+) = ", text, re.M)
    aliases = {name: f"#{prefix}_{name}" for name in names}
    return _ALIAS.sub(lambda match: aliases.get(match[1], match[0]), text)


def _donor_symbols(functions, root):
    names = [root]
    for name in names:
        fn = functions[name]
        if fn.visibility != "private ":
            raise LinkError(f"cannot import an entry point as a private dependency: {name}")
        for ref in _SYMBOL.finditer(fn.body):
            if ref[1] is None or ref[1] in names:
                continue
            if ref[1] not in functions:
                raise LinkError(f"unresolved donor symbol {ref[1]}")
            names.append(ref[1])
    return names


def _module_attributes(text):
    header = _MODULE.search(text)
    if header is None:
        raise LinkError("expected canonical TTGIR module attributes")
    attrs = dict((name.strip().strip('"'), value.strip()) for name, value in
                 (item.split("=", 1) for item in _split(header[1])))
    return header, attrs


def _prepare_host(host, donor_attrs):
    header, host_attrs = _module_attributes(host)
    for attr in ("ttg.target", "ttg.num-warps", "ttg.num-ctas", "ttg.threads-per-warp"):
        if attr not in host_attrs or host_attrs.get(attr) != donor_attrs.get(attr):
            raise LinkError(f"incompatible module attribute {attr}: {host_attrs.get(attr)} vs {donor_attrs.get(attr)}")
    donor_two_ctas = donor_attrs.get("ttng.two-ctas")
    if donor_two_ctas == "true" and host_attrs.get("ttng.two-ctas") != "true":
        updated = re.sub(r'"ttng\.two-ctas"\s*=\s*false', '"ttng.two-ctas" = true', header[1])
        if updated == header[1]:
            updated += ', "ttng.two-ctas" = true'
        return host[:header.start(1)] + updated + host[header.end(1):]
    return host


def _convert(lines, label, value, source, target, aliases):
    if source == target:
        return value
    if source.startswith("!tt.tensordesc<") and target.startswith("!tt.tensordesc<"):
        def expand(ty):
            return _ALIAS.sub(lambda match: aliases.get(match[1], match[0]), ty)

        if expand(source) == expand(target):
            return value
        raise LinkError(f"incompatible tensor descriptors {expand(source)} and {expand(target)}")
    if source.startswith("tensor<") and target.startswith("tensor<"):
        source_shape = next(_split(source[7:-1]))
        target_shape = next(_split(target[7:-1]))
        if source_shape == target_shape:
            result = f"%{label}"
            lines.append(f"    {result} = ttg.convert_layout {value} : {source} -> {target}")
            return result
    raise LinkError(f"incompatible ABI types {source} and {target}")


def link_ttgir(host: str, donor: str, *, stub: str, function: str) -> str:
    """Replace a host's private stub with a call to a private donor function.

    Match targets and launch geometry, import reachable donor functions, and
    bridge differing layouts of otherwise identical tensor types. Both inputs
    must use the canonical TTGIR format emitted by Triton.
    """
    _, donor_attrs = _module_attributes(donor)
    host = _prepare_host(host, donor_attrs)
    host_aliases = set(re.findall(r"^#([\w.]+) = ", host, re.M))
    donor_aliases = re.findall(r"^#([\w.]+) = ", donor, re.M)
    prefix = "gluetron_donor"
    while any(f"{prefix}_{name}" in host_aliases for name in donor_aliases):
        prefix += "_"
    donor = _rename_aliases(donor, prefix)
    host_functions, donor_functions = _functions(host), _functions(donor)
    target_name = _find_symbol(host_functions, stub)
    donor_name = _find_symbol(donor_functions, function)
    target, source = host_functions[target_name], donor_functions[donor_name]
    if target.visibility != "private ":
        raise LinkError(f"cannot replace the public entry point {target_name}")
    if len(target.parameters) != len(source.parameters):
        raise LinkError("stub and donor arity differ")

    names = _donor_symbols(donor_functions, donor_name)
    symbols = {}
    for i, name in enumerate(names):
        replacement = f"gluetron_import_{i}"
        while replacement in host_functions or replacement in symbols.values():
            replacement += "_"
        symbols[name] = replacement

    def rewrite_symbol(match):
        return f"@{symbols[match[1]]}" if match[1] in symbols else match[0]

    aliases = dict(re.findall(r"^#([\w.]+) = (.+)$", host + "\n" + donor, re.M))
    lines = []
    args = [
        _convert(lines, f"gluetron_arg_{i}", arg, host_type, donor_type, aliases)
        for i, ((arg, host_type), (_, donor_type)) in enumerate(zip(target.parameters, source.parameters))
    ]
    types = ", ".join(ty for _, ty in source.parameters)
    call = f"tt.call @{symbols[donor_name]}({', '.join(args)}) : ({types}) -> {source.result}"
    if source.result == target.result == "()":
        lines.extend((f"    {call}", "    tt.return"))
    elif "()" in (source.result, target.result):
        raise LinkError("void and value-returning functions cannot be linked")
    else:
        lines.append(f"    %gluetron_return = {call}")
        value = _convert(lines, "gluetron_result", "%gluetron_return", source.result, target.result, aliases)
        lines.append(f"    tt.return {value} : {target.result}")
    clean_header = re.sub(r"\s+attributes \{noinline = true\}", "", target.header)
    replacement = clean_header.rstrip() + " {\n" + "\n".join(lines) + "\n  }"
    imported = []
    for name in names:
        fn = donor_functions[name]
        text = _SYMBOL.sub(rewrite_symbol, fn.header + fn.body)
        imported.append(re.sub(r"\s+attributes \{noinline = true\}", "", text, count=1))
    aliases = "\n".join(line for line in donor.splitlines() if re.match(r"#([\w.]+) = ", line))
    module = host[:target.start] + replacement + "\n" + "\n".join(imported) + host[target.end:]
    return (aliases + "\n" if aliases else "") + module
