"""Compile a mixed Triton/Gluon vector kernel for sm_90 without a GPU."""

from hashlib import sha256

import triton
import triton.language as tl
from triton._C.libtriton import ir
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import ASTSource, make_backend
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon._runtime import GluonASTSource
from triton.runtime.cache import get_cache_manager

from gluetron import link_ttgir


@triton.jit(noinline=True)
def placeholder(X, block, BLOCK: tl.constexpr):
    i = block * BLOCK + tl.arange(0, BLOCK)
    return tl.load(X + i)


@triton.jit
def triton_host(X, Y, BLOCK: tl.constexpr):
    block = tl.program_id(0)
    tile = placeholder(X, block, BLOCK)
    tl.store(Y + block * BLOCK + tl.arange(0, BLOCK), tile)


@gluon.jit(noinline=True)
def double_tile(X, block, BLOCK: gl.constexpr):
    layout: gl.constexpr = gl.BlockedLayout([2], [32], [4], [0])
    i = block * BLOCK + gl.arange(0, BLOCK, layout=layout)
    return 2 * gl.load(X + i)


@gluon.jit
def gluon_donor(X, Y, BLOCK: gl.constexpr):
    block = gl.program_id(0)
    tile = double_tile(X, block, BLOCK)
    i = block * BLOCK + gl.arange(0, BLOCK, layout=tile.type.layout)
    gl.store(Y + i, tile)


def lower(source, target, options):
    backend = make_backend(target)
    stages = {}
    backend.add_stages(stages, options, source.language)
    ctx = ir.context()
    ir.load_dialects(ctx)
    backend.load_dialects(ctx)
    module = source.make_ir(target, options, backend.get_codegen_implementation(options), backend.get_module_map(), ctx)
    for name in list(stages)[list(stages).index(source.ext):]:
        module = stages[name](module, {})
        if name == "ttgir":
            return str(module)
    raise ValueError("the backend did not produce TTGIR")


def main():
    target = GPUTarget("cuda", 90, 32)
    summary = {"num_warps": 4}
    options = make_backend(target).parse_options(summary)
    signature = {"X": "*fp32", "Y": "*fp32", "BLOCK": "constexpr"}
    constants = {"BLOCK": 256}
    attrs = {(0,): [["tt.divisibility", 16]], (1,): [["tt.divisibility", 16]]}
    host = lower(ASTSource(triton_host, signature, constants, attrs), target, options)
    donor = lower(GluonASTSource(gluon_donor, signature, constants, attrs), target, options)
    linked = link_ttgir(host, donor, stub="placeholder", function="double_tile")
    cache = get_cache_manager(sha256(linked.encode()).hexdigest())
    path = cache.put(linked, "gluetron_example.ttgir")
    program = triton.compile(path, target=target, options=summary)
    assert "st.global" in program.asm["ptx"]
    print(f"Compiled linked {program.name} for {target.arch}: {program.metadata.shared} bytes of shared memory")


if __name__ == "__main__":
    main()
