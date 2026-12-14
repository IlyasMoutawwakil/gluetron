import pytest

import gluetron

triton = pytest.importorskip("triton", minversion="3.9")
tl = pytest.importorskip("triton.language")
gluon = pytest.importorskip("triton.experimental.gluon")
gl = pytest.importorskip("triton.experimental.gluon.language")


@triton.jit(noinline=True)
def tile_stub(X, BLOCK: tl.constexpr):
    return tl.full((BLOCK,), 0, tl.float32)


@gluon.jit
def triple_tile(X, BLOCK: gl.constexpr):
    layout: gl.constexpr = gl.BlockedLayout([2], [32], [4], [0])
    i = gl.arange(0, BLOCK, layout=layout)
    return gl.load(X + i) * 3.0


@gluetron.jit(replace={tile_stub: triple_tile})
def mixed_kernel(X, Y, BLOCK: tl.constexpr):
    tl.store(Y + tl.arange(0, BLOCK), tile_stub(X, BLOCK))


def test_jit_lowers_gluon_device_function_without_explicit_entry_point():
    from triton.backends.compiler import GPUTarget

    from gluetron._jit import LinkedSource

    source = LinkedSource(mixed_kernel, {"X": "*fp32", "Y": "*fp32", "BLOCK": "constexpr"}, {"BLOCK": 256})
    kernel = triton.compile(source, target=GPUTarget("cuda", 90, 32), options={"num_warps": 4})
    ptx = kernel.asm["ptx"]
    assert "ld.global" in ptx
    assert "mul.f32" in ptx
    assert "st.global" in ptx


@triton.jit
def default_tile(X, BLOCK: tl.constexpr):
    return tl.load(X + tl.arange(0, BLOCK)) + 5.0


@gluetron.jit(
    replace={default_tile: triple_tile},
    when=lambda target: target.backend == "cuda" and target.arch == 90,
)
def portable_kernel(X, Y, BLOCK: tl.constexpr):
    tl.store(Y + tl.arange(0, BLOCK), default_tile(X, BLOCK))


@pytest.mark.parametrize(("arch", "instruction"), ((80, "add.f32"), (90, "mul.f32")))
def test_device_selector_uses_the_right_loop(arch, instruction):
    from triton.backends.compiler import GPUTarget

    target = GPUTarget("cuda", arch, 32)
    source = portable_kernel._source_for(target)(
        portable_kernel, {"X": "*fp32", "Y": "*fp32", "BLOCK": "constexpr"}, {"BLOCK": 256}
    )
    kernel = triton.compile(source, target=target, options={"num_warps": 4})
    assert instruction in kernel.asm["ptx"]
