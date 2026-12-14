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
