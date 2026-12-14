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


@gluetron.jit
def lexical_kernel(X, Y, BLOCK: tl.constexpr):
    base = tl.program_id(0) * BLOCK
    with gluetron.gluon(when=lambda target: target.backend == "cuda" and target.arch == 90):
        layout: gl.constexpr = gl.BlockedLayout([2], [32], [4], [0])
        indices = gl.arange(0, BLOCK, layout=layout)
        tile = gl.load(X + base + indices) * 3.0
    with gluetron.fallback():
        tile = tl.load(X + base + tl.arange(0, BLOCK)) + 5.0
    tl.store(Y + base + tl.arange(0, BLOCK), tile)


@triton.jit
def triple(x):
    return x * 3.0


@gluetron.jit
def lexical_no_fallback(X, Y, BLOCK: tl.constexpr):
    with gluetron.gluon(shape=(BLOCK,), dtype=tl.float32):
        layout: gl.constexpr = gl.BlockedLayout([2], [32], [4], [0])
        tile = triple(gl.load(X + gl.arange(0, BLOCK, layout=layout)))
    tl.store(Y + tl.arange(0, BLOCK), tile)


@pytest.mark.parametrize(("kernel", "arch", "instruction"), (
    (lexical_kernel, 80, "add.f32"),
    (lexical_kernel, 90, "mul.f32"),
    (lexical_no_fallback, 90, "mul.f32"),
))
def test_lexical_gluon_block(kernel, arch, instruction):
    from triton.backends.compiler import GPUTarget

    target = GPUTarget("cuda", arch, 32)
    source = kernel._source_for(target)(
        kernel, {"X": "*fp32", "Y": "*fp32", "BLOCK": "constexpr"}, {"BLOCK": 256}
    )
    binary = triton.compile(source, target=target, options={"num_warps": 4})
    assert "ld.global" in binary.asm["ptx"]
    assert instruction in binary.asm["ptx"]
    assert "st.global" in binary.asm["ptx"]


def test_inline_gemm_preserves_host_descriptor_abi():
    pytest.importorskip("torch")
    from triton.backends.compiler import GPUTarget

    from gluetron._jit import _compile_linked
    from gluetron.examples.gemm_2cta import gluetron_gemm

    def descriptor(rows):
        layout = gl.NVMMASharedLayout.get_default_for([rows, 64], gl.bfloat16, cga_layout=((1, 0),))
        return f"tensordesc<bf16[{rows},64],{layout!r}>"

    signature = {
        "A": "*bf16", "B": "*bf16", "AD": descriptor(256), "BD": descriptor(128),
        "Bias": "*bf16", "C": "*bf16", "M": "i32", "N": "i32", "K": "i32",
        "BM": "constexpr", "BN": "constexpr", "BK": "constexpr", "SLOTS": "constexpr",
    }
    target = GPUTarget("cuda", 100, 32)
    source = gluetron_gemm._source_for(target)(
        gluetron_gemm, signature, {"BM": 256, "BN": 128, "BK": 64, "SLOTS": 3},
    )
    kernel = _compile_linked(source, target=target, options={"num_ctas": 2, "num_warps": 4})
    assert "tcgen05.mma.cta_group::2" in kernel.asm["ptx"]
    assert "cp.async.bulk.tensor" in kernel.asm["ptx"]
    assert "tensormap.replace" not in kernel.asm["ptx"]
    assert kernel.metadata.global_scratch_size == 0
    assert [desc["block_size"] for desc in kernel.metadata.tensordesc_meta] == [[128, 64], [64, 64]]


def test_inline_gemm_falls_back_without_descriptors():
    pytest.importorskip("torch")
    from triton.backends.compiler import GPUTarget

    from gluetron.examples.gemm_2cta import gluetron_gemm

    signature = {
        "A": "*bf16", "B": "*bf16", "AD": "constexpr", "BD": "constexpr", "Bias": "*bf16", "C": "*bf16",
        "M": "i32", "N": "i32", "K": "i32", "BM": "constexpr", "BN": "constexpr",
        "BK": "constexpr", "SLOTS": "constexpr",
    }
    target = GPUTarget("cuda", 80, 32)
    source = gluetron_gemm._source_for(target)(
        gluetron_gemm, signature, {"AD": None, "BD": None, "BM": 64, "BN": 64, "BK": 64, "SLOTS": 3},
    )
    kernel = triton.compile(source, target=target, options={"num_warps": 4})
    assert "mma.sync" in kernel.asm["ptx"]
    assert kernel.metadata.num_ctas == 1
