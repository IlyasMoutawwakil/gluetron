# Gluetron

Gluetron links separately lowered Triton and Gluon functions within the same
GPU kernel. A Triton entry point can keep its launch geometry and epilogue
while a Gluon function supplies the hardware-specific computation.

Both frontends already lower to TTGIR. Gluetron matches the modules' target,
warp count, and CTA geometry, copies the private donor functions and their
dependencies, and inserts layout conversions at the typed call boundary.
The caller then resumes compilation with upstream Triton.

## Try it

Install from GitHub with the upstream Triton wheel:

```sh
pip install 'gluetron[triton] @ git+https://github.com/IlyasMoutawwakil/gluetron.git'
```

### Complete GEMM example

This example computes BF16 `A @ B.T + bias` with CUDA-enabled PyTorch.
Save it as `gemm_2cta.py` and run `python gemm_2cta.py`.

- `triton_gemm` uses `tl.dot` and a Triton epilogue.
- `gluon_gemm` uses a two-CTA warp-specialized Gluon mainloop and a Gluon epilogue.
- `gluetron_gemm` uses the same Gluon mainloop with a Triton epilogue on B200.
  On other NVIDIA GPUs with BF16 support, the same launch uses the Triton loop.

`@gluetron.jit` takes a replacement map, a predicate on the active target,
and launch defaults for the linked variant. The script launches each
applicable kernel and checks its output against PyTorch.

```python
import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.blackwell import (
    TensorMemoryLayout,
    allocate_tensor_memory,
    mbarrier,
    tcgen05_commit,
    tcgen05_mma,
    tcgen05_mma_barrier_count,
    tma,
)

import gluetron


@gluon.jit
def _load(ad, bd, a_slots, b_slots, ready, free, m, n, K, BK: gl.constexpr, SLOTS: gl.constexpr):
    bytes_per_cta: gl.constexpr = ad.nbytes_per_cta + bd.nbytes_per_cta
    for step in range(gl.cdiv(K, BK)):
        slot = step % SLOTS
        mbarrier.wait(free.index(slot), ((step // SLOTS) & 1) ^ 1, pred=step >= SLOTS)
        bar = ready.index(slot)
        mbarrier.expect(bar, bytes_per_cta)
        tma.async_load(ad, [m, step * BK], bar, a_slots.index(slot), multicast=True)
        tma.async_load(bd, [n, step * BK], bar, b_slots.index(slot), multicast=True)


@gluon.jit
def _multiply(a_slots, b_slots, ready, free, acc, done, K, BK: gl.constexpr, SLOTS: gl.constexpr):
    for step in range(gl.cdiv(K, BK)):
        slot = step % SLOTS
        mbarrier.wait(ready.index(slot), (step // SLOTS) & 1)
        tcgen05_mma(
            a_slots.index(slot), b_slots.index(slot).permute((1, 0)), acc,
            use_acc=step > 0, multicast=True, mbarriers=[free.index(slot)],
        )
    tcgen05_commit(done, descs=[a_slots.index(0), b_slots.index(0)])


@gluon.jit
def _load_acc(acc, done):
    mbarrier.wait(done, 0)
    return acc.load()


@gluon.jit
def gluon_loop_cluster(
    A, B, pid_m, pid_n, M, N, K,
    BM: gl.constexpr, BN: gl.constexpr, BK: gl.constexpr, SLOTS: gl.constexpr,
):
    CGA: gl.constexpr = ((1, 0),)
    a_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BM, BK], A.dtype.element_ty, cga_layout=CGA)
    b_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BN, BK], B.dtype.element_ty, cga_layout=CGA)
    ad = tma.make_tensor_descriptor(A, [M, K], [K, 1], [BM, BK], a_layout)
    bd = tma.make_tensor_descriptor(B, [N, K], [K, 1], [BN, BK], b_layout)
    a_slots = gl.allocate_shared_memory(ad.dtype, (SLOTS, BM, BK), ad.layout)
    b_slots = gl.allocate_shared_memory(bd.dtype, (SLOTS, BN, BK), bd.layout)
    tmem: gl.constexpr = TensorMemoryLayout([BM // 2, BN], col_stride=1, cga_layout=CGA, two_ctas=True)
    acc = allocate_tensor_memory(gl.float32, (BM, BN), tmem)
    ready = mbarrier.allocate_mbarrier(batch=SLOTS, two_ctas=True)
    free = mbarrier.allocate_mbarrier(batch=SLOTS)
    done = mbarrier.allocate_mbarrier()
    arrivals: gl.constexpr = tcgen05_mma_barrier_count(
        [a_slots.index(0), b_slots.index(0)], multicast=True, two_ctas=True
    )
    for i in gl.static_range(SLOTS):
        mbarrier.init(ready.index(i), count=1)
        mbarrier.init(free.index(i), count=arrivals)
    mbarrier.init(done, count=arrivals)
    return gl.warp_specialize(
        [
            (_load_acc, (acc, done)),
            (_load, (ad, bd, a_slots, b_slots, ready, free, pid_m * BM, pid_n * BN, K, BK, SLOTS)),
            (_multiply, (a_slots, b_slots, ready, free, acc, done, K, BK, SLOTS)),
        ],
        [1, 1],
        [24, 24],
    )


@gluon.jit
def gluon_gemm(A, B, Bias, C, M, N, K, BM: gl.constexpr, BN: gl.constexpr, BK: gl.constexpr, SLOTS: gl.constexpr):
    pid_m, pid_n = gl.program_id(0), gl.program_id(1)
    acc = gluon_loop_cluster(A, B, pid_m, pid_n, M, N, K, BM, BN, BK, SLOTS)

    # The standalone Gluon kernel spells out the epilogue layouts.
    layout: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [4, 1], [1, 0], cga_layout=((1, 0),))
    rows = pid_m * BM + gl.arange(0, BM, layout=gl.SliceLayout(1, layout))
    cols = pid_n * BN + gl.arange(0, BN, layout=gl.SliceLayout(0, layout))
    bias = gl.load(Bias + cols, cols < N, other=0)
    result = gl.convert_layout(acc, layout) + bias[None, :]
    gl.store(C + rows[:, None] * N + cols[None, :], result, (rows[:, None] < M) & (cols[None, :] < N))


@triton.jit
def triton_loop(A, B, pid_m, pid_n, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                SLOTS: tl.constexpr):
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for step in tl.range(K // BK, num_stages=SLOTS):
        k = step * BK + kk
        a = tl.load(A + rows[:, None] * K + k[None, :], rows[:, None] < M, other=0)
        b = tl.load(B + cols[None, :] * K + k[:, None], cols[None, :] < N, other=0)
        acc = tl.dot(a, b, acc)
    return acc


@triton.jit
def triton_gemm(A, B, Bias, C, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SLOTS: tl.constexpr):
    pid_m, pid_n = tl.program_id(0), tl.program_id(1)
    acc = triton_loop(A, B, pid_m, pid_n, M, N, K, BM, BN, BK, SLOTS)
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    result = acc + tl.load(Bias + cols, cols < N, other=0)[None, :]
    tl.store(C + rows[:, None] * N + cols[None, :], result, (rows[:, None] < M) & (cols[None, :] < N))


def supports_two_cta(target):
    return target.backend == "cuda" and target.arch == 100


@gluetron.jit(
    replace={triton_loop: gluon_loop_cluster},
    when=supports_two_cta,
    linked_options={"num_ctas": 2},
)
def gluetron_gemm(A, B, Bias, C, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SLOTS: tl.constexpr):
    pid_m, pid_n = tl.program_id(0), tl.program_id(1)
    acc = triton_loop(A, B, pid_m, pid_n, M, N, K, BM, BN, BK, SLOTS)
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    result = acc + tl.load(Bias + cols, cols < N, other=0)[None, :]
    tl.store(C + rows[:, None] * N + cols[None, :], result, (rows[:, None] < M) & (cols[None, :] < N))


def main():
    # BF16 GEMM with a row tail and a column tail.
    m, n, k = 769, 1025, 512
    triton_target = triton.runtime.driver.active.get_current_target()
    use_two_cta = supports_two_cta(triton_target)
    bm, bn, bk = (256, 128, 64) if use_two_cta else (64, 64, 64)
    stages = 3
    grid = (triton.cdiv(m, bm), triton.cdiv(n, bn))

    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    device, dtype = "cuda", torch.bfloat16
    a = torch.randint(-8, 9, (m, k), device=device).to(dtype) / 16
    b = torch.randint(-8, 9, (n, k), device=device).to(dtype) / 16
    bias = torch.randint(-8, 9, (n,), device=device).to(dtype) / 16
    expected = (a.float() @ b.float().T + bias.float()).to(dtype)
    shape = (m, n, k, bm, bn, bk, stages)

    triton_out = torch.empty_like(expected)
    triton_gemm[grid](a, b, bias, triton_out, *shape, num_warps=4)
    torch.testing.assert_close(triton_out, expected, rtol=0, atol=0)

    if use_two_cta:
        # Device-built TMA maps require temporary global storage.
        triton.set_allocator(lambda size, alignment, stream: torch.empty(size, device=device, dtype=torch.int8))
        gluon_out = torch.empty_like(expected)
        gluon_gemm[grid](a, b, bias, gluon_out, *shape, num_ctas=2, num_warps=4)
        torch.testing.assert_close(gluon_out, expected, rtol=0, atol=0)

    gluetron_out = torch.empty_like(expected)
    gluetron_gemm[grid](a, b, bias, gluetron_out, *shape, num_warps=4)
    torch.testing.assert_close(gluetron_out, expected, rtol=0, atol=0)
    print("Triton, Gluon, and Gluetron match PyTorch" if use_two_cta else "Triton and its fallback match PyTorch")


if __name__ == "__main__":
    main()
```

### TTGIR API

For compiler tooling, `link_ttgir` also accepts the canonical TTGIR text
emitted by Triton:

```python
from gluetron import link_ttgir

combined = link_ttgir(host_ir, donor_ir, stub="placeholder", function="double_tile")
```

`@gluetron.jit` currently targets NVIDIA and takes scalar and pointer
arguments at the call boundary. The linker supports a single return value or
a void return. A tensor boundary can change layout while keeping its shape and
element type. Module target, CTA count, and warp counts must match.
The NVIDIA two-CTA module flag follows the imported program when needed.

The Python linker has no native build step. The examples use upstream
Triton 3.9 and its compiler APIs. TTGIR is a compiler IR, so support for
another Triton build requires verification. A GPU launch also has to
supply any runtime allocator, descriptors, and stream information required
by the linked kernel.
