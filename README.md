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

This kernel computes BF16 `A @ B.T + bias`. The Gluon block selects
two-CTA MMA on B200. The fallback block runs the Triton K loop on other
supported NVIDIA GPUs.

Build the TMA descriptors on the host before launching the B200 variant.
Given contiguous BF16 CUDA tensors `a` and `b`, reuse `ad` and `bd` across
launches with the same tensors and tile shape. The kernel expects `K` to
be a multiple of `BK`. Pass `None` for both descriptors on the Triton fallback.

```python
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

BM, BN, BK = 256, 128, 64
a_layout = gl.NVMMASharedLayout.get_default_for([BM, BK], gl.bfloat16, cga_layout=((1, 0),))
b_layout = gl.NVMMASharedLayout.get_default_for([BN, BK], gl.bfloat16, cga_layout=((1, 0),))
ad = TensorDescriptor.from_tensor(a, [BM, BK], a_layout)
bd = TensorDescriptor.from_tensor(b, [BN, BK], b_layout)
```

```python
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


def supports_two_cta(target):
    return target.backend == "cuda" and target.arch == 100


@gluetron.jit
def gluetron_gemm(A, B, AD, BD, Bias, C, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                  SLOTS: tl.constexpr):
    pid_m, pid_n = tl.program_id(0), tl.program_id(1)
    with gluetron.gluon(when=supports_two_cta, linked_options={"num_ctas": 2}):
        CGA: gl.constexpr = ((1, 0),)
        a_slots = gl.allocate_shared_memory(AD.dtype, (SLOTS, BM, BK), AD.layout)
        b_slots = gl.allocate_shared_memory(BD.dtype, (SLOTS, BN, BK), BD.layout)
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
        acc = gl.warp_specialize(
            [
                (_load_acc, (acc, done)),
                (_load, (AD, BD, a_slots, b_slots, ready, free, pid_m * BM, pid_n * BN, K, BK, SLOTS)),
                (_multiply, (a_slots, b_slots, ready, free, acc, done, K, BK, SLOTS)),
            ],
            [1, 1],
            [24, 24],
        )
    with gluetron.fallback():
        rows = pid_m * BM + tl.arange(0, BM)
        cols = pid_n * BN + tl.arange(0, BN)
        kk = tl.arange(0, BK)
        acc = tl.zeros((BM, BN), tl.float32)
        for step in tl.range(K // BK, num_stages=SLOTS):
            k = step * BK + kk
            a = tl.load(A + rows[:, None] * K + k[None, :], rows[:, None] < M, other=0)
            b = tl.load(B + cols[None, :] * K + k[:, None], cols[None, :] < N, other=0)
            acc = tl.dot(a, b, acc)
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    result = acc + tl.load(Bias + cols, cols < N, other=0)[None, :]
    tl.store(C + rows[:, None] * N + cols[None, :], result, (rows[:, None] < M) & (cols[None, :] < N))
```

### TTGIR API

For compiler tooling, `link_ttgir` also accepts the canonical TTGIR text
emitted by Triton:

```python
from gluetron import link_ttgir

combined = link_ttgir(host_ir, donor_ir, stub="placeholder", function="double_tile")
```

`@gluetron.jit` currently targets NVIDIA. Block inputs can be scalars,
pointers, or host-built tiled Gluon TMA descriptors forwarded directly
from the kernel arguments. The linker supports a single return value or
a void return. A tensor boundary can change layout while keeping its shape and
element type. Module target, CTA count, and warp counts must match.
The NVIDIA two-CTA module flag follows the imported program when needed.

The Python linker has no native build step. The examples use upstream
Triton 3.9 and its compiler APIs. TTGIR is a compiler IR, so support for
another Triton build requires verification. A GPU launch also has to
supply any runtime allocator, descriptors, and stream information required
by the linked kernel.
