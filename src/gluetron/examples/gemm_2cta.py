"""Run a Triton GEMM with a two-CTA, warp-specialized Gluon mainloop on B200."""

import argparse
from pathlib import Path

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


@gluon.jit(noinline=True)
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


@triton.jit(noinline=True)
def loop_stub(A, B, pid_m, pid_n, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SLOTS: tl.constexpr):
    # Declares the tile returned by the Gluon mainloop.
    return tl.full((BM, BN), 0, tl.float32)


@gluetron.jit(replace={loop_stub: gluon_loop_cluster})
def biased_gemm(A, B, Bias, C, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SLOTS: tl.constexpr):
    # Ordinary Triton grid mapping, row/column masks, bias, and output store.
    pid_m, pid_n = tl.program_id(0), tl.program_id(1)
    acc = loop_stub(A, B, pid_m, pid_n, M, N, K, BM, BN, BK, SLOTS)
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    result = acc + tl.load(Bias + cols, cols < N, other=0)[None, :]
    tl.store(C + rows[:, None] * N + cols[None, :], result, (rows[:, None] < M) & (cols[None, :] < N))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=int, default=769)
    parser.add_argument("--n", type=int, default=1025)
    parser.add_argument("--k", type=int, default=512)
    parser.add_argument("--dump-ptx", type=Path)
    args = parser.parse_args()
    m, n, k = args.m, args.n, args.k
    bm, bn, bk, stages = 256, 128, 64, 3
    if min(m, n, k) <= 0 or k % bk:
        parser.error("M and N must be positive and K must be a positive multiple of 64")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        parser.error("this example requires a datacenter Blackwell GPU such as B200")

    torch.manual_seed(0)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    a = torch.randint(-8, 9, (m, k), device=device).to(dtype) / 16
    b = torch.randint(-8, 9, (n, k), device=device).to(dtype) / 16
    bias = torch.randint(-8, 9, (n,), device=device).to(dtype) / 16
    out = torch.empty((m, n), device=device, dtype=dtype)

    # Device-built TMA maps require temporary global storage at launch.
    triton.set_allocator(lambda size, alignment, stream: torch.empty(size, device=device, dtype=torch.int8))
    grid = (triton.cdiv(m, bm), triton.cdiv(n, bn))
    program = biased_gemm[grid](a, b, bias, out, m, n, k, bm, bn, bk, stages, num_ctas=2, num_warps=4)
    ptx = program.asm["ptx"]
    assert "tcgen05.mma.cta_group::2" in ptx
    assert "setmaxnreg" in ptx
    if args.dump_ptx:
        args.dump_ptx.write_text(ptx)

    reference = (a.float() @ b.float().T + bias.float()).to(dtype)
    torch.testing.assert_close(out, reference, rtol=0, atol=0)
    print(f"{torch.cuda.get_device_name()} | {m}×{n}×{k} BF16 GEMM + bias | bit-exact vs PyTorch")
    print(f"PTX | two-CTA tcgen05 MMA and warp specialization | {program.metadata.shared:,} B shared memory per CTA")


if __name__ == "__main__":
    main()
