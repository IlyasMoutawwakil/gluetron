"""Compare pure Triton, pure Gluon, and linked GEMM with bias on Blackwell."""

import argparse
from pathlib import Path
from statistics import median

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
    when=supports_two_cta,
    linked_options={"num_ctas": 2},
)
def gluetron_gemm(A, B, Bias, C, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SLOTS: tl.constexpr):
    pid_m, pid_n = tl.program_id(0), tl.program_id(1)
    with gluetron.gluon():
        acc = gluon_loop_cluster(A, B, pid_m, pid_n, M, N, K, BM, BN, BK, SLOTS)
    with gluetron.fallback():
        acc = triton_loop(A, B, pid_m, pid_n, M, N, K, BM, BN, BK, SLOTS)
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    result = acc + tl.load(Bias + cols, cols < N, other=0)[None, :]
    tl.store(C + rows[:, None] * N + cols[None, :], result, (rows[:, None] < M) & (cols[None, :] < N))


def cold_times(launches, repeats=41):
    # Warm every launch before capturing one graph per implementation.
    graphs = {}
    for name, launch in launches.items():
        launch()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            launch()
        graphs[name] = graph

    flush = torch.empty(512 * 1024**2, device="cuda", dtype=torch.int8)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    measurements = {name: ([], []) for name in launches}
    for _ in range(repeats):
        for name, launch in launches.items():
            for samples, run in zip(measurements[name], (launch, graphs[name].replay)):
                flush.zero_()
                start.record()
                run()
                end.record()
                end.synchronize()
                samples.append(start.elapsed_time(end) * 1000)
    return {name: (median(eager), median(graph)) for name, (eager, graph) in measurements.items()}


def run_case(m, n, k, use_two_cta, bench, dump_ptx):
    # Match the tile and stage count on B200. Smaller tiles keep the portable
    # Triton fallback within the shared-memory budget of older NVIDIA GPUs.
    bm, bn, bk, stages = (256, 128, 64, 3) if use_two_cta else (64, 64, 64, 3)
    dtype = torch.bfloat16
    a = torch.randint(-8, 9, (m, k), device="cuda").to(dtype) / 16
    b = torch.randint(-8, 9, (n, k), device="cuda").to(dtype) / 16
    bias = torch.randint(-8, 9, (n,), device="cuda").to(dtype) / 16
    reference = (a.float() @ b.float().T + bias.float()).to(dtype)

    implementations = [("Triton", triton_gemm, {})]
    if use_two_cta:
        implementations.append(("Gluon", gluon_gemm, {"num_ctas": 2}))
    implementations.append(("Gluetron" if use_two_cta else "Gluetron (Triton fallback)", gluetron_gemm, {}))

    launches = {}
    print(f"\n{torch.cuda.get_device_name()} | {m}×{n}×{k} BF16 GEMM + bias", flush=True)
    grid = (triton.cdiv(m, bm), triton.cdiv(n, bn))
    for name, kernel, options in implementations:
        out = torch.full_like(reference, float("nan"))

        def launch(kernel=kernel, out=out, options=options):
            return kernel[grid](a, b, bias, out, m, n, k, bm, bn, bk, stages, num_warps=4, **options)

        program = launch()
        torch.testing.assert_close(out, reference, rtol=0, atol=0, msg=lambda details: f"{name} differs from PyTorch. {details}")
        ptx = program.asm["ptx"]
        if use_two_cta and name in ("Gluon", "Gluetron"):
            assert "tcgen05.mma.cta_group::2" in ptx
            assert "setmaxnreg" in ptx
        if not use_two_cta and name.startswith("Gluetron"):
            assert program.metadata.num_ctas == 1
        if dump_ptx and name.startswith("Gluetron"):
            dump_ptx.write_text(ptx)
        launches[name] = launch
        print(f"{name:28} bit-exact | {program.n_regs:3} registers | {program.n_spills:3} spills "
              f"| {program.metadata.shared:7,} B shared/CTA", flush=True)

    if bench:
        print(f"{'Implementation':28} {'Eager (µs)':>12} {'CUDA graph (µs)':>17}", flush=True)
        for name, (eager, graph) in cold_times(launches).items():
            print(f"{name:28} {eager:12.2f} {graph:17.2f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=int)
    parser.add_argument("--n", type=int)
    parser.add_argument("--k", type=int)
    parser.add_argument("--bench", action="store_true", help="measure cold-weight eager and CUDA-graph latency")
    parser.add_argument("--dump-ptx", type=Path, help="save the Gluetron arm's PTX for the last shape")
    args = parser.parse_args()
    sizes = (16, 256, 4096) if args.bench else (769,)
    if args.m is not None:
        sizes = (args.m,)
    n = args.n if args.n is not None else (4096 if args.bench else 1025)
    k = args.k if args.k is not None else (4096 if args.bench else 512)
    if min(*sizes, n, k) <= 0 or k % 64:
        parser.error("M and N must be positive and K must be a positive multiple of 64")
    if not torch.cuda.is_available() or torch.version.cuda is None or torch.cuda.get_device_capability()[0] < 8:
        parser.error("this BF16 example requires an NVIDIA Ampere or newer GPU")

    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    use_two_cta = supports_two_cta(triton.runtime.driver.active.get_current_target())
    if use_two_cta:
        # Device-built TMA maps require temporary global storage at launch.
        triton.set_allocator(lambda size, alignment, stream: torch.empty(size, device="cuda", dtype=torch.int8))
    for m in sizes:
        run_case(m, n, k, use_two_cta, args.bench, args.dump_ptx)


if __name__ == "__main__":
    main()
