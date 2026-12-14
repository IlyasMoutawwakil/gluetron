"""Run a Triton GEMM with a two-CTA, warp-specialized Gluon mainloop on B200."""

import argparse
from hashlib import sha256
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton._C.libtriton import ir, passes
from triton.compiler.compiler import ASTSource, make_backend
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon._runtime import GluonASTSource
from triton.experimental.gluon.language.nvidia.blackwell import (
    TensorMemoryLayout,
    allocate_tensor_memory,
    mbarrier,
    tcgen05_commit,
    tcgen05_mma,
    tcgen05_mma_barrier_count,
    tma,
)
from triton.runtime.cache import get_cache_manager

from gluetron import link_ttgir


@triton.jit(noinline=True)
def loop_stub(A, B, pid_m, pid_n, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Defines the ABI of the typed call. Gluetron replaces this function body.
    rows = (pid_m * BM + tl.arange(0, BM)) % M
    cols = (pid_n * BN + tl.arange(0, BN)) % N
    kk = tl.arange(0, BK)
    a = A + rows[:, None] * K + kk[None, :]
    b = B + kk[:, None] + cols[None, :] * K
    acc = tl.zeros((BM, BN), tl.float32)
    for step in range(K // BK):
        acc = tl.dot(tl.load(a + step * BK), tl.load(b + step * BK), acc)
    return acc


@triton.jit
def biased_gemm(A, B, Bias, C, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Ordinary Triton grid mapping, row/column masks, bias, and output store.
    pid_m, pid_n = tl.program_id(0), tl.program_id(1)
    acc = loop_stub(A, B, pid_m, pid_n, M, N, K, BM, BN, BK)
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    result = acc + tl.load(Bias + cols, cols < N, other=0)[None, :]
    tl.store(C + rows[:, None] * N + cols[None, :], result, (rows[:, None] < M) & (cols[None, :] < N))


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


@gluon.jit
def loop_module_cluster(A, B, Out, M, N, K, BM: gl.constexpr, BN: gl.constexpr, BK: gl.constexpr, SLOTS: gl.constexpr):
    output = gluon_loop_cluster(A, B, gl.program_id(0), gl.program_id(1), M, N, K, BM, BN, BK, SLOTS)
    layout: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [4, 1], [1, 0], cga_layout=((1, 0),))
    rows = gl.arange(0, BM, layout=gl.SliceLayout(1, layout))
    cols = gl.arange(0, BN, layout=gl.SliceLayout(0, layout))
    gl.store(Out + rows[:, None] * BN + cols[None, :], gl.convert_layout(output, layout))


class LinkedGemm(ASTSource):
    """Lower the two frontends and continue upstream compilation from linked TTGIR."""

    def __init__(self, fn, signature, constexprs, attrs):
        super().__init__(fn, signature, constexprs, attrs)
        self.ext = "llir"

    def hash(self):
        key = super().hash() + loop_module_cluster.cache_key + Path(__file__).read_text()
        return sha256(key.encode()).hexdigest()

    def make_ir(self, target, options, codegen_fns, module_map, context):
        backend = make_backend(target)
        host = super().make_ir(target, options, codegen_fns, module_map, context)
        host = backend.make_ttir(host, {}, options, target.arch)
        host = backend.make_ttgir(host, {}, options, target.arch)
        tiles = {axis: self.constants[(self.fn.arg_names.index(axis),)] for axis in ("BM", "BN", "BK")}
        constants = {**tiles, "SLOTS": options.num_stages}
        signature = {"A": "*bf16", "B": "*bf16", "Out": "*fp32", "M": "i32", "N": "i32", "K": "i32"}
        signature.update(dict.fromkeys(constants, "constexpr"))
        donor = GluonASTSource(loop_module_cluster, signature, constants, self.attrs)
        donor = donor.make_ir(target, options, codegen_fns, module_map, context)
        donor = backend.gluon_to_ttgir(donor, {}, options, target.arch)

        combined = link_ttgir(str(host), str(donor), stub="loop_stub", function="gluon_loop_cluster")
        cache = get_cache_manager(sha256(combined.encode()).hexdigest())
        path = cache.put(combined, "linked_gemm.ttgir")
        linked = ir.parse_mlir_module(path, context)
        linked.context = context
        pm = ir.pass_manager(context)
        passes.gluon.add_inliner(pm)
        passes.ttgpuir.add_remove_layout_conversions(pm)
        passes.common.add_canonicalizer(pm)
        passes.common.add_cse(pm)
        pm.run(linked, "link_gemm_mainloop")
        return linked


def compile_gemm(bm, bn, bk, stages):
    signature = {
        "A": "*bf16", "B": "*bf16", "Bias": "*bf16", "C": "*bf16",
        "M": "i32", "N": "i32", "K": "i32", "BM": "constexpr", "BN": "constexpr", "BK": "constexpr",
    }
    constants = {"BM": bm, "BN": bn, "BK": bk}
    attrs = {(0,): [["tt.divisibility", 16]], (1,): [["tt.divisibility", 16]]}
    source = LinkedGemm(biased_gemm, signature, constants, attrs)
    return triton.compile(source, options={"num_ctas": 2, "num_warps": 4, "num_stages": stages})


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
    program = compile_gemm(bm, bn, bk, stages)
    ptx = program.asm["ptx"]
    assert "tcgen05.mma.cta_group::2" in ptx
    assert "setmaxnreg" in ptx
    if args.dump_ptx:
        args.dump_ptx.write_text(ptx)

    grid = (triton.cdiv(m, bm), triton.cdiv(n, bn), 1)
    program[grid](a, b, bias, out, m, n, k)
    reference = (a.float() @ b.float().T + bias.float()).to(dtype)
    torch.testing.assert_close(out, reference, rtol=0, atol=0)
    print(f"{torch.cuda.get_device_name()} | {m}×{n}×{k} BF16 GEMM + bias | bit-exact vs PyTorch")
    print(f"PTX | two-CTA tcgen05 MMA and warp specialization | {program.metadata.shared:,} B shared memory per CTA")


if __name__ == "__main__":
    main()
