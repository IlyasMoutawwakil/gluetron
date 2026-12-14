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

Run the three implementations of BF16 `A @ B.T + bias` with CUDA-enabled
PyTorch and a B200:

```sh
python -m gluetron.examples.gemm_2cta --dump-ptx gemm.ptx
python -m gluetron.examples.gemm_2cta --bench
```

The [complete source](src/gluetron/examples/gemm_2cta.py) includes all three
entry points, input creation, launch grids, and a PyTorch reference:

- `triton_gemm` uses `tl.dot` and a Triton bias and store epilogue.
- `gluon_gemm` uses TMA, a two-CTA warp-specialized Gluon mainloop, and a Gluon epilogue.
- `mixed_gemm` calls the same Gluon mainloop and reuses the Triton epilogue.

The mix is declared on the Triton entry point:

```python
@gluetron.jit(
    replace={triton_loop: gluon_loop_cluster},
    when=supports_two_cta,
    linked_options={"num_ctas": 2},
)
def mixed_gemm(A, B, Bias, C, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SLOTS: tl.constexpr):
    pid_m, pid_n = tl.program_id(0), tl.program_id(1)
    acc = triton_loop(A, B, pid_m, pid_n, M, N, K, BM, BN, BK, SLOTS)
    _triton_epilogue(Bias, C, acc, pid_m, pid_n, M, N, BM, BN)
```

`when` receives the active Triton target. The example selects the Gluon
mainloop for CUDA `sm_100` (B200). The same `mixed_gemm[grid](...)` launch
uses the original Triton functions on other supported NVIDIA GPUs.
`linked_options` supplies launch defaults for the linked variant, and
explicit launch keywords take precedence. Both functions use their usual
`@triton.jit` and `@gluon.jit` decorators. Donor constexprs use names from
the Triton kernel's constexpr parameters.

The default run includes partial output tiles and verifies all outputs bit
for bit. It also verifies two-CTA MMA and warp specialization in the PTX
for the Gluon and linked kernels. The benchmark replays all implementations
in one warmed process and flushes 512 MiB from L2 before every eager or
CUDA-graph sample. On B200 the three arms use the same 256×128×64 tile and
three pipeline stages. The default benchmark uses 16, 256, and 4096 tokens
with N=K=4096. Use `--m`, `--n`, and `--k` to choose a single problem.

From a checkout, `python examples/compile_tile.py` is a smaller example that
compiles for Hopper offline.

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
