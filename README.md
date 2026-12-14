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

### Two-CTA GEMM with bias on Blackwell

With a CUDA-enabled PyTorch installation and a B200, run:

```sh
python -m gluetron.examples.gemm_2cta --dump-ptx gemm.ptx
```

The [GEMM example](src/gluetron/examples/gemm_2cta.py) keeps tile indexing,
the bias, and the masked output store in ordinary Triton. The Gluon function
owns the K loop, where a producer warp uses TMA to fill shared operand rings
and a consumer warp issues two-CTA tcgen05 MMA into tensor memory. Gluetron
joins them at the typed call in TTGIR so the result flows into the Triton
epilogue in the same GPU launch.

The example runs BF16 `A @ B.T + bias` with partial output tiles, checks the
result against PyTorch, and checks the PTX for `tcgen05.mma.cta_group::2` and
`setmaxnreg`. Use `--m`, `--n`, and `--k` to choose dimensions.

From a checkout, `python examples/compile_tile.py` is a smaller example that
compiles for Hopper offline.

The public function takes the canonical TTGIR text emitted by Triton:

```python
from gluetron import link_ttgir

combined = link_ttgir(host_ir, donor_ir, stub="placeholder", function="double_tile")
```

The prototype imports private functions with one tensor return or a void
return. A tensor boundary can change layout while keeping its shape and
element type. Module target, CTA count, and warp counts must match.
The NVIDIA two-CTA module flag follows the imported program when needed.

The Python linker has no native build step. The examples use upstream
Triton 3.9 and its compiler APIs. TTGIR is a compiler IR, so support for
another Triton build requires verification. A GPU launch also has to
supply any runtime allocator, descriptors, and stream information required
by the linked kernel.
