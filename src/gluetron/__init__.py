"""Compose Triton and Gluon at their common TTGIR stage."""

from .linker import LinkError, link_ttgir

__all__ = ["LinkError", "jit", "link_ttgir"]


def jit(*, replace, **options):
    """JIT-compile a Triton kernel, replacing selected calls with Gluon functions.

    Map each `@triton.jit(noinline=True)` stub to a `@gluon.jit` function.
    The stub defines the call's runtime arguments and return type. Donor
    constexprs use the same names as constexprs on the outer Triton kernel.
    Launch the decorated kernel with `kernel[grid](...)` as usual.
    """
    from ._jit import jit as decorate

    return decorate(replace=replace, **options)
