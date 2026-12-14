"""Compose Triton and Gluon at their common TTGIR stage."""

from .linker import LinkError, link_ttgir

__all__ = ["LinkError", "jit", "link_ttgir"]


def jit(*, replace, when=None, linked_options=None, **options):
    """JIT-compile a Triton kernel, replacing selected calls with Gluon functions.

    Map each `@triton.jit` function to a `@gluon.jit` function.
    The Triton function defines the call's runtime arguments and return type. Donor
    constexprs use the same names as constexprs on the outer Triton kernel.
    Launch the decorated kernel with `kernel[grid](...)` as usual.
    An optional `when(target)` predicate selects the Gluon replacements per
    GPU architecture. On other targets the original Triton bodies run.
    `linked_options` supplies launch defaults only for the linked variant.
    Explicit launch keyword arguments still take precedence.
    """
    from ._jit import jit as decorate

    return decorate(replace=replace, when=when, linked_options=linked_options, **options)
