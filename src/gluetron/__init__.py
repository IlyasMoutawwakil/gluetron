"""Compose Triton and Gluon at their common TTGIR stage."""

from .linker import LinkError, link_ttgir

__all__ = ["LinkError", "fallback", "gluon", "jit", "link_ttgir"]


def gluon(*, shape=None, dtype=None):
    """Mark a lexical Gluon block inside a Gluetron kernel."""
    raise LinkError("gluetron.gluon() is only valid inside a Gluetron kernel")


def fallback():
    """Mark the portable Triton body immediately following a Gluon block."""
    raise LinkError("gluetron.fallback() is only valid inside a Gluetron kernel")


def jit(fn=None, *, replace=None, when=None, linked_options=None, **options):
    """JIT-compile a Triton kernel, replacing selected calls with Gluon functions.

    Map each `@triton.jit` function to a `@gluon.jit` function.
    The Triton function defines the call's runtime arguments and return type. Donor
    constexprs use the same names as constexprs on the outer Triton kernel.
    Launch the decorated kernel with `kernel[grid](...)` as usual.
    An optional `when(target)` predicate selects the Gluon replacements per
    GPU architecture. On other targets the original Triton bodies run.
    `linked_options` supplies launch defaults only for the linked variant.
    Explicit launch keyword arguments still take precedence.

    Instead of a replacement map, write one top-level `with gluetron.gluon()`
    block and an adjacent `with gluetron.fallback()` Triton block. Both
    assign the same output tile. A block with no fallback needs `shape`
    and `dtype` keyword annotations and is always linked.
    """
    from ._jit import jit as decorate

    return decorate(fn, replace=replace, when=when, linked_options=linked_options, **options)
