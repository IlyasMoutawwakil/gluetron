"""Compose Triton and Gluon at their common TTGIR stage."""

from .linker import LinkError, link_ttgir

__all__ = ["LinkError", "link_ttgir"]
