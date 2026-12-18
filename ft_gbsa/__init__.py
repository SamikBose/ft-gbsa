"""Isolated-ghost GBSA aqueous-reference design correction."""

__all__ = ["GhostGBSAReference"]


def __getattr__(name):
    """Load the optional Python Torch model only when explicitly requested.

    Importing ft_gbsa or its integration/validation modules does not require
    Python torch. ``from ft_gbsa import GhostGBSAReference`` still does.
    """
    if name == "GhostGBSAReference":
        from .model import GhostGBSAReference
        return GhostGBSAReference
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
