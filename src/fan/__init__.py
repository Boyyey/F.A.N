"""
Failure Anticipation Networks (FAN) package.

This package implements a research-grade prototype of a neural architecture
that jointly predicts task answers and its own failure modes.
"""

from importlib import metadata

__all__ = ["__version__"]


def __getattr__(name: str):
    if name == "__version__":
        try:
            return metadata.version("fan")
        except metadata.PackageNotFoundError:  # pragma: no cover
            return "0.1.0-dev"
    raise AttributeError(name)
