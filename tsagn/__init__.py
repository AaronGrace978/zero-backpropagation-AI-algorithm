"""Thermodynamic Self-Assembling Graph Network."""

from .core import GraphStats, StepResult, TSAGN

__all__ = ["GraphStats", "StepResult", "TSAGN"]

_LEGACY = {"Events", "Forecast", "Graph", "MODEL_KEYS", "OnlineLMS", "PORT_OFFSETS", "Rules",
           "main", "simulate", "summarize"}


def __getattr__(name):
    # The original experiments keep their NumPy imports out of the public API.
    if name in _LEGACY:
        from . import _v1
        return getattr(_v1, name)
    raise AttributeError(f"module 'tsagn' has no attribute {name!r}")
