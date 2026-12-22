"""OSRGAN super-resolution enhancement (self-contained PyTorch implementation)."""

from qdl_cmfd.sr.enhancer import OSRGANEnhancer, resolve_device
from qdl_cmfd.sr.rrdbnet import RRDB, ResidualDenseBlock, RRDBNet

__all__ = [
    "OSRGANEnhancer",
    "RRDB",
    "RRDBNet",
    "ResidualDenseBlock",
    "resolve_device",
]
