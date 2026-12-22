"""Backward-compatible CLI wrapper for OSRGAN super-resolution enhancement.

Delegates to ``qdl_cmfd.cli.osrgan_main`` now that the vendored ``basicsr``
and ``realesrgan`` snapshots have been replaced by ``qdl_cmfd.sr``.
"""

from __future__ import annotations

import sys
from pathlib import Path


def main() -> int:
    try:
        from qdl_cmfd.cli import osrgan_main
    except ImportError:
        repo_src = Path(__file__).resolve().parents[1] / "src"
        if repo_src.is_dir():
            sys.path.insert(0, str(repo_src))
        from qdl_cmfd.cli import osrgan_main
    return osrgan_main()


if __name__ == "__main__":
    raise SystemExit(main())
