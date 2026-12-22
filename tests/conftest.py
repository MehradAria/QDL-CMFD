"""Shared pytest fixtures for QDL-CMFD tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from qdl_cmfd.config import get_repo_root


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return get_repo_root()


@pytest.fixture(scope="session")
def lr_image_path(repo_root: Path) -> Path:
    return repo_root / "Images" / "LR.jpg"


@pytest.fixture(scope="session")
def sr_image_path(repo_root: Path) -> Path:
    return repo_root / "Images" / "SR.jpg"
