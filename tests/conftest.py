"""pytest config — skip tests that need heavy deps when not installed."""
import importlib

import pytest


def _has(pkg: str) -> bool:
    try:
        importlib.import_module(pkg)
        return True
    except ImportError:
        return False


def pytest_collection_modifyitems(config, items):
    skip_torch = pytest.mark.skip(reason="torch not installed")
    for item in items:
        if "needs_torch" in item.keywords and not _has("torch"):
            item.add_marker(skip_torch)
