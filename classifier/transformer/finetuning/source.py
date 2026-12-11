"""Configure imports from the pretraining code directory (pretraining/)."""

import importlib
import sys
from pathlib import Path

_SOURCE = None
_MODULES = (
    "cached_dataset", "dataset", "fold_branch", "unfolded_branch", "pretrain",
)


def configure_src(path=None):
    global _SOURCE
    source = (
        Path(path) if path is not None
        else Path(__file__).resolve().parent.parent / "pretraining"
    ).resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"pretraining code directory does not exist: {source}")
    for name in _MODULES:
        module = sys.modules.get(name)
        filename = getattr(module, "__file__", None)
        if filename and Path(filename).resolve().parent != source:
            raise RuntimeError(
                f"{name!r} is already imported from {filename}; "
                f"start a fresh interpreter to use {source}"
            )
    source_string = str(source)
    if source_string in sys.path:
        sys.path.remove(source_string)
    sys.path.insert(0, source_string)
    importlib.invalidate_caches()
    _SOURCE = source
    return source


def source_module(name):
    if _SOURCE is None:
        configure_src()
    return importlib.import_module(name)


def initialise_worker(worker_id, src):
    """Configure spawned workers before collating, retaining RNG seeding."""
    configure_src(src)
    try:
        from .data import seed_worker
    except ImportError:
        from data import seed_worker
    seed_worker(worker_id)
