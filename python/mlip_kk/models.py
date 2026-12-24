"""Finding MLIP models (PET, MACE, MACE-POLAR), and fetching published PET models."""

from __future__ import annotations

import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

from ._backend import core as _core

REPOSITORY = "peterspackman/pet-kokkos-models"
_URL = "https://huggingface.co/{repo}/resolve/main/{file}"


def data_dir() -> Path:
    """Where downloaded models go."""
    base = os.environ.get("XDG_DATA_HOME") or os.path.join(os.path.expanduser("~"), ".local", "share")
    return Path(base) / "pet" / "models"


def download(name: str, directory: str | os.PathLike | None = None) -> Path:
    """Download a published PET model into ``directory`` (default ``data_dir()``)."""
    target = Path(directory) if directory is not None else data_dir()
    target.mkdir(parents=True, exist_ok=True)
    for suffix in (".json", ".safetensors"):
        dest = target / f"{name}{suffix}"
        if dest.exists():
            continue
        url = _URL.format(repo=REPOSITORY, file=f"{name}{suffix}")
        with urllib.request.urlopen(url) as response, tempfile.NamedTemporaryFile(
            dir=target, prefix=f".{name}{suffix}.", delete=False
        ) as tmp:
            shutil.copyfileobj(response, tmp)
        os.chmod(tmp.name, 0o644)
        os.replace(tmp.name, dest)
    return target / name


def resolve(spec: str, fetch: bool = True) -> str:
    """Resolve a model name or path prefix to what the C++ library loads."""
    if os.sep in spec or "/" in spec or Path(f"{spec}.json").exists() or Path(spec).exists():
        return spec
    if _core.find_model(spec) is not None:
        return spec
    if not fetch:
        raise FileNotFoundError(
            f"MLIP model '{spec}' not found; looked in: " + ", ".join(_core.model_search_dirs())
        )
    return str(download(spec))
