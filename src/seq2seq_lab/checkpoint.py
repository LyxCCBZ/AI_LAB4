from __future__ import annotations

import json
import os
import random
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch


def _fsync_file(path: Path) -> None:
    try:
        with path.open("r+b") as handle:
            os.fsync(handle.fileno())
    except OSError:
        # Some Windows filesystems do not expose fsync for ordinary files.
        pass


def _validate_checkpoint(path: Path, expected_fingerprint: str | None = None) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    required = {"model", "model_config", "optimizer", "scheduler", "epoch", "history"}
    if not required.issubset(checkpoint):
        raise ValueError(f"Checkpoint misses required fields: {path}")
    if expected_fingerprint and checkpoint.get("config_fingerprint") != expected_fingerprint:
        raise ValueError(
            f"Checkpoint configuration does not match current experiment: {path}"
        )
    return checkpoint


def save_checkpoint(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    _fsync_file(temporary)
    if path.name == "last.pt" and path.exists():
        previous = path.with_name("last_prev.pt")
        shutil.copy2(path, previous.with_suffix(".tmp"))
        previous.with_suffix(".tmp").replace(previous)
    temporary.replace(path)


def find_resume_checkpoint(
    run_dir: Path, fingerprint: str, mode: str = "auto"
) -> tuple[Path, dict[str, Any]] | None:
    if mode == "none":
        return None
    candidates = (
        [run_dir / mode]
        if mode not in {"auto", "last", "best"}
        else [run_dir / "last.pt", run_dir / "last_prev.pt", run_dir / "best.pt"]
        if mode in {"auto", "last"}
        else [run_dir / "best.pt", run_dir / "last.pt", run_dir / "last_prev.pt"]
    )
    errors: list[str] = []
    for path in candidates:
        if not path.exists():
            continue
        try:
            return path, _validate_checkpoint(path, fingerprint)
        except Exception as exc:
            errors.append(f"{path.name}: {exc}")
    if errors:
        raise RuntimeError("No valid checkpoint found:\n" + "\n".join(errors))
    return None


def rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])
