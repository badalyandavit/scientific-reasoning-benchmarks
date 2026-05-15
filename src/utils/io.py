from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_json(path: str | Path, obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_json_atomic(
    path: str | Path,
    obj: Any,
    *,
    indent: int | None = 2,
    ensure_ascii: bool = False,
    sort_keys: bool = False,
) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(p.parent),
            prefix=f".{p.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            json.dump(obj, handle, indent=indent, ensure_ascii=ensure_ascii, sort_keys=sort_keys)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
            temp_path = Path(handle.name)
        temp_path.replace(p)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def _iter_jsonl_rows(rows: Mapping[str, Any] | Iterable[Mapping[str, Any]]) -> Iterable[Mapping[str, Any]]:
    if isinstance(rows, Mapping):
        yield rows
        return
    yield from rows


def append_jsonl(
    path: str | Path,
    rows: Mapping[str, Any] | Iterable[Mapping[str, Any]],
    *,
    ensure_ascii: bool = True,
) -> int:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with p.open("a", encoding="utf-8") as f:
        for row in _iter_jsonl_rows(rows):
            f.write(json.dumps(row, ensure_ascii=ensure_ascii) + "\n")
            count += 1
    return count


def write_jsonl(
    path: str | Path,
    rows: Mapping[str, Any] | Iterable[Mapping[str, Any]],
    *,
    overwrite: bool = True,
    ensure_ascii: bool = True,
) -> int:
    p = Path(path)
    if p.exists() and not overwrite:
        raise FileExistsError(f"{p} already exists. Use overwrite=True to replace it.")
    p.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with p.open("w", encoding="utf-8") as f:
        for row in _iter_jsonl_rows(rows):
            f.write(json.dumps(row, ensure_ascii=ensure_ascii) + "\n")
            count += 1
    return count
