"""Versioned JSON formats and safe, atomic file operations."""

from __future__ import annotations

import functools
import json
import math
import os
from importlib import resources
from pathlib import Path
import tempfile

from jsonschema import Draft202012Validator


class ValidationError(ValueError):
    """A malformed or inconsistent model input."""


def _reject_constant(value: str):
    raise ValidationError(f"JSON number {value} is not finite")


def read_json(path: Path) -> dict:
    try:
        with path.open(encoding="utf-8") as stream:
            data = json.load(stream, parse_constant=_reject_constant)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValidationError(f"Cannot read {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValidationError(f"{path}: expected a JSON object")
    return data


@functools.lru_cache(maxsize=1)
def _package_schema() -> dict:
    return json.loads(resources.files("membrane").joinpath("schema.json").read_text(encoding="utf-8"))


def validate_schema(data: dict, kind: str) -> None:
    schema = _package_schema()
    if kind not in schema["$defs"]:
        raise ValueError(f"Unknown format kind: {kind}")
    wrapper = {"$ref": f"#/$defs/{kind}", "$defs": schema["$defs"]}
    errors = sorted(Draft202012Validator(wrapper).iter_errors(data), key=lambda e: (list(map(str, e.absolute_path)), e.message))
    if errors:
        error = errors[0]
        location = ".".join(map(str, error.absolute_path)) or "root"
        detail = error.message
        if error.context:
            detail += "; " + "; ".join(sub.message for sub in error.context[:3])
        raise ValidationError(f"{kind}.{location}: {detail}")
    check_finite(data)


def check_finite(value, label: str = "root") -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            check_finite(item, f"{label}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            check_finite(item, f"{label}[{index}]")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValidationError(f"{label}: non-finite number")


def relative_path(base: Path, name: str) -> Path:
    raw = Path(name)
    if raw.is_absolute() or raw.drive or not name or "\\" in name:
        raise ValidationError(f"Path must be relative to {base}: {name!r}")
    if any(part in ("..", "") for part in raw.parts):
        raise ValidationError(f"Path escapes {base}: {name!r}")
    result = (base / raw).resolve()
    if not result.is_relative_to(base.resolve()):
        raise ValidationError(f"Path escapes {base}: {name!r}")
    return result


def write_json(path: Path, data: dict) -> None:
    check_finite(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=".membrane-", suffix=".json", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)
