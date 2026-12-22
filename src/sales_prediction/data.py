"""Loading and validation of advertising data. Invalid input gives an explicit message."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CHANNELS, TARGET
from .messages import message

logger = logging.getLogger(__name__)

# Hard plausibility bounds: outside, the value is an error, not just unusual.
LOW, HIGH = 0.0, 100_000.0
_NAMES = {c.lower(): c for c in (*CHANNELS, TARGET)}


class SchemaError(ValueError):
    """The file or record does not match the expected schema."""


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonicalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the known columns (any letter case); the row index of the source is dropped."""
    mapping = {c: _NAMES[k] for c in df.columns if (k := str(c).strip().lower()) in _NAMES}
    renamed = df.rename(columns=mapping)[list(mapping.values())]
    if renamed.columns.duplicated().any():
        twice = sorted(set(renamed.columns[renamed.columns.duplicated()]))
        raise SchemaError(f"Several columns have the same meaning: {', '.join(twice)}.")
    return renamed


def clean_number(column: str, value: object, lang: str = "en") -> tuple[float | None, str | None]:
    """Validate one amount. Returns the number, or None and an error message."""
    if value is None or pd.isna(value):
        return None, message("missing", lang, column=column)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None, message("not_number", lang, column=column, value=value)
    if not np.isfinite(number):
        return None, message("not_number", lang, column=column, value=value)
    if not LOW <= number <= HIGH:
        return None, message("bounds", lang, column=column, value=number, low=LOW, high=HIGH)
    return number, None


def clean_record(row: dict, require_target: bool, lang: str = "en") -> tuple[dict, list[str]]:
    """Validate one record. Returns the cleaned record and its error messages."""
    out, errors = {}, []
    for column in (*CHANNELS, *([TARGET] * require_target)):
        out[column], error = clean_number(column, row.get(column), lang)
        if error:
            errors.append(error)
    return out, errors


def validate_frame(
    df: pd.DataFrame, require_target: bool = False, lang: str = "en"
) -> tuple[pd.DataFrame, dict[int, list[str]]]:
    """Validate a table. Returns valid rows (original index kept) and errors by index."""
    df = canonicalise_columns(df)
    needed = [*CHANNELS, *([TARGET] * require_target)]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise SchemaError(
            f"Missing column(s): {', '.join(missing)}. Expected: {', '.join(needed)}."
        )
    if df.empty:
        raise SchemaError("The file has no data row.")
    good, errors = {}, {}
    for index, row in zip(df.index, df.to_dict("records"), strict=True):
        record, problems = clean_record(row, require_target, lang)
        if problems:
            errors[index] = problems
        else:
            good[index] = record
    return pd.DataFrame.from_dict(good, orient="index", columns=needed), errors


def read_csv(source) -> pd.DataFrame:
    try:
        return pd.read_csv(source)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise SchemaError(f"The file is not a readable CSV: {exc}") from exc


@dataclass(frozen=True)
class Dataset:
    """Training table after validation and removal of exact duplicates."""

    frame: pd.DataFrame
    rows_raw: int
    duplicates_removed: int
    sha256: str


def load_training_data(path: Path) -> Dataset:
    """Load a labelled CSV. Any invalid row stops the training."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Data file not found: {path}. See 'Data' in README.md.")
    clean, errors = validate_frame(read_csv(path), require_target=True)
    if errors:
        shown = [f"line {i + 2}: {'; '.join(e)}" for i, e in list(errors.items())[:10]]
        raise SchemaError(f"{len(errors)} invalid row(s) in {path.name}:\n" + "\n".join(shown))
    # Identical rows could land on both sides of the split and leak the answer.
    frame = clean.drop_duplicates().reset_index(drop=True)
    removed = len(clean) - len(frame)
    logger.info("Loaded %d rows, removed %d exact duplicate(s)", len(clean), removed)
    return Dataset(frame, len(clean), removed, sha256_file(path))


def row_hashes(frame: pd.DataFrame) -> list[str]:
    """Stable fingerprint of each row, used to know which rows a model has already seen."""
    return [
        hashlib.sha256("|".join(str(float(v)) for v in row).encode()).hexdigest()[:16]
        for row in frame[[*CHANNELS, TARGET]].itertuples(index=False)
    ]
