import pandas as pd
import pytest

from sales_prediction.config import RAW_CSV
from sales_prediction.data import (
    SchemaError,
    clean_record,
    load_training_data,
    read_csv,
    validate_frame,
)


def test_valid_record(valid_record):
    clean, errors = clean_record(valid_record, require_target=False)
    assert errors == []
    assert clean == valid_record


@pytest.mark.parametrize(
    ("change", "word"),
    [
        ({"TV": -1}, "TV"),
        ({"Radio": "lots"}, "not a number"),
        ({"Newspaper": None}, "missing"),
        ({"TV": float("inf")}, "not a number"),
    ],
)
def test_invalid_record_has_clear_error(valid_record, change, word):
    _, errors = clean_record(valid_record | change, require_target=False)
    assert len(errors) == 1
    assert word in errors[0]


def test_errors_exist_in_french(valid_record):
    _, errors = clean_record(valid_record | {"TV": -1}, require_target=False, lang="fr")
    assert "doit être" in errors[0]


def test_index_column_is_dropped_and_case_ignored(valid_record):
    frame = pd.DataFrame([valid_record]).rename(columns=str.lower).assign(**{"Unnamed: 0": 1})
    clean, errors = validate_frame(frame)
    assert not errors
    assert list(clean.columns) == ["TV", "Radio", "Newspaper"]


def test_missing_column_is_rejected(valid_record):
    with pytest.raises(SchemaError, match="Missing column"):
        validate_frame(pd.DataFrame([valid_record]).drop(columns="Radio"))


def test_empty_file_is_rejected(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("")
    with pytest.raises(SchemaError, match="readable CSV"):
        read_csv(path)


def test_training_stops_on_invalid_row(artificial_csv, tmp_path):
    frame = pd.read_csv(artificial_csv)
    frame.loc[3, "Sales"] = -5
    path = tmp_path / "bad.csv"
    frame.to_csv(path, index=False)
    with pytest.raises(SchemaError, match="line 5"):
        load_training_data(path)


def test_missing_file_has_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="README"):
        load_training_data(tmp_path / "none.csv")


@pytest.mark.skipif(not RAW_CSV.is_file(), reason="source CSV not redistributed, see README.md")
def test_real_source_file():
    dataset = load_training_data(RAW_CSV)
    assert dataset.rows_raw == 200
    assert dataset.duplicates_removed == 0
