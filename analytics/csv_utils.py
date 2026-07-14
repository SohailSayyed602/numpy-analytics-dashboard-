"""
csv_utils.py
============
Small helper to turn an uploaded CSV into a numeric numpy array plus
column names, without requiring pandas. Non-numeric columns are
reported separately rather than silently dropped, so the UI can tell
the user what got excluded and why.
"""
from __future__ import annotations

import csv
import io

import numpy as np


class CSVParseError(ValueError):
    pass


def parse_numeric_csv(file_obj, max_rows: int = 5000) -> tuple[np.ndarray, list[str], list[str]]:
    """
    Parameters
    ----------
    file_obj : a file-like object (e.g. Django UploadedFile) opened for reading
    max_rows : safety cap on number of data rows processed

    Returns
    -------
    (data, numeric_columns, skipped_columns)
    """
    raw = file_obj.read()
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8-sig", errors="replace")

    reader = csv.reader(io.StringIO(raw))
    try:
        header = next(reader)
    except StopIteration:
        raise CSVParseError("The CSV file appears to be empty.")

    header = [h.strip() for h in header]
    rows = []
    for i, row in enumerate(reader):
        if i >= max_rows:
            break
        if row:
            rows.append(row)

    if not rows:
        raise CSVParseError("No data rows found after the header.")

    n_cols = len(header)
    columns_values: list[list[str]] = [[] for _ in range(n_cols)]
    for row in rows:
        for c in range(n_cols):
            columns_values[c].append(row[c].strip() if c < len(row) else "")

    numeric_columns, skipped_columns = [], []
    numeric_data = []
    for name, values in zip(header, columns_values):
        parsed = _try_parse_numeric(values)
        if parsed is None:
            skipped_columns.append(name)
        else:
            numeric_columns.append(name)
            numeric_data.append(parsed)

    if not numeric_columns:
        raise CSVParseError("No numeric columns were found to analyze.")

    data = np.array(numeric_data, dtype=float).T  # rows = samples, cols = features
    return data, numeric_columns, skipped_columns


def _try_parse_numeric(values: list[str]) -> list[float] | None:
    out = []
    for v in values:
        if v == "":
            return None
        try:
            out.append(float(v))
        except ValueError:
            return None
    return out
