"""SQLite storage for prediction history, plus CSV export."""

import csv
import io
import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

DEFAULT_DB = Path(__file__).resolve().parent.parent / "history" / "predictions.db"

COLUMNS = [
    "id",
    "created_at",
    "source",
    "predicted_class",
    "confidence",
    "threshold",
    "low_confidence",
    "model_name",
    "probabilities",
]


def _resolve_db(db_path):
    if db_path is not None:
        return Path(db_path)
    env_db = os.environ.get("WASTE_HISTORY_DB")
    return Path(env_db) if env_db else Path(DEFAULT_DB)


def _connect(db_path=None):
    target = _resolve_db(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(target, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """CREATE TABLE IF NOT EXISTS predictions (
               id INTEGER PRIMARY KEY AUTOINCREMENT,
               created_at TEXT NOT NULL,
               source TEXT NOT NULL,
               predicted_class TEXT NOT NULL,
               confidence REAL NOT NULL,
               threshold REAL NOT NULL,
               low_confidence INTEGER NOT NULL,
               model_name TEXT NOT NULL,
               probabilities TEXT NOT NULL)"""
    )
    return conn


def add_prediction(
    source,
    predicted_class,
    confidence,
    threshold,
    model_name,
    probabilities,
    db_path=None,
):
    with closing(_connect(db_path)) as conn, conn:
        cursor = conn.execute(
            "INSERT INTO predictions (created_at, source, predicted_class, confidence, "
            "threshold, low_confidence, model_name, probabilities) VALUES (?,?,?,?,?,?,?,?)",
            (
                datetime.now().astimezone().isoformat(timespec="seconds"),
                source,
                predicted_class,
                float(confidence),
                float(threshold),
                int(float(confidence) < float(threshold)),
                model_name,
                json.dumps(probabilities),
            ),
        )
        return cursor.lastrowid


def fetch_predictions(category=None, db_path=None):
    """Return predictions ordered newest first."""
    query, params = "SELECT * FROM predictions", ()
    if category:
        query, params = query + " WHERE predicted_class = ?", (category,)
    with closing(_connect(db_path)) as conn:
        return [dict(r) for r in conn.execute(query + " ORDER BY id DESC", params)]


def clear_history(db_path=None):
    with closing(_connect(db_path)) as conn, conn:
        conn.execute("DELETE FROM predictions")


def to_csv(rows):
    def safe(value):
        # Prevent spreadsheet applications from interpreting text cells as formulas.
        if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r")):
            return "'" + value
        return value

    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=COLUMNS, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: safe(v) for k, v in row.items()})
    return buffer.getvalue()
