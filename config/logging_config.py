"""
Logging configuration for the Merge Tactics bot.
Logs concisely to stdout and persists timestamped logs to logs/bot.log,
with one-line per-match summaries written to logs/matches.log.
"""

import json
import logging
import os
import sys
import uuid
from datetime import datetime

LOG_DIR = "logs"
BOT_LOG_FILE = os.path.join(LOG_DIR, "bot.log")
MATCH_LOG_FILE = os.path.join(LOG_DIR, "matches.log")
ROUND_LOG_FILE = os.path.join(LOG_DIR, "rounds.jsonl")


def make_match_id():
    """Return a compact, sortable unique identifier for a live match."""
    return f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"


def setup_logging():
    """Setup console + persistent file logging (idempotent)."""
    os.makedirs(LOG_DIR, exist_ok=True)
    root = logging.getLogger()
    root.setLevel(logging.INFO)

    if not root.handlers:
        console = logging.StreamHandler(sys.stdout)
        console.setLevel(logging.INFO)
        console.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
        root.addHandler(console)

        file_handler = logging.FileHandler(BOT_LOG_FILE, encoding="utf-8")
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s: %(message)s", "%Y-%m-%d %H:%M:%S")
        )
        root.addHandler(file_handler)

    return logging.getLogger(__name__)


def append_match_summary(summary_line):
    """Append a timestamped match summary line to logs/matches.log."""
    try:
        os.makedirs(LOG_DIR, exist_ok=True)
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(MATCH_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(f"{ts} | {summary_line}\n")
    except OSError:
        pass


def append_round_record(record, path=ROUND_LOG_FILE):
    """Append one JSONL round telemetry record for Sim-to-Real calibration."""
    try:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        payload = {"schema_version": 1, "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
        payload.update(record)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")
    except (OSError, TypeError, ValueError):
        pass


def get_logger(name):
    """Get a logger instance."""
    return logging.getLogger(name)
