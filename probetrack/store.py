"""Calibration records, one file per camera serial number. Lengths in millimeters."""
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def save(path, record: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {**record, "saved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "units": "mm"}
    path.write_text(json.dumps(record, indent=2, default=lambda a: np.asarray(a).tolist()))


def load(path) -> dict:
    return json.loads(Path(path).read_text())
