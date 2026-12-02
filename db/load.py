"""Load the Jena Climate corpus into Supabase (seq.sequences).

Subsamples the 10-minute readings to hourly, splits chronologically
70/15/15 into train/val/test, and batch-inserts. Idempotent: clears
the table first. Run once:

    SUPABASE_URL=... SUPABASE_SERVICE_ROLE_KEY=... python db/load.py
"""

from __future__ import annotations

import csv
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from supabase import create_client

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "data" / "jena_climate_2009_2016.csv"
BATCH = 1000


def read_hourly() -> list[dict]:
    rows, seen = [], set()
    with open(CSV_PATH) as f:
        reader = csv.DictReader(f)
        for row in reader:
            ts = datetime.strptime(row["Date Time"], "%d.%m.%Y %H:%M:%S")
            # the raw file has duplicated and misaligned readings, so
            # select on-the-hour rows explicitly and dedupe by timestamp
            if ts.minute != 0 or ts in seen:
                continue
            seen.add(ts)
            rows.append({
                "ts": ts.replace(tzinfo=timezone.utc).isoformat(),
                "value": float(row["T (degC)"]),
            })
    return rows


def main() -> None:
    rows = read_hourly()
    n = len(rows)
    train_end, val_end = int(n * 0.7), int(n * 0.85)
    for i, row in enumerate(rows):
        row["split"] = ("train" if i < train_end
                        else "val" if i < val_end else "test")
    print(f"{n} hourly rows "
          f"(train {train_end}, val {val_end - train_end}, "
          f"test {n - val_end})")

    client = create_client(os.environ["SUPABASE_URL"],
                           os.environ["SUPABASE_SERVICE_ROLE_KEY"])
    seq = client.schema("seq")
    seq.table("sequences").delete().gt("id", -1).execute()
    for i in range(0, n, BATCH):
        seq.table("sequences").insert(rows[i:i + BATCH]).execute()
        print(f"  inserted {min(i + BATCH, n)}/{n}", flush=True)
    print("done")


if __name__ == "__main__":
    sys.exit(main())
