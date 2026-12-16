#!/usr/bin/env python3
"""Progress of a campaign.

    python3 -I hpc/status.py CAMPAIGN_DIR                        # status.csv + one line
    python3 -I hpc/status.py CAMPAIGN_DIR --unfinished-elements  # e.g. "0,3,7"

States of a run directory (written by hpc/run_tasks.sh), first match wins:

    done     DONE exists: rfmd finished;
    locked   the newest launch record of launches.jsonl has no exit record:
             a worker runs it now (or was killed hard, e.g. node failure);
    FAILED   FAILED exists (rfmd exited with an error; the file holds the rc),
             or stderr.log shows a panic or "error:" after its last
             "=== launch" marker (a worker that died before writing FAILED);
    partial  out/summary.json exists (a checkpoint was written);
    pending  never ran.

Only the stderr of the latest launch counts, so an error that a later launch
got past does not mark the run FAILED forever.

--unfinished-elements prints the comma-separated indices of the array
elements (CAMPAIGN/elements/<k>.txt) holding a run that is neither done nor
FAILED, i.e. the elements hpc/resubmit.sh submits again. It prints an empty
line if there are none.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python3 -I drops the script dir
import costmodel  # noqa: E402

MARKER = "=== launch "
STATES = ("done", "partial", "pending", "FAILED", "locked")


def last_launch_open(d: Path) -> bool:
    """True if the newest launch record in launches.jsonl has no exit record."""
    f = d / "launches.jsonl"
    if not f.exists():
        return False
    records = []
    for ln in f.read_text().splitlines():
        try:
            records.append(json.loads(ln))
        except json.JSONDecodeError:  # empty, or cut short by a crash
            pass
    launches = [r for r in records if r.get("event") == "launch"]
    if not launches:
        return False
    last = launches[-1]["id"]
    return not any(r.get("event") == "exit" and r.get("id") == last for r in records)


def stderr_of_last_launch(d: Path) -> str:
    """The text of stderr.log after its last launch marker (whole file if none)."""
    f = d / "stderr.log"
    if not f.exists():
        return ""
    text = f.read_text(errors="replace")
    i = text.rfind(MARKER)
    return text if i < 0 else text[i:]


def run_state(d: Path) -> dict:
    """One row of status.csv for run directory d."""
    try:
        inp = json.loads((d / "input.json").read_text())
        target = inp["Production"]["Time"]
    except (OSError, ValueError, KeyError, TypeError):  # rfmd rejects it too: FAILED
        inp, target = {}, None
    row = {"run": d.name, "state": "pending", "time": 0.0, "target": target}
    summary = d / inp.get("Output", "out") / "summary.json"
    if summary.exists():
        row["time"] = json.loads(summary.read_text()).get("time", 0.0)
        row["state"] = "partial"
    err = stderr_of_last_launch(d)
    if (d / "DONE").exists():
        row["state"] = "done"
    elif last_launch_open(d):
        row["state"] = "locked"
    elif (d / "FAILED").exists() or "panicked" in err or "error:" in err:
        row["state"] = "FAILED"
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("campaign", type=Path)
    ap.add_argument("--unfinished-elements", action="store_true",
                    help="print the array indices whose element holds runs neither done nor FAILED")
    args = ap.parse_args()
    camp = args.campaign.resolve()
    rows = {d: run_state(Path(d)) for d in costmodel.read_tasks(camp)}

    if args.unfinished_elements:
        elements = costmodel.read_elements(camp)
        if elements is None:
            sys.exit(f"status.py: {camp}/elements does not exist (run hpc/pack.py)")
        todo = [k for k, el in enumerate(elements)
                if any(rows[d]["state"] not in ("done", "FAILED") for d in el)]
        print(",".join(map(str, todo)))
        return

    with open(camp / "status.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(next(iter(rows.values()))))
        w.writeheader()
        w.writerows(rows.values())
    n = {k: sum(r["state"] == k for r in rows.values()) for k in STATES}
    print(" ".join(f"{k} {v}" for k, v in n.items()), f"of {len(rows)}; {camp}/status.csv")


if __name__ == "__main__":
    main()
