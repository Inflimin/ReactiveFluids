#!/usr/bin/env python3
"""Progress of a campaign: python3 hpc/status.py CAMPAIGN_DIR -> status.csv + one line."""
import csv
import json
import sys
from pathlib import Path

camp = Path(sys.argv[1])
rows = []
for line in (camp / "tasks.txt").read_text().split():
    d = Path(line)
    inp = json.loads((d / "input.json").read_text())
    r = {"run": d.name, "state": "pending", "time": 0.0, "target": inp["Production"]["Time"]}
    s = d / inp.get("Output", "out") / "summary.json"
    if s.exists():
        j = json.loads(s.read_text())
        r["time"] = j.get("time", 0.0)
        r["state"] = "done" if (d / "DONE").exists() else "partial"
    err = d / "stderr.log"
    if err.exists() and ("panicked" in err.read_text() or "error:" in err.read_text()):
        r["state"] = "FAILED"
    rows.append(r)
with open(camp / "status.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
n = {k: sum(r["state"] == k for r in rows) for k in ("done", "partial", "pending", "FAILED")}
print(" ".join(f"{k} {v}" for k, v in n.items()), f"of {len(rows)}; {camp}/status.csv")
