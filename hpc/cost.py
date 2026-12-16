#!/usr/bin/env python3
"""Core-hour estimate of a campaign directory made by make_campaign.py.

    python3 hpc/cost.py CAMPAIGN_DIR [--us 0.09]

cost of a run = N x (preparation steps + production steps) x us, with `us`
the measured microseconds per molecule-step including sampling (0.084-0.09
on the development machine for RATTLE at N = 256-2048; re-measure on the
cluster with a pilot and pass --us).
"""
import argparse
import collections
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("campaign", type=Path)
ap.add_argument("--us", type=float, default=0.09)
args = ap.parse_args()
groups = collections.defaultdict(lambda: [0, 0.0, 0.0])
for line in (args.campaign / "tasks.txt").read_text().split():
    inp = json.loads((Path(line) / "input.json").read_text())
    prep = inp["Preparation"]
    steps = prep["LangevinTime"] / prep.get("Dt", inp["Dt"]) + inp["Production"]["Time"] / inp["Dt"]
    hours = inp["N"] * steps * args.us * 1e-6 / 3600
    g = groups[Path(line).parent.name]
    g[0] += 1
    g[1] += hours
    g[2] = max(g[2], hours)
total = sum(g[1] for g in groups.values())
print(f"{'group':18s} {'runs':>5s} {'core-h':>8s} {'longest run h':>14s}")
for name, (n, h, longest) in groups.items():
    print(f"{name:18s} {n:5d} {h:8.1f} {longest:14.1f}")
print(f"{'total':18s} {sum(g[0] for g in groups.values()):5d} {total:8.1f}")
