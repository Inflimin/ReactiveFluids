# Local pilot runs (December 2026), compact copy

Small files of the runs made in the cloud development container before the
`christmas2026` campaign (`runs/`, which git ignores): every `input.json`,
`summary.json`, `events.csv`, logs, and the analysis outputs. Left out: the
binary series (`*.bin`, 518 MB), checkpoints and correlator dumps.

These runs are the source of the numbers in `docs/PILOT_RESULTS.md`. The
binary data can be regenerated: `rfmd` is deterministic, so rerunning an
`input.json` with the binary of the commit in its `summary.json` (`git`)
reproduces the run bit for bit.
