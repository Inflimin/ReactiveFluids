#!/usr/bin/env python3
"""Finite-run bias of the N_D relaxation time measured by
tools/composition_relaxation.py: Ornstein-Uhlenbeck series with a known tau,
the same replicas, run length, pooled-mean ACF and exponential fit, 300
trials per tau (seed 12345).

    python3 tools/report/acf_bias.py NVE 144 237 ...    (7 replicas of 20000)
    python3 tools/report/acf_bias.py CSVR 320 530 ...   (6 replicas of 10000)
"""
import sys, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import composition_relaxation as cr
rng = np.random.default_rng(12345)
def trial(tau, nrep, T, stride=2.0, t1=10.0):
    n = int(T/stride); a = np.exp(-stride/tau)
    runs = []
    for _ in range(nrep):
        x = np.empty(n); x[0] = rng.normal()
        e = rng.normal(size=n)*np.sqrt(1-a*a)
        for k in range(1,n): x[k] = a*x[k-1]+e[k]
        runs.append(x)
    mean = np.mean(np.concatenate(runs)); nlag = int(T/5/stride)+1
    parts = [cr.acf_sum(r-mean, nlag) for r in runs]
    c = sum(p[0] for p in parts)/sum(p[1] for p in parts); c = c/c[0]
    lags = np.arange(nlag)*stride
    f = cr.fit_exp(lags, c, t1, T/5)
    return f["tau"]
cases = [(sys.argv[1], float(a)) for a in sys.argv[2:]]
for label, tau in cases:
    nrep, T = (7, 20000.0) if label.startswith("NVE") else (6, 10000.0)
    v = np.array([trial(tau, nrep, T) for _ in range(300)])
    v = v[np.isfinite(v)]
    print(f"{label} tau_true {tau:7.0f}: fitted median {np.median(v):7.0f}, mean {v.mean():7.0f}, 16-84% {np.percentile(v,16):7.0f}-{np.percentile(v,84):7.0f}")
