"""Simulation-based power analysis for the breakpoint test described in Paper G.

Design: N subjects, four load levels, a step of size s at the high-load end.
Model comparison: linear fit vs linear + step at a candidate breakpoint,
F-test for the extra parameter.  Reported effect size is the step divided by
the within-subject residual SD.

Run:  python power_sim.py
"""
import numpy as np
from scipy import stats

rng = np.random.default_rng(20261130)
LEVELS = np.array([0.0, 1.0, 2.0, 3.0])
BREAK = 2.0          # true change point, between 1-back and 2-back
B0, SLOPE = 0.35, -0.02
RESID_SD = 0.05
SUBJ_SD = 0.04


def simulate(n_subj, step):
    subj = rng.normal(0, SUBJ_SD, size=(n_subj, 1))
    base = B0 + SLOPE * LEVELS
    signal = base + step * (LEVELS >= BREAK)
    y = signal + subj + rng.normal(0, RESID_SD, size=(n_subj, len(LEVELS)))
    return y


def fit_linear(y):
    n, k = y.shape
    X = np.column_stack([np.ones(n * k), np.tile(LEVELS, n)])
    yy = y.ravel()
    beta, *_ = np.linalg.lstsq(X, yy, rcond=None)
    rss = ((yy - X @ beta) ** 2).sum()
    return rss, 2


def fit_step(y, break_at):
    n, k = y.shape
    step = (LEVELS >= break_at).astype(float)
    X = np.column_stack([np.ones(n * k), np.tile(LEVELS, n), np.tile(step, n)])
    yy = y.ravel()
    beta, *_ = np.linalg.lstsq(X, yy, rcond=None)
    rss = ((yy - X @ beta) ** 2).sum()
    return rss, 3


def one_run(n_subj, step, n_perm=1):
    y = simulate(n_subj, step)
    rss0, k0 = fit_linear(y)
    best = None
    for b in (1.0, 2.0):
        rss1, k1 = fit_step(y, b)
        df1, df2 = k0, y.size - k1
        f = ((rss0 - rss1) / (k1 - k0)) / (rss1 / df2)
        p = 1 - stats.f.cdf(f, k1 - k0, df2)
        if best is None or p < best[1]:
            best = (b, p)
    return best[0], best[1]


def power(n_subj, step, n_sim=1000, alpha=0.05):
    hits = 0
    for _ in range(n_sim):
        b, p = one_run(n_subj, step)
        if p < alpha and b == BREAK:
            hits += 1
    return hits / n_sim


if __name__ == "__main__":
    for n in (100, 250):
        for step in (0.02, 0.03, 0.04, 0.05):
            d = step / np.sqrt(RESID_SD ** 2 + SUBJ_SD ** 2)
            print(f"N={n:4d}  step={step:.3f}  d={d:.2f}  power={power(n, step):.3f}")
