"""HCP seven-task analysis: fixation versus task topology.

For every subject, task and run this script builds the task and fixation windows
from the event files, computes parcel-wise correlation matrices per state, and
saves graph metrics (Q, global and weighted efficiency, participation spread,
system segregation) at two edge densities.
"""
import os
import re
import glob
import json
import numpy as np
import networkx as nx
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
from sklearn.covariance import LedoitWolf

ROOT = r"F:\hcp\hcp_task"
OUT = r"F:\PaperG7\results"
TR = 0.72
N_VOL = 405
DENSITIES = (0.10, 0.20)
EXCLUDE = re.compile(r"(Stats|Sync|_cor|_err|_nlr|all_bk)", re.I)
BUFFER = 3.0  # seconds trimmed at each block edge to absorb the HRF


def load_events(evdir):
    """Return list of (onset, duration) for stimulus blocks."""
    events = []
    for f in sorted(glob.glob(os.path.join(evdir, "*.txt"))):
        name = os.path.basename(f)
        if EXCLUDE.search(name.replace(".txt", "")):
            continue
        try:
            rows = np.loadtxt(f, ndmin=2)
        except Exception:
            continue
        if rows.size == 0:
            continue
        if rows.shape[1] < 2:
            continue
        for row in rows:
            onset, dur = float(row[0]), float(row[1])
            if dur >= 1.0:
                events.append((onset, dur))
    return events


def state_masks(events, n_vol):
    t = (np.arange(n_vol) + 0.5) * TR
    task = np.zeros(n_vol, dtype=bool)
    for onset, dur in events:
        task |= (t >= onset) & (t < onset + dur)
    # fixation: outside any task block, at least BUFFER seconds from a block edge
    near = np.zeros(n_vol, dtype=bool)
    for onset, dur in events:
        near |= (t >= onset - BUFFER) & (t < onset + dur + BUFFER)
    fixation = (~near)
    return task, fixation


def shrunk_corr(ts):
    """Ledoit-Wolf shrinkage correlation, needed because fixation windows have
    fewer volumes than parcels (p >> n)."""
    lw = LedoitWolf(assume_centered=True).fit(ts.T)
    cov = lw.covariance_
    d = np.sqrt(np.diag(cov))
    return cov / np.outer(d, d)


def graph_metrics(ts, density):
    r = shrunk_corr(ts)
    np.fill_diagonal(r, 0.0)
    n = r.shape[0]
    iu = np.triu_indices(n, 1)
    thr = np.quantile(np.abs(r[iu]), 1 - density)
    A = (np.abs(r) >= thr).astype(float)
    np.fill_diagonal(A, 0.0)
    G = nx.from_numpy_array(A)

    best_q, best_comms = -1.0, None
    for seed in range(3):
        comms = nx.community.louvain_communities(G, seed=seed, resolution=1.0)
        q = nx.community.modularity(G, comms)
        if q > best_q:
            best_q, best_comms = q, comms

    # efficiency measures via scipy (C implementation; networkx Dijkstra is ~1000x slower)
    def efficiency(adj, weighted):
        csr = sp.csr_matrix(adj)
        D = dijkstra(csr, directed=False)
        np.fill_diagonal(D, np.inf)
        with np.errstate(divide="ignore"):
            inv = np.where(np.isfinite(D) & (D > 0), 1.0 / D, 0.0)
        return float(inv.sum() / (n * (n - 1)))

    e_glob = efficiency(A, weighted=False)

    W = np.clip(r, 0, None)
    np.fill_diagonal(W, 0.0)
    Wd = np.where(W > 0, 1.0 / np.maximum(W, 1e-9), 0.0)
    e_w = efficiency(Wd, weighted=True)

    # system segregation on the z-transformed correlations
    z = np.arctanh(np.clip(r, -0.999, 0.999))
    label = np.zeros(n, dtype=int)
    for k, c in enumerate(best_comms):
        for node in c:
            label[node] = k
    same = label[:, None] == label[None, :]
    iu2 = np.triu_indices(n, 1)
    within = z[iu2][same[iu2]]
    between = z[iu2][~same[iu2]]
    seg = (within.mean() - between.mean()) / within.mean() if within.mean() != 0 else np.nan

    # participation coefficient spread
    comm_sizes = np.bincount(label)
    P = np.zeros(n)
    for i in range(n):
        k_i = A[i].sum()
        if k_i == 0:
            continue
        s = 0.0
        for c in range(len(comm_sizes)):
            k_ic = A[i][label == c].sum()
            s += (k_ic / k_i) ** 2
        P[i] = 1 - s

    return {"Q": float(best_q), "Eglob": float(e_glob), "Ew": float(e_w),
            "segregation": float(seg), "P_mean": float(P.mean()), "P_sd": float(P.std())}


def dvars(ts):
    d = np.diff(ts, axis=1)
    return float(np.sqrt((d ** 2).mean()))


def process_subject(sub):
    recs = []
    sdir = os.path.join(ROOT, "subjects", sub)
    for task in sorted(os.listdir(sdir)):
        tdir = os.path.join(sdir, task)
        if not os.path.isdir(tdir):
            continue
        for run in sorted(os.listdir(tdir)):
            rdir = os.path.join(tdir, run)
            dpath = os.path.join(rdir, "data.npy")
            if not os.path.exists(dpath):
                continue
            data = np.load(dpath)
            n_vol = data.shape[1]
            if n_vol < 120:
                continue
            events = load_events(os.path.join(rdir, "EVs"))
            task_m, fix_m = state_masks(events, n_vol)
            if task_m.sum() < 30 or fix_m.sum() < 15:
                continue
            for state, mask in (("task", task_m), ("fix", fix_m)):
                ts = data[:, mask]
                ts = (ts - ts.mean(axis=1, keepdims=True)) / (ts.std(axis=1, keepdims=True) + 1e-12)
                for dens in DENSITIES:
                    m = graph_metrics(ts, dens)
                    m.update({"subject": sub, "task": task, "run": run, "state": state,
                              "density": dens, "n_vol": int(mask.sum()), "dvars": dvars(ts)})
                    recs.append(m)
    return recs


def main():
    os.makedirs(OUT, exist_ok=True)
    subs = sorted(os.listdir(os.path.join(ROOT, "subjects")))
    from multiprocessing import Pool
    recs = []
    with Pool(6) as pool:
        for i, out in enumerate(pool.imap_unordered(process_subject, subs), 1):
            recs.extend(out)
            print(f"[{i}/{len(subs)}] rows {len(recs)}", flush=True)
    with open(os.path.join(OUT, "task_state_metrics.json"), "w") as f:
        json.dump(recs, f)


if __name__ == "__main__":
    main()
