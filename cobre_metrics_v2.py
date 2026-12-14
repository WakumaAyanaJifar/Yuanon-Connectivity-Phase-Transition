"""COBRE metrics with the same estimator used for the HCP task battery.

Ledoit-Wolf shrinkage, 10% edge density, Louvain best-of-three, scipy efficiencies.
"""
import os
import glob
import json
import numpy as np
import networkx as nx
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
from scipy.stats import wilcoxon
from sklearn.covariance import LedoitWolf

PARC = r"F:\ds000115\parcels"
OUT = r"F:\PaperG7\results"
DENS = 0.10
LOADS = ("0back", "1back", "2back")


def shrunk_corr(ts):
    lw = LedoitWolf(assume_centered=True).fit(ts.T)
    cov = lw.covariance_
    d = np.sqrt(np.diag(cov))
    return cov / np.outer(d, d)


def metrics(ts):
    r = shrunk_corr(ts)
    np.fill_diagonal(r, 0.0)
    n = r.shape[0]
    iu = np.triu_indices(n, 1)
    thr = np.quantile(np.abs(r[iu]), 1 - DENS)
    A = (np.abs(r) >= thr).astype(float)
    np.fill_diagonal(A, 0.0)
    G = nx.from_numpy_array(A)

    best_q, best_comms = -1.0, None
    for seed in range(3):
        comms = nx.community.louvain_communities(G, seed=seed)
        q = nx.community.modularity(G, comms)
        if q > best_q:
            best_q, best_comms = q, comms

    def efficiency(adj):
        D = dijkstra(sp.csr_matrix(adj), directed=False)
        np.fill_diagonal(D, np.inf)
        inv = np.where(np.isfinite(D) & (D > 0), 1.0 / D, 0.0)
        return float(inv.sum() / (n * (n - 1)))

    e_glob = efficiency(A)
    W = np.clip(r, 0, None)
    np.fill_diagonal(W, 0.0)
    e_w = efficiency(np.where(W > 0, 1.0 / np.maximum(W, 1e-9), 0.0))

    z = np.arctanh(np.clip(r, -0.999, 0.999))
    label = np.zeros(n, dtype=int)
    for k, c in enumerate(best_comms):
        for node in c:
            label[node] = k
    same = label[:, None] == label[None, :]
    iu2 = np.triu_indices(n, 1)
    within = z[iu2][same[iu2]]
    between = z[iu2][~same[iu2]]
    seg = (within.mean() - between.mean()) / within.mean()

    P = np.zeros(n)
    sizes = np.bincount(label)
    for i in range(n):
        k_i = A[i].sum()
        if k_i == 0:
            continue
        P[i] = 1 - sum((A[i][label == c].sum() / k_i) ** 2 for c in range(len(sizes)))

    d = np.diff(ts, axis=1)
    return {"Q": float(best_q), "Eglob": float(e_glob), "Ew": float(e_w),
            "segregation": float(seg), "P_sd": float(P.std()),
            "dvars": float(np.sqrt((d ** 2).mean()))}


def main():
    rows = []
    for f in sorted(glob.glob(os.path.join(PARC, "*.npz"))):
        sub = os.path.basename(f)[:-4]
        d = np.load(f)
        for load in LOADS:
            ts = d[load]
            ts = ts[np.isfinite(ts).all(axis=1)]
            ts = (ts - ts.mean(1, keepdims=True)) / (ts.std(1, keepdims=True) + 1e-12)
            m = metrics(ts)
            m.update({"subject": sub, "load": load})
            rows.append(m)
        print(sub, len(rows), flush=True)
    json.dump(rows, open(os.path.join(OUT, "cobre_metrics.json"), "w"))

    import pandas as pd
    df = pd.DataFrame(rows)
    summary = {}
    for metric in ["Q", "Eglob", "Ew", "segregation", "P_sd"]:
        w = df.pivot(index="subject", columns="load", values=metric)
        line = {}
        for a, b in (("0back", "2back"), ("0back", "1back"), ("1back", "2back")):
            dlt = (w[b] - w[a]).dropna()
            line[f"{a}_vs_{b}"] = {"mean": float(dlt.mean()), "dz": float(dlt.mean() / dlt.std(ddof=1)),
                                   "p": float(wilcoxon(dlt).pvalue)}
        curv = (w["1back"] - 0.5 * (w["0back"] + w["2back"])).dropna()
        line["curvature"] = {"mean": float(curv.mean()), "p": float(wilcoxon(curv).pvalue)}
        summary[metric] = line
        print(metric, {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in line.items()})
    json.dump(summary, open(os.path.join(OUT, "cobre_summary.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
