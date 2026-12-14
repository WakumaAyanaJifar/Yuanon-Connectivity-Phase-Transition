"""Final Paper G analysis run on the three datasets actually held.

1. HCP working-memory task fMRI (100 subjects x 2 runs, Glasser 360)
2. behavioural d' from Stats.txt
3. motion proxy (DVARS) computed from the task series

Outputs
    results/final_results.json
    results/final_table.csv
    figures/fig7_final.png
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from diptest import diptest

BASE = Path(__file__).resolve().parents[1]
RES = BASE / "results"
FIG = BASE / "figures"
TASK = Path(r"F:\hcp\hcp_task\subjects")

METRICS = ["modularity", "efficiency", "participation", "strength", "efficiency_w", "segregation"]
CONDS = ["fixation", "0back", "2back"]


# --------------------------------------------------------------------------
def dvars_table() -> pd.DataFrame:
    """Mean DVARS per subject, run and condition (condition-specific motion)."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import paperg_hcp as ph

    rows = []
    for subj in sorted([p for p in TASK.iterdir() if p.is_dir()]):
        for run in ("tfMRI_WM_LR", "tfMRI_WM_RL"):
            f = subj / "WM" / run / "data.npy"
            if not f.exists():
                continue
            x = np.load(f).astype(float)
            x = (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-12)
            d = np.sqrt(((np.diff(x, axis=1)) ** 2).mean(axis=0))   # length n-1
            evs = [(t, 1) for t in ph.load_events(subj / "WM" / run / "EVs", "0bk")]
            evs += [(t, 2) for t in ph.load_events(subj / "WM" / run / "EVs", "2bk")]
            lab = ph.label_volumes(x.shape[1], evs)
            for code, name in ((0, "fixation"), (1, "0back"), (2, "2back")):
                idx = np.where(lab[1:] == code)[0]
                if len(idx) > 10:
                    rows.append(dict(subject=subj.name, run=run, condition=name,
                                     dvars=float(np.median(d[idx]))))
    return pd.DataFrame(rows)


def boot_ci(x, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    m = np.array([rng.choice(x, len(x)).mean() for _ in range(n)])
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    df = pd.read_csv(RES / "subject_metrics.csv")
    sub = df[(df.run == "mean") & (df.note.fillna("") == "")].copy()
    runs = df[(df.run != "mean") & (df.note.fillna("") == "")].copy()
    sub["subject"] = sub["subject"].astype(str)
    runs["subject"] = runs["subject"].astype(str)

    beh = pd.read_csv(BASE / "analysis" / "behaviour.csv")
    beh["subject"] = beh["subject"].astype(str)
    d0 = beh[beh.cond == 0].groupby("subject")["dprime"].mean()
    d2 = beh[beh.cond == 2].groupby("subject")["dprime"].mean()

    dv = dvars_table()
    dv.to_csv(RES / "motion_proxy.csv", index=False)
    dv["subject"] = dv["subject"].astype(str)
    dv_cond = dv.groupby(["subject", "condition"])["dvars"].mean().rename("motion").reset_index()
    dv_subj = dv_cond.groupby("subject")["motion"].mean()
    dv_subj.index = dv_subj.index.astype(str)

    out = {"n_subjects": int(sub.subject.nunique()), "results": {}, "verdict": {}}

    # ---- A. condition means and paired tests -----------------------------
    A = {}
    for m in METRICS:
        p = sub.pivot_table(index="subject", columns="condition", values=m).dropna()
        a, b, c = p["fixation"], p["0back"], p["2back"]
        A[m] = dict(
            mean={k: round(float(v), 4) for k, v in zip(CONDS, (a.mean(), b.mean(), c.mean()))},
            p_fix0=float(stats.wilcoxon(a, b).pvalue),
            p_02=float(stats.wilcoxon(b, c).pvalue),
            dz_fix0=round(float((b - a).mean() / (b - a).std(ddof=1)), 2),
            dz_02=round(float((c - b).mean() / (c - b).std(ddof=1)), 2),
        )
    out["results"]["state_difference"] = A

    # ---- B. curvature ----------------------------------------------------
    B = {}
    for m in METRICS:
        p = sub.pivot_table(index="subject", columns="condition", values=m).dropna()
        delta = p["0back"] - 0.5 * (p["fixation"] + p["2back"])
        lo, hi = boot_ci(delta.values)
        B[m] = dict(mean=round(float(delta.mean()), 4), ci95=[round(lo, 4), round(hi, 4)],
                    sig=bool(lo > 0 or hi < 0), pct_pos=int((delta > 0).sum()))
    out["results"]["curvature"] = B

    # ---- C. bimodality ---------------------------------------------------
    CURV_BIN = {}
    for m in ("modularity", "efficiency_w", "segregation"):
        p = sub.pivot_table(index="subject", columns="condition", values=m).dropna()
        for tag, v in (("2back", p["2back"].values),
                       ("delta", (p["2back"] - p["0back"]).values)):
            dip, pv = diptest(v)
            CURV_BIN[f"{m}:{tag}"] = dict(dip=round(float(dip), 4), p=float(pv), bimodal=bool(pv < 0.05))
    out["results"]["bimodality"] = CURV_BIN

    # ---- D. continuous load proxy ----------------------------------------
    D = dict(d0=round(float(d0.mean()), 2), d2=round(float(d2.mean()), 2),
             dz=round(float((d2 - d0).mean() / (d2 - d0).std(ddof=1)), 2),
             p=float(stats.wilcoxon(d0, d2).pvalue), corr={})
    for m in ("modularity", "efficiency_w", "segregation"):
        q = sub.pivot_table(index="subject", columns="condition", values=m).dropna()
        common = q.index.intersection(d2.index)
        rho, pv = stats.spearmanr(d2.loc[common], q.loc[common, "2back"])
        D["corr"][m] = dict(rho=round(float(rho), 2), p=float(pv))
    out["results"]["load_proxy"] = D

    # ---- E. reliability --------------------------------------------------
    E = {}
    for m in METRICS:
        vals = []
        for c in CONDS:
            w = runs[runs.condition == c].pivot_table(index="subject", columns="run", values=m).dropna()
            if len(w) > 5:
                vals.append(float(w.corr().iloc[0, 1]))
        E[m] = round(float(np.mean(vals)), 2)
    out["results"]["reliability"] = E

    # ---- F. motion proxy and adjusted models -----------------------------
    merged = sub.merge(dv_cond, on=["subject", "condition"], how="inner")
    merged["motion_z"] = (merged["motion"] - merged["motion"].mean()) / merged["motion"].std()
    F = {"motion_by_condition": {}, "adjusted": {}, "corr_motion_metric": {}}
    for c in CONDS:
        F["motion_by_condition"][c] = round(float(merged[merged.condition == c]["motion"].mean()), 4)
    import statsmodels.formula.api as smf

    for m in ("modularity", "efficiency_w", "segregation"):
        d = merged[["subject", "condition", m, "motion_z"]].dropna()
        d["condition"] = pd.Categorical(d["condition"], CONDS)
        fit = smf.mixedlm(f"{m} ~ C(condition) + motion_z", d, groups=d["subject"]).fit(reml=True)
        F["adjusted"][m] = {
            k: dict(coef=round(float(fit.params[k]), 4), p=float(fit.pvalues[k]))
            for k in fit.params.index if k.startswith("C(condition)")
        }
        F["corr_motion_metric"][m] = dict(
            rho=round(float(stats.spearmanr(d["motion_z"], d[m])[0]), 2),
            p=float(stats.spearmanr(d["motion_z"], d[m])[1]))
    out["results"]["motion"] = F

    # ---- G. individual differences ---------------------------------------
    G = {}
    base = sub[sub.condition == "fixation"].set_index("subject")
    for m in ("modularity", "efficiency_w", "segregation"):
        q = sub.pivot_table(index="subject", columns="condition", values=m).dropna()
        delta = q["0back"] - 0.5 * (q["fixation"] + q["2back"])
        common = base.index.intersection(delta.index).intersection(dv_subj.index)
        rho, pv = stats.spearmanr(base.loc[common, "modularity"], delta.loc[common])
        # partial correlation controlling motion
        r_md = np.corrcoef(dv_subj.loc[common], delta.loc[common])[0, 1]
        r_bm = np.corrcoef(dv_subj.loc[common], base.loc[common, "modularity"])[0, 1]
        r_bd = np.corrcoef(base.loc[common, "modularity"], delta.loc[common])[0, 1]
        partial = (r_bd - r_bm * r_md) / np.sqrt((1 - r_bm ** 2) * (1 - r_md ** 2))
        G[m] = dict(rho_baseline_vs_curvature=round(float(rho), 2), p=float(pv),
                    partial_controlling_motion=round(float(partial), 2))
    out["results"]["individual_differences"] = G

    # ---- H. verdict ------------------------------------------------------
    out["verdict"] = {
        "P1_curvature_Q": "supported" if B["modularity"]["sig"] else "not supported",
        "P1_bimodality": "supported" if any(v["bimodal"] for v in CURV_BIN.values()) else "not supported",
        "P2_state_difference": "supported" if A["efficiency_w"]["p_02"] < 0.05 else "only fixation vs task",
        "P3_individual_differences": "direction opposite to prediction" if G["modularity"]["rho_baseline_vs_curvature"] < 0 else "consistent",
        "reliability_warning": "modularity r = %.2f" % E["modularity"],
    }

    (RES / "final_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    rows = []
    for m in METRICS:
        rows.append(dict(metric=m, fixation=A[m]["mean"]["fixation"], zero=A[m]["mean"]["0back"],
                         two=A[m]["mean"]["2back"], p_fix0=round(A[m]["p_fix0"], 4),
                         p_02=round(A[m]["p_02"], 4), dz_02=A[m]["dz_02"],
                         curvature=B[m]["mean"], curv_sig=B[m]["sig"],
                         reliability=E[m], motion_rho=F["corr_motion_metric"].get(m, {}).get("rho")))
    pd.DataFrame(rows).to_csv(RES / "final_table.csv", index=False)

    print(json.dumps(out, indent=2))
    plot(merged, dv_subj, base, out)


def plot(merged, dv_subj, base, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(7.6, 2.6))
    conds = CONDS
    for m, lab, col in (("modularity", r"modularity $Q$", "#1a365d"),
                        ("efficiency_w", "weighted efficiency", "#c05621"),
                        ("segregation", "segregation", "#2f855a")):
        p = merged.pivot_table(index="subject", columns="condition", values=m).dropna()
        pct = (p[conds].div(p["fixation"], axis=0) - 1) * 100
        ax[0].plot(range(3), pct.mean(), "o-", color=col, ms=4, lw=1.2, label=lab)
    ax[0].axhline(0, color="0.7", lw=0.7, ls=":")
    ax[0].set_xticks(range(3)); ax[0].set_xticklabels(["fix", "0-back", "2-back"], fontsize=7)
    ax[0].set_ylabel("change from fixation (%)", fontsize=8)
    ax[0].legend(frameon=False, fontsize=6)
    ax[0].set_title("(a) state difference", fontsize=8)

    q = merged.pivot_table(index="subject", columns="condition", values="modularity").dropna()
    delta = (q["0back"] - 0.5 * (q["fixation"] + q["2back"])).values
    ax[1].hist(delta, bins=20, color="#cbd5e0", edgecolor="white")
    ax[1].axvline(0, color="#4a5568", lw=0.8, ls=":")
    _, pv = diptest(delta)
    ax[1].set_title(f"(b) curvature, dip p={pv:.2f}", fontsize=8)
    ax[1].set_xlabel(r"$\Delta Q$", fontsize=8); ax[1].set_ylabel("subjects", fontsize=8)

    common = base.index.intersection(dv_subj.index)
    ax[2].scatter(dv_subj.loc[common], base.loc[common, "modularity"], s=12,
                  color="#1a365d", alpha=0.7)
    rho = np.corrcoef(dv_subj.loc[common], base.loc[common, "modularity"])[0, 1]
    ax[2].set_xlabel("motion proxy (DVARS)", fontsize=8)
    ax[2].set_ylabel(r"baseline $Q$", fontsize=8)
    ax[2].set_title(f"(c) motion check, r={rho:.2f}", fontsize=8)

    for a in ax:
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "fig7_final.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
