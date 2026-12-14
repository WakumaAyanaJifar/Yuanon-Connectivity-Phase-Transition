"""Analysis of the HCP five-task fixation/task comparison (v2).

Adds motion adjustment, a meta-analytic summary across tasks, and a guarded
run-to-run reliability estimate.
"""
import json
import os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, spearmanr, norm

RES = r"F:\PaperG7\results\task_state_metrics.json"
OUT = r"F:\PaperG7\results"
DENS = 0.10
METRICS = ["Q", "Eglob", "Ew", "segregation", "P_sd"]


def load_subject_level():
    df = pd.DataFrame(json.load(open(RES)))
    df = df[np.isclose(df.density, DENS)]
    return df.groupby(["subject", "task", "state"])[METRICS + ["dvars", "n_vol"]].mean().reset_index()


def effects(g, metric, adjust_motion=True):
    rows = []
    for task, sub in g.groupby("task"):
        w = sub.pivot(index="subject", columns="state", values=[metric, "dvars"]).dropna()
        d = (w[(metric, "task")] - w[(metric, "fix")]).values
        m = (w[("dvars", "task")] - w[("dvars", "fix")]).values
        if adjust_motion and np.std(m) > 0:
            beta = np.polyfit(m, d, 1)
            d_adj = d - beta[0] * m
        else:
            d_adj = d
        p = wilcoxon(d).pvalue
        p_adj = wilcoxon(d_adj).pvalue
        rows.append({"task": task, "n": len(d), "diff": float(d.mean()),
                     "dz": float(d.mean() / d.std(ddof=1)),
                     "p": float(p),
                     "diff_motion_adjusted": float(d_adj.mean()),
                     "dz_motion_adjusted": float(d_adj.mean() / d_adj.std(ddof=1)),
                     "p_motion_adjusted": float(p_adj),
                     "motion_slope": float(beta[0]) if adjust_motion and np.std(m) > 0 else np.nan})
    return pd.DataFrame(rows)


def stouffer(pvals):
    z = norm.isf(np.array(pvals) / 2)
    return float(norm.sf(abs(z.sum()) / np.sqrt(len(z))) * 2)


def reliability(df):
    out = []
    for m in METRICS:
        piv = df.pivot_table(index=["subject", "task", "state"], columns="run", values=m)
        cols = [c for c in piv.columns if c.endswith("LR") or c.endswith("RL")]
        if len(cols) < 2:
            continue
        a, b = piv[cols[0]], piv[cols[1]]
        ok = a.notna() & b.notna()
        if ok.sum() < 10:
            continue
        r = float(np.corrcoef(a[ok], b[ok])[0, 1])
        out.append({"metric": m, "r": r, "n": int(ok.sum())})
    return pd.DataFrame(out)


def main():
    raw = pd.DataFrame(json.load(open(RES)))
    g = load_subject_level()
    summary = {}
    print("subjects:", g.subject.nunique(), "tasks:", sorted(g.task.unique()))
    for m in METRICS:
        t = effects(g, m)
        print(f"\n=== {m} ===")
        print(t.to_string(index=False, float_format=lambda x: f"{x:+.4f}"))
        summary[m] = {
            "per_task": t.to_dict(orient="records"),
            "n_positive": int((t["diff"] > 0).sum()),
            "mean_diff": float(t["diff"].mean()),
            "stouffer_p": stouffer(t["p"].tolist()),
            "stouffer_p_adjusted": stouffer(t["p_motion_adjusted"].tolist()),
            "mean_diff_adjusted": float(t["diff_motion_adjusted"].mean()),
        }
        t.to_csv(os.path.join(OUT, f"state_effect_{m}.csv"), index=False)

    rel = reliability(raw)
    print("\n=== run-to-run reliability ===")
    print(rel.to_string(index=False, float_format=lambda x: f"{x:.3f}") if len(rel) else "insufficient runs")
    summary["reliability"] = rel.to_dict(orient="records") if len(rel) else []

    # motion coupling per task and metric
    coupling = {}
    for m in METRICS:
        rows = []
        for task, sub in g.groupby("task"):
            w = sub.pivot(index="subject", columns="state", values=[m, "dvars"]).dropna()
            d_m = w[(m, "task")] - w[(m, "fix")]
            d_v = w[("dvars", "task")] - w[("dvars", "fix")]
            rho, p = spearmanr(d_m, d_v)
            rows.append({"task": task, "rho": float(rho), "p": float(p)})
        coupling[m] = rows
    summary["motion_coupling"] = coupling

    g.to_csv(os.path.join(OUT, "state_metrics_subject_level.csv"), index=False)
    json.dump(summary, open(os.path.join(OUT, "state_effect_summary.json"), "w"), indent=2)
    print("\nsaved state_effect_summary.json")


if __name__ == "__main__":
    main()
