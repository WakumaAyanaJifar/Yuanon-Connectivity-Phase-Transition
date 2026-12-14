"""Bayes factors and figure for the five-task fixation/task comparison."""
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import integrate
from scipy.stats import t as tdist

RES = r"F:\PaperG7\results\task_state_metrics.json"
OUT = r"F:\PaperG7\results"
METRICS = ["Q", "Eglob", "Ew", "segregation"]
NICE = {"Q": "modularity Q", "Eglob": "global efficiency", "Ew": "weighted efficiency",
        "segregation": "segregation"}


def bf10_one_sample(d, r=0.707):
    """JZS Bayes factor for a one-sample t-test (Rouder et al. 2009).

    Cauchy prior of scale r on the standardised effect; inverse-chi-square(1)
    prior on g with the r^2 scaling included.
    """
    n = len(d)
    nu = n - 1
    t = d.mean() / (d.std(ddof=1) / np.sqrt(n))

    def integrand(g):
        ng = n * g * r ** 2
        return ((1 + ng) ** -0.5
                * (1 + t ** 2 / ((1 + ng) * nu)) ** (-(nu + 1) / 2)
                * (2 * np.pi) ** -0.5 * g ** -1.5 * np.exp(-1 / (2 * g)))

    val, _ = integrate.quad(integrand, 1e-10, 200, limit=400)
    # denominator: marginal likelihood under H0
    return float(val * (1 + t ** 2 / nu) ** ((nu + 1) / 2))


def main():
    df = pd.DataFrame(json.load(open(RES)))
    df = df[np.isclose(df.density, 0.10)]
    g = df.groupby(["subject", "task", "state"])[METRICS].mean().reset_index()

    rows = []
    for m in METRICS:
        for task, sub in g.groupby("task"):
            w = sub.pivot(index="subject", columns="state", values=m).dropna()
            d = (w["task"] - w["fix"]).values
            rows.append({"metric": m, "task": task, "diff": d.mean(),
                         "dz": d.mean() / d.std(ddof=1), "bf10": bf10_one_sample(d)})
    t = pd.DataFrame(rows)
    t["bf01"] = 1 / t["bf10"]
    t.to_csv(os.path.join(OUT, "bayes_factors.csv"), index=False)
    print(t.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # figure
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    tasks = sorted(g.task.unique())
    colors = plt.cm.tab10(np.linspace(0, 1, len(tasks)))

    for ax, m in zip(axes[:2], ["Q", "Eglob"]):
        for i, task in enumerate(tasks):
            sub = g[g.task == task]
            w = sub.pivot(index="subject", columns="state", values=m).dropna()
            x = np.array([0, 1]) + i * 0.12
            for _, row in w.iterrows():
                ax.plot(x, [row["fix"], row["task"]], color=colors[i], alpha=0.06, lw=0.6)
            ax.plot(x, [w["fix"].mean(), w["task"].mean()], "o-", color=colors[i], lw=2,
                    ms=5, label=task)
        ax.set_xticks([0.24, 1.24]); ax.set_xticklabels(["fixation", "task"])
        ax.set_ylabel(NICE[m]); ax.set_title(f"({'ab'[['Q','Eglob'].index(m)]}) {NICE[m]}")
        ax.legend(frameon=False, fontsize=7)
        for s in ("top", "right"): ax.spines[s].set_visible(False)

    ax = axes[2]
    y = np.arange(len(tasks))
    for j, m in enumerate(["Q", "Eglob", "Ew", "segregation"]):
        sub = t[t.metric == m].set_index("task").loc[tasks]
        ax.plot(sub["dz"], y + (j - 1.5) * 0.15, "o", label=NICE[m], ms=5)
    ax.axvline(0, color="0.6", ls="--", lw=0.8)
    ax.set_yticks(y); ax.set_yticklabels(tasks)
    ax.set_xlabel("effect size dz (task − fixation)")
    ax.set_title("(c) effect sizes")
    ax.legend(frameon=False, fontsize=7)
    for s in ("top", "right"): ax.spines[s].set_visible(False)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_task_states.png"), dpi=200)
    fig.savefig(os.path.join(OUT, "fig_task_states.pdf"))
    print("figure saved")


if __name__ == "__main__":
    main()
