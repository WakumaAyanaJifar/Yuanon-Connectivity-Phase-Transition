"""Final figure for the empirical section of Paper G.

(a) fixation versus task across five HCP paradigms
(b) effect sizes with Bayes factors
(c) COBRE load series (0/1/2-back)
(d) run-to-run reliability of the two designs
"""
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = r"F:\PaperG7\results"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                     "axes.linewidth": 0.8, "savefig.bbox": "tight"})

hcp = pd.DataFrame(json.load(open(os.path.join(R, "task_state_metrics.json"))))
hcp = hcp[np.isclose(hcp.density, 0.10)]
hcp = hcp.groupby(["subject", "task", "state"])[["Q", "Eglob", "Ew", "segregation"]].mean().reset_index()
bf = pd.read_csv(os.path.join(R, "bayes_factors.csv"))
cobre = pd.DataFrame(json.load(open(os.path.join(R, "cobre_metrics.json"))))

tasks = sorted(hcp.task.unique())
colors = dict(zip(tasks, plt.cm.tab10(np.linspace(0, 0.9, len(tasks)))))

fig, ax = plt.subplots(2, 2, figsize=(7.0, 5.2))

# (a) paired fixation/task for modularity
for i, t in enumerate(tasks):
    w = hcp[hcp.task == t].pivot(index="subject", columns="state", values="Q").dropna()
    x = np.array([0, 1]) + (i - 2) * 0.12
    ax[0, 0].plot(x, [w["fix"].mean(), w["task"].mean()], "o-", color=colors[t], lw=1.6, ms=4, label=t)
    for _, r in w.iterrows():
        ax[0, 0].plot(x, [r["fix"], r["task"]], color=colors[t], alpha=0.05, lw=0.5)
ax[0, 0].set_xticks([0, 1]); ax[0, 0].set_xticklabels(["fixation", "task"])
ax[0, 0].set_ylabel(r"modularity $Q$")
ax[0, 0].set_title("(a) modularity across five paradigms", loc="left", fontsize=8.5)
ax[0, 0].set_ylim(0.26, 0.42)
ax[0, 0].legend(frameon=False, fontsize=6.2, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.18))

# (b) forest of effect sizes
y = np.arange(len(tasks))[::-1]
for j, (metric, marker, col) in enumerate([("Q", "o", "#1f4e79"), ("Eglob", "s", "#c0392b")]):
    sub = bf[bf.metric == metric].set_index("task").loc[tasks]
    for yi, t in zip(y, tasks):
        dz = sub.loc[t, "dz"]
        ax[0, 1].plot([0, dz], [yi + (j - 0.5) * 0.22] * 2, color="0.7", lw=0.8, zorder=1)
        ax[0, 1].plot(dz, yi + (j - 0.5) * 0.22, marker, color=col, ms=5,
                      label=r"$\Delta Q$" if j == 0 and yi == y[0] else (r"$\Delta E_{\rm glob}$" if j == 1 and yi == y[0] else None))
ax[0, 1].axvline(0, color="0.4", ls="--", lw=0.8)
ax[0, 1].set_yticks(y); ax[0, 1].set_yticklabels(tasks, fontsize=7)
ax[0, 1].set_xlabel("effect size $d_z$ (task $-$ fixation)")
ax[0, 1].set_title("(b) effect sizes", loc="left", fontsize=8.5)
ax[0, 1].legend(frameon=False, fontsize=6.5, loc="lower right")

# (c) COBRE load series, as percent change from 0-back
loads = ["0back", "1back", "2back"]
xs = np.arange(3)
for metric, marker, col in [("Q", "o", "#1f4e79"), ("Eglob", "s", "#c0392b")]:
    base = cobre[cobre.load == "0back"].set_index("subject")[metric]
    vals = []
    for l in loads:
        cur = cobre[cobre.load == l].set_index("subject")[metric]
        common = base.index.intersection(cur.index)
        vals.append(100 * (cur.loc[common] / base.loc[common] - 1))
    m = [v.mean() for v in vals]
    se = [v.sem() for v in vals]
    ax[1, 0].errorbar(xs, m, yerr=se, marker=marker, color=col, lw=1.4, ms=4, capsize=3,
                      label=r"$Q$" if metric == "Q" else r"$E_{\rm glob}$")
ax[1, 0].axhline(0, color="0.75", lw=0.7, ls=":")
ax[1, 0].set_xticks(xs); ax[1, 0].set_xticklabels(["0-back", "1-back", "2-back"])
ax[1, 0].set_title("(c) COBRE, three loads (n = 99)", loc="left", fontsize=8.5)
ax[1, 0].set_ylabel("change from 0-back (%)")
ax[1, 0].legend(frameon=False, fontsize=6.5, loc="upper right")

# (d) reliability
rel_labels = ["$Q$", r"$E_{\rm glob}$", r"$E_{\rm w}$", "segr.", "$P$ sd"]
rel_wm = [0.11, 0.13, 0.38, 0.39, 0.06]
rel_task = [0.23, 0.37, 0.45, 0.34, 0.24]
xx = np.arange(len(rel_labels))
ax[1, 1].bar(xx - 0.2, rel_wm, 0.38, color="0.75", label="WM blocks (pilot)")
ax[1, 1].bar(xx + 0.2, rel_task, 0.38, color="#2b6cb0", label="task battery")
ax[1, 1].axhline(0.5, color="0.5", ls=":", lw=0.8)
ax[1, 1].set_xticks(xx); ax[1, 1].set_xticklabels(rel_labels, fontsize=7)
ax[1, 1].set_ylabel("run to run correlation")
ax[1, 1].set_title("(d) reliability of the two designs", loc="left", fontsize=8.5)
ax[1, 1].legend(frameon=False, fontsize=6.5)

for a in ax.ravel():
    for s in ("top", "right"):
        a.spines[s].set_visible(False)

fig.tight_layout(w_pad=1.5, h_pad=1.6)
fig.savefig(os.path.join(R, "fig5_empirical.png"), dpi=300)
fig.savefig(os.path.join(R, "fig5_empirical.pdf"))
print("saved fig5_empirical")
