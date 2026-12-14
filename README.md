# Yuanon Connectivity and Topological Phase Transitions in Brain Functional Networks

Reproducibility code for the manuscript

> Ayana, J.W., Ning, H. *Topological Phase Transitions in Brain Functional
> Networks: A Testable Prediction of Mind–Thought Entanglement Theory.*
> Cognitive Neurodynamics (submitted).

This repository contains the scripts that produce every figure, table and
statistic reported in the manuscript. The analysis has three parts: a five-task
state comparison and an independent three-level replication, a working-memory
pilot, and a simulation-based power analysis.

## Files

| Script | Produces |
|---|---|
| `hcp_task_states.py` | per-run graph metrics (modularity, efficiencies, segregation, participation) for the fixation and task windows of five HCP paradigms |
| `analyze7.py` | subject-level state effects, run-to-run reliability, motion coupling, and the failure-criteria summary |
| `cobre_metrics_v2.py` | the same metrics for the COBRE 0/1/2-back runs |
| `bayes_fig.py` | JZS Bayes factors per task and metric |
| `fig5.py` | the four-panel empirical figure (Fig. 3 of the manuscript) |
| `paperg_final.py` | the HCP working-memory pilot (Fig. 4) |
| `power_sim.py` | the breakpoint power simulation (protocol Table) |
| `download.py` | downloads COBRE from OpenNeuro (ds000115) |
| `parcellate_mni.py` | registers COBRE to MNI and extracts Schaefer-100 parcel time series |

## Data

The scripts reference two datasets, which must be present locally:

- **HCP task battery** (100 subjects, seven paradigms), Glasser-360 parcellated
  time series. Default path `F:\hcp\hcp_task`.
- **COBRE** (OpenNeuro ds000115), raw BIDS and parcellated time series. Default
  paths `F:\ds000115\raw` and `F:\ds000115\parcels`.

The paths are hardcoded at the top of each script for this study; change them to
your own copies before running.

## Environment

- Python 3.11 for the analysis scripts.
- Python 3.12 for the COBRE registration (`parcellate_mni.py`), which uses
  ANTsPy.
- Dependencies: `numpy`, `scipy`, `pandas`, `networkx`, `scikit-learn`,
  `nibabel`, `nilearn`, `matplotlib`, `SimpleITK`, `antspyx`.

## License

MIT
