# CMFH Interdiction for Cloud IAM and Kubernetes RBAC

This repository contains the research code, frozen benchmark inputs, experiment outputs, and figure generation scripts for **Counterexample-Guided Lazy Interdiction for Cloud-Native Privilege Escalation Hardening Across AWS IAM and Kubernetes RBAC**.

## Repository contents

- `src/` — CMFH hypergraph model, unbounded fixed-point verifier, `CEGLI-Exact`, `CEGLI-Dual`, `CEGLI-Budget`, baselines, and experiment runners.
- `data/iampere/tasks/` — Sealed AWS IAM task archives (`maxsat-train-small.zip`, `maxsat-test-small.zip`).
- `data/k8s_charts/` — Frozen CNCF Helm chart split manifest and deterministic rendered Kubernetes RBAC manifests.
- `results_v2_final/` — Raw CSV experiment logs (E1–E5) and aggregated JSON summaries.
- `figures/` — Vector PDF, SVG, and PNG versions of all eight paper figures.
- `scripts/` — Figure-generation scripts reading from `results_v2_final/`.
- `docs/` — Reproducibility guide (`REPRODUCIBILITY.md`) and third-party notices (`THIRD_PARTY_NOTICES.md`).
- `checksums/` — SHA-256 manifest (`SHA256SUMS.txt`) covering all repository files.

## Environment

Experiments were executed on Python 3.11 with NumPy, SciPy (HiGHS LP/MILP backend), NetworkX, PyYAML, Matplotlib, and PySAT. Install dependencies from `requirements.txt`:

```bash
pip install -r requirements.txt
```

To reproduce the single-core latency and isolated OS-level Peak RSS measurements from the repository root:

```bash
taskset -c 0 python src/run_all_v2_final.py
taskset -c 0 python src/run_plan_a_supplement.py
```

Helm 3.16+ is required only if regenerating the rendered Kubernetes chart inputs from upstream repositories. See `docs/REPRODUCIBILITY.md` for details.

## Reproducing figures

Run the figure scripts from the repository root to regenerate figures from `results_v2_final/`:

```bash
python scripts/generate_quant_figures_nature.py
```

## License and third-party notices

Original source code and experimental scripts in this repository are released under the [MIT License](LICENSE). Benchmark datasets and upstream utilities retain their original public licenses; see `docs/THIRD_PARTY_NOTICES.md`.
