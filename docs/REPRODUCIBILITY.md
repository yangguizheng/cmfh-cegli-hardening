# Reproducibility

## Inputs

The IAM runners read `data/iampere/tasks/maxsat-test-small.zip` and `maxsat-train-small.zip`. Kubernetes runners read the frozen chart split in `data/k8s_charts/frozen_chart_split.json` and rendered manifests in `data/k8s_charts/rendered/`.

## Main entry points

- `src/run_all_v2_final.py` runs the main E1–E5 suite and writes to `results_v2_final/`.
- `src/run_plan_a_supplement.py` runs the isolated RSS, E5a, E5b, and E5c supplements.
- `src/run_confirmation_suite.py` runs the earlier confirmation suite and writes to `results/` when used with a compatible input layout.
- `scripts/generate_figures.py` and `scripts/generate_quant_figures_nature.py` regenerate the figure files.

## Execution notes

Use a single CPU core for timing experiments.

```bash
taskset -c 0 python src/run_all_v2_final.py
taskset -c 0 python src/run_plan_a_supplement.py
```

The experiment scripts use relative repository paths. Peak memory measurements in the supplemental runner are collected in isolated child processes from `/proc/self/status`.

## Output integrity

The raw CSV and JSON outputs are retained in `results_v2_final/`. A checksum manifest is provided in `checksums/SHA256SUMS.txt`.
