# Scope Change Log

Every change to the agreed project scope is recorded here with its reason (scope-lock rule, project document §14).

| Date | Step | Change | Reason |
|---|---|---|---|
| 2026-12-11 | P3.3 | Replaced the `drain3` package with our own Drain implementation (`src/driftsense/data/drain.py`) | `drain3>=0.9.11` pins `cachetools==4.2.1`, which conflicts with MLflow 3.18 (`cachetools>=5`). The older `drain3 0.9.1` that installs has no read-only `match()`, which leakage-safe parsing of val/test data requires. The algorithm is the same (He et al., ICWS 2017); it is now fully unit-tested. |
| 2026-12-11 | P4 | Experiment configs use plain YAML files (`configs/*.yaml`) loaded with PyYAML instead of Hydra | Same reproducibility (one config file per experiment, stored in git) with less tooling. Hydra changes working directories and adds output folders, which complicates Windows paths for no benefit at this project size. |
| 2026-12-11 | P4 | PCA and Isolation Forest are each reported in two settings: semi-supervised (fit on normal train sessions) and unsupervised (fit on all train sessions) | The best setting differs per model (PCA: semi 0.93 vs unsup 0.57 PR-AUC; Isolation Forest: semi 0.13 vs unsup 0.74). Reporting both avoids cherry-picking. |
| 2026-12-12 | P5.3 | DriftSense Transformer trains with dropout 0.0 instead of 0.1 (still an Optuna search option) | Profiling showed dropout's random-number generation (`aten::bernoulli_`) took 42% of each CPU training step in the Windows PyTorch build: 226 ms vs 102 ms per batch. With 345k training sessions, weight decay and early stopping on validation PR-AUC already guard against over-fitting. |
