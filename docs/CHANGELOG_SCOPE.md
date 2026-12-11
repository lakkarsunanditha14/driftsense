# Scope Change Log

Every change to the agreed project scope is recorded here with its reason (scope-lock rule, project document §14).

| Date | Step | Change | Reason |
|---|---|---|---|
| 2026-12-11 | P3.3 | Replaced the `drain3` package with our own Drain implementation (`src/driftsense/data/drain.py`) | `drain3>=0.9.11` pins `cachetools==4.2.1`, which conflicts with MLflow 3.18 (`cachetools>=5`). The older `drain3 0.9.1` that installs has no read-only `match()`, which leakage-safe parsing of val/test data requires. The algorithm is the same (He et al., ICWS 2017); it is now fully unit-tested. |
