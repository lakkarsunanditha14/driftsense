"""Phase 5, Step P5.4: Optuna hyper-parameter search for the DriftSense Transformer.

Each trial trains on a 10% subsample for a few epochs and reports validation PR-AUC after
every epoch; Optuna's median pruner stops trials that are clearly worse than earlier ones.
The test split is never touched here. The best settings are written into a new config
file for the final full-data run (5 seeds).

Run:
    uv run python -m driftsense.evaluate.tune_driftsense --config configs/tune_driftsense.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import optuna
import polars as pl
import torch
import yaml

from driftsense.evaluate.run_driftsense import load_embeddings
from driftsense.models.driftsense import DriftSense


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune the DriftSense Transformer.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--n-trials", type=int, help="override n_trials (e.g. quick test)")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    base = yaml.safe_load(Path(cfg["base_config"]).read_text(encoding="utf-8"))
    torch.set_num_threads(base["threads"])
    space = cfg["search_space"]

    sessions = pl.read_parquet(base["sessions"])
    train = sessions.filter(pl.col("split") == "train").sample(
        fraction=cfg["train_fraction"], seed=cfg["seed"]
    )
    val = sessions.filter(pl.col("split") == "val")
    embeddings = load_embeddings(base["embeddings"])

    def objective(trial: optuna.Trial) -> float:
        d = trial.suggest_categorical("d", space["d"])
        params = {
            **base["model"],
            "d": d,
            "ff": 2 * d,
            "layers": trial.suggest_categorical("layers", space["layers"]),
            "lr": trial.suggest_float("lr", *space["lr"], log=True),
            "dropout": trial.suggest_categorical("dropout", space["dropout"]),
            "epochs": cfg["trial_epochs"],
        }

        def report(epoch: int, val_pr_auc: float) -> None:
            trial.report(val_pr_auc, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        model = DriftSense(embeddings, **params, log=None, epoch_callback=report)
        model.fit(train, val, seed=cfg["seed"])
        return max(model.history_)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        study_name=cfg["study_name"],
        storage=cfg["storage"],
        direction="maximize",
        load_if_exists=True,  # re-running continues the same study
        sampler=optuna.samplers.TPESampler(seed=cfg["seed"]),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=4, n_warmup_steps=3),
    )

    def progress(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        value = f"{trial.value:.4f}" if trial.value is not None else "  -   "
        print(
            f"trial {trial.number:2d} {trial.state.name:8s} val PR-AUC={value}  {trial.params}"
            f"   (best so far {study.best_value:.4f})"
        )

    done = len([t for t in study.trials if t.state.is_finished()])
    n_trials = args.n_trials if args.n_trials is not None else max(0, cfg["n_trials"] - done)
    study.optimize(objective, n_trials=n_trials, callbacks=[progress])

    best = study.best_trial
    out = Path(cfg["output"])
    out.mkdir(parents=True, exist_ok=True)
    trials = [
        {"number": t.number, "state": t.state.name, "value": t.value, "params": t.params}
        for t in study.trials
    ]
    (out / "study.json").write_text(
        json.dumps(
            {"best_value": best.value, "best_params": best.params, "trials": trials}, indent=2
        ),
        encoding="utf-8",
    )

    full = dict(base)
    full["model"] = {
        **base["model"],
        **best.params,
        "ff": 2 * best.params["d"],
        "epochs": cfg["full_run"]["epochs"],
        "patience": cfg["full_run"]["patience"],
    }
    full.update(
        train_fraction=1.0, seeds=cfg["full_run"]["seeds"], output=cfg["full_run"]["output"]
    )
    header = (
        "# Final E1 run of the DriftSense Transformer: full training data, 5 seeds.\n"
        f"# Written by tune_driftsense.py from the best Optuna trial "
        f"(#{best.number}, val PR-AUC {best.value:.4f}).\n"
    )
    Path(cfg["full_config"]).write_text(
        header + yaml.safe_dump(full, sort_keys=False), encoding="utf-8"
    )
    print(f"\nBest trial #{best.number}: val PR-AUC={best.value:.4f}  {best.params}")
    print(f"Wrote {cfg['full_config']} and {out / 'study.json'}")


if __name__ == "__main__":
    main()
