# Contributing to DriftSense

Bug reports, questions and small fixes are welcome.

## Report a problem

Open an [issue](https://github.com/lakkarsunanditha14/driftsense/issues) with what you did, what you
expected and what happened. Please include the command, the full error message and your operating system.
Do not paste logs that contain private data.

## Set up

```bash
uv sync
uv run pre-commit install
```

## Before you open a pull request

```bash
uv run ruff check .
uv run ruff format .
uv run pytest
```

If you changed the dashboard:

```bash
cd frontend
npm ci
npm run lint
npm run build
```

CI runs the same checks on every pull request and also builds the Docker image.

## Rules for results

- Every number in the documentation must come from a file in `results/`, written by a script with a
  config in `configs/`.
- Choose thresholds, settings and checkpoints on validation data, never on the test split.
- Keep the DriftBench `dev` word lists (used for choosing) separate from the `final` ones (used for
  testing).
- Record any change of plan in [`docs/CHANGELOG_SCOPE.md`](docs/CHANGELOG_SCOPE.md).
