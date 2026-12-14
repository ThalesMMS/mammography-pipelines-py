# Testing the research workflows

Run the existing pytest suite from a source checkout. Test files and local
datasets are outside the Python distributions. The `dev` extra supplies pytest,
pytest-cov and pytest-mock. Shared fixtures in `tests/conftest.py` create
temporary directories, images, DICOM objects and labels.

## Select a test group

```bash
uv sync --locked --extra dev
uv run --locked --extra dev pytest tests/integration/test_smoke_workflows.py
uv run --locked --extra dev pytest tests/unit
uv run --locked --extra dev pytest tests/integration
uv run --locked --extra dev pytest -m "not slow and not gpu and not medical_data"
uv run --locked --extra dev pytest
```

The smoke workflows exercise the CLI without a large dataset. Some cases
mock command handlers or skip when dependencies are unavailable. Review the
skip summary. A successful CLI smoke run does not measure model quality.

For CLI or configuration changes, concentrate on the parser, dispatcher and
YAML loading first.

```bash
uv run --locked --extra dev pytest tests/unit/test_cli.py tests/unit/test_cli_config.py tests/unit/test_cli_dispatch.py tests/integration/test_config_loading.py
```

## Reproduce and report results

Use `-k` to select a case, `-x` to stop after the first failure and `-ra` to
summarize skipped cases. For coverage, run the following from the same checkout.

```bash
uv run --locked --extra dev pytest --cov=mammography --cov-report=term-missing --cov-report=html
```

Open `htmlcov/index.html` locally. Report the commit, Python and PyTorch
versions, hardware, selected tests, failures and skips. Record GPU and
dataset-dependent runs separately. Keep private data, logs and generated
coverage output outside the repository.

See the [release checklist](release-checklist.md) for distribution checks.
