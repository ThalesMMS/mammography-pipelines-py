# Quick start

Use a fresh workspace for each experiment. This software is for research only.
You can inspect the CLI without a dataset, checkpoint or GPU.

## Install

From the repository root, use Python 3.11 or newer and the committed lockfile.

```bash
python -m pip install uv
uv sync --locked
uv run --locked mammography --help
uv run --locked mammography --dry-run embed --dataset archive
```

The remaining examples use `mammography` directly. When using uv, prefix it
with `uv run --locked` or activate the environment using `source .venv/bin/activate`
on Linux/macOS or `.\.venv\Scripts\Activate.ps1` in PowerShell.

For a release wheel, create and activate a clean virtual environment using
`python -m venv .venv` and the activation command above. Compare the downloaded
wheel's SHA-256 with `SHA256SUMS.txt`, then run the following in the download folder.

```bash
python -m pip install mammography_pipelines-1.1.0a1-py3-none-any.whl
mammography --help
```

An installed wheel resolves relative data and output paths from the directory
where you launch the CLI. In an editable checkout, launch from the repository root.
The CLI loads PyTorch even for help. CPU execution is available for the basic
workflows. Training on large collections benefits from a compatible GPU.
Pretrained backbones may download weights on first use. Pass `--no-pretrained`
to `train-density` for a run initialized without pretrained weights.

Optional components in a checkout include `uv sync --locked --extra eda` for
`eda-cancer` and `uv sync --locked --extra viewer` for the OpenCV desktop viewer.
The desktop viewer also requires Tk and a graphical session. Include the same
`--extra` options on subsequent `uv run` commands to retain those dependencies.

## Prepare local inputs

The `archive` preset expects this layout. The identifiers below are fictitious.

```text
classificacao.csv
archive/
  EXAMPLE001/
    cc.dcm
    mlo.dcm
  EXAMPLE002/
    cc.dcm
```

```csv
AccessionNumber,Classification
EXAMPLE001,1
EXAMPLE002,3
```

This illustrates the schema. Training needs enough independent examples of
each class for the chosen splits. For a collection of labeled PNG/JPEG files,
you can use a CSV with `image_path` and `density_label` columns instead.
Use `--csv labels.csv` to specify that file. The `mamografias` and
`patches_completo` presets also accept `featureS.txt` metadata.

## Extract, inspect and train

```bash
mammography embed --dataset archive --outdir outputs/features
mammography visualize --input outputs/features/features.npy --output outputs/plots --pca
mammography embeddings-baselines --embeddings-dir outputs/features --outdir outputs/baselines
mammography train-density --dataset archive --arch resnet50 --epochs 5 --outdir outputs/density
```

Use the actual output directory printed by the command. Repeated embedding
runs can append a numeric suffix. Training can resume from a checkpoint in
the selected output directory. Pick a new directory for an independent run.
For repeated images from one participant, plan your split by patient and
review the resulting groups before comparing validation metrics.

See [CLI recipes](cli-cheatsheet.md) for more commands and
[testing](../TESTING.md) for developer setup.
