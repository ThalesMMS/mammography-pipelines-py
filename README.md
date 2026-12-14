# Mammography Pipelines

Extract image embeddings, train breast density classifiers and compare experiments
with the `mammography` command. The density task supports four categories (A–D)
or two groups (A/B and C/D). Inputs can be DICOM, PNG or JPEG files with labels.

**Research and education only.** This alpha release is unsuitable for diagnosis,
screening or patient care. It includes no trained model or clinical dataset.

[Quick start](docs/guides/quickstart.md) · [CLI recipes](docs/guides/cli-cheatsheet.md) · [Testing](docs/TESTING.md) · [Changelog](CHANGELOG.md)

## Install from a checkout

Use Python 3.11.5 or newer. Start in the repository root. The first sync installs
PyTorch and the scientific Python stack, which can require several GB.

```bash
python -m pip install uv
uv sync --locked
uv run --locked mammography --help
```

To install from a downloaded release wheel in a virtual environment, use
`python -m pip install mammography_pipelines-1.1.0a1-py3-none-any.whl`.
The wheel includes the CLI presets. Run `mammography` directly after installation.
For optional components and hardware notes, see the [installation guide](docs/guides/quickstart.md).

## Explore without a dataset

```bash
uv run --locked mammography --dry-run train-density --dataset archive --epochs 2
uv run --locked mammography wizard
```

The first command prints the planned arguments without starting training.
The wizard can launch real jobs. Its prompts and parts of the CLI help are in Portuguese.

## Work with your own data

For the `archive` preset, put `classification.csv` or `classificacao.csv` next to
`archive/`. The CSV
needs `AccessionNumber` and `Classification` columns. Each accession identifies
a directory under `archive/`. The [quick start](docs/guides/quickstart.md)
shows the directory layout and alternatives for PNG and JPEG collections.

```bash
uv run --locked mammography embed --dataset archive --outdir outputs/features
uv run --locked mammography train-density --dataset archive --arch resnet50 --epochs 8 --outdir outputs/density
```

| Research task | Commands |
| --- | --- |
| Inspect inputs and prepare images | `data-audit`, `preprocess`, `augment` |
| Open the Streamlit dashboard | `web` |
| Label exam density or mark ROIs | `label-density`, `label-patches` |
| Extract and compare features | `embed`, `embeddings-baselines`, `visualize` |
| Train and compare models | `train-density`, `cross-validate`, `tune`, `automl` |
| Run an existing checkpoint | `inference`, `batch-inference` |
| Export results | `eval-export`, `report-pack` |

See the [CLI recipes](docs/guides/cli-cheatsheet.md) for CC/MLO training,
caching, cross-validation and report generation. The article workspace is
external to this repository.

### Label exams and save regions of interest

Run `mammography web` and choose **Density Labeling** or **ROI Annotation** in
the sidebar. Select the folder containing `archive/train.csv`. In **Training**,
choose **Labeled exams** or **Annotated ROIs** to split by patient.
The [annotation guide](docs/guides/quickstart.md#label-exams-and-annotate-rois)
covers the desktop commands, CSV compatibility and the meaning of patch labels.

## Docker

Build the CLI image from the checkout. Its working directory is `/work`.
Mount a research workspace there when running with data.

```bash
docker build -t mammography-pipelines .
docker run --rm mammography-pipelines --help
docker run --rm -v "${PWD}:/work" mammography-pipelines --dry-run embed --dataset archive
```

## Cite and reproduce a run

Use [CITATION.cff](CITATION.cff) for attribution. Record the package version,
exact command, configuration, seed, environment, dataset revision and split.
Keep each run's outputs together, including the following when available.

| Workflow | Local artifacts |
| --- | --- |
| Training | `summary.json`, `metrics/val_metrics.json`, `best_model.pt` and view-specific variants |
| Embeddings | `features.npy`, `metadata.csv` and optional `joined.csv` |
| Cross-validation | `cv_summary.json` and per-fold metrics |
| Data audit | `data_manifest.json` and `data_audit.csv` |

Logs, filenames, exported figures, features and checkpoints can contain information
from the original dataset. Review them before sharing. The [MIT license](LICENSE)
covers this software. Third-party datasets and weights have their own terms.

## Release status

**1.1.0a1** is a research prerelease. The [release checklist](docs/release-checklist.md)
describes the remaining validation for stable releases. The [GitHub workflow](https://github.com/ThalesMMS/mammography-pipelines-py/blob/main/.github/workflows/release.yml)
builds a source distribution, a wheel and `SHA256SUMS.txt`. It attaches them
when a maintainer publishes a matching GitHub release.
