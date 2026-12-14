# Quick start

Use a fresh workspace for each experiment. This software is for research only.
You can inspect the CLI without a dataset, checkpoint or GPU.

## Install

From the repository root, use Python 3.11.5 or newer and the committed lockfile.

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

## Label exams and annotate ROIs

Launch `mammography web` from the project directory containing `archive/`.
To offer a choice of projects, set `MAMMOGRAPHY_ANNOTATION_ROOTS` on the
server before launch. Separate project directories with `;` on Windows or
`:` on Linux and macOS. Every user of this server can annotate any listed
project. Use ordinary files and directories inside each project. The tools
reject linked studies, annotation files and backup directories.

Both tools expect `archive/train.csv`
with one row per study. Folder names must match `AccessionNumber`, including
leading zeros. The density tool only needs the first column. The following example works with both tools.

```csv
AccessionNumber,PatientID,Laterality,target
EXAMPLE001,P001,L,0
EXAMPLE002,P002,R,1
```

1. In **Density Labeling**, select **Load exams**. Review the views together.
   Press 1–4 for density A–D or 5 to flag an issue. Each key saves and advances.
2. In **ROI Annotation**, select **Load studies** and choose a DICOM. Click the
   image to position the square, adjust the coordinates or size if needed, and
   press Enter to save. Each crop defaults to 448 × 448 pixels. The PNG goes
   next to its DICOM, and the annotation CSV records its source and coordinates.
3. In **Training**, select **Labeled exams** or **Annotated ROIs** and generate
   the command. Both presets use the selected project and split by patient.
   The source DICOM must contain a patient ID for this split.

The standalone browser commands are `mammography label-density` and
`mammography label-patches`. For native windows, run these from the directory
containing `archive/` with the package installed and the viewer extra enabled.

```bash
mammography label-density --desktop
mammography label-patches --desktop
```

New projects use `classification.csv` and `annotations.csv`. Existing
`classificacao.csv` and `markups.csv` stay in place and receive updates.
If both names exist for either file, the English names take precedence.
Backups include both names. Cleanup only deletes recorded ROI crops in
the selected archive and is disabled when both ROI CSVs exist.

For patch experiments, pass the annotation CSV directly. Keep the classification
CSV beside it. The loader links each PNG to the **exam-level density** by
accession. This is a weak label for the crop. The ROI coordinates and the
`target` column do not establish a local diagnosis. Training skips unlabeled
examples and excludes class 5 by default.

```bash
mammography train-density --csv annotations.csv --dicom-root archive --split-mode patient
mammography embed --csv markups.csv --dicom-root archive
```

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
