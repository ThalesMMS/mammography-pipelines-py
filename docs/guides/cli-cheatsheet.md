# CLI recipes

Run these commands from an activated environment as described in the
[quick start](quickstart.md). Put global flags such as `--dry-run` before the
subcommand. Use `mammography train-density --help` for wrapper options and
`mammography train-density -- --help` for the training parser.

## Choose inputs and cache mode

| Preset | Expected files |
| --- | --- |
| `archive` | `classificacao.csv` and DICOM files under `archive/<AccessionNumber>/` |
| `mamografias` | Subfolders of `mamografias/` containing images and `featureS.txt` |
| `patches_completo` | Images and `featureS.txt` directly under `patches_completo/` |

```bash
mammography embed --dataset mamografias --arch resnet50 --outdir outputs/embeddings
mammography train-density --dataset patches_completo --epochs 10 --outdir outputs/patches
mammography train-density --no-auto-detect --csv classificacao.csv --dicom-root archive --outdir outputs/manual
```

For training, `--cache-mode auto` uses the dataset settings. Other choices include
`none`, `memory`, `disk`, `tensor-disk` and `tensor-memmap`. Keep cached pixels
with the source data. Use `--cache-dir` to choose the location.

## Embeddings and visualization

```bash
mammography embed --dataset archive --arch resnet50 --run-reduction --run-clustering --outdir outputs/features
mammography visualize --input outputs/features/features.npy --labels outputs/features/metadata.csv --output outputs/plots --tsne
mammography embeddings-baselines --embeddings-dir outputs/features --outdir outputs/baselines
```

`--run-reduction` enables PCA, t-SNE and UMAP. For small datasets, select
projection settings appropriate to the number of samples. Match `--label-col`
to the column in your metadata when using a custom label file.

## Density and projection-specific training

```bash
mammography train-density --dataset archive --arch efficientnet_b0 --classes binary --epochs 10 --batch-size 16 --outdir outputs/binary
mammography train-density --dataset archive --view-specific-training --view-column view --views CC,MLO --ensemble-method average --outdir outputs/views
```

Use `--classes multiclass` for four density categories. Separate CC and MLO
training requires projection labels in the selected column. Compare individual
models with `--ensemble-method none`. Alternatives are `average`, `weighted` and `max`.

A YAML or JSON file passed with `--config` replaces the default file. The CLI
reads the `global` section and the named command section, then forwards explicit
CLI options. Here is a minimal `experiment.yaml`.

```yaml
train-density:
  arch: resnet50
  batch_size: 8
  epochs: 5
  seed: 42
```

```bash
mammography --dry-run train-density --config experiment.yaml --dataset archive --epochs 10
mammography train-density --config configs/view_specific_training.yaml --dataset archive
mammography train-density --config configs/examples/splits_example.yaml --dataset archive
```

The last two examples use files from the source checkout. A wheel user can
save a custom YAML file in the working directory.

For a CSV of images with a `patient_id` or `PatientID` column, use
`mammography train-density --csv labels.csv --split-mode patient` to keep
each participant's images in one split. The default split is random.

## Cross-validation and inference

```bash
mammography cross-validate --dataset archive --n-folds 5 --cv-seed 42 --epochs 10 --outdir outputs/cv
mammography inference --checkpoint outputs/density/results/best_model.pt --input archive --output outputs/preds.csv
```

Substitute the actual checkpoint path from your training run. Use the same
architecture and class mode as the checkpoint. No weights ship with the package.

## Audit, augmentation and article assets

```bash
mammography data-audit --archive archive --csv classificacao.csv --manifest outputs/data_manifest.json --audit-csv outputs/data_audit.csv --log outputs/audit.log
mammography augment --source-dir archive --output-dir outputs/augmented --num-augmentations 2
mammography report-pack --run outputs/density/results --assets-dir Article/assets --tex Article/sections/density_model.tex
```

Point `report-pack` at your own run and LaTeX workspace. Review generated
tables, images and logs before distributing them.
