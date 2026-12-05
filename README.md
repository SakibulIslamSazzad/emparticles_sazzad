# emparticles — one database, tensors and a model for EM nanoparticle segmentation

EMA 5937 *AI/ML for Materials Science*, Project A (ETL I and II, Model & Report Part I).
Author: Sakibul Islam Sazzad (UCF).

```bash
git clone https://github.com/SakibulIslamSazzad/emparticles_sazzad && cd emparticles_sazzad && just && just check
```

`just` runs the whole chain, with no manual step, and ends with `results/report.pdf`:

```
Justfile → Containerfile → Makefile → src/emparticles/*.py → data/dataset.db
        → data/inputs/{train,eval}.safetensors → results/results.json → report/report.typ → results/report.pdf
```

`just check` audits the tensors (no leakage between train and eval, folds, byte-identical rebuild, loading).
Training progress (loss and validation AUC per epoch) is printed to the terminal.

**Requirements:** `podman` and `just`, and network access: the default build downloads about 4 GB
(EMPS 0.1 GB, HRTEM 2 GB for 30 images, Co3O4 1.6 GB).
Without podman: `uv sync && make all && make check`. Settings: `config.yaml` (data), `train.yaml` (model).

## What it does

Three EM nanoparticle datasets (EMPS, HRTEM, Co3O4) arrive in three conventions. The pipeline turns them into
one DuckDB file with one schema, one unit (nm per pixel) and one train/eval split made **by group** (paper,
recording session, or image), so no group is on both sides. Pictures are then cut into 256 × 256 tiles and written
as two safetensors files with five cross-validation folds made of whole groups. A small U-Net is trained on the
training folds and scored on the held-out eval file next to a negative control (a dummy) and a positive control
(a model handed the answer).

| source | images | particles | pixel size |
|---|---:|---:|---|
| EMPS | 465 | 11,535 | read by hand from the burnt-in scale bar (346 of 465) |
| HRTEM (30-image subset) | 30 | 641 | `.dm3` header |
| Co3O4 | 256 | 3,790 | not in the files (NULL) |

Held-out result of the first model (6 epochs, CPU): pixel AUC 0.85, IoU 0.49; the negative controls give
AUC 0.50, the positive control 1.00. The model is a first baseline; improving it is Model & Report Part II.

## Repository layout

```
Justfile, Containerfile, Makefile   the entry chain (just → podman → make)
config.yaml, train.yaml             data settings and model settings
schema.sql                          the database schema
src/emparticles/                    etl.py, emps.py, hrtem.py, co3o4.py (ETL I) · tensors.py, check.py (ETL II)
                                    model.py, train.py, plots.py, report.py (model and report)
annotations/                        the hand-made EMPS scale-bar table (committed, so nothing is re-labelled)
report/report.typ                   the Typst report; every number and figure comes from results/
docs/                               the details (below)
```

## Details (`docs/`)

* [database.md](docs/database.md): sources, schema, why DuckDB, sizes, HRTEM and Co3O4 handling
* [scale-bars.md](docs/scale-bars.md): the human-in-the-loop reading of EMPS scale bars (and why)
* [tensors.md](docs/tensors.md): tiles, normalisation, folds, the leakage checks
* [model.md](docs/model.md): the U-Net, validation and test, the controls, re-running
* [problems.md](docs/problems.md): problems I ran into, what was verified and what was not, limitations

## Problems I ran into (short version)

| problem | what I did |
|---|---|
| EMPS has no pixel size (scale bars burnt into the pixels) | human-in-the-loop measurement with review sheets |
| LanceDB crashed in the course VM | switched to one DuckDB file |
| HRTEM images are 65 MB each | bin by 4, deterministic 30-image subset, raw files deleted after use |
| DuckDB 2.0.0 crashed in the VM (illegal instruction) | pinned `duckdb==1.5.6` |
| VM network dropped during downloads | retries with backoff, cached downloads |

The full list, with causes, is in [docs/problems.md](docs/problems.md). Coding assistants (Claude) helped write
the code; how it was checked is described there too.

## Part II: evaluation, analysis, article and slides

`make all` (or `just`) now also runs `evaluate.py` (validation-chosen threshold, confusion matrices, ROC/PR curves,
group-bootstrap confidence intervals, per-tile tables), `analyze.py` (pairplot, predicted vs actual, UMAP, SHAP),
and compiles `results/report.pdf` (`report/report.typ`, a scientific article) and `results/slides.pdf`
(`slides/slides.typ`, UCF gold and black). Put the UCF logo at `slides/ucf_logo.png`; a labelled placeholder is drawn if it is missing.
Settings: `train.yaml` (`analysis:` section for the embedding method).
