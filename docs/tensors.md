# ETL part 2: from the database to tensors

Back to the [README](../README.md).

## What `tensors.py` does

`data/dataset.db` holds pictures as PNG BLOBs of different sizes and masks of different kinds (EMPS has
instance ids, HRTEM and Co3O4 are binary). A model needs fixed-shape batches, so `src/emparticles/tensors.py`
turns the database into two files, `data/inputs/train.safetensors` and `data/inputs/eval.safetensors`,
plus `data/inputs/manifest.json` (every group, every picture, tile counts, file hashes).

**Loading** (the files are standard safetensors, written without needing torch):

```python
from safetensors.torch import load_file
from torch.utils.data import DataLoader, TensorDataset

d = load_file("data/inputs/train.safetensors")
loader = DataLoader(TensorDataset(d["x"], d["y"]), batch_size=16, shuffle=True)

# 5-fold cross-validation, folds are made of whole groups:
k = 0
tr, va = d["fold"] != k, d["fold"] == k
train_set = TensorDataset(d["x"][tr], d["y"][tr])
val_set   = TensorDataset(d["x"][va], d["y"][va])
```

| tensor | dtype, shape (N tiles, T = 256) | meaning |
|---|---|---|
| `x` | float32 `[N,1,T,T]` | picture, stretched per picture to 0..1 |
| `y` | uint8 `[N,1,T,T]` | 1 = particle, 0 = background |
| `source` | uint8 `[N]` | 0 EMPS, 1 HRTEM, 2 Co3O4 |
| `group` | int32 `[N]` | index into `manifest["groups"]` (paper / session / image) |
| `image` | int32 `[N]` | index into `manifest["images"]` |
| `fold` | int8 `[N]` | 0..4 in train, -1 in eval |
| `pixel_size_nm` | float32 `[N]` | nm per pixel of the stored picture, NaN if unknown |
| `origin` | int32 `[N,2]` | (row, col) of the tile in the stored picture |

**No leakage.** The split is by group, never by row or tile: all pictures of one EMPS paper, one HRTEM
session, or one Co3O4 image, and all tiles of a picture, are on the same side (`assign_split` hashes the
group key with the seed; `tensors.py` refuses to write if a group is on both sides). Intensities are
stretched per picture, so no statistic is shared between train and eval. The cross-validation folds are
also built from whole groups of the train set, one source at a time so each fold contains every source
that has enough groups.

**Deterministic.** Every query has an `ORDER BY`; nothing uses random numbers except the seeded hash.
Files are written to a temporary name and renamed, and two builds from the same database are
byte-identical (`just check` rebuilds into a temporary folder and compares hashes).

**What `just check` verifies** (`src/emparticles/check.py`, one line per check): tensor names, dtypes and
shapes; value ranges; no group in both files and each group in exactly one fold; every picture's split
agrees with the database; no identical (non-blank) tile in both files; folds non-empty; byte-identical
rebuild; loading with `safetensors.torch` and a `DataLoader` batch when torch is installed.

**Choices and limits.**
* Pictures are cut into non-overlapping 256×256 tiles, centred; the border that does not fill a tile
  (under 256 px per side) is dropped, and pictures smaller than a tile are skipped and listed in the
  manifest. Tile size, folds, dtype and the stretch percentiles are in `config.yaml` (`tensors:`).
* The label is semantic (particle vs background). Instance ids (EMPS only) stay in the database.
* The pixel size differs between sources and is missing for 119 EMPS images and all of Co3O4: it is
  given as `pixel_size_nm` (NaN if unknown), the pictures are not resampled to a common scale.
* Co3O4 has one group per picture, so its split is the weakest against near-duplicate pictures.
* EMPS pictures with a burnt-in scale-bar banner keep it in their bottom tile.
* torch is optional (`uv sync --extra torch`); the container does not install it.
* Size: about 0.9 GB in total at `float32` with the default 30 HRTEM images (set `dtype: float16` to halve it).
