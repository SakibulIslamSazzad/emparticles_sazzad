# The database: sources, schema, sizes

Details behind `data/dataset.db` (built by `src/emparticles/etl.py`). Back to the [README](../README.md).

## What this builds

Three EM nanoparticle datasets arrive in three different conventions. This repository turns them into
**one DuckDB file, `data/dataset.db`**, with one schema, one unit (nm per pixel), one train/eval split
and one table of particles. Everything downstream (figures, model training, leaderboard evaluation)
reads from that file only.

| source | images | what the raw data looks like | labels | pixel size |
|---|---|---|---|---|
| **EMPS** (github.com/by256/emps, MIT) | 465 literature TEM/SEM images, PNG | uint16 **instance** masks | instance ids | **burnt into the image** as a scale bar (see [scale-bars.md](scale-bars.md)) |
| **HRTEM** (doi:10.7941/D1SP93, CC0) | raw OneView `.dm3`, 4096×4096 float32; 407 listed in the metadata | **binary** PNG labels (touching particles are merged) | binary | in the `.dm3` header |
| **Co3O4** (zenodo 14927582, CC BY 4.0) | 256 hand-labelled 512×512 images in HDF5 | one-hot float64, 2 channels | binary (channel 1 = particle) | **not in the files** (record says 67–86 pm/px) |

### Schema (`schema.sql`)

```mermaid
erDiagram
  sources  ||--o{ images    : has
  images   ||--|| masks     : has
  images   ||--o{ particles : contains
  sources { text source PK  text license  text url  text pixel_size_origin }
  images  { text image_id PK  text source FK  text group_key  int width  int height  double pixel_size_nm  text scale_status  text split  blob image_png  int n_particles }
  masks   { text image_id PK  text mask_kind  blob mask_png }
  particles { text image_id PK  int particle_id PK  int area_px  double area_nm2  double equiv_diameter_nm  bool touches_edge  double centroid_x  double centroid_y }
```

* `images.pixel_size_nm` is **nm per pixel for every source**. It is `NULL` when no scale exists, and
  `scale_status` says why: `ok` (EMPS, read from the burnt-in bar), `no_scale` (EMPS, none), `header`
  (HRTEM `.dm3`), `metadata_csv` (HRTEM fallback), `range_only` (Co3O4).
* `masks.mask_kind` is `instance` (EMPS ids) or `binary` (HRTEM, Co3O4; particles are the connected
  components, so **touching particles count as one**).
* `particles.touches_edge` flags particles cut off by the image border; size statistics exclude them.
* `images.split` is `train` or `eval`, assigned **by group** (`group_key`) with a seeded hash:
  EMPS by paper DOI, HRTEM by acquisition-session folder, Co3O4 one group per image (the files carry
  no acquisition information, so this is the weakest split — see Limitations in [problems.md](problems.md)).
* Pixels are lossless PNG BLOBs (uint16 for float sources; the original min/max are kept in
  `intensity_min/max`).

### Why these tools

* **DuckDB, a single file**: no server, SQL for the figures, BLOBs for pixels, and the whole database
  is one artifact to hash and compare. (I first tried Zarr + Parquet, then LanceDB; LanceDB crashed in
  the course VM, and two stores doubled the places where metadata and pixels could drift apart.)
* **Build to `dataset.db.tmp`, then rename**: an interrupted build never leaves a half-written database.
* **Idempotent and deterministic**: sorted inputs, deterministic ids, seeded hash splits. A second run of
  the EMPS part gave a byte-identical content hash.
* **Downloads cached in `data/raw`** (HRTEM/Co3O4 raw files are deleted after use, `keep_raw: false`).

## Configuration

`config.yaml` controls everything: seed, eval fraction, per-source switches, the HRTEM subset size
(`limit`, default 30), downsampling (`downsample: 4`), and `keep_raw`. To change the subset edit `limit` (use `null`
for all 407 HRTEM images, about 26 GB of downloads).

```
make all        # data/dataset.db, figures/, results/summary.json
make clean
```

## Sizes and the choices they forced

* HRTEM raw images are 4096×4096 float32 (65 MB each; 26 GB for all 407). I bin them by 4 to
  1024×1024 (block mean for the image, majority vote for the mask) and **multiply the pixel size by
  4**, so physical sizes stay correct. The default build uses a deterministic, hash-ordered subset of
  **30** images (`limit: 30`) so a fresh `just` run stays practical (about 4 GB of downloads in total: 2 GB HRTEM, 1.6 GB Co3O4, 0.1 GB EMPS). Raise `limit` for more HRTEM images; larger values only change the download size.
* Raw HRTEM and Co3O4 files are deleted right after they are processed, so peak disk use stays small.

## HRTEM: from raw `.dm3` to particles

* The list of images comes from the dataset's `Dataset_metadata.csv`
  (`annotations/hrtem_metadata.csv`, columns `Folder` and `File name`). Files are fetched from the NERSC
  mirror as `<Folder>/<File name>`, labels from `<Folder>/Labels/<name>_label.png`. Folder names contain
  spaces and a sub-path, so URLs are escaped.
* **The same file name appears in different session folders; those are different acquisitions.** The
  image id is `hrtem:<Folder>/<name>`, never the bare name.
* Pixel size is read from the `.dm3` header with `ncempy` (`pixelSize`, `pixelUnit` = nm). It differs
  between images (different magnifications), which is why a single constant would have been wrong.
  After the 4× binning the values I saw were about 0.10 to 0.17 nm/px.
* Labels are binary: a blob of touching particles is one object, so **particle counts are lower bounds**
  and **sizes of touching particles are overestimates**.
* The split is by session folder: images from one session are near-duplicates.

## Co3O4

* `training_images.h5` → `images` (256, 512, 512) float64; `training_labels.h5` → `labels`
  (256, 512, 512, 2) one-hot. The channel means were 0.72 / 0.28, and an overlay confirmed that
  **channel 1 is the particle** (red mask on the cubic crystals, background untouched).
* The files contain **no pixel size**. The Zenodo record gives only a range, 67–86 pm/px, so
  `pixel_size_nm` is `NULL` with `scale_status = 'range_only'` rather than an invented number.
