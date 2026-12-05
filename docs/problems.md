# Problems, verification and limitations

Back to the [README](../README.md).

## Problems I ran into

| problem | what happened | what I did |
|---|---|---|
| EMPS has no pixel size | scale bars are burnt into the pixels | human-in-the-loop measurement ([scale-bars.md](scale-bars.md)) |
| Automatic bar detection | 3/30 and 9/30 correct on banners; OCR unreliable | candidates + manual confirmation + snapping |
| nm vs µm | a 1000× error if misread | every value checked against its tile |
| Instance ids with gaps | max id ≠ number of particles | count unique non-zero ids |
| Binary masks | touching particles merge | `mask_kind = 'binary'`, documented as a lower bound |
| HRTEM names not unique | same file name, different session | id includes the session folder |
| HRTEM size | 65 MB per image | bin by 4, subset of 30, delete raw after use |
| Co3O4 pixel size | not in the files | stored as NULL + `range_only` |
| LanceDB | crashed in the VM | switched to DuckDB |
| DuckDB 2.0.0 crashed the VM | inside the container `import duckdb` died with exit code 132 (illegal instruction) on the course VM's virtual CPU; numpy, scipy, h5py etc. were fine | pinned `duckdb==1.5.6` in `pyproject.toml` (the version that works in the VM) and re-locked `uv.lock`; bump the pin only after testing on the target machine |
| VM instability | disk I/O errors and the virtual network dropping about every 20–30 minutes while downloading | downloads retry with backoff for ~35 minutes; raw files cleaned as I go; builds done right after a reboot |

## Verification (what has and has not been checked)

Coding assistants (Claude) helped write the code; I verified it as follows.

* **Part 1, full database build, 7 Oct 2026** (in the course QEMU VM, `limit: 30`, about 24 minutes):
  `wrote data/dataset.db {'co3o4': 256, 'emps': 465, 'hrtem': 30}`, 0 HRTEM files skipped.

| Source | Images | With pixel size | Particles | Train / eval images |
|---|---|---|---|---|
| EMPS | 465 | 346 | 11,535 | 349 / 116 |
| HRTEM | 30 | 30 | 641 | 17 / 13 |
| Co3O4 | 256 | 0 | 3,790 | 203 / 53 |

* EMPS: a second build gave an identical content hash. Overlays of the HRTEM and Co3O4 masks on their
  images line up with the particles (`check_overlay.py`).
* **Part 2, full pipeline, 24 Oct 2026** (course VM, `limit: 30`, a fresh `just` through podman, then `just check`):
  `train.safetensors` 2,556 tiles from 569 pictures, `eval.safetensors` 876 tiles from 182 pictures
  (453 train and 134 eval groups, no overlap); tiles per fold `[506, 506, 490, 520, 534]`;
  `ALL CHECKS PASSED`, including a byte-identical rebuild. The `safetensors.torch` + `DataLoader` check
  is skipped inside the container because torch is an optional extra (the files are then read with `safetensors`).
* I also broke things on purpose on a small synthetic three-source database (a group split over both
  sides, a training tile copied into eval, a wrong group index) and each was caught.

Not checked: a run with a larger `limit`, and the check on a machine other than my VM.

## Limitations

* HRTEM and Co3O4 labels are binary, so particle counts and sizes of touching particles are biased.
* Co3O4 has no per-image pixel size and no group information (one group per image).
* The HRTEM default build is a 30-image subset, binned by 4: few sessions, so the HRTEM eval share and folds are coarse.
* 119 EMPS images have no usable scale and are `NULL` in nm columns.
