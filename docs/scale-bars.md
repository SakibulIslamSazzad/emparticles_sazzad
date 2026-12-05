# EMPS pixel size: reading the scale bar by hand

Back to the [README](../README.md).

## How and why

EMPS has masks but **no pixel size**. Each picture carries a scale bar and a label ("200 nm", "2 µm")
burnt into the pixels. Without it, particle sizes cannot be compared in nanometres across images. Pixel
size spans about 0.09 to 5,200 nm/px, and the bars come in every style: black, white, grey; left or
right; plain rectangles, two-sided arrows, whisker rulers.

![A sample of the review tiles: every image gets a tile with the candidate bar drawn on top](img/label_sheet.png)

**Pixel size = printed value / bar length in pixels.** Both numbers have to be right.

### What did not work

Automatic detection was not reliable enough. Scored against my own marks on 30 banner images, the first
bar finder matched 3 of 30 and a thin-line finder 9 of 30; OCR of the labels was also too unreliable
(and a 1000× mix-up between nm and µm would silently ruin every size). I therefore used a
**human-in-the-loop** procedure:

1. A script proposes candidate bars (length in px) and draws them on review sheets.
2. I confirm correct ones, and mark the true bar **in green** on the sheet where the candidate is wrong
   (my hand-drawn marks are slightly slanted, so the script **snaps** each mark to the exact bar edges).
3. I read the printed value and unit from the tile itself.
4. A script (`annotations/emps_scale.csv`) stores `bar_px`, `scale_nm`, `pixel_size_nm` and a status.

Three passes covered all 465 images:

| pass | images | how |
|---|---:|---|
| Round 1 | 204 | detector line matched the bar; value read by eye |
| Excluded early | 50 | no scale bar or no readable value |
| Round 2, bottom strip | 101 | candidates reviewed, wrong ones re-marked |
| Round 2, banner | 40 | bars marked in green, snapped to pixels |
| Round 2, whole image | 70 | full-frame review; most have no bar |
| **total** | **465** | every image has a decision |

![Banner bars: magenta line = extracted bar, label = its length in pixels](img/banner_check.png)

I cross-checked the extracted bars against the images tile by tile. On the bottom strips four bars had
to be corrected (images 126, 206, 289, 319):

![Corrected bars for images 126, 206, 289 and 319](img/bottom_fix.png)

### Edge cases I decided by hand

* **Image 212**: the label is cut off by the left edge (only the letter "m" survives), so there is no
  readable scale. It is flagged `no_scale`, not guessed.
  ![Image 212](img/img212.png)
* **Image 307**: the automatic candidate was a 25 px stub, far from the real bar (tile #307 in the review
  sheet above, whose magenta mark sits on the wrong spot on purpose: it is the wrong candidate that the
  human step caught). The real "200 nm" bar runs tick to tick, 242 px, and is stored as `ok_manual_px`.
* **Image 376**: my table said 20 µm, the tile reads 2.0 µm. Units were re-checked on every tile.
* **Images without a bar** (many SEM pictures): kept, with `pixel_size_nm = NULL` and
  `scale_status = 'no_scale'`.
* **Instance ids** are not always consecutive (3 of 465 masks have gaps, from shapes fully covered or
  outside the image). Rule used everywhere: count the **unique non-zero ids**, never the maximum id.

**Result: 346 of 465 images have a pixel size (74%); 119 have none and keep a flag.** Median pixel size
1.8 nm/px.

![Pixel size distribution](img/pixel_size_hist.png)

The labels live in `annotations/emps_scale_labels.txt` (raw) and `annotations/emps_scale.csv`
(processed); both are committed so the table is reproducible without repeating the manual work.
