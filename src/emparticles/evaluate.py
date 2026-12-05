"""Score the trained model on the held-out test tiles in detail (run after train.py).

    python -m emparticles.evaluate        (from the repository root; settings are the variables below)

Reads  : train.yaml, data/inputs/{train,eval}.safetensors, results/model.safetensors, results/results.json
Writes : results/evaluation.json    threshold, confusion counts, PR/ROC curves, calibration, bootstrap CIs
         results/test_tiles.csv     one row per test tile: truth, prediction, simple picture features
         results/test_particles.csv one row per particle found in the truth masks and in the predictions
         results/test_embeddings.npy  one bottleneck vector per test tile (for UMAP)

The decision threshold is chosen on the VALIDATION fold (best Dice) and then applied unchanged to the
test set. Confidence intervals come from resampling whole GROUPS (papers / sessions / images) of the
test set, because tiles of one group are not independent.
"""
import csv
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from safetensors.torch import load_file
from scipy import ndimage

from emparticles.model import UNet
from emparticles.train import NBINS, LOGIT_RANGE, SOURCES, Hist

# --- settings ---
TRAIN_CONFIG = "train.yaml"
INPUTS = Path("data/inputs")
RESULTS = Path("results")
N_BOOT = 300              # group-bootstrap resamples
MIN_AREA_PX = 4           # ignore specks smaller than this when counting particles
CURVE_POINTS = 200
CALIB_BINS = 10

# --- load config, model, data ---
cfg = yaml.safe_load(open(TRAIN_CONFIG))
mc = cfg["model"]
seed = int(cfg["seed"])
torch.set_num_threads(int(mc.get("threads", 0)) or torch.get_num_threads())
model = UNet(in_ch=1, base=mc["base"], depth=mc["depth"])
model.load_state_dict(load_file(str(RESULTS / "model.safetensors")))
model.eval()
tr = load_file(str(INPUTS / "train.safetensors"))
ev = load_file(str(INPUTS / "eval.safetensors"))
is_val = tr["fold"] == int(mc["val_fold"])
x_val, y_val = tr["x"][is_val].clone(), tr["y"][is_val].clone()
del tr
x_te, y_te = ev["x"], ev["y"]
src_te, grp_te, img_te = ev["source"].numpy(), ev["group"].numpy(), ev["image"].numpy()
px_te, org_te = ev["pixel_size_nm"].numpy(), ev["origin"].numpy()
n_te = len(x_te)
bs = int(mc["eval_batch_size"])
print(f"evaluate: {len(x_val)} validation tiles, {n_te} test tiles", flush=True)

# --- choose the threshold on the validation fold (best Dice) ---
val_pos = np.zeros(NBINS)
val_neg = np.zeros(NBINS)
with torch.no_grad():
    for i in range(0, len(x_val), bs):
        logit = model(x_val[i:i + bs])
        h = Hist()
        h.add(logit, y_val[i:i + bs])
        val_pos += h.pos
        val_neg += h.neg
tp = np.cumsum(val_pos[::-1])[::-1]               # pixels called particle if bin >= b
fp = np.cumsum(val_neg[::-1])[::-1]
fn = val_pos.sum() - tp
dice_by_bin = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
tb = int(np.argmax(dice_by_bin))                  # threshold bin
thr_logit = -LOGIT_RANGE + (tb - 0.5) / (NBINS - 1) * 2 * LOGIT_RANGE
thr_prob = float(1 / (1 + np.exp(-thr_logit)))
print(f"threshold from validation: probability {thr_prob:.3f}, validation Dice {dice_by_bin[tb]:.3f}",
      flush=True)
del x_val, y_val

# --- score every test tile ---
tile_pos = np.zeros((n_te, NBINS))
tile_neg = np.zeros((n_te, NBINS))
emb = []
rows = []
part_rows = []
with torch.no_grad():
    for i in range(0, n_te, bs):
        xb = x_te[i:i + bs]
        logit = model(xb)
        emb.append(model.embed(xb).numpy())
        for j in range(len(xb)):
            k = i + j
            lg = logit[j, 0]
            truth = y_te[k, 0].numpy().astype(bool)
            h = Hist()
            h.add(lg, y_te[k, 0])
            tile_pos[k] = h.pos
            tile_neg[k] = h.neg
            pred = (lg >= thr_logit).numpy()
            tp_k = int((pred & truth).sum())
            fp_k = int((pred & ~truth).sum())
            fn_k = int((~pred & truth).sum())
            tn_k = int((~pred & ~truth).sum())
            dice = 2 * tp_k / (2 * tp_k + fp_k + fn_k) if (tp_k + fp_k + fn_k) > 0 else np.nan
            pic = xb[j, 0].numpy()
            lap = ndimage.laplace(pic)
            row = dict(tile=k, source=SOURCES[src_te[k]], group=int(grp_te[k]), image=int(img_te[k]),
                       row0=int(org_te[k, 0]), col0=int(org_te[k, 1]), pixel_size_nm=float(px_te[k]),
                       fg_true=truth.mean(), fg_pred=pred.mean(), tp=tp_k, fp=fp_k, fn=fn_k, tn=tn_k,
                       dice=dice, tile_mean=pic.mean(), tile_std=pic.std(), lap_var=lap.var())
            # connected particles in the truth and in the prediction, border-touching ones left out
            for kind, mask in [("true", truth), ("pred", pred)]:
                lab, n_lab = ndimage.label(mask)
                edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
                areas = np.bincount(lab.ravel(), minlength=n_lab + 1)[1:]
                diam = []
                for idx in range(1, n_lab + 1):
                    if idx in edge or areas[idx - 1] < MIN_AREA_PX:
                        continue
                    d = 2 * np.sqrt(areas[idx - 1] / np.pi)
                    diam.append(d)
                    part_rows.append(dict(tile=k, kind=kind, source=SOURCES[src_te[k]],
                                          pixel_size_nm=float(px_te[k]), area_px=int(areas[idx - 1]),
                                          diameter_px=d))
                row[f"n_{kind}"] = len(diam)
                row[f"diam_{kind}_px"] = float(np.mean(diam)) if diam else np.nan
            rows.append(row)
        print(f"evaluate: scored {min(i + bs, n_te)}/{n_te} tiles", flush=True)

# --- write the per-tile and per-particle tables ---
RESULTS.mkdir(exist_ok=True)
with open(RESULTS / "test_tiles.csv", "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    wr.writeheader()
    for row in rows:
        wr.writerow({kk: (round(v, 6) if isinstance(v, float) else v) for kk, v in row.items()})
with open(RESULTS / "test_particles.csv", "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(part_rows[0].keys()))
    wr.writeheader()
    for row in part_rows:
        wr.writerow({kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in row.items()})
np.save(RESULTS / "test_embeddings.npy", np.concatenate(emb).astype(np.float32))

# --- metrics from the summed histograms ---
sel = {"overall": np.ones(n_te, bool)}
for k, name in enumerate(SOURCES):
    if (src_te == k).any():
        sel[name] = src_te == k
out = dict(threshold=dict(logit=float(thr_logit), probability=thr_prob, val_dice=float(dice_by_bin[tb]),
                          chosen_on="validation fold " + str(int(mc["val_fold"]))),
           tuned={}, at_half={}, confusion={}, roc={}, pr={})
for name, mask in sel.items():
    pos = tile_pos[mask].sum(0)
    neg = tile_neg[mask].sum(0)
    h = Hist()
    h.pos, h.neg = pos, neg
    out["at_half"][name] = h.metrics()
    TP, FN = pos[tb:].sum(), pos[:tb].sum()
    FP, TN = neg[tb:].sum(), neg[:tb].sum()
    out["confusion"][name] = dict(tp=int(TP), fp=int(FP), fn=int(FN), tn=int(TN))
    out["tuned"][name] = dict(iou=float(TP / max(TP + FP + FN, 1)),
                              dice=float(2 * TP / max(2 * TP + FP + FN, 1)),
                              precision=float(TP / max(TP + FP, 1)), recall=float(TP / max(TP + FN, 1)),
                              accuracy=float((TP + TN) / max(TP + TN + FP + FN, 1)),
                              specificity=float(TN / max(TN + FP, 1)))
    # ROC and precision-recall curves, thinned
    fpr, tpr = h.roc()
    keep = np.unique(np.linspace(0, len(fpr) - 1, CURVE_POINTS).round().astype(int))
    out["roc"][name] = dict(fpr=[round(float(v), 5) for v in fpr[keep]],
                            tpr=[round(float(v), 5) for v in tpr[keep]], auc=out["at_half"][name]["auc"])
    ctp = np.cumsum(pos[::-1])
    cfp = np.cumsum(neg[::-1])
    rec = ctp / max(ctp[-1], 1)
    prec = ctp / np.maximum(ctp + cfp, 1)
    keep = np.unique(np.linspace(0, len(rec) - 1, CURVE_POINTS).round().astype(int))
    out["pr"][name] = dict(recall=[round(float(v), 5) for v in rec[keep]],
                           precision=[round(float(v), 5) for v in prec[keep]], ap=out["at_half"][name]["ap"])

# --- calibration of the predicted probabilities (overall) ---
centers = -LOGIT_RANGE + np.arange(NBINS) / (NBINS - 1) * 2 * LOGIT_RANGE
prob = 1 / (1 + np.exp(-centers))
pos_all, neg_all = tile_pos.sum(0), tile_neg.sum(0)
edges = np.linspace(0, 1, CALIB_BINS + 1)
cal = dict(predicted=[], observed=[], n_pixels=[])
for b in range(CALIB_BINS):
    inb = (prob >= edges[b]) & (prob < edges[b + 1] if b < CALIB_BINS - 1 else prob <= 1)
    n_b = pos_all[inb].sum() + neg_all[inb].sum()
    if n_b == 0:
        continue
    cal["predicted"].append(float((prob[inb] * (pos_all[inb] + neg_all[inb])).sum() / n_b))
    cal["observed"].append(float(pos_all[inb].sum() / n_b))
    cal["n_pixels"].append(int(n_b))
out["calibration"] = cal

# --- group bootstrap (whole groups are resampled) ---
groups = np.unique(grp_te)
g_pos = np.stack([tile_pos[grp_te == g].sum(0) for g in groups])
g_neg = np.stack([tile_neg[grp_te == g].sum(0) for g in groups])
rng = np.random.default_rng(seed + 5)
boot = dict(auc=[], ap=[], iou=[], dice=[])
for rep in range(N_BOOT):
    ids = rng.integers(0, len(groups), len(groups))
    h = Hist()
    h.pos, h.neg = g_pos[ids].sum(0), g_neg[ids].sum(0)
    m = h.metrics()
    TP, FN = h.pos[tb:].sum(), h.pos[:tb].sum()
    FP = h.neg[tb:].sum()
    boot["auc"].append(m["auc"])
    boot["ap"].append(m["ap"])
    boot["iou"].append(TP / max(TP + FP + FN, 1))
    boot["dice"].append(2 * TP / max(2 * TP + FP + FN, 1))
out["bootstrap"] = dict(n_boot=N_BOOT, n_groups=int(len(groups)), unit="group",
                        **{kk: dict(low=float(np.percentile(v, 2.5)), high=float(np.percentile(v, 97.5)),
                                    std=float(np.std(v))) for kk, v in boot.items()})

# --- save ---
(RESULTS / "evaluation.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
m = out["at_half"]["overall"]
t = out["tuned"]["overall"]
b = out["bootstrap"]
print(f"evaluate: test AUC {m['auc']:.3f} (95% CI {b['auc']['low']:.3f}-{b['auc']['high']:.3f}), "
      f"Dice {t['dice']:.3f}, IoU {t['iou']:.3f} at the validation threshold", flush=True)
print(f"evaluate: wrote {RESULTS / 'evaluation.json'}", flush=True)
