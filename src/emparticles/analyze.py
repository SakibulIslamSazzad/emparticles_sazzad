"""Exploratory and explanatory figures for the report (run after evaluate.py).

    python -m emparticles.analyze        (from the repository root; settings are the variables below)

Reads  : data/dataset.db, train.yaml, results/evaluation.json, results/test_tiles.csv,
         results/test_particles.csv, results/test_embeddings.npy
Writes : figures/pairplot.png            exploratory pairplot of image-level properties, by source
         figures/predicted_vs_actual.png per-tile particle fraction, count and size: predicted vs true
         figures/size_distributions.png  particle diameters in nm, truth vs prediction
         figures/confusion.png           confusion matrices (overall and per source)
         figures/curves_by_source.png    ROC, precision-recall and calibration
         figures/umap.png                2-D map of the model's tile embeddings
         figures/shap_summary.png, figures/shap_bar.png   which tile properties explain the errors
         results/analysis.json           every number the report quotes from these figures
"""
import io
import json
from pathlib import Path

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import yaml
from PIL import Image
from scipy.stats import spearmanr
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.metrics import r2_score, silhouette_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

# --- settings ---
TRAIN_CONFIG = "train.yaml"
DB = "data/dataset.db"
RESULTS = Path("results")
FIGURES = Path("figures")
SOURCES = ["emps", "hrtem", "co3o4"]
COLORS = {"emps": "#257de0", "hrtem": "#f47230", "co3o4": "#00b894"}   # one hue per source, everywhere
INK, GREY = "#191919", "#666666"
DPI = 150
PAIRPLOT_MAX_PER_SOURCE = 150

# --- config ---
cfg = yaml.safe_load(open(TRAIN_CONFIG))
ac = cfg.get("analysis", {})
EMBEDDING = ac.get("embedding", "umap")          # umap | tsne | pca
UMAP_NEIGHBORS = int(ac.get("umap_neighbors", 15))
UMAP_MIN_DIST = float(ac.get("umap_min_dist", 0.1))
SHAP_TREES = int(ac.get("shap_trees", 200))
seed = int(cfg["seed"])
FIGURES.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": DPI, "savefig.dpi": DPI, "font.size": 9, "axes.edgecolor": GREY,
                     "axes.labelcolor": INK, "text.color": INK, "xtick.color": GREY, "ytick.color": GREY,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "legend.frameon": False})

# --- load results ---
ev = json.loads((RESULTS / "evaluation.json").read_text())
tiles = pd.read_csv(RESULTS / "test_tiles.csv")
parts = pd.read_csv(RESULTS / "test_particles.csv")
emb = np.load(RESULTS / "test_embeddings.npy")
out = {}
print(f"analyze: {len(tiles)} test tiles, {len(parts)} particles, embedding {emb.shape}", flush=True)

# --- 1. exploratory pairplot of image-level properties (whole database) ---
con = duckdb.connect(DB, read_only=True)
imgs = con.execute("SELECT image_id, source, width, height, image_png FROM images ORDER BY image_id").fetchdf()
agg = con.execute("SELECT image_id, count(*) AS n_particles, median(equiv_diameter_px) AS median_diameter_px, "
                  "sum(area_px) AS area_px FROM particles GROUP BY image_id").fetchdf()
db_counts = con.execute("SELECT source, count(*) AS images, sum(n_particles) AS particles, "
                        "count(pixel_size_nm) AS with_scale FROM images GROUP BY source ORDER BY source").fetchdf()
out["database"] = {r.source: dict(images=int(r.images), particles=int(r.particles), with_pixel_size=int(r.with_scale))
                   for r in db_counts.itertuples()}
con.close()
imgs = imgs.merge(agg, on="image_id", how="inner")
brightness, contrast = [], []
for blob in imgs["image_png"]:
    a = np.asarray(Image.open(io.BytesIO(blob))).astype(float)
    if a.ndim == 3:
        a = a[..., :3].mean(axis=2)
    a = a / max(a.max(), 1e-9)
    brightness.append(a.mean())
    contrast.append(a.std())
imgs["brightness"] = brightness
imgs["contrast"] = contrast
imgs["particle_fraction"] = imgs["area_px"] / (imgs["width"] * imgs["height"])
imgs["log10 particles"] = np.log10(imgs["n_particles"])
imgs["log10 diameter (px)"] = np.log10(imgs["median_diameter_px"])
imgs["particle fraction"] = imgs["particle_fraction"]
imgs["brightness "] = imgs["brightness"]
imgs["contrast "] = imgs["contrast"]
keep = []
for s in SOURCES:
    sub = imgs[imgs["source"] == s]
    keep.append(sub.sample(min(len(sub), PAIRPLOT_MAX_PER_SOURCE), random_state=seed))
pp = pd.concat(keep)
cols = ["log10 particles", "log10 diameter (px)", "particle fraction", "brightness ", "contrast "]
grid = sns.pairplot(pp, vars=cols, hue="source", hue_order=SOURCES, palette=COLORS, corner=True,
                    diag_kind="hist", plot_kws=dict(s=14, alpha=0.7, linewidth=0),
                    diag_kws=dict(common_norm=False, bins=20, alpha=0.5), height=1.7)
grid.figure.suptitle("Image-level properties of the dataset, by source", y=1.0, fontsize=10)
grid.savefig(FIGURES / "pairplot.png", bbox_inches="tight")
plt.close("all")
out["pairplot"] = dict(n_images=int(len(pp)), n_images_total=int(len(imgs)),
                       images_per_source={s: int((pp["source"] == s).sum()) for s in SOURCES})
print("analyze: pairplot.png", flush=True)

# --- 2. predicted vs actual, per tile ---
pairs = [("fg_true", "fg_pred", "particle fraction of the tile", False),
         ("n_true", "n_pred", "number of whole particles", False),
         ("diam_true_px", "diam_pred_px", "mean particle diameter (px)", True)]
fig, axes = plt.subplots(1, 3, figsize=(11, 3.7))
out["predicted_vs_actual"] = {}
for ax, (ct, cp, title, logscale) in zip(axes, pairs):
    sub = tiles[[ct, cp, "source"]].dropna()
    if logscale:
        sub = sub[(sub[ct] > 0) & (sub[cp] > 0)]
    for s in SOURCES:
        d = sub[sub["source"] == s]
        ax.scatter(d[ct], d[cp], s=9, alpha=0.6, linewidth=0, color=COLORS[s], label=f"{s} (n={len(d)})")
    hi = max(sub[ct].max(), sub[cp].max()) * 1.05
    lo = min(sub[ct].min(), sub[cp].min()) / 1.05 if logscale else 0
    ax.plot([lo, hi], [lo, hi], color=GREY, lw=1, ls=":")
    if logscale:
        ax.set_xscale("log")
        ax.set_yscale("log")
    r2 = float(r2_score(sub[ct], sub[cp])) if len(sub) > 2 else float("nan")
    rho = float(spearmanr(sub[ct], sub[cp])[0]) if len(sub) > 2 else float("nan")
    ax.set_title(f"{title}\nR$^2$ = {r2:.2f}, Spearman {rho:.2f}", fontsize=9)
    ax.set_xlabel("actual")
    ax.set_ylabel("predicted")
    out["predicted_vs_actual"][ct] = dict(r2=r2, spearman=rho, n=int(len(sub)))
axes[0].legend(fontsize=7, loc="upper left")
fig.tight_layout()
fig.savefig(FIGURES / "predicted_vs_actual.png")
plt.close(fig)
print("analyze: predicted_vs_actual.png", flush=True)

# --- 3. particle size distributions in nm (sources with a known pixel size) ---
parts["diameter_nm"] = parts["diameter_px"] * parts["pixel_size_nm"]
known = parts.dropna(subset=["diameter_nm"])
srcs = [s for s in SOURCES if (known["source"] == s).sum() > 5]
out["size_distributions"] = {}
if srcs:
    fig, axes = plt.subplots(1, len(srcs), figsize=(4.2 * len(srcs), 3.2), squeeze=False)
    for ax, s in zip(axes[0], srcs):
        d = known[known["source"] == s]
        lo, hi = np.log10(d["diameter_nm"].min()), np.log10(d["diameter_nm"].max())
        bins = np.linspace(lo, hi, 30)
        for kind, style in [("true", dict(color=INK, ls="-")), ("pred", dict(color=COLORS[s], ls="-"))]:
            vals = np.log10(d[d["kind"] == kind]["diameter_nm"])
            ax.hist(vals, bins=bins, histtype="step", lw=1.6, density=True, label=kind, **style)
        ax.set_title(f"{s}: particle diameter (nm)", fontsize=9)
        ax.set_xlabel("log10 diameter (nm)")
        ax.set_ylabel("density")
        ax.legend(fontsize=7)
        med_t = float(d[d["kind"] == "true"]["diameter_nm"].median())
        med_p = float(d[d["kind"] == "pred"]["diameter_nm"].median())
        out["size_distributions"][s] = dict(median_true_nm=med_t, median_pred_nm=med_p,
                                            n_true=int((d["kind"] == "true").sum()),
                                            n_pred=int((d["kind"] == "pred").sum()))
    fig.tight_layout()
    fig.savefig(FIGURES / "size_distributions.png")
    plt.close(fig)
print("analyze: size_distributions.png", flush=True)

# --- 4. confusion matrices at the validation-chosen threshold ---
names = [n for n in ["overall"] + SOURCES if n in ev["confusion"]]
fig, axes = plt.subplots(1, len(names), figsize=(3.1 * len(names), 3.3), squeeze=False)
for ax, n in zip(axes[0], names):
    c = ev["confusion"][n]
    m = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]], dtype=float)
    rate = m / m.sum(axis=1, keepdims=True)
    ax.imshow(rate, cmap="Blues", vmin=0, vmax=1)
    ax.grid(False)
    for i in range(2):
        for j in range(2):
            count = f"{m[i, j] / 1e6:.2f} M" if m[i, j] >= 1e6 else f"{m[i, j] / 1e3:.0f} k"
            ax.text(j, i, f"{100 * rate[i, j]:.1f}%\n({count})", ha="center", va="center",
                    color="white" if rate[i, j] > 0.5 else INK, fontsize=8)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["background", "particle"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["background", "particle"])
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    ax.set_title(n, fontsize=9)
fig.tight_layout()
fig.savefig(FIGURES / "confusion.png")
plt.close(fig)
print("analyze: confusion.png", flush=True)

# --- 5. ROC, precision-recall and calibration ---
fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
for n in names:
    col = INK if n == "overall" else COLORS[n]
    lw = 1.8 if n == "overall" else 1.3
    r = ev["roc"][n]
    axes[0].plot(r["fpr"], r["tpr"], color=col, lw=lw, label=f"{n}  AUC {r['auc']:.3f}")
    p = ev["pr"][n]
    axes[1].plot(p["recall"], p["precision"], color=col, lw=lw, label=f"{n}  AP {p['ap']:.3f}")
axes[0].plot([0, 1], [0, 1], color=GREY, lw=1, ls=":")
axes[0].set(xlabel="false positive rate", ylabel="true positive rate", title="ROC (test pixels)")
axes[1].set(xlabel="recall", ylabel="precision", title="Precision-recall (test pixels)")
for ax in axes[:2]:
    ax.legend(fontsize=7, loc="lower right" if ax is axes[0] else "lower left")
cal = ev["calibration"]
axes[2].plot([0, 1], [0, 1], color=GREY, lw=1, ls=":")
axes[2].plot(cal["predicted"], cal["observed"], "-o", color=INK, lw=1.4, ms=4)
axes[2].set(xlabel="predicted probability", ylabel="observed particle fraction", title="Calibration (test pixels)")
fig.tight_layout()
fig.savefig(FIGURES / "curves_by_source.png")
plt.close(fig)
print("analyze: curves_by_source.png", flush=True)

# --- 6. 2-D map of the tile embeddings ---
z = StandardScaler().fit_transform(emb)
if EMBEDDING == "umap":
    import umap
    xy = umap.UMAP(n_neighbors=min(UMAP_NEIGHBORS, len(z) - 1), min_dist=UMAP_MIN_DIST,
                   random_state=seed).fit_transform(z)
elif EMBEDDING == "tsne":
    xy = TSNE(perplexity=min(30, (len(z) - 1) / 3), random_state=seed, init="pca").fit_transform(z)
else:
    xy = PCA(n_components=2, random_state=seed).fit_transform(z)
codes = tiles["source"].map({s: i for i, s in enumerate(SOURCES)}).to_numpy()
fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
for s in SOURCES:
    m = (tiles["source"] == s).to_numpy()
    axes[0].scatter(xy[m, 0], xy[m, 1], s=9, alpha=0.7, linewidth=0, color=COLORS[s], label=s)
axes[0].legend(fontsize=7, markerscale=1.5)
axes[0].set_title("coloured by source", fontsize=9)
for ax, col, title in [(axes[1], "fg_true", "coloured by true particle fraction"),
                       (axes[2], "dice", "coloured by per-tile Dice")]:
    vals = tiles[col].to_numpy()
    ok = np.isfinite(vals)
    ax.scatter(xy[~ok, 0], xy[~ok, 1], s=9, linewidth=0, color="#cccccc")
    sc = ax.scatter(xy[ok, 0], xy[ok, 1], s=9, linewidth=0, c=vals[ok], cmap="Blues")
    fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02)
    ax.set_title(title, fontsize=9)
for ax in axes:
    ax.set_xlabel(f"{EMBEDDING} 1")
    ax.set_ylabel(f"{EMBEDDING} 2")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
fig.tight_layout()
fig.savefig(FIGURES / "umap.png")
plt.close(fig)
out["embedding"] = dict(method=EMBEDDING, n_tiles=int(len(z)), dim=int(z.shape[1]),
                        silhouette_by_source=float(silhouette_score(xy, codes)) if len(set(codes)) > 1 else None)
print("analyze: umap.png", flush=True)

# --- 7. SHAP: which tile properties explain where the model fails? ---
# A small gradient-boosted tree predicts the per-tile Dice from simple tile properties;
# SHAP then shows how much each property pushes the Dice up or down.
feat = pd.DataFrame({
    "source: emps": (tiles["source"] == "emps").astype(float),
    "source: hrtem": (tiles["source"] == "hrtem").astype(float),
    "source: co3o4": (tiles["source"] == "co3o4").astype(float),
    "particle fraction": tiles["fg_true"],
    "particle count": tiles["n_true"],
    "particle diameter (px)": tiles["diam_true_px"].fillna(tiles["diam_true_px"].median()),
    "picture mean": tiles["tile_mean"],
    "picture contrast": tiles["tile_std"],
    "picture sharpness": np.log10(tiles["lap_var"] + 1e-9),
})
valid = tiles["dice"].notna() & (tiles["fg_true"] > 0)
X, y, grp = feat[valid].reset_index(drop=True), tiles.loc[valid, "dice"].reset_index(drop=True), tiles.loc[valid, "group"]
out["shap"] = dict(n_tiles=int(len(X)))
if len(X) >= 30 and y.std() > 0:
    gbr = GradientBoostingRegressor(n_estimators=SHAP_TREES, max_depth=3, learning_rate=0.05, subsample=0.8,
                                    random_state=seed)
    n_split = min(5, grp.nunique())
    cv_pred = cross_val_predict(gbr, X, y, groups=grp.to_numpy(), cv=GroupKFold(n_splits=n_split))
    out["shap"]["surrogate_cv_r2"] = float(r2_score(y, cv_pred))
    gbr.fit(X, y)
    sv = shap.TreeExplainer(gbr).shap_values(X)
    shap.summary_plot(sv, X, show=False, plot_size=(7, 4))
    plt.title("SHAP: effect of tile properties on the per-tile Dice", fontsize=9)
    plt.tight_layout()
    plt.savefig(FIGURES / "shap_summary.png")
    plt.close("all")
    importance = np.abs(sv).mean(axis=0)
    order = np.argsort(importance)
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.barh(np.array(X.columns)[order], importance[order], color=INK, height=0.6)
    ax.set_xlabel("mean |SHAP value| (change in Dice)")
    ax.set_title("Which tile properties matter most", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "shap_bar.png")
    plt.close(fig)
    out["shap"]["mean_abs"] = {c: float(v) for c, v in zip(X.columns, importance)}
    out["shap"]["top"] = [c for c in np.array(X.columns)[np.argsort(-importance)][:3]]
else:
    fig, ax = plt.subplots(figsize=(5, 1))
    ax.text(0.5, 0.5, "too few test tiles with particles for SHAP", ha="center")
    ax.axis("off")
    fig.savefig(FIGURES / "shap_summary.png")
    fig.savefig(FIGURES / "shap_bar.png")
    plt.close(fig)
print("analyze: shap_summary.png shap_bar.png", flush=True)

# --- save the numbers ---
(RESULTS / "analysis.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
print(f"analyze: wrote {RESULTS / 'analysis.json'}", flush=True)
