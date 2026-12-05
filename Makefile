# make all    -> data/dataset.db, the preliminary figures, data/inputs/{train,eval}.safetensors,
#                training (results/results.json), evaluation, analysis figures, results/report.pdf
#                and the presentation results/slides.pdf
# make check  -> audit the tensors (leakage, folds, idempotency, loading)
# Recipes: 'output: inputs' followed by a tab-indented command ($@ = output, $< = first input)
CONFIG ?= config.yaml
TRAIN_CONFIG ?= train.yaml
INPUTS = data/inputs
TRAINING = src/emparticles/train.py src/emparticles/model.py

all: results/summary.json $(INPUTS)/train.safetensors $(INPUTS)/eval.safetensors results/report.pdf results/slides.pdf

data/dataset.db: src/emparticles/etl.py src/emparticles/common.py src/emparticles/emps.py \
                 src/emparticles/hrtem.py src/emparticles/co3o4.py schema.sql $(CONFIG) \
                 annotations/emps_scale.csv
	uv run python -m emparticles.etl $(CONFIG) $@

results/summary.json: data/dataset.db src/emparticles/figures.py
	uv run python -m emparticles.figures $< figures $@

# one script writes both files and manifest.json; eval depends on train so make runs it once
$(INPUTS)/train.safetensors: data/dataset.db src/emparticles/tensors.py $(CONFIG)
	uv run python -m emparticles.tensors $(CONFIG) $< $(INPUTS)

$(INPUTS)/eval.safetensors: $(INPUTS)/train.safetensors
	@test -f $@ || { echo "$@ is missing: run 'rm $<' and make again"; exit 1; }

# training + held-out test + controls -> results/results.json (also results/model.safetensors, examples.npz)
results/results.json: $(INPUTS)/train.safetensors $(INPUTS)/eval.safetensors $(TRAINING) $(TRAIN_CONFIG)
	uv run python -m emparticles.train $(TRAIN_CONFIG) $(INPUTS) results

# detailed test scoring: threshold from validation, confusion, curves, bootstrap CIs, per-tile tables
results/evaluation.json: results/results.json src/emparticles/evaluate.py $(TRAIN_CONFIG)
	uv run python -m emparticles.evaluate

# one script writes the four model figures; roc.png is the one make tracks
figures/roc.png: results/results.json src/emparticles/plots.py
	uv run python -m emparticles.plots results figures

# exploratory and explanatory figures (pairplot, UMAP, SHAP, predicted vs actual, confusion, curves)
results/analysis.json: results/evaluation.json data/dataset.db src/emparticles/analyze.py $(TRAIN_CONFIG)
	uv run python -m emparticles.analyze

# the article and the slides are Typst; every number and figure in them is read from results/ and figures/
results/report.pdf: report/report.typ report/refs.bib results/results.json results/evaluation.json results/analysis.json figures/roc.png src/emparticles/report.py
	uv run python -m emparticles.report report/report.typ $@

results/slides.pdf: slides/slides.typ results/results.json results/evaluation.json results/analysis.json figures/roc.png src/emparticles/report.py
	uv run python -m emparticles.report slides/slides.typ $@

check: $(INPUTS)/train.safetensors $(INPUTS)/eval.safetensors src/emparticles/check.py
	uv run python -m emparticles.check $(CONFIG) data/dataset.db $(INPUTS)

clean:
	rm -rf data/dataset.db data/inputs results figures

.PHONY: all check clean
