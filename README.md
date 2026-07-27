# DIFrauD-PU: Quality Analysis and a PU / Semi-Supervised Deception Detector

Data-quality audit of the [DIFrauD](https://huggingface.co/datasets/difraud/difraud)
domain-independent deception benchmark, and a positive-unlabeled (PU) +
semi-supervised deception detector evaluated on it with the statistical rigor
(trivial baselines, multi-seed variance, paired bootstrap, validation-only
thresholds) that the benchmark's own papers were criticised for lacking.

The full writeup is in [`paper/`](paper/) (IEEE format); a plain-markdown
version is in [`docs/report.md`](docs/report.md).

## Headline findings

**Dataset quality.** DIFrauD reproduces exactly against its published counts,
but three problems survive the advertised cleaning:

- **Train/test leakage.** At cosine ≥ 0.99 in MiniLM space, 14.9% of phishing,
  12.8% of job-scams, and 4.9% of SMS *test* rows have a near-identical twin in
  their own *train* split — including byte-for-byte duplicates.
- **Residual label noise.** Cleanlab confident learning still flags 33.7% of
  product-review labels (matching the authors' own "~6,713 potentially
  mislabeled" admission of samples they left in) and 38.5% of political
  statements.
- **Domains are not one problem.** A classifier predicting *which domain* a text
  came from hits 94.3% accuracy (21.9% majority baseline), so pooled
  "domain-independent" training is largely multi-task routing.

**Detector.** With frozen `all-MiniLM-L6-v2` embeddings and a small MLP head,
**nnPU + semi-supervised learning does not beat the naive PU baseline** on any
setting (paired bootstrap: differences zero or significantly negative), which is
what SCAR theory predicts for a ranking metric. The real signal is the gap to a
fully-supervised oracle that scarce labels cannot close (job-scams PR-AUC
0.17→0.55).

## Repository layout

```
difraud-pu-detector/
├── src/difraud_pu/        importable package
│   ├── data.py            load + verify corpus, embeddings, splits
│   ├── encode.py          frozen MiniLM encoder
│   ├── pu.py              PU construction, nnPU, Elkan-Noto, SSL, evaluation
│   └── paths.py           project path resolution (DIFRAUD_ROOT override)
├── scripts/               numbered, resumable CLI pipeline (01..10)
├── notebooks/             difraud_pipeline.ipynb — end-to-end walkthrough
├── paper/                 IEEE (IEEEtran) LaTeX source + PDF + figures
├── docs/                  markdown report
├── results/               generated CSVs (checked in for reference)
├── figs/                  generated figures
├── tests/                 pytest unit tests for the PU library
├── pyproject.toml         installable package metadata
└── requirements.txt
```

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .                     # installs the difraud_pu package
# CPU-only torch:
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Quickstart (library)

```python
from difraud_pu import load_corpus, load_embeddings, domain_split, pu

df = load_corpus()                       # downloads from HF on first call
E  = load_embeddings()                   # requires scripts/02_encode.py first
(Xtr, ytr), (Xva, yva), (Xte, yte) = domain_split(df, E, "job_scams")

labeled = pu.make_pu(ytr, c=0.10, seed=0)          # SCAR PU labels
pi_hat  = pu.estimate_prior_en(Xtr, labeled, 0)    # Elkan-Noto prior estimate
model   = pu.train_nnpu(Xtr, labeled, pi_hat, seed=0, ssl=True)
metrics = pu.evaluate(pu._proba(model, Xte), yte, pu._proba(model, Xva), yva)
print(metrics)   # {'prauc':..., 'f1':..., 'recall_at_fpr10':..., 'threshold':...}
```

## Reproduce the full study (pipeline)

The numbered scripts are resumable (each checkpoints its own outputs), so they
run fine in short-lived or CPU-only environments. Run in order:

```bash
python scripts/01_load_verify.py      # verify counts vs the dataset card
python scripts/02_encode.py           # frozen MiniLM embeddings (re-run until ALL_DONE)
python scripts/03_quality_eda.py      # profile, duplication, artifacts, trivial baselines
python scripts/04_leakage_embed.py    # embedding near-duplicate leakage
python scripts/05_label_noise.py <domain>   # Cleanlab re-audit, one domain per call; then: combine
python scripts/06_geometry.py         # inter-domain cosine, domain-ID, linear probe, PCA
python scripts/07_run_detector.py     # main PU sweep (re-run until ALL_DONE)
python scripts/08_ablations.py prior  # prior misestimation
python scripts/08_ablations.py xdom   # cross-domain transfer
python scripts/09_analyze.py          # mean±std + paired bootstrap
python scripts/10_figs.py             # figures
```

## Notebook

`notebooks/difraud_pipeline.ipynb` walks through loading, the quality audit, and
a single PU training cell using the installed package, and renders the results
tables and figures inline. Register a kernel with
`pip install -e ".[notebook]" && python -m ipykernel install --user --name difraud-pu`.

## Tests

```bash
pip install pytest && pytest -q
```

## Data & licensing

Code is MIT (see `LICENSE`). The DIFrauD dataset is downloaded at runtime and is
**not** redistributed here; it is MIT-licensed by its authors. `IEEEtran.cls`
under `paper/` is © IEEE / Michael Shell under the LPPL. Cite the DIFrauD paper
(Boumber, Qachfar & Verma, LREC-COLING 2024) if you use the data.
