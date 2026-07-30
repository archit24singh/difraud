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
│   ├── finetune.py        BERT-base fine-tuning under the same PU/SSL objectives
│   └── paths.py           project path resolution (DIFRAUD_ROOT override)
├── scripts/               numbered, resumable CLI pipeline (01..11)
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

Use **Python 3.11 or 3.12** (tested). Python 3.14 is very new and may not yet
have wheels for `torch`/`cleanlab`; if `pip install` fails to find those, create
the venv with `python3.12`.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -e .                     # installs the difraud_pu package + deps
```

`torch` comes from the default PyPI wheel, which is correct on **macOS /
Apple Silicon** (arm64 with MPS) and on any machine with or without CUDA. Only
on a **Linux CPU-only** box should you instead use the CPU wheel index:

```bash
# Linux, no GPU only — NOT needed on macOS:
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

The code runs on CPU by default (deterministic, seed-controlled). On Apple
Silicon this is fast enough that no GPU/MPS path is required.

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

## Reproduce the full study

**One command:**

```bash
./run_all.sh                          # ~10-15 min on an Apple-silicon laptop
```

`run_all.sh` runs every stage in order and writes all CSVs to `results/` and all
figures to `figs/`. It is safe to re-run: the embedding step and the PU sweep
short-circuit if their caches already exist, and every stage is idempotent.

**Or step by step:**

```bash
python scripts/01_load_verify.py      # verify counts vs the dataset card
python scripts/02_encode.py           # frozen MiniLM embeddings (one pass; prints ALL_DONE)
python scripts/03_quality_eda.py      # profile, duplication, artifacts, trivial baselines
python scripts/04_leakage_embed.py    # embedding near-duplicate leakage
for d in phishing fake_news political_statements product_reviews job_scams sms twitter_rumours; do
    python scripts/05_label_noise.py "$d"    # Cleanlab re-audit, one domain per call
done
python scripts/05_label_noise.py combine
python scripts/06_geometry.py         # inter-domain cosine, domain-ID, linear probe, PCA
python scripts/07_run_detector.py     # main PU sweep (one pass; prints ALL_DONE)
python scripts/08_ablations.py prior  # prior misestimation
python scripts/08_ablations.py xdom   # cross-domain transfer
python scripts/09_analyze.py          # mean±std + paired bootstrap
python scripts/10_figs.py             # figures
```

The numbered scripts remain **resumable**: `02_encode.py` and
`07_run_detector.py` checkpoint their work, so if interrupted they continue
where they left off. In a time-capped environment you can pass a per-call
wall-clock budget in seconds (e.g. `python scripts/02_encode.py 30`) and
re-invoke until each prints `ALL_DONE`.

## Reproducibility notes

- **Seeds are fixed** (`0/1/2` for the detector; `42` in the dataset splits).
  Re-running on the same machine reproduces the numbers in `results/`.
- **Cross-platform floats.** Exact decimals can differ by ~0.001-0.01 between
  Apple Silicon, x86, and different `torch`/`scikit-learn` versions, because the
  MiniLM forward pass and MLP training are not bit-identical across BLAS
  backends. The **qualitative conclusions are stable**: naive-PN ≥ nnPU ≈
  nnPU+SSL, the large oracle gap, and every quality finding (leakage %, flagged
  %, 94.3% domain-ID) reproduce within noise. Do not expect the last digit to
  match; do expect the story to.
- **Data is downloaded at runtime** from the Hugging Face Hub on first
  `load_corpus()`; nothing dataset-derived is committed (see `.gitignore`).
- Pin versions for an exact archive with `pip freeze > requirements.lock.txt`
  after a successful run if you need byte-stable reproduction.

## High-capacity probe: BERT-base fine-tuning

The frozen-embedding study (steps 02–10) carries the full-grid, multi-seed
rigor. `scripts/11_finetune.py` adds a **scoped high-capacity probe**:
end-to-end fine-tuning of **BERT-base** under the *same* nnPU / SSL / naive /
oracle objectives, so the only variable versus the frozen study is the
backbone. It answers the one question a frozen head cannot: does the "nnPU+SSL
doesn't beat naive-PN" result still hold once the model has enough capacity to
overfit the naive "unlabeled = negative" mislabeling — the regime where nnPU's
non-negative correction is supposed to matter?

Scoped grid (kept small on purpose — a few hours on an Apple-silicon GPU):
3 focus domains × label budgets {0.10, 0.50} × {naive_pn, nnpu, nnpu_ssl,
oracle} × 2 seeds.

```bash
# Uses the Metal (MPS) GPU automatically on Apple silicon.
python scripts/11_finetune.py --domains sms   # recommended: SMS only, a few min/method
python scripts/11_finetune.py                  # full grid (3 domains; 15+ hr on a laptop GPU)
python scripts/11_finetune.py --summary        # aggregate + frozen-vs-finetuned table
```

**Recommended scope: SMS only.** On a laptop-class MPS GPU, the long-document
domains (job_scams, phishing) cost ~21 min per single training at seq 256, so
the full grid runs 15+ hours. SMS is short-text (minutes per training) and is
also the cleanest domain in the audit (0.2% flagged labels, negligible
leakage), so it isolates the learning-paradigm question from data-quality
confounds. Run the other two with `--domains job_scams,phishing` only if you
have the GPU time.

Tunable via environment variables (defaults in parentheses):
`DIFRAUD_FT_MODEL` (`bert-base-uncased`), `DIFRAUD_FT_MAXLEN` (`256` — raise to
help long job-scams/fake-news docs), `DIFRAUD_FT_EPOCHS` (`3`),
`DIFRAUD_FT_BATCH` (`16`), `DIFRAUD_FT_DEVICE` (auto: `mps`>`cuda`>`cpu`).

Notes: the run is resumable (one row per cell is checkpointed to
`results/11_finetune_results.csv`, completed cells are skipped), so you can stop
and restart it — e.g. run it overnight. It uses the **true class prior**
(prior *estimation* was already studied in step 08 and shown not to be the
bottleneck, so the probe isolates the backbone). Use `bert-base-uncased` to
match Paper 2's backbone; set `DIFRAUD_FT_MODEL=distilbert-base-uncased` for a
~2× faster first pass. On a laptop, start with one domain to calibrate timing
before launching the whole grid.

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
