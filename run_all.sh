#!/usr/bin/env bash
# Reproduce the entire study end to end. Safe to re-run: every step is
# idempotent and the two heavy steps checkpoint their own outputs.
#
#   ./run_all.sh
#
# Expected wall-clock on an Apple-silicon laptop (M-series, >=16 GB): ~10-15 min,
# dominated by the one-time MiniLM encoding of the 95,854 texts.
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-python}"
echo "== 01 verify counts vs the dataset card =="
$PY scripts/01_load_verify.py

echo "== 02 frozen MiniLM embeddings (one-time) =="
$PY scripts/02_encode.py            # runs to completion; prints ALL_DONE

echo "== 03 profile / duplication / artifacts / trivial baselines =="
$PY scripts/03_quality_eda.py

echo "== 04 embedding near-duplicate train/test leakage =="
$PY scripts/04_leakage_embed.py

echo "== 05 Cleanlab label-noise re-audit (per domain) =="
for d in phishing fake_news political_statements product_reviews job_scams sms twitter_rumours; do
    $PY scripts/05_label_noise.py "$d"
done
$PY scripts/05_label_noise.py combine

echo "== 06 domain geometry (cosine, domain-ID, linear probe, PCA) =="
$PY scripts/06_geometry.py

echo "== 07 PU + SSL sweep (4 domains x 4 c x 3 seeds x 5 methods) =="
$PY scripts/07_run_detector.py      # runs the full sweep; prints ALL_DONE

echo "== 08 ablations: prior misestimation + cross-domain transfer =="
$PY scripts/08_ablations.py prior
$PY scripts/08_ablations.py xdom

echo "== 09 aggregate: mean+/-std + paired bootstrap =="
$PY scripts/09_analyze.py

echo "== 10 figures =="
$PY scripts/10_figs.py

echo "ALL STEPS COMPLETE -- see results/ and figs/"
