# OpenADMET × Phare Bio — ADMET Blind Challenge starter kit

Self-contained pipeline for the [OpenADMET × Phare Bio ADMET Blind Challenge](https://openadmet.org).
Two independent tracks:

| Track | Task | Metric |
|---|---|---|
| ADME & RPTEC Regression | 4 continuous endpoints | macro-averaged RAE (lower better, `<1` beats the mean) |
| hERG Classification | tier 0/1/2 | MCC |

The data releases **Dec 15, 2026**; the intermediate deadline is **Jan 20, 2027** and
submissions close **Mar 2, 2027**. Everything here is built to be pointed at the
real files by editing one config.

## What this gives you

- **Schema-tolerant data prep** — auto-detects id/SMILES columns, canonicalises
  SMILES with RDKit, treats `ND`/`NC`/`<`/`>` as unmodelled rather than imputing.
- **Challenge-matched splits** — Taylor–Butina clustering (ECFP4, Tanimoto ≥ 0.35)
  with greedy balanced fold assignment, mirroring the train/test construction.
- **Chemprop v2 multitask training** — one directed-message-passing model with a
  head per endpoint; missing labels are fine, which matters because coverage is
  uneven (only ~1,700 compounds have all five endpoints).
- **Scored-scale targets** — the three log-scored endpoints are trained in log10
  space, so the loss matches the leaderboard metric; predictions are inverted
  back to linear units for submission.
- **Submission writer + validator** — writes both track files and refuses to
  emit one with missing ids, NaN/non-positive log values, or out-of-range tiers.
- **Tests** for metrics (RAE/MA-RAE/MCC) and submission validation.

## Layout

```
openadmet-challenge/
├── configs/base.yaml          <-- the only file you edit on Dec 15
├── requirements.txt
├── src/admet/
│   ├── schema.py              endpoint registry, hERG tier thresholds
│   ├── config.py              YAML loader
│   ├── data.py                load / detect / clean / transform
│   ├── splits.py              Taylor–Butina scaffold folds
│   ├── metrics.py             RAE, MA-RAE, MCC
│   ├── descriptors.py         RDKit descriptors + Morgan bits for baseline
│   ├── chemprop_runner.py     Chemprop v2 CLI wrapper
│   └── submission.py          build + validate both tracks
├── scripts/
│   ├── prepare_data.py        raw CSVs -> model-ready artefacts + folds
│   ├── run_cv.py              scaffold CV for either/both tracks
│   ├── train_final.py         train final models on all data
│   ├── predict.py             predict test -> linear-unit predictions
│   ├── make_submission.py     assemble + validate submission files
│   ├── check_submission.py    validate an existing CSV
│   ├── make_synthetic.py      tiny synthetic dataset for pipeline checks
│   ├── smoke_test.py          one-command end-to-end GPU smoke test
│   ├── baseline_cv.py         RDKit + LightGBM baseline (both tracks)
│   └── blend.py               GNN/baseline OOF-weighted blend
├── data/raw/                  <-- drop released CSVs here
├── data/processed/            generated
└── work/                      models, fold files, intermediate predictions
```

## Quickstart

```bash
cd openadmet-challenge

# Isolated env — do NOT install into the medical-agent venv.
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Point configs/base.yaml at the released files, then:
python scripts/prepare_data.py
python scripts/run_cv.py --track both          # scaffold CV, writes work/cv_both.json
python scripts/train_final.py --track both
python scripts/predict.py --track both
python scripts/make_submission.py
```

On a GPU box, Chemprop picks up CUDA automatically. For a dry run of the command
lines before committing compute: `python scripts/run_cv.py --dry-run`.

## Remote GPU (JarvisLabs)

No local GPU is required. The `jl` CLI can rent one, sync this folder, install
`pyproject.toml` dependencies, and run a script:

```bash
# one-off smoke test of the entire pipeline on synthetic data (~minutes)
jl run . --script scripts/smoke_test.py --gpu L4 --yes --json --keep --name admet-smoke
jl run logs <run_id> --tail 80
jl destroy <machine_id> --yes        # always clean up; --keep leaves it billing

# real run once data is in data/raw/
jl run . --script scripts/run_cv.py --gpu L4 --yes --json --keep \
  -- --track both
```

**Python 3.11 is required.** Chemprop needs `>=3.11`, but the default JarvisLabs
`pytorch` template ships Python 3.10. Pre-create the venv once on the instance:

```bash
jl exec <machine_id> -- sh -lc 'cd /home/openadmet-challenge && \
  export PATH="$HOME/.local/bin:$PATH" && \
  uv python install 3.11 && rm -rf .venv && \
  uv venv --python 3.11 --system-site-packages --seed .venv'
```

Then `jl run` reuses that `.venv` (it is excluded from sync) and only installs
the remaining dependencies.

Notes:
- **Run `jl run` from inside this folder**, not its parent. The folder name
  becomes the remote path and the whole directory is synced.
- Folder targets sync the whole directory; `.venv/`, `.git/` and `__pycache__/`
  are excluded.
- Use `--spot` for cheaper runs, but it can be preempted.
- `--json` requires `--keep`, so record `run_id`/`machine_id` and destroy the
  instance yourself when done.

## Smoke test

`scripts/smoke_test.py` generates 120 synthetic compounds, then runs
prepare -> 1-fold CV -> final train -> predict -> submit with a 2-epoch,
single-model override. It is the fastest way to confirm the Chemprop CLI and
prediction parsing work on your installed version:

```bash
python scripts/smoke_test.py
```

## Dec 15 checklist

1. **Filenames** — set `data.train_file` / `data.test_file` in `configs/base.yaml`.
2. **Columns** — if the released headers differ, set `data.columns.*`
   (`HLM_CLint`, `MDCK-MDR1_Papp`, `PPB_fu`, `RPTEC_Cytotoxicity`,
   `hERG_Inhibition`, `hERG_Tier`). `id_column`/`smiles_column` auto-detect, but
   set them explicitly if there are several candidates.
3. **Submission headers** — set `submission.regression_columns` and
   `submission.classification_column` to the exact names on the Submit tab.
4. **Sanity-check coverage** — `data/processed/report.json` prints per-endpoint
   usable counts; compare against the brief (≈1,961 / 4,226 / 3,629 / 5,698 / 6,479).
   A large mismatch means a column or censoring rule is wrong.
5. **Run one-fold CV first** — `python scripts/run_cv.py --track both --folds 1`
   to confirm the Chemprop CLI flags match your installed version before the
   full 5-fold run.

## Descriptor baseline and blending

Antibiotic chemical space is adversarial for graph models, so the kit includes a
CPU-only RDKit-descriptor + Morgan-fingerprint LightGBM baseline and a blender:

```bash
python scripts/baseline_cv.py                 # scaffold CV + OOF + test predictions
python scripts/blend.py                       # per-endpoint OOF weights -> blend
python scripts/make_submission.py --suffix _blend
```

- `baseline_cv.py` writes `work/baseline_oof_*.csv`, `work/baseline_test_*.csv`
  and `work/baseline_cv.json`.
- `run_cv.py` also writes `work/oof_regression.csv` / `work/oof_herg.csv`.
- `blend.py` grid-searches the GNN weight (0–1) per regression endpoint on the
  OOF predictions, in the scored log/linear space, then applies it to the test
  predictions. For hERG it picks whichever model has the better OOF MCC.
- `work/blend_report.json` records the chosen weights and the RAE of each model
  and the blend, so you can see whether blending actually helps.

## Reminders

`scripts/notify.py` sends a message over Telegram and, if SMTP is configured,
email. It reads secrets at runtime from the other projects' `.env` files.

```bash
python scripts/notify.py --message "test"            # Telegram (+ email if set up)
python scripts/notify.py --channel telegram --message "test"
```

Email is disabled until `SMTP_HOST`, `SMTP_USER` and `SMTP_PASS` are present
(see `.env.example`; Gmail needs an App Password). Three reminders are already
scheduled for Dec 15, Jan 18 and Mar 1.

## Modelling notes

- **Multitask is the point.** All four regression heads share the message-passing
  encoder. Compounds measured on only some endpoints still contribute gradient
  to the shared representation. The challenge explicitly flags this overlap.
- **Train on the scored scale.** `configs/base.yaml` maps `HLM_CLint`,
  `MDCK-MDR1_Papp`, `PPB_fu` to `log10` and `RPTEC_Cytotoxicity` to `identity`.
  If you later add auxiliary endpoints, give them the transform that matches
  their physical distribution.
- **Ensembles.** `train.ensemble_size: 5` averages five seeds, which usually buys
  a small but reliable MA-RAE improvement on noisy endpoints like RPTEC.
- **Noise floors.** Replicate agreement caps what is achievable: PPB is very
  reproducible (r=0.95), RPTEC is noisy (r=0.77). Do not chase CV differences
  below those floors.
- **hERG** trains on `hERG_Tier` (derived from `hERG_Inhibition` if the tier
  column is absent). Chemprop's multiclass head emits per-class probabilities;
  `parse_predictions` takes the argmax.
- **Invalid test SMILES** are filled with training medians / majority tier so
  every test row gets a prediction.

## Where the assumptions live

The released schema is not public yet, so a few seams are deliberately explicit:

- `configs/base.yaml` — every file/column name.
- `src/admet/chemprop_runner.py` — the Chemprop v2 CLI surface. If a flag differs
  in your version, add it via `train.extra_args` / `predict.extra_args`.
- `src/admet/splits.py` — `Butina.ClusterData(..., 1 - similarity_cutoff)`; the
  challenge uses Tanimoto ≥ 0.35, which is distance ≤ 0.65.

## Run the tests

```bash
pip install pytest
pytest -q
```

The metric and submission tests do not need Chemprop or a GPU.
