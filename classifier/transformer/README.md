# Roman classifier (adapted from the Rubin DP2 classifier)

Working copy on NT: `/fred/oz480/aagrawal/roman/classifier/`. The scripts and Slurm jobs (`jobs/`) use the NT paths of the Roman data and of our period runs.

The model is the best DP2 setup: a transformer pretrained without labels, then fine-tuned to classify.
- **Fold branch:** a RoPE transformer on the light curve folded at each of the 50 multi-criterion ascent (MCA) candidate periods, with attention across the candidates.
- **Unfolded branch:** a transformer on the raw time series.

Pretraining predicts hidden parts of each light curve, and the mixture over candidate periods is weighted by the MCA scores (the DP2 model `full100_mcas_fw_lr3`). Fine-tuning adds a hierarchical classification head (periodic / aperiodic / non-variable, then families, then classes).

## Code

| Folder / file | What it is |
|---|---|
| `src_roman_pre/` | pretraining code (adapted from the DP2 pretraining code) |
| `src_roman_ft/` | fine-tuning and classification code (adapted from the DP2 fine-tuning code) |
| `build_cache_roman.py` | builds the training cache from the Roman light curves and our MCA periods |
| `build_cache_roman_b.py` | the same, for any list of candidate periods (scores optional) |
| `make_labels_roman.py` | fine-tuning labels from our catalogue cross-match (OGLE-IV, VSX, ZTF, Gaia DR3/DR4) |
| `make_side_table_roman.py` | galactic latitude and (optional) Gaia parallax per object |
| `test_roman_b.py` | synthetic end-to-end test |

## Changes from DP2

- **8 Roman WFI filters** (F062 to F213). Single-filter objects (datasets M and M13) are handled too.
- **Error channel, off by default.** Pretraining with `--use-errors` uses the quoted errors as they are, divided by the same per-object scale as the magnitudes. A hidden point's error is hidden too.
- **Masking:** pretraining hides contiguous time blocks, each 5% of the light curve's span, until 30% of the points are hidden. DP2 hid 5-day blocks of nights, which Roman's continuous sampling does not have.
- **Time range:** the time embedding covers 0.002 to 60 days (Roman spans reach 52 days).
- **No cadence filter:** the 5-minute filter is off, since Roman samples every 2 to 11 minutes.
- **Side inputs in fine-tuning, each a switch:**
  - **colours** (adjacent-filter median differences): **on** by default; `--no-use-colours` turns them off;
  - **Gaia parallax:** **off** by default; `--use-parallax` with `--side-table`;
  - **galactic latitude:** **off** by default; `--use-latitude` with `--side-table`.
- **Object id:** `rid = task * 100000 + diaObjectId`. The cache's `ids.parquet` maps each rid to its key (`dataset:skycell:diaObjectId`), RA and Dec.

## Candidate periods

The classifier takes up to 50 candidate periods per object, best first. `build_cache_roman_b.py` accepts any source: one parquet per task with a `key` column (`dataset:skycell:diaObjectId`) and a list of periods (`--cands`, `--period-col`), plus a list of scores if there are any (`--score-col`). Without scores (`--score-col none`), the order of the list is used: rank 1 counts most. For example, with our Lomb-Scargle top 50:

```
python build_cache_roman_b.py OUT TASK --cands /fred/oz480/aagrawal/roman/full_step1_20261210/task_{task:04d}.parquet --period-col LS --score-col none
```

Our period runs:
- **`/fred/oz480/aagrawal/roman/full_step1_20261210/`:** the top 50 periods of each algorithm (Lomb-Scargle, conditional entropy, analysis of variance, Fourier power, multi-harmonic, box least squares, and multiband Lomb-Scargle).
- **`/fred/oz480/aagrawal/roman/full_mca_20261210/`:** the MCA top 50 periods with their scores. These are final for datasets M and M13. For Q and Kepler, MCA needs a rerun: the MCA build used there handled only 6 filters and left out the F184 and F213 points.

## Running (Slurm jobs in `jobs/`, in order)

| Job | What it does |
|---|---|
| `test_roman_b.sbatch` | synthetic test of the whole chain (CPU, minutes) |
| `cache_roman.sbatch` | builds the cache: array of 1,115 tasks (CPU) |
| `cache_roman_finalize.sbatch` | writes the cache metadata, the MCA score table, the labels and the side table |
| `pretrain_roman_smoke.sbatch` | 1 GPU, 20,000 objects, 1 epoch, to measure speed |
| `pretrain_roman.sbatch` | full pretraining, 4 A100s, 20 epochs |
| `finetune_roman.sbatch` | 5 folds, 100 epochs each |
| `classify_roman.sbatch` | classifies every object with the fold-0 model |

## Labels

The labels table is a CSV with columns `oid` (= rid), `label`, `field`, `period`.
- **Classes** (`src_roman_ft/taxonomy_default.json`): EW, EA, EB, RRab, RRc, DSCT, RSCVn, nonvar, AGN and YSO; parent-only labels Eclipsing and RR; Cepheid held out.
- **`field`:** M 0, Q 1, M13 2, Kepler 3.

Labels from Orcus can be appended in the same format.
