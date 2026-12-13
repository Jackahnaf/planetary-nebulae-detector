# PN candidate search, phase 2: Cygnus test field (l = 75–80°, b = −2.5° to +2.5°)

This phase uses the trained PN-vs-mimic models to look for new planetary nebula **candidates** in IPHAS H-alpha
imaging. It is separate from the benchmark paper. It reads the paper's locked-test predictions but never re-runs or
changes anything in the paper. Every output is a candidate. Only spectroscopy confirms a PN.

## Why this field

`choose_field.py` compares, for each 5° strip of the IPHAS plane (|b| ≤ 2.5°), the number of known HASH true PNe with
a smooth-disc expectation. The model is an exponential disc with no extinction, so treat it as a rough guide.

| l | known PNe | disc expectation | ratio |
|---|---|---|---|
| 70–75 | 8 | 9.1 | 0.88 |
| **75–80** | **4** | **8.1** | **0.49** |
| 80–85 | 1 | 7.3 | 0.14 |
| 85–90 | 9 | 6.6 | 1.36 |

Cygnus (l = 75–85°) is the only stretch of the IPHAS plane where the shortfall is clearly larger than chance: 5 known
PNe against about 15 expected. The usual explanation is heavy extinction plus confusion with the Cygnus X HII regions.
IPHAS DR2 covers the field completely, and the field is far from the VPHAS+ overlap, so every tile comes from one
survey.

**The catch:** this is the hardest field for false positives. Bright HII knots and filaments are exactly the mimics
the models were trained against. The background calibration below is measured on ordinary plane sky, so in Cygnus it
is a lower limit. Li et al. (2024) and Sun et al. (2024) searched VPHAS+ (the south), so expect few or no matches to
them here. They are cross-matched anyway.

## The three steps

1. **Tiling** (`plan_tiles.py`, `fetch_tiles.py`). Overlapping 512 px tiles at three pixel scales, because the
   training frames had fields of view from 134″ to 1800″:

   | scale | field of view | pixel size | catches PNe of | tiles |
   |---|---|---|---|---|
   | fine | 134″ | 0.26″ | ~5–30″ | 32,853 |
   | medium | 536″ | 1.05″ | ~20–120″ | 2,191 |
   | coarse | 1800″ | 3.5″ | ~1–7′ | 269 |

   Tiles are fetched with the training builders' own code (`fetch_halpha_recovering`): hips2fits JPEG, north up, and
   the same `halpha_defects` checks and thresholds. A defective tile tries the other survey, then shifts off the
   defect by at most 25% of its width. A tile that stays defective is dropped, because the models never saw a
   defective frame, and `coverage.txt` reports how much of the field was lost. The fetch makes about 106,000
   requests, which is about 3–6 h over 8 shards. The tiles take about 2–3 GB, so they are stored on scratch.
2. **Scoring** (`thresholds.py`, `scan_models.py`, `merge_rescore.py`).
   * **Each model scans on its own.** The final Faster R-CNN runs on whole tiles. Each of the six final CNNs
     (ResNet-18/50 and ConvNeXt-T, H-alpha only and composite) slides its training crop (2.5 × box, ≥ 64 px) over
     every tile at five crop sizes. This is done as one fully convolutional pass per size (see `search_torch.py`).
   * The proposals are merged on the sky. **Every candidate is then re-scored by every model on the exact
     training-style crop** with the 8-view test-time augmentation, so the score is the one the model would have
     given it on the test set.
   * **Thresholds come from the locked test set (as asked).** Each model family's threshold lets 1% of the test
     mimics through. `thresholds.txt` gives the PN recall at that threshold.
3. **Review** (`calibrate_background.py report`, `crossmatch.py`, `contact_sheets.py`).
   * Known objects are removed: HASH (true and rejected), the project's mimic catalogue, Li et al. 2024 and
     Sun et al. 2024 via VizieR, and SIMBAD PN/PN? plus about 40 nebula and emission-line object types. Plain stars
     are not used, because the plane is too crowded for that.
   * The step writes `candidates_new.csv` (ranked), `field_report.md` and contact sheets with an empty
     `review_sheet.csv` to fill in.

## Consensus scheme (Ahnaf's proposal), and how far to trust it

Agreement is counted over **families**, not individual models:

* detector (Faster R-CNN);
* `cnn_halpha` (the three H-alpha-only CNNs, averaged);
* `cnn_rgb` (the three composite CNNs, averaged).

The three architectures inside a family see the same crop and the same labels. Counting them separately would
triple-count one opinion.

* `tier` is the number of families whose **own scan** found the object **and** whose score is above threshold.
  Tier 3 is the highest confidence, then 2, then 1.
* `combined` is the mean over families of −log10(fraction of test mimics that score at least this high).
* The ranking is tier first, then combined score.

**Be careful with what agreement means.** All three families learned from the same images, the same labels and mostly
the same pixels, so their mistakes are correlated. `thresholds.txt` measures this on the test set. It prints the rate
at which all three families flag a mimic, next to the rate you would get if they were independent (the product of the
single rates). The measured rate is the one to believe. The gap shows how much less agreement buys than independent
evidence would. Spectra or other wavelengths are independent evidence. Model agreement is not.

There is one more limitation, which matters for sky scanning. **The six CNNs were trained only on PNe vs mimics and
never saw empty sky,** and the v2 detector was trained without negative frames. On a random patch of stars, a CNN's
P(PN) means little. The background calibration measures how often this produces false candidates. This is also why
tiers that include the detector should be trusted more than CNN-only agreement.

## Expected false positives per field

The locked test set only says how often a known mimic passes. It does not say how many random sky patches pass when a
whole field is scanned. So the same scan is run on `negative_dataset_ha`: 1,600 plane star fields away from every
known object, never used to train any v2 model. `calibrate_background.py manifest` checks this against the split files
and drops any frame used in training. The result is a count of false candidates per deg² per tier, scaled to the
25 deg² field. `crossmatch.py` adds a check from inside the field: how many *known* non-PN objects in Cygnus were
flagged. The report shows both.

## How to run (Longleaf, from ~/pn_project)

```bash
cd $HOME/pn_project
unzip -o pn_search_bundle.zip          # creates pn_search/
s=$(sbatch --parsable pn_search/run_search_setup.sl)      # must end with SEARCH SETUP OK
```
When the setup log ends with `SEARCH SETUP OK`, run a **2-minute fetch smoke test** on the login node and look at a
few tiles:
```bash
module add anaconda/2024.02; conda activate pndet
export PYTHONPATH=$PWD/pn_search:$PWD:$PWD/halpha_benchmark:$PWD/frcnn_v2
python pn_search/fetch_tiles.py --config pn_search/config_search.yaml --shard 0 --num-shards 8 --limit 20
ls search_runs/cygnus_l75_80/tiles/fine | head      # open 2-3: should look like the training frames
```
Then submit the chain. The calibration on the negatives runs alongside the fetch.
```bash
f=$(sbatch --parsable pn_search/run_search_fetch.sl)
t=$(sbatch --parsable --dependency=afterok:$f pn_search/run_search_tiles_done.sl)
sc=$(sbatch --parsable --dependency=afterok:$t pn_search/run_search_scan.sl)
r=$(sbatch --parsable --dependency=afterok:$sc pn_search/run_search_rescore.sl)
nc=$(sbatch --parsable --export=ALL,MANIFEST=negatives pn_search/run_search_scan.sl)
nr=$(sbatch --parsable --dependency=afterok:$nc --export=ALL,MANIFEST=negatives pn_search/run_search_rescore.sl)
sbatch --dependency=afterok:$r:$nr pn_search/run_search_review.sl          # must end with SEARCH REVIEW DONE
```
Optional, once the tiles exist: `sbatch --array=1 --export=ALL,CHECK_DENSE=40 pn_search/run_search_scan.sl` compares
ResNet-18's dense map with its exact crop scores on 40 tiles. Repeat with `--array=3` for ConvNeXt-T.
* Pearson > 0.9 means the dense scan is a good proposal generator.
* If it is much lower for the ResNets, the proposals still get exact scores, but a ResNet family may "find" fewer
  objects on its own. Tell me and I will switch its scan to explicit crops.

**Please send back:** `coverage.txt`, `thresholds.txt`, `calibration.txt`, `field_report.md`, and the first 3–4
contact-sheet pages.

If a step fails:
* **A fetch shard was cut off:** resubmit it; saved tiles are skipped. After a CDS outage, use
  `--export=ALL,RETRY=1`.
* **A scan task was cut off:** resubmit the same `--array=N`.

## Outputs (search_runs/cygnus_l75_80/)

| file | what |
|---|---|
| tiles_manifest.csv, coverage.txt | every tile, its status, and how much of the field clean tiles cover |
| thresholds.json / .txt | thresholds, PN recall, consensus measured against the independence prediction, score correlations |
| field/proposals/*.csv | each model's own scan |
| field/candidates_all.csv | merged, re-scored, tiered candidates (before removing known objects) |
| calibration.json / .txt | expected false candidates per field and tier |
| **candidates_new.csv** | **ranked new candidates**: tier, combined score, all model and family scores, position, size, tile |
| candidates_known.csv | candidates that match a known object |
| known_pn_recovery.csv | every known PN in the coverage: found or not, tier, and whether the models trained on it |
| field_report.md | the summary |
| contact_sheets/ | new_page*.png, known_pn_page*.png, review_sheet.csv |

Recovery of known PNe is only meaningful for objects the models did **not** train on: the "test set" and
"never seen" rows of `known_pn_recovery.csv`. Those trained on are expected to be found.

## Settings worth knowing (config_search.yaml)

* `field.*` is the sky box. Change `run_name` too when you change it.
* `thresholds.mimic_fpr` (default 0.01) is the share of test mimics each family lets through.
* `thresholds.source: cv` takes the thresholds from the pooled CV predictions instead. Setting them on the test set,
  as asked, makes the test-set recall at that threshold slightly optimistic. It does not touch the paper's numbers,
  because no model is re-run on the test set.
* `crossmatch.local_catalogs` can take a full HASH export with L/P objects (recommended), or the Serandour+2026
  candidates. If VizieR has no table for Sun et al. 2024, the report says so; add their list as a local CSV.

## What was tested

Tested here on a simulated sky with random-weight models on CPU (`test_search_pipeline.py`, all checks pass):
* The real fetch and defect code runs against a fake hips2fits.
  * A tile with a no-data strip was shifted or dropped, never saved defective.
  * Every saved tile passes the defect check.
* The tile geometry puts a nebula within a few pixels of where `sky_to_pixel` says.
* Thresholds land exactly at the target mimic rate, and the consensus statistics come out right.
* The scans, merging, re-scoring, tiers, calibration, cross-match and contact sheets all run.
  * The simulated known PN is matched and removed from the new list.
* The dense-scan geometry is exact for ConvNeXt (correlation 1.0 with explicit crops). For a random-weight ResNet it
  peaks at the right offset, but the correlation is lower because of edge effects. That is why the check above
  exists.

**Not tested:**
* real hips2fits requests for this field;
* the real trained checkpoints, and therefore the real score distributions and real candidate counts;
* SIMBAD and VizieR queries (no CDS access from here);
* GPU speed. The estimates are about 0.5–1 h per model for the scan and under 1 h for the re-scoring, on an A100.

## Sources

* Li et al. 2024, A&A 692, A103 (VizieR J/A+A/692/A103): 31 VPHAS+ candidates observed, 22 confirmed as true,
  likely or possible PNe.
* Sun et al. 2024, MNRAS 528, 4733: AI search of VPHAS+, 815 candidates.
* SIMBAD object types: https://simbad.u-strasbg.fr/guide/otypes_desc.htx
