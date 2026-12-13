# Is a fresh independent test sample feasible?

Short answer: **partly, yes, and cheaply**: a held-out sample of objects the models and splits have never seen can be built without telescope time. A
**fully blind, spectroscopically new sample is possible only with follow-up observations**, so it is a future-work item, not something to do for this paper.
Nothing below has been run. I could not look at HASH or any catalogue from here (no network route to them), so counts of available objects are unknown and are
the first thing to measure.

## Why a fresh sample is worth having
* The locked test set has been scored twice (see test_access.log; the second time for the S/N-matched models) and its predictions were also used to set the candidate-search thresholds. It is no longer untouched in practice, even though it was never used for training or early stopping.
* Every object (PN and mimic) comes from one HASH snapshot and one set of SIMBAD queries, so the data share a selection function (catalogued, bright, >= 6 arcsec for PNe). A fresh sample drawn the same way tests overfitting; one drawn differently tests the selection function.

## What "independent" must mean (write these down before looking at any score)
1. **Object-level**: no object, and no object within about 1 arcmin of one, in the training, CV, dev or locked-test lists or in the mimic catalogue (`mimic_catalog_ha.csv`, 1630 rows). Apply the existing duplicate audit in `make_bench_splits.py` (dhash plus position clusters) to the new frames too.
2. **Sky-level**: report separately objects whose 5-degree block holds no development object. Same-sky objects share background, defect and PSF context with training frames, which the background-only control (AUC 0.78) shows the networks can use.
3. **Pipeline-level**: same fetch, defect screen and crop code (halpha_fix v3), unchanged models (final locked-test-run weights or the CV fold models), unchanged preprocessing.
4. **Decision-level**: thresholds and any calibration fixed from CV predictions only. Metrics fixed in advance: AUC, AP at stated mimic:PN ratios, recall at 1 % mimic false-positive rate. One scoring run, logged like test_access.log. No tuning, no second look.

## Candidate sources, in order of value for effort
| source | what it gives | independence | limits | needs |
|---|---|---|---|---|
| **A. HASH entries added after your snapshot** (new True / Likely PNe, and newly Rejected objects) | PNe and rejected mimics with expert/spectroscopic status | objects new; same catalogue, so similar selection | count unknown; may be tens, not hundreds; some are already in the Sun/Li candidate papers | re-export HASH (needs the snapshot date of `hash_true_pne.csv`); fetch frames |
| **B. Mimics from catalogues not used before** (updated SNR catalogue, WISE HII-region catalogue, symbiotic star catalogue, other SIMBAD types) with positions in IPHAS/VPHAS+ and >1 arcmin from every existing mimic | many mimics cheaply | objects new | PN-sized aperture is a nominal choice (as in the paper); catalogue labels are not spectroscopic for every entry | catalogue pulls on Longleaf/laptop |
| **C. Other-instrument Ha images of the same objects** (e.g. the SuperCOSMOS Halpha Survey in the south, where it overlaps VPHAS+) | pixels independent of IPHAS/VPHAS+ | objects NOT new | tests instrument transfer, not fresh-object performance; different pixel scale and depth | new fetch and a pixel-scale-aware config |
| **D. Literature-confirmed objects from similar ML searches** (Li et al. 2024 report 22 of 31 followed up as true, likely or possible PNe) | spectroscopic status for objects found by a detector | objects new | selected by a detector, so biased towards what ML finds; mimics are only the 9 non-PNe | transcribe/obtain lists |
| **E. Spectroscopy of the Cygnus candidates** (pn_search) | a truly blind, prospective test of both ranking and thresholds | fully independent | needs telescope time; Cygnus X is rich in HII regions; thresholds there came from locked-test predictions | proposal / collaborator |

## Labels needed
* PNe: HASH status True (or Likely, reported separately). This is spectroscopic or expert multi-wavelength status, so no new spectra are needed for A. For sources D/E you need line ratios (e.g. [N II]/Ha, [S II]/Ha, [O III]) and a continuum check.
* Mimics: catalogue class (SNR, HII, symbiotic, post-AGB, reflection nebula, HASH-Rejected). State plainly that these are not all spectroscopic.
* Do not label by the model's own score or by Ha morphology.

## How big
Rough binomial/AUC arithmetic, not a power study: with 100 PNe and 200 mimics at an area of about 0.98 the 95 % interval on AUC is about +-0.015, and recall at a fixed threshold near 0.95 is known to about +-0.04. That is enough to see a 0.03 drop from CV, not a 0.01 one. With 30 PNe the interval on recall is about +-0.08, so a small A-only sample can confirm "no collapse" but not a precise number.

## Recommendation
1. **Now (cheap, no new training):** count what A and B would give. I can write the selection script (`make_fresh_sample.py`: re-export of HASH, exclusion by position/block/duplicate audit against all existing lists, fetch via the existing defect-aware fetcher) once you tell me the snapshot date of `hash_true_pne.csv` and can run a HASH export on Longleaf or locally. Decide go / no-go on the count: if A gives fewer than about 50 PNe, say so in the paper as a limitation and stop there.
2. **If the count is adequate:** score once with frozen models and thresholds; report next to CV and the locked test, flagged as the only fully unseen result.
3. **Future work in the paper:** C (instrument transfer) and E (blind spectroscopy of candidates) as the genuinely independent tests.

Nothing touches the locked test set in this plan.
