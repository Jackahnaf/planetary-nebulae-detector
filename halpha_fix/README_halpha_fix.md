# H-alpha defect fix: recover frames instead of dropping them

## What was going wrong

The H-alpha images come from the CDS HiPS mosaics of IPHAS DR2 and VPHAS+ DR4 (via hips2fits). Those mosaics are
stitched from separate survey fields and CCD chips that were **not background-matched**, and they have holes.
hips2fits then applies one contrast cut (0.5 to 99.5 percentile) per band over the whole cutout, so:

| Defect | Cause | Your example |
|---|---|---|
| **nodata** | Frame runs past the survey edge, a missing field or a chip gap. Comes back as a flat black or fill block. | Black strip on the right of example 2 |
| **fill** | Same as nodata but in a fill colour, for example (H-alpha, r, i) = (255, 0, 254), which shows as magenta | (in the old QC docstring) |
| **clipped_patch** | One field or chip whose level is far off the rest, so the cut clips it flat at 0 or 255 in one or two bands | Blue/cyan block in example 1 (i, then r + i) |
| **seam** | Straight background step between two fields with different zero points | Green field + bright green strip in example 2 |

Two problems with the old pipeline:

1. **The builder dropped the frame and gave up.** It re-used the same random placement on every rerun, so a
   frame set aside by the QC came back defective again and the object lost that image for good.
2. **The old QC rule both over- and under-counts.** It flags a frame when more than 2% of its 8x8 tiles are flat
   in all three bands. JPEG compression also flattens tiles of quiet dark sky: on synthetic clean star fields
   saved as JPEG, the old rule flagged **22 of 60**. It also misses clipped patches and seams. Example 1 is only
   0.4% flat tiles, so the old rule **passed it**. Part of your 2226 are probably false alarms. The new QC report
   tells you how many (`legacy_reject` = 1 with `verdict` = ok).

## What the new code does

`halpha_defects.py` (new, numpy only) finds the four defect types and returns a pixel mask. It detects both of your
example images, and it found no false positives on 60 synthetic clean fields. Those fields included bright
saturated stars with bleed trails, big ring nebulae and diffuse H-alpha gradients.

**`build_pn_dataset_halpha.py`** (also used by `build_mimic_dataset_halpha.py`, which is unchanged) checks every
H-alpha frame. If a frame is defective, it is recovered in this order:

1. **Other survey, same pointing.** IPHAS and VPHAS+ overlap around l = 30 to 40 deg.
2. **Shift.** The frame is moved by the smallest amount that puts the known defect outside it. The zoom stays the
   same and the object stays fully inside. Then it is refetched, up to `--max-shifts` times.
3. **Redraw.** A new random placement and zoom is drawn from the *same* distribution as before
   (`--max-redraws`).
4. **Skip.** Only an object that itself sits in a survey hole or across a gap is skipped. The log says
   `defect covers the target`.

Redraw 0 is exactly the placement the old code used, so frames that were already clean come out the same.
`--max-frames-per-target` caps how many requests one image can cost.

**`make_negatives_halpha.py`**: a defective background frame is shifted off the defect. Any shifted centre is
checked again against the known-object exclusion list. If that fails, a new random position is drawn.

Every attempt is written to `<out>/fetch_log_shard<N>.csv` (outcome, survey, frames, shifts, redraws, defects
seen, reason). At the end the job prints a summary: clean / recovered_other_survey / recovered_shift /
recovered_redraw / failed by reason.

**`qc_halpha_images.py`** is still the final safety net and uses the same detector and thresholds. It now writes
`qc_report_<folder>.csv` with the verdict, main category, % per category, seams, whether the defect touches the
border or the labelled box, and what the old rule said. It also prints a rejection-rate summary.
`--apply` still moves the frames aside (nothing is deleted) and rewrites the CSVs with `.bak` backups. It now also
writes `rejected/to_refetch.txt` and never overwrites an earlier rejected copy.

The rest is unchanged: classes, file names, annotation columns, box geometry, the zoom range, the
`--per-pn` count, the shard layout and the resume behaviour. `uncovered_fraction()` is still there for old imports.

## How to repair your current dataset (keeps it at full size)

```bash
cp halpha_fix/*.py halpha_fix/*.sl  <your project folder>/   # halpha_defects.py must sit next to the scripts
sbatch run_halpha_selftest.sl          # 1 min: live check of the fetch (could not be run from here)
sbatch run_halpha_qc.sl                # dry run: see how many frames are really defective, and why
# then the full chain (QC --apply -> PN + mimic refetch -> negatives refetch -> final QC):
q=$(sbatch --parsable --export=ALL,APPLY=1 run_halpha_qc.sl)
i=$(sbatch --parsable --dependency=afterok:$q run_halpha_images.sl)
n=$(sbatch --parsable --dependency=afterok:$i run_halpha_negatives.sl)
sbatch --dependency=afterok:$n run_halpha_qc.sl
```

The builders skip every image that is still there and re-create the missing ones under the **same file names**,
so splits keyed on object names are not disturbed. For a fresh build, just run `run_halpha_images.sl` and then
`run_halpha_negatives.sl` as before.

## Options

| Flag | Default | Meaning |
|---|---|---|
| `--max-blank-frac` | 0.005 | A frame is defective above 0.5% nodata/fill/clipped pixels. The old value was 0.02, but that counted JPEG-flat sky. |
| `--max-seams` | 0 | Any background seam makes a frame defective (seams around the labelled object itself are ignored) |
| `--max-shifts` / `--max-redraws` | 3 / 3 | Recovery effort per image (negatives: `--max-shifts 2`, new positions via `--tries`) |
| `--max-frames-per-target` | 12 | Hard cap on frames per image (negatives: `--max-frames-per-image 20`) |
| `--fetch-format` | jpg | `fits` gives exact NaN masks and applies the same cut locally. Use it only if the self-test prints "FITS OK". Each FITS band is about 1 MB instead of about 50 kB. |
| `--moc-dir` | off | Coverage maps (`ha_fetch_selftest.py --download-mocs mocs`, needs `pip install mocpy`) to skip requests a survey cannot cover |

## What was and was not tested

Tested here, offline:

- Detector on both of your example images: both flagged.
- Detector on synthetic defects of each type: all flagged.
- Detector on 60 synthetic clean JPEG fields: 0 flagged.
- End-to-end runs of the PN builder, the negatives script and the QC loop against a simulated sky. The simulated
  sky had a footprint edge, a chip gap, an r-band field offset and a bad i-band chip.
  - All saved frames were clean.
  - Every box still sat on its nebula.
  - 9 frames the old code would have lost were recovered.
  - Only objects actually inside a hole were skipped.
  - QC after the repair reported 0 defective frames.
- FITS reader (no astropy needed), Python syntax and `bash -n` on the SLURM files.

**Not tested:** live requests to hips2fits, MocServer or mocpy, because this sandbox has no access to CDS. In
particular:

- how the real server renders no-data in JPEG output;
- FITS orientation and percentile cut on real data (`ha_fetch_selftest.py` checks both);
- the exact MocServer download URL;
- how many requests recovery costs on the real footprint. Watch `fetch_log*.csv` on the first shard.

Seam thresholds were tuned on synthetic data. If the first real QC report flags frames that look fine, send me a
few file names from `qc_report_*.csv`.

## Update: saturated blocks in JPEG frames (after the first real QC sheets)

The first real contact sheets showed the original detector missed blocks where ONE band is stuck at 255 (blue = i,
cyan = r + i, red = H-alpha) while the other bands still show stars, and frames that are mostly a fill colour.
`halpha_defects.py` now finds those as rectangular saturated blocks (per band, JPEG ringing tolerated), counted as
`clipped_patch` however small they are. Checked on tile crops from your sheets (downscaled, so approximate): 7 of 8
known-bad tiles caught, 0 of 32 clean tiles flagged. Re-run `run_halpha_qc.sl` with the new file; the counts will rise.
