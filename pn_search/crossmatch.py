#!/usr/bin/env python3
"""
STEP 3a (CPU, needs internet for SIMBAD / VizieR): remove known objects, check what the search recovered, and write
the ranked candidate list and the field report.

    python pn_search/crossmatch.py --config pn_search/config_search.yaml \
        --datasets pn_dataset_ha mimic_dataset_ha --bench-splits splits_bench_v2.json

Catalogues (config crossmatch.*): local CSVs (HASH true + rejected, the project's mimic catalogue, optionally a full
HASH export with L/P objects and Serandour+2026), VizieR tables (Li et al. 2024 = J/A+A/692/A103; Sun et al. 2024 if
VizieR has it, otherwise give it as a local CSV) and SIMBAD (PN / PN? and a list of nebula, emission-line and other
mimic object types; plain stars are NOT used, the plane is too crowded for that). Downloads are cached in
search_runs/<run>/catalogs/ and a failed download is reported in the report, never silently skipped.

A candidate matches a catalogue object if they are within max(match_min_arcsec, half the catalogue size + half the
candidate size).

Outputs in search_runs/<run>/:
  candidates_new.csv         candidates with NO known counterpart, ranked (tier, then combined score). CANDIDATES ONLY.
  candidates_known.csv       candidates that match a known object (with the match), for checking the method
  known_pn_recovery.csv      every known PN inside the clean-tile coverage: found or not, at which tier, and whether
                             the models trained on it (dev), were tested on it (test) or never saw it
  field_report.md            counts, thresholds, expected false positives, recovery, caveats
"""
import argparse
import io
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import search_common as S  # noqa: E402

RA_COLS = ["DRAJ2000", "RAdeg", "RA_deg", "ra_deg", "_RAJ2000", "RAJ2000", "ra", "RA"]
DEC_COLS = ["DDECJ2000", "DEdeg", "Dec_deg", "dec_deg", "_DEJ2000", "DEJ2000", "DECJ2000", "dec", "Dec", "DEC"]
DIAM_COLS = ["MajDiam", "Diam", "diam", "MajAxis", "Size", "size_arcsec", "diam_arcsec"]
NAME_COLS = ["Name", "name", "PNG", "main_id", "ID", "Seq"]


def _pick(cols, cands):
    for c in cands:
        if c in cols:
            return c
    return None


def rows_to_objects(rows, src, kind, status_col=None):
    if not rows:
        return []
    cols = list(rows[0].keys())
    cra, cdec = _pick(cols, RA_COLS), _pick(cols, DEC_COLS)
    if not cra or not cdec:
        raise ValueError(f"{src}: no RA/Dec columns among {cols[:15]}")
    cdi, cna = _pick(cols, DIAM_COLS), _pick(cols, NAME_COLS)
    cst = status_col or _pick(cols, ["PNstat"])
    out = []
    for r in rows:
        ra, dec = S.fnum(r.get(cra)), S.fnum(r.get(cdec))
        if not (np.isfinite(ra) and np.isfinite(dec)):
            continue
        k = kind
        if kind == "hash":
            st = (r.get(cst) or "").strip().upper() if cst else ""
            k = "pn" if st in ("T", "L", "P", "TRUE") else "other"
        d = S.fnum(r.get(cdi), 0.0) if cdi else 0.0
        out.append(dict(source=src, kind=k, name=(r.get(cna) or "").strip() if cna else "", ra=ra, dec=dec,
                        size_arcsec=d if np.isfinite(d) else 0.0, otype=(r.get(cst) or "") if cst else ""))
    return out


def fetch_cached(cache, fn):
    if cache.exists():
        return cache.read_text()
    txt = fn()
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(txt)
    return txt


def simbad(cfg, ra0, dec0, rad, cdir):
    import requests
    types = cfg["crossmatch"]["simbad_pn_types"] + cfg["crossmatch"]["simbad_other_types"]
    q = ("SELECT main_id, ra, dec, otype, galdim_majaxis FROM basic WHERE "
         f"CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra0:.6f}, {dec0:.6f}, {rad:.4f})) = 1 AND otype IN ("
         + ", ".join("'" + t.replace("'", "''") + "'" for t in types) + ")")

    def get():
        r = requests.post("https://simbad.cds.unistra.fr/simbad/sim-tap/sync",
                          data=dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", QUERY=q, MAXREC=500000), timeout=600)
        r.raise_for_status()
        return r.text
    txt = fetch_cached(cdir / "simbad.csv", get)
    import csv
    rows = list(csv.DictReader(io.StringIO(txt)))
    pn_types = set(cfg["crossmatch"]["simbad_pn_types"])
    out = []
    for r in rows:
        ra, dec = S.fnum(r.get("ra")), S.fnum(r.get("dec"))
        if not np.isfinite(ra):
            continue
        maj = S.fnum(r.get("galdim_majaxis"), 0.0)
        out.append(dict(source="simbad", kind="pn" if r["otype"].strip() in pn_types else "other",
                        name=r["main_id"].strip(), ra=ra, dec=dec, size_arcsec=60.0 * maj if np.isfinite(maj) else 0.0,
                        otype=r["otype"].strip()))
    return out


def parse_asu_tsv(txt):
    """VizieR asu-tsv: one or more tables, each = header line, units line, dashes line, data lines."""
    lines = [ln for ln in txt.splitlines() if not ln.startswith("#")]
    tables, i = [], 0
    while i < len(lines):
        if lines[i].strip() and i + 2 < len(lines) and set(lines[i + 2].replace("\t", "").strip()) <= {"-"} \
                and lines[i + 2].strip():
            head = [h.strip() for h in lines[i].split("\t")]
            j = i + 3
            rows = []
            while j < len(lines) and lines[j].strip():
                vals = lines[j].split("\t")
                rows.append({h: (vals[k].strip() if k < len(vals) else "") for k, h in enumerate(head)})
                j += 1
            tables.append(rows)
            i = j
        else:
            i += 1
    return tables


def vizier(entry, ra0, dec0, rad, cdir):
    import requests

    def get():
        r = requests.get("https://vizier.cds.unistra.fr/viz-bin/asu-tsv",
                         params={"-source": entry["source"], "-c": f"{ra0:.6f} {dec0:+.6f}", "-c.rd": f"{rad:.4f}",
                                 "-out.max": "unlimited", "-out.add": "_RAJ,_DEJ", "-oc.form": "d", "-out.all": ""},
                         timeout=300)
        r.raise_for_status()
        if "No catalogue or table was specified" in r.text or "****" in r.text[:2000]:
            raise RuntimeError(f"VizieR does not know {entry['source']}")
        return r.text
    txt = fetch_cached(cdir / f"vizier_{entry['name']}.tsv", get)
    out = []
    for t in parse_asu_tsv(txt):
        out += rows_to_objects(t, entry["name"], entry.get("kind", "pn"))
    return out


def load_catalogs(cfg, cdir, notes):
    ra0, dec0 = S.field_centre(cfg)
    f = cfg["field"]
    rad = 0.5 * math.hypot(f["l_max"] - f["l_min"], f["b_max"] - f["b_min"]) + 0.2
    objs = []
    for e in cfg["crossmatch"].get("local_catalogs", []):
        p = Path(e["path"])
        if not p.exists():
            notes.append(f"local catalogue {e['name']}: {p} NOT FOUND, not used")
            continue
        o = rows_to_objects(S.read_csv(p), e["name"], e["kind"])
        objs += o
        notes.append(f"local catalogue {e['name']}: {len(o)} objects read")
    for e in cfg["crossmatch"].get("vizier", []):
        try:
            o = vizier(e, ra0, dec0, rad, cdir)
            objs += o
            notes.append(f"VizieR {e['name']} ({e['source']}): {len(o)} objects near the field")
        except Exception as ex:                                      # noqa: BLE001 - reported, not hidden
            notes.append(f"VizieR {e['name']} ({e['source']}): FAILED ({str(ex)[:120]}). Add it as a local CSV.")
    if cfg["crossmatch"].get("simbad", True):
        try:
            o = simbad(cfg, ra0, dec0, rad, cdir)
            objs += o
            notes.append(f"SIMBAD: {len(o)} objects of the listed types near the field "
                         f"({dict(Counter(x['otype'] for x in o).most_common(8))})")
        except Exception as ex:                                      # noqa: BLE001
            notes.append(f"SIMBAD: FAILED ({str(ex)[:120]}). Candidates are NOT cleaned against SIMBAD.")
    keep = []
    for o in objs:
        l, b = S.radec_to_lb(o["ra"], o["dec"])
        if S.in_field(cfg, l, b, pad=0.05):
            o["l"], o["b"] = l, b
            keep.append(o)
    return keep


def match(cands, objs, rmin):
    """For each candidate the matched catalogue objects (list of (obj, sep))."""
    if not objs:
        return [[] for _ in cands]
    ora = np.array([o["ra"] for o in objs])
    odec = np.array([o["dec"] for o in objs])
    osz = np.array([o["size_arcsec"] for o in objs])
    res = []
    for c in cands:
        d = S.sep_arcsec(c["ra"], c["dec"], ora, odec)
        r = np.maximum(rmin, 0.5 * osz + 0.5 * c["size_arcsec"])
        hit = np.nonzero(d <= r)[0]
        res.append(sorted([(objs[i], float(d[i])) for i in hit], key=lambda t: (t[0].get("kind") != "pn", t[1])))
    return res


def dataset_status(datasets, splits_path):
    """[(ra, dec, 'test'|'dev')] of the objects in the benchmark datasets, by split of their frames."""
    if not splits_path or not Path(splits_path).exists():
        return None
    sp = json.load(open(splits_path))
    test = set(sp.get("test", []))
    dev = set(sp.get("dev", []))
    out = []
    for d in datasets:
        for p in sorted(Path(d).glob("annotations*.csv")):
            for r in S.read_csv(p):
                st = "test" if r["file"] in test else "dev" if r["file"] in dev else None
                if st:
                    out.append((S.fnum(r["ra"]), S.fnum(r["dec"]), st))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="pn_search/config_search.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--datasets", nargs="*", default=["pn_dataset_ha", "mimic_dataset_ha"])
    ap.add_argument("--bench-splits", default="splits_bench_v2.json")
    args = ap.parse_args()
    cfg = S.load_config(args.config, args.set)
    rdir = S.run_dir(cfg)
    fams = list(cfg["models"]["families"])
    nf = len(fams)
    cands = S.read_csv(rdir / "field" / "candidates_all.csv")
    for c in cands:
        for k in ("ra", "dec", "l", "b", "size_arcsec", "combined"):
            c[k] = float(c[k])
        c["tier"], c["n_flag"] = int(c["tier"]), int(c["n_flag"])
    notes = []
    objs = load_catalogs(cfg, rdir / "catalogs", notes)
    rmin = cfg["crossmatch"]["match_min_arcsec"]
    m = match(cands, objs, rmin)
    new, known = [], []
    for c, hits in zip(cands, m):
        if hits:
            o, d = hits[0]
            c.update(match_kind=o["kind"], match_source=o["source"], match_name=o["name"], match_otype=o["otype"],
                     match_sep_arcsec=d, n_matches=len(hits),
                     all_matches="; ".join(f"{h['source']}:{h['name']}({h['otype']})" for h, _ in hits[:5]))
            known.append(c)
        else:
            new.append(c)
    for i, c in enumerate(new, 1):
        c["new_rank"] = i
        c["label"] = "CANDIDATE (unconfirmed; needs spectroscopy)"
    lead = ["new_rank", "name", "label"]
    S.write_csv(rdir / "candidates_new.csv", new, fields=lead + [k for k in new[0] if k not in lead] if new else lead)
    S.write_csv(rdir / "candidates_known.csv", known)

    # known PNe inside the clean coverage: recovered?
    tiles = S.load_manifest(rdir / "tiles_manifest.csv")
    idx = S.TileIndex(tiles)
    status = dataset_status(args.datasets, args.bench_splits)
    seen = {}
    for o in objs:                                     # one row per position (catalogues overlap)
        if o["kind"] != "pn":
            continue
        key = (round(o["ra"], 3), round(o["dec"], 3))
        if key not in seen:
            seen[key] = o
    pn_objs = list(seen.values())
    rec_rows = []
    cand_m = match(pn_objs, cands, rmin) if cands else [[] for _ in pn_objs]
    for o, hits in zip(pn_objs, cand_m):
        if not idx.containing(o["ra"], o["dec"]):
            continue
        best = max(hits, key=lambda h: (h[0]["tier"], h[0]["combined"]))[0] if hits else None
        st = "unknown (no split file)"
        if status is not None:
            st = "never seen"
            for ra, dec, s in status:
                if abs(ra - o["ra"]) < 0.003 and float(S.sep_arcsec(ra, dec, o["ra"], o["dec"])) < 5.0:
                    st = "trained on (dev)" if s == "dev" else "test set"
                    break
        rec_rows.append(dict(source=o["source"], name=o["name"], ra=o["ra"], dec=o["dec"], l=o["l"], b=o["b"],
                             size_arcsec=o["size_arcsec"], models_saw_it=st, found=int(best is not None),
                             tier=best["tier"] if best else 0, n_flag=best["n_flag"] if best else 0,
                             combined=best["combined"] if best else float("nan"), cand=best["name"] if best else ""))
    S.write_csv(rdir / "known_pn_recovery.csv", rec_rows)

    # field-internal leakage check: known NON-PN objects that were flagged
    other = [o for o in objs if o["kind"] == "other" and idx.containing(o["ra"], o["dec"])]
    kn_other = [c for c in known if c["match_kind"] == "other"]

    # report
    thr = S.load_thresholds(cfg)
    cal = json.load(open(rdir / "calibration.json")) if (rdir / "calibration.json").exists() else None
    cov = (rdir / "coverage.txt").read_text() if (rdir / "coverage.txt").exists() else "(coverage.txt missing)"
    L = [f"# PN candidate search: {cfg['run_name']}", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')}. **Every object below is a candidate.** Only spectroscopy "
         f"(e.g. [N II]/H-alpha, [O III]) can confirm a planetary nebula.", "",
         "## Field and coverage", "```", cov.strip(), "```", "",
         f"## Thresholds ({'locked test set' if thr['source'] == 'test' else 'pooled CV'}, "
         f"{100 * thr['mimic_fpr_target']:.0f}% of test mimics let through per family)", "",
         "| family | threshold | PN recall on test | test mimics through |", "|---|---|---|---|"]
    for f, d in thr["families"].items():
        L.append(f"| {f} | {d['threshold']:.3f} | {100 * d['pn_recall']:.1f}% "
                 f"[{100 * d['pn_recall_ci'][0]:.1f}, {100 * d['pn_recall_ci'][1]:.1f}] | {100 * d['mimic_fpr']:.2f}% |")
    cs = thr["consensus"]
    L += ["", f"Consensus on the test set: all {nf} families flag {100 * cs['all_flag_pn_recall']:.1f}% of PNe and "
          f"{100 * cs['all_flag_mimic_rate']:.2f}% of mimics. If the families were independent, the mimic rate would "
          f"be {100 * cs['all_flag_mimic_rate_if_independent']:.4f}%. The families learned from the same images and "
          f"labels, so their errors are correlated: agreement raises confidence, but by the measured amount, not the "
          f"independent one. It is not a substitute for independent evidence (spectra, other wavelengths).", "",
          "## Candidates", "",
          f"- merged candidates in the field with at least one family above threshold: {len(cands)}",
          f"- matched to a known object (removed): {len(known)} "
          f"(known PN: {sum(c['match_kind'] == 'pn' for c in known)}, known non-PN: {len(kn_other)})",
          f"- **new candidates: {len(new)}**"]
    for t in range(nf, 0, -1):
        L.append(f"    - tier {t} (found independently and flagged by {t} of {nf} families): "
                 f"{sum(c['tier'] == t for c in new)}")
    L.append(f"    - tier 0 (proposed by one family, flagged only after rescoring by another): "
             f"{sum(c['tier'] == 0 for c in new)}")
    L += ["", "## Expected false positives in this field"]
    if cal:
        L += ["", "From the background calibration (negative frames, never used in training):", "",
              "| level | expected false candidates | 95% interval |", "|---|---|---|"]
        for k, v in cal["expected_per_field"].items():
            L.append(f"| {k} | {v['mean']:.1f} | {v['ci'][0]:.1f} to {v['ci'][1]:.1f} |")
        L += ["", "Random plane sky is quieter than Cygnus X, so read these as LOWER limits for this field."]
    else:
        L.append("\n(calibration.json missing: run the background calibration to get these numbers)")
    nflag_other = Counter(c["tier"] for c in kn_other)
    L += ["", f"Field-internal check: {len(other)} known non-PN objects of the listed types lie in the clean coverage; "
          f"{len(kn_other)} candidates matched one (by tier: {dict(sorted(nflag_other.items()))}). Unknown mimics will "
          f"pass at a similar rate, so they are the main contaminant of the new list.", "",
          "## Known PNe recovered (sanity check of the method)", ""]
    if rec_rows:
        by = Counter(r["models_saw_it"] for r in rec_rows)
        for st, n in by.items():
            rr = [r for r in rec_rows if r["models_saw_it"] == st]
            L.append(f"- {st}: {n} known PNe in coverage; found {sum(r['found'] for r in rr)}; "
                     + ", ".join(f"tier>={t}: {sum(r['tier'] >= t for r in rr)}" for t in range(1, nf + 1)))
        L.append("\nOnly the 'never seen' and 'test set' rows say anything about recall on new objects; PNe the "
                 "models trained on are expected to be found.")
    else:
        L.append("No known PN lies inside the clean coverage.")
    L += ["", "## Catalogues", ""] + [f"- {n}" for n in notes]
    L += ["", "## Files", "", "- candidates_new.csv: ranked new candidates (tier, then combined score)",
          "- candidates_known.csv: candidates matching a known object", "- known_pn_recovery.csv",
          "- contact_sheets/: images for visual review, review_sheet.csv to fill in"]
    (rdir / "field_report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
