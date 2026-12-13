#!/usr/bin/env python3
"""
End-to-end self-test of the search pipeline on a SIMULATED sky (no network, random-weight models, CPU, ~5-10 min).

    python pn_search/test_search_pipeline.py --workdir /tmp/pn_search_selftest

What it checks:
  * plan_tiles covers a tiny field; fetch_tiles runs the REAL defect-aware fetch code (build_pn_dataset_halpha
    .fetch_halpha_recovering + halpha_defects) against a simulated hips2fits that renders a consistent star field, one
    bright H-alpha nebula, and a no-data strip in some tiles (those must be shifted or dropped, never saved defective);
  * every saved tile passes halpha_defects again; merge writes the manifest and coverage;
  * tile geometry: the nebula's sky position lands on the same pixel the builders' sky_to_pixel gives;
  * thresholds.py on synthetic test predictions (correct threshold, consensus numbers);
  * scan_models.py for the detector and two CNNs (random weights), merge_rescore.py, the background calibration,
    crossmatch.py with a local catalogue (the nebula is listed as a known PN and must be matched or reported missed),
    contact_sheets.py.
Random-weight models make the scores meaningless; the test checks that every step runs and the bookkeeping is right.
Needs torch + torchvision and the project modules on PYTHONPATH (halpha_fix, halpha_benchmark, frcnn_v2).
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import search_common as S  # noqa: E402

PN_LB = (77.012, 0.013)                     # simulated nebula (l, b)


def sim_band(band_idx, ra_c, dec_c, fov, size, stars, neb, strip):
    """Render one band of a north-up TAN frame: stars (all bands), nebula (H-alpha and r), optional no-data strip."""
    scale = fov / size
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    img = np.full((size, size), 40.0, np.float32)
    rng = np.random.default_rng(abs(hash((round(ra_c, 6), round(dec_c, 6), band_idx))) % 2 ** 32)
    img += rng.normal(0, 3, img.shape)
    for ra, dec, flux in stars:
        x, y = S.sky_to_pixel(ra, dec, ra_c, dec_c, scale, size)
        if -10 < x < size + 10 and -10 < y < size + 10:
            s = max(1.2, 1.0 / scale)
            img += flux * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * s * s))
    if band_idx in (0, 1):
        ra, dec, diam = neb
        x, y = S.sky_to_pixel(ra, dec, ra_c, dec_c, scale, size)
        r = diam / 2 / scale
        d = np.hypot(xx - x, yy - y)
        img += (120 if band_idx == 0 else 40) * np.exp(-((d - 0.7 * r) ** 2) / (2 * (0.25 * r + 1) ** 2))
    img = np.clip(img, 0, 255).astype(np.uint8)
    if strip:
        img[:, -60:] = 0
    return img


def install_fake_hips(BP, stars, neb, bad_centres):
    import build_pn_dataset_halpha as BPm

    def fake(hips, ra_c, dec_c, fov, size, timeout, fmt="jpg"):
        if "VPHAS" in hips:
            raise BPm.NoImage("not covered")
        band = 0 if "halpha" in hips.lower() else 1 if hips.endswith("/r") else 2
        strip = any(float(S.sep_arcsec(ra_c, dec_c, r, d)) < 1.0 for r, d in bad_centres)
        return sim_band(band, ra_c, dec_c, fov, size, stars, neb, strip), None
    BP._hips_band = fake


def run(cmd, env):
    print("$", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    print(r.stdout[-3000:])
    if r.returncode:
        print(r.stderr[-5000:])
        raise SystemExit(f"FAILED: {' '.join(cmd)}")
    return r.stdout


def make_models(work, cfg):
    import torch
    import bench_common as B
    import bench_torch as T
    import pndet_common as PC
    import pndet_torch as PT
    bcfg = B.load_config(os.environ["BENCH_CONFIG"], [])
    for name in S.all_models(cfg):
        if name == "detector":
            continue
        variant, arch = name.split("__")
        c = json.loads(json.dumps(bcfg))
        c["model"]["arch"] = arch
        c["data"]["channel"] = "halpha" if variant == "main" else "rgb"
        m = T.build_model(arch, 2, pretrained="none")
        p = work / cfg["models"]["bench_runs"] / name / "test" / "fold0" / "best.pt"
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(model=m.state_dict(), cfg=c, classes=None, epoch=1, inner_auc=0.5), p)
    dcfg = PC.load_config(os.environ["DET_CONFIG"], [])
    dcfg["model"]["pretrained"] = "none"
    dcfg["model"]["score_floor"] = 0.0
    torch.manual_seed(0)
    det = PT.build_model(dcfg)
    p = work / cfg["models"]["detector_ckpt"]
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model=det.state_dict()), p)


def fake_test_preds(work, cfg):
    rng = np.random.default_rng(1)
    n_pn, n_mi = 300, 400
    files = [f"pn{i}.jpg" for i in range(n_pn)] + [f"mi{i}.jpg" for i in range(n_mi)]
    y = np.r_[np.ones(n_pn), np.zeros(n_mi)]
    latent = rng.normal(0, 1, len(y))                         # shared component -> correlated families
    for name in S.all_models(cfg):
        own = rng.normal(0, 0.6, len(y))
        p = 1 / (1 + np.exp(-(2.5 * (y - 0.5) * 2 + latent + own)))
        d = "detector__frcnn" if name == "detector" else name
        path = work / cfg["models"]["bench_runs"] / d / "test" / "fold0" / "predictions.csv"
        S.write_csv(path, [dict(file=f, y=int(t), p_pn=float(v)) for f, t, v in zip(files, y, p)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", default="/tmp/pn_search_selftest")
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()
    work = Path(args.workdir)
    if work.exists() and not args.keep:
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    os.chdir(work)
    env = dict(os.environ)
    py = sys.executable

    # --- config for a tiny field, small models so CPU is enough
    cfg = S.load_config(HERE / "config_search.yaml")
    cfg["run_name"] = "selftest"
    cfg["field"] = dict(l_min=77.0, l_max=77.03, b_min=0.0, b_max=0.03)
    cfg["tiles"]["scales"] = [dict(name="fine", fov_arcsec=134, overlap=0.25),
                              dict(name="medium", fov_arcsec=536, overlap=0.25)]
    cfg["tiles"]["delay"] = 0.0
    cfg["models"]["families"] = dict(detector=["detector"], cnn_halpha=["main__resnet18"], cnn_rgb=["rgb__resnet18"])
    cfg["scan"]["cnn_windows_px"] = [64, 144]
    cfg["scan"]["cnn_floor"] = 0.0                            # random weights: keep proposals so later steps run
    cfg["scan"]["detector_floor"] = 0.0
    cfg["thresholds"]["mimic_fpr"] = 0.05
    cfg["crossmatch"]["vizier"] = []
    cfg["crossmatch"]["simbad"] = False
    cfg["crossmatch"]["local_catalogs"] = [dict(name="hash_true", path="hash_sim.csv", kind="hash")]
    cfg["review"]["max_candidates"] = 20
    cfg["models"]["detector_config"] = os.environ["DET_CONFIG"]
    import yaml
    (work / "config.yaml").write_text(yaml.safe_dump(cfg))
    C = ["--config", "config.yaml"]

    ra_n, dec_n = S.lb_to_radec(*PN_LB)
    neb = (ra_n, dec_n, 20.0)
    S.write_csv(work / "hash_sim.csv", [dict(Name="SimNeb 1", PNstat="T", DRAJ2000=ra_n, DDECJ2000=dec_n, MajDiam=20)])
    rng = np.random.default_rng(3)
    ra0, dec0 = S.field_centre(cfg)
    stars = [(ra0 + rng.uniform(-0.08, 0.08) / math.cos(math.radians(dec0)), dec0 + rng.uniform(-0.08, 0.08),
              rng.uniform(60, 200)) for _ in range(400)]

    # --- step 1
    run([py, str(HERE / "plan_tiles.py")] + C, env)
    plan = S.read_csv(work / "search_runs/selftest/tiles_plan.csv")
    assert len(plan) >= 4, plan
    bad = [(float(plan[1]["ra_c"]), float(plan[1]["dec_c"]))]              # this tile gets a no-data strip
    import build_pn_dataset_halpha as BP
    import fetch_tiles as FT
    install_fake_hips(BP, stars, neb, bad)
    a = argparse.Namespace(shard=0, num_shards=1, limit=0, retry_failed=False)
    FT.do_fetch(cfg, a)
    FT.do_merge(cfg)
    man = S.read_csv(work / "search_runs/selftest/tiles_manifest.csv")
    st = {r["tile"]: r for r in man}
    assert all(r["status"] in ("ok", "failed") for r in man), "missing tiles"
    b = st[plan[1]["tile"]]
    print("defective tile:", b["status"], b.get("shift_arcsec"), b.get("defects_seen"), b.get("reason"))
    assert b["status"] == "failed" or float(b["shift_arcsec"]) > 0, "defective tile saved unshifted"
    import halpha_defects as hd
    for r in man:
        if r["status"] == "ok":
            arr = np.asarray(Image.open(work / "search_runs/selftest" / r["file"]).convert("RGB"))
            rep = hd.find_defects([arr[..., 0], arr[..., 1], arr[..., 2]])
            assert not hd.is_defective(rep), f"saved tile {r['tile']} is defective: {hd.describe(rep)}"
    print("step 1 ok: all saved tiles pass the defect check")

    # geometry: the nebula lands where sky_to_pixel says (brightest H-alpha minus i ring centre)
    t = next(r for r in man if r["status"] == "ok" and r["scale_name"] == "fine" and
             0 < S.sky_to_pixel(ra_n, dec_n, float(r["ra_c"]), float(r["dec_c"]), 134 / 512, 512)[0] < 512 and
             0 < S.sky_to_pixel(ra_n, dec_n, float(r["ra_c"]), float(r["dec_c"]), 134 / 512, 512)[1] < 512)
    arr = np.asarray(Image.open(work / "search_runs/selftest" / t["file"]).convert("RGB")).astype(float)
    diff = arr[..., 0] - arr[..., 2]
    yy, xx = np.mgrid[0:512, 0:512]
    w = np.clip(diff - 30, 0, None)
    cx, cy = (w * xx).sum() / w.sum(), (w * yy).sum() / w.sum()
    ex, ey = S.sky_to_pixel(ra_n, dec_n, float(t["ra_c"]), float(t["dec_c"]), 134 / 512, 512)
    print(f"nebula centroid {cx:.1f},{cy:.1f}  expected {ex:.1f},{ey:.1f}")
    assert math.hypot(cx - ex, cy - ey) < 6, "tile geometry off"

    # --- step 2
    make_models(work, cfg)
    fake_test_preds(work, cfg)
    run([py, str(HERE / "thresholds.py")] + C, env)
    th = json.load(open(work / "search_runs/selftest/thresholds.json"))
    for f, d in th["families"].items():
        assert d["mimic_fpr"] <= 0.05 + 1e-9, (f, d["mimic_fpr"])
    assert th["consensus"]["all_flag_mimic_rate"] >= th["consensus"]["all_flag_mimic_rate_if_independent"]
    # lower thresholds so random models produce flagged candidates downstream
    for f in th["families"]:
        th["families"][f]["threshold"] = 0.0
    for m in th["models"]:
        th["models"][m]["threshold"] = 0.0
    json.dump(th, open(work / "search_runs/selftest/thresholds.json", "w"))
    for m in S.all_models(cfg):
        run([py, str(HERE / "scan_models.py")] + C + ["--model", m, "--chunk", "4"], env)
    run([py, str(HERE / "scan_models.py")] + C + ["--model", "main__resnet18", "--check-dense", "3"], env)
    run([py, str(HERE / "merge_rescore.py")] + C, env)
    cands = S.read_csv(work / "search_runs/selftest/field/candidates_all.csv")
    assert cands, "no candidates"
    for c in cands:
        l, b = float(c["l"]), float(c["b"])
        assert S.in_field(cfg, l, b), "candidate outside field"
    print(f"step 2 ok: {len(cands)} candidates")

    # background calibration on two fake negative frames
    nd = work / "negative_dataset_ha"
    (nd / "images").mkdir(parents=True)
    rows = []
    for i, (l, b) in enumerate([(77.2, 0.5), (77.4, -0.5)]):
        ra, dec = S.lb_to_radec(l, b)
        img = Image.merge("RGB", [Image.fromarray(sim_band(k, ra, dec, 140, 512, stars, (0, 0, 1), False))
                                  for k in range(3)])
        img.save(nd / "images" / f"neg_starfield_{i}.jpg", quality=95)
        rows.append(dict(file=f"neg_starfield_{i}.jpg", name="", ra=ra, dec=dec, diam_arcsec="", x0="", y0="", x1="",
                         y1="", img_size=512, source="halpha", fov_arcsec=140, **{"class": ""}, subtype="starfield"))
    S.write_csv(nd / "annotations.csv", rows)
    run([py, str(HERE / "calibrate_background.py"), "manifest"] + C + ["--splits"], env)
    for m in S.all_models(cfg):
        run([py, str(HERE / "scan_models.py")] + C + ["--model", m, "--manifest", "negatives"], env)
    run([py, str(HERE / "merge_rescore.py")] + C + ["--manifest", "negatives"], env)
    run([py, str(HERE / "calibrate_background.py"), "report"] + C, env)

    # --- step 3
    run([py, str(HERE / "crossmatch.py")] + C + ["--datasets", "--bench-splits", ""], env)
    rec = S.read_csv(work / "search_runs/selftest/known_pn_recovery.csv")
    assert len(rec) == 1 and rec[0]["name"] == "SimNeb 1", rec
    new = S.read_csv(work / "search_runs/selftest/candidates_new.csv")
    known = S.read_csv(work / "search_runs/selftest/candidates_known.csv")
    for c in new:
        assert float(S.sep_arcsec(float(c["ra"]), float(c["dec"]), ra_n, dec_n)) > 10, "known PN left in new list"
    assert all(c["label"].startswith("CANDIDATE") for c in new)
    run([py, str(HERE / "contact_sheets.py")] + C, env)
    assert list((work / "search_runs/selftest/contact_sheets").glob("new_page*.png")) or not new
    print(f"\nALL CHECKS PASSED ({len(new)} new, {len(known)} known-matched candidates; recovery row: {rec[0]})")


if __name__ == "__main__":
    main()
