"""Self-checks for the torch-free parts: geometry, metrics, FP/deg^2, splits.  Run: python tests_pndet.py"""
import csv, math, os, random, shutil, tempfile
from pathlib import Path
import numpy as np
from PIL import Image

import pndet_common as C
import pndet_metrics as M
import make_splits as S


def test_box_geometry():
    n = 64
    for k in range(4):
        img = np.zeros((n, n), np.uint8)
        img[10:20, 30:50] = 1                       # rows 10-20, cols 30-50 -> box x 30..50, y 10..20
        box = np.array([[30, 10, 50, 20]], np.float32)
        r = np.rot90(img, k)
        ys, xs = np.where(r > 0)
        got = np.array([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]])
        assert np.allclose(C.rot90_boxes(box, k, n), got), (k, C.rot90_boxes(box, k, n), got)
    img = np.zeros((n, n), np.uint8); img[10:20, 30:50] = 1
    for fn, op in ((C.hflip_boxes, np.fliplr), (C.vflip_boxes, np.flipud)):
        ys, xs = np.where(op(img) > 0)
        assert np.allclose(fn(np.array([[30, 10, 50, 20]]), n), [[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]])
    print("ok  box rotation/flip match numpy")


def test_frame_center_roundtrip():
    # Re-project the object from the recovered centre; it must land on the box centre.
    def sky_to_pixel(ra, dec, ra0, dec0, scale_arcsec, size):
        ra, dec, ra0, dec0 = map(math.radians, (ra, dec, ra0, dec0))
        dra = ra - ra0
        cc = math.sin(dec0) * math.sin(dec) + math.cos(dec0) * math.cos(dec) * math.cos(dra)
        xi = math.cos(dec) * math.sin(dra) / cc
        eta = (math.cos(dec0) * math.sin(dec) - math.sin(dec0) * math.cos(dec) * math.cos(dra)) / cc
        sc = math.radians(scale_arcsec / 3600.0)
        return size / 2 - xi / sc, size / 2 - eta / sc
    rng = random.Random(3)
    for _ in range(200):
        ra, dec = rng.uniform(0, 360), rng.uniform(-80, 80)
        fov, size = rng.choice([256.0, 600.0, 2000.0]), 512
        cx, cy = rng.uniform(60, 450), rng.uniform(60, 450)
        box = [cx - 20, cy - 20, cx + 20, cy + 20]
        cra, cdec = C.frame_center("pn", ra, dec, fov, size, box)
        px, py = sky_to_pixel(ra, dec, cra, cdec, fov / size, size)
        assert abs(px - cx) < 0.5 and abs(py - cy) < 0.5, (px, cx, py, cy)
    print("ok  frame centre recovered to <0.5 px")


def test_area_union():
    a = dict(cra=10.0, cdec=0.0, fov=3600.0)         # 1 deg square
    b = dict(cra=10.5, cdec=0.0, fov=3600.0)         # shifted by half a degree -> overlap 0.5 deg^2
    assert abs(C.frame_overlap_deg2(a, b) - 0.5) < 1e-6
    recs = [dict(group="g", area_deg2=1.0, **a), dict(group="g", area_deg2=1.0, **b),
            dict(group="h", area_deg2=1.0, cra=100.0, cdec=0.0, fov=3600.0)]
    areas = C.group_areas(recs)
    assert abs(areas["g"] - 1.5) < 1e-6 and abs(areas["h"] - 1.0) < 1e-6
    print("ok  overlapping crops are not double counted")


def mk_rec(i, kind="pn", fov=360.0, group=None, b=0.0):
    return dict(file=f"f{i}", kind=kind, subtype=kind, source="dss", fov=fov, area_deg2=(fov / 3600) ** 2,
                group=group or f"{kind}:{i}", cra=float(i * 10), cdec=0.0, b=b, l=0.0, diam=30.0)


def test_metrics_by_hand():
    # image 0: one PN. detections: a TP (0.9) and a background FP (0.8)
    # image 1: one mimic. detections: PN call on it (0.7)  -> FP "on_other"; mimic call (0.3)
    # image 2: empty sky. detections: PN (0.6) -> FP background
    box = lambda x: np.array([[x, 100, x + 50, 150]], float)
    r0 = dict(gt_boxes=box(100), gt_labels=np.array([1]),
              boxes=np.vstack([box(100), box(300)]), scores=np.array([0.9, 0.8]), labels=np.array([1, 1]))
    r1 = dict(gt_boxes=box(100), gt_labels=np.array([2]),
              boxes=np.vstack([box(100), box(102)]), scores=np.array([0.7, 0.3]), labels=np.array([1, 2]))
    r2 = dict(gt_boxes=np.zeros((0, 4)), gt_labels=np.zeros(0, int),
              boxes=box(200), scores=np.array([0.6]), labels=np.array([1]))
    recs = [mk_rec(0, "pn"), mk_rec(1, "mimic"), mk_rec(2, "background")]
    flags = M.flag_detections([r0, r1, r2], 0.1)
    mask = np.ones(3, bool)
    c = M.counts_at(flags, mask, 1, 0.5)
    assert (c["tp"], c["fn"], c["fp"]) == (1, 0, 3), c
    assert c["fp_on_other_class"] == 1 and c["fp_background"] == 2, c
    area = 3 * (360 / 3600) ** 2
    row = M.sweep(flags, recs, mask, [0.5])[0]
    assert abs(row["fp_per_deg2"] - 3 / area) < 1e-9, row
    assert abs(row["precision"] - 0.25) < 1e-9 and row["recall"] == 1.0
    c = M.counts_at(flags, mask, 1, 0.75)                     # only 0.9 and 0.8 remain
    assert (c["tp"], c["fp"]) == (1, 1), c
    # agnostic NMS: the PN (0.7) and mimic (0.3) calls on the same object collapse to the PN call
    r1n = M.class_agnostic_nms(r1, 0.5)
    assert len(r1n["scores"]) == 1 and r1n["labels"][0] == 1
    # duplicates are flagged, not hidden
    rd = dict(gt_boxes=box(100), gt_labels=np.array([1]), boxes=np.vstack([box(100), box(101)]),
              scores=np.array([0.9, 0.8]), labels=np.array([1, 1]))
    fd = M.flag_detections([rd], 0.1)
    cd = M.counts_at(fd, np.ones(1, bool), 1, 0.5)
    assert (cd["tp"], cd["fp"], cd["fp_duplicate"]) == (1, 1, 1), cd
    print("ok  TP/FP/FN, FP causes and FP per deg^2 match hand calculation")


def test_ap_and_perfect_detector():
    rng = np.random.default_rng(0)
    results, recs = [], []
    for i in range(40):
        kind = ["pn", "mimic", "background"][i % 3]
        if kind == "background":
            gb, gl = np.zeros((0, 4)), np.zeros(0, int)
        else:
            x = rng.uniform(50, 350)
            gb, gl = np.array([[x, x, x + 60, x + 60]]), np.array([1 if kind == "pn" else 2])
        results.append(dict(gt_boxes=gb, gt_labels=gl, boxes=gb.copy(), scores=np.full(len(gl), 0.95), labels=gl.copy()))
        recs.append(mk_rec(i, kind))
    ap, *_ = M.class_ap(results, 1, 0.5)
    assert abs(ap - 1.0) < 1e-9
    cfg = C.load_config("config.yaml", ["eval.bootstrap=50"])
    out, flags, _ = M.evaluate_all(results, recs, cfg)
    t = out["at_threshold"]["all"]
    assert t["recall"] == 1.0 and t["fp"] == 0 and out["ap"]["iou_0.5"]["mAP"] > 0.999
    assert out["confusion"][0][0] > 0 and out["confusion"][0][1] == 0 and out["confusion"][1][1] > 0
    print("ok  perfect detector: recall 1, FP 0, AP 1, diagonal confusion")
    # a detector that calls every mimic a PN must show up as mimic->PN confusion and FPs
    bad = []
    for r in results:
        r = dict(r)
        r["labels"] = np.ones_like(r["labels"])
        bad.append(r)
    out2, *_ = M.evaluate_all(bad, recs, cfg, threshold=0.5)
    assert out2["confusion"][1][0] > 0 and out2["at_threshold"]["all"]["fp_on_other_class"] > 0
    print("ok  mimic called PN is counted as a false PN candidate")


def make_fake_dataset(root, n_pn=120, n_mimic=100, n_bg=60, seed=0):
    rng = random.Random(seed)
    hdr = ["file", "name", "ra", "dec", "diam_arcsec", "x0", "y0", "x1", "y1", "img_size", "source",
           "fov_arcsec", "class", "subtype"]
    def folder(name, rows):
        d = Path(root) / name
        (d / "images").mkdir(parents=True)
        with open(d / "annotations.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(hdr)
            for r in rows:
                Image.new("L", (16, 16)).save(d / "images" / r[0])
                w.writerow(r)
    def obj(prefix, name, cls, sub, k):
        ra, dec = rng.uniform(0, 360), rng.uniform(-60, 60)
        out = []
        for c in range(k):
            x = rng.uniform(60, 400)
            out.append([f"{prefix}{name}_{c}.jpg", name, ra, dec, 30, x, x, x + 50, x + 50, 512, "dss", 256, cls, sub])
        return out
    pn = [r for i in range(n_pn) for r in obj("", f"pn{i}", "0", "pn", 2)]
    mi = [r for i in range(n_mimic) for r in obj("mimic_", f"m{i}", "1", rng.choice(["galaxy", "hii_region", "hash_rejected"]), 2)]
    bg = [[f"neg_{i}.jpg", f"neg_{i}", rng.uniform(0, 360), rng.uniform(-60, 60), "", "", "", "", "", 512, "dss", 256, "",
           rng.choice(["empty", "starfield"])] for i in range(n_bg)]
    folder("pn_dataset", pn); folder("mimic_dataset", mi); folder("negative_dataset", bg)


def test_splits_no_leakage():
    tmp = tempfile.mkdtemp()
    cwd = os.getcwd()
    try:
        make_fake_dataset(tmp)
        os.chdir(tmp)
        cfg = C.load_config(os.path.join(cwd, "config.yaml"))
        recs = C.load_records(cfg, verbose=False)
        assert len(recs) == 240 + 200 + 60
        sp = S.make_splits(recs, cfg)                   # raises on any leakage
        by = {r["file"]: r for r in recs}
        # both crops of an object stay together
        for part in (sp["test"],) + tuple(f["val"] for f in sp["folds"]):
            groups = {by[x]["group"] for x in part}
            assert all(sum(by[x]["group"] == g for x in part) == (2 if not g.startswith("background") else 1) for g in groups)
        assert len(sp["test"]) + len(sp["dev"]) == len(recs)
        # force a leak and make sure the checker catches it
        bad = {k: (list(v) if isinstance(v, list) else v) for k, v in sp.items()}
        bad["folds"] = [dict(f) for f in sp["folds"]]
        leaked = sp["dev"][0]
        bad["test"] = sp["test"] + [leaked]
        try:
            S.check_no_leakage(recs, bad, cfg["splits"]["block_deg"])
        except AssertionError:
            print("ok  splits: crops/objects/sky blocks never shared; deliberate leak is caught")
        else:
            raise SystemExit("leak checker failed to catch a leak")
    finally:
        os.chdir(cwd); shutil.rmtree(tmp)


if __name__ == "__main__":
    test_box_geometry(); test_frame_center_roundtrip(); test_area_union()
    test_metrics_by_hand(); test_ap_and_perfect_detector(); test_splits_no_leakage()
    print("\nALL CHECKS PASSED")
