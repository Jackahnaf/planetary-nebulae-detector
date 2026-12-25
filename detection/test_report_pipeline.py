"""End-to-end check of evaluate_all + write_reports on synthetic detections with real (fake) image files."""
import os, shutil, tempfile, json
import numpy as np
from PIL import Image
import pndet_common as C, pndet_metrics as M, pndet_report as R
import tests_pndet as T

tmp = tempfile.mkdtemp(); cwd = os.getcwd()
try:
    T.make_fake_dataset(tmp, n_pn=40, n_mimic=40, n_bg=40)
    os.chdir(tmp)
    cfg = C.load_config(os.path.join(cwd, "config.yaml"), ["eval.bootstrap=40"])
    recs = C.load_records(cfg, verbose=False)
    rng = np.random.default_rng(0)
    results = []
    for r in recs:
        gb, gl = r["boxes"].astype(float), r["labels"]
        boxes, scores, labels = [], [], []
        if len(gl):
            if rng.random() < 0.85:                     # detect it
                lab = gl[0]
                if lab == 2 and rng.random() < 0.3: lab = 1       # some mimics called PN
                boxes.append(gb[0]); scores.append(rng.uniform(0.5, 0.99)); labels.append(lab)
        if rng.random() < 0.2:                           # random false detection
            x = rng.uniform(20, 400); boxes.append([x, x, x + 40, x + 40]); scores.append(rng.uniform(0.05, 0.9)); labels.append(1)
        results.append(dict(gt_boxes=gb, gt_labels=gl, boxes=np.array(boxes, float).reshape(-1, 4),
                            scores=np.array(scores), labels=np.array(labels, int)))
    out, flags, res = M.evaluate_all(results, recs, cfg)
    d = os.path.join(tmp, "report")
    txt, shown = R.write_reports(d, out, res, recs, flags, cfg, "synthetic")
    print(txt); print(shown)
    files = sorted(os.listdir(d)); print(files)
    for f in ("summary.txt", "metrics.json", "pr_curve.png", "recall_vs_fp.png", "confusion_matrix.png", "false_pn_candidates.csv"):
        assert f in files, f
    assert os.path.isdir(os.path.join(d, "examples", "false_positives"))
    json.load(open(os.path.join(d, "metrics.json")))
    print("report pipeline OK")
finally:
    os.chdir(cwd); shutil.rmtree(tmp)
