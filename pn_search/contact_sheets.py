#!/usr/bin/env python3
"""
STEP 3b (CPU): contact sheets for visual review, plus an empty review sheet to fill in.

    python pn_search/contact_sheets.py --config pn_search/config_search.yaml

For each candidate (from candidates_new.csv in rank order, up to review.max_candidates) three panels from its tile,
3x the object size (at least 64 px): the (H-alpha, r, i) composite with the box, the H-alpha band, and the i band.
A real PN is usually bright in H-alpha and absent in i; a star is bright in all bands; a galaxy is bright in i.
Under the panels: rank, name, tier, combined score, family scores, size.
Writes search_runs/<run>/contact_sheets/new_pageNNN.png, known_pn_pageNNN.png (the known PNe the search found, to
see what a hit looks like), and review_sheet.csv with an empty 'visual_class' column
(suggested values: PN-like / HII knot / star / galaxy / artefact / unsure) and 'notes'.
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import search_common as S  # noqa: E402


def crop(rgb, cx, cy, side, out):
    h, w = rgb.shape[:2]
    half = side / 2.0
    x0, y0 = int(round(cx - half)), int(round(cy - half))
    n = int(round(side))
    pad = max(0, -x0, -y0, x0 + n - w, y0 + n - h)
    a = np.pad(rgb, ((pad, pad), (pad, pad), (0, 0)), mode="constant") if pad else rgb
    sub = a[y0 + pad: y0 + pad + n, x0 + pad: x0 + pad + n]
    return Image.fromarray(sub).resize((out, out), Image.LANCZOS), out / max(n, 1)


def panels(c, P, families):
    rgb = np.asarray(Image.open(c["tile_path"]).convert("RGB"))
    box = float(c["box_px"])
    side = max(3.0 * box, 64.0)
    im, s = crop(rgb, float(c["x"]), float(c["y"]), side, P)
    comp = im.copy()
    d = ImageDraw.Draw(comp)
    h = box * s / 2.0
    d.rectangle([P / 2 - h, P / 2 - h, P / 2 + h, P / 2 + h], outline=(60, 255, 60), width=1)
    a = np.asarray(im)
    ha = Image.fromarray(a[..., 0]).convert("RGB")
    ib = Image.fromarray(a[..., 2]).convert("RGB")
    return [comp, ha, ib]


def text_lines(c, families):
    fs = " ".join(f"{f.replace('cnn_', '')}={float(c[f'famscore_{f}']):.2f}{'*' if int(c[f'flag_{f}']) else ''}"
                  for f in families)
    rank = c.get("new_rank") or c.get("rank")
    extra = f"  = {c.get('match_name', '')}" if c.get("match_name") else ""
    return [f"#{rank} {c['name']}{extra}",
            f"tier {c['tier']}  n_flag {c['n_flag']}  comb {float(c['combined']):.2f}  size {float(c['size_arcsec']):.0f}\"",
            f"{fs}   (* = above threshold)",
            f"RA {float(c['ra']):.5f} Dec {float(c['dec']):+.5f}  tile {c['tile_scale_name']}"]


def sheets(cands, out_prefix, cfg, title):
    if not cands:
        return 0
    rv = cfg["review"]
    P, per = int(rv["panel_px"]), int(rv["per_page"])
    fams = list(cfg["models"]["families"])
    cols = 2
    cell_w, cell_h = 3 * P + 2 * 4, P + 62
    font = ImageFont.load_default()
    pages = math.ceil(len(cands) / per)
    for pg in range(pages):
        chunk = cands[pg * per: (pg + 1) * per]
        rows = math.ceil(len(chunk) / cols)
        W, H = cols * cell_w + (cols + 1) * 16, rows * cell_h + 40
        sheet = Image.new("RGB", (W, H), (25, 25, 25))
        d = ImageDraw.Draw(sheet)
        d.text((16, 10), f"{title}  page {pg + 1}/{pages}   panels: composite (H-alpha, r, i) | H-alpha | i   "
                         f"CANDIDATES ONLY - not confirmed", fill=(255, 255, 255), font=font)
        for k, c in enumerate(chunk):
            r, q = divmod(k, cols)
            x0, y0 = 16 + q * (cell_w + 16), 34 + r * cell_h
            try:
                for j, im in enumerate(panels(c, P, fams)):
                    sheet.paste(im, (x0 + j * (P + 4), y0))
            except (OSError, ValueError) as e:
                d.text((x0, y0 + P // 2), f"image error: {e}", fill=(255, 80, 80), font=font)
            for i, ln in enumerate(text_lines(c, fams)):
                d.text((x0, y0 + P + 3 + 14 * i), ln, fill=(230, 230, 230), font=font)
        sheet.save(f"{out_prefix}{pg + 1:03d}.png")
    return pages


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="pn_search/config_search.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = S.load_config(args.config, args.set)
    rdir = S.run_dir(cfg)
    out = rdir / "contact_sheets"
    out.mkdir(exist_ok=True)
    new = S.read_csv(rdir / "candidates_new.csv")
    known = [c for c in S.read_csv(rdir / "candidates_known.csv") if c.get("match_kind") == "pn"]
    top = new[: int(cfg["review"]["max_candidates"])]
    n1 = sheets(top, str(out / "new_page"), cfg, f"{cfg['run_name']}: new candidates (ranked)")
    n2 = sheets(known, str(out / "known_pn_page"), cfg, f"{cfg['run_name']}: known PNe the search found")
    review = [dict(new_rank=c["new_rank"], name=c["name"], ra=c["ra"], dec=c["dec"], l=c["l"], b=c["b"],
                   tier=c["tier"], combined=c["combined"], size_arcsec=c["size_arcsec"],
                   page=(i // int(cfg["review"]["per_page"])) + 1, visual_class="", notes="")
              for i, c in enumerate(top)]
    S.write_csv(out / "review_sheet.csv", review,
                fields=["new_rank", "name", "ra", "dec", "l", "b", "tier", "combined", "size_arcsec", "page",
                        "visual_class", "notes"])
    print(f"{n1} pages of new candidates ({len(top)} of {len(new)}), {n2} pages of recovered known PNe -> {out}")


if __name__ == "__main__":
    main()
