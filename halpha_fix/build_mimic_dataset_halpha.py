#!/usr/bin/env python3
"""
Build the MIMIC-only H-alpha image dataset (class 1) into its own folder.

This is build_pn_dataset_halpha.py with the mimic settings pre-filled:
    catalog  mimic_catalog_ha.csv      (made by make_mimic_catalog_halpha.py)
    output   mimic_dataset_ha/         (kept separate from the PN and the DSS folders)
    class    1 = mimic, files prefixed mimic_, red boxes in preview/
    source   halpha (red = H-alpha, green = r, blue = i), frames >= 134 arcsec, PNe/mimics >= 6 arcsec

Anything you add on the command line overrides these defaults:
    python build_mimic_dataset_halpha.py --limit 5
    python build_mimic_dataset_halpha.py --shard 0 --num-shards 8
"""
import sys

import build_pn_dataset_halpha

DEFAULTS = [
    "--catalog", "mimic_catalog_ha.csv",
    "--out", "mimic_dataset_ha",
    "--class-id", "1", "--class-name", "mimic", "--prefix", "mimic_",
    "--per-pn", "2",
    "--source", "halpha",
    "--min-fov-arcsec", "134",
    "--min-diam-arcsec", "6",
]

if __name__ == "__main__":
    # argparse keeps the LAST value given, so user arguments placed after win
    sys.argv = [sys.argv[0]] + DEFAULTS + sys.argv[1:]
    build_pn_dataset_halpha.main()
