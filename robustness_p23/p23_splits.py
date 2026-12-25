"""Pure-numpy split builders for problems 2 and 3 (no torch, no image files; unit-tested on synthetic data)."""
from collections import Counter

import numpy as np

from match_and_score import match_1to1, slog, smd


# ------------------------------------------------------------------------------------------ problem 2
def snr_matched_subset(files, y, snr, caliper=0.10):
    """Keep only a 1:1 S/N-matched subset of `files` (PNe paired with mimics of nearly the same signed-log S/N).
    Returns (kept files, stats). Objects with no S/N value or no partner inside the caliper are dropped."""
    files = list(files)
    y = np.asarray(y, int)
    s = slog(np.array([np.nan if v is None else v for v in snr], float))
    ok = np.isfinite(s)
    idx = np.where(ok)[0]
    ipn, imi = idx[y[idx] == 1], idx[y[idx] == 0]
    a, b = match_1to1(s[ipn][:, None], s[imi][:, None], caliper)
    pn, mi = ipn[a], imi[b]
    keep = sorted(np.concatenate([pn, mi]).tolist())
    stats = dict(n_in=len(files), pn_in=int((y == 1).sum()), mimic_in=int((y == 0).sum()),
                 no_snr=int((~ok).sum()), pn_kept=len(pn), mimic_kept=len(mi),
                 smd_before=smd(s[ipn], s[imi]), smd_after=smd(s[pn], s[mi]))
    return [files[i] for i in keep], stats


# ------------------------------------------------------------------------------------------ problem 3
def survey_pools(info, dev, exclude, cluster, lo, hi):
    """Same rule as make_bench_splits.py: development images only, 5-degree-overlap zone l in [lo, hi] removed,
    and a cluster is used only if all its images come from one survey.
    info: file -> dict(survey, l, y).  Returns {'iphas': [(file, y, cluster)], 'vphas': [...]}."""
    ex = set(exclude)
    by_cl = {}
    for f in dev:
        if f in ex or f not in info:
            continue
        r = info[f]
        if r["survey"] in ("iphas", "vphas") and not (lo <= r["l"] <= hi):
            by_cl.setdefault(cluster.get(f, f), []).append(f)
    pool = {"iphas": [], "vphas": []}
    for c, fs in by_cl.items():
        sv = {info[f]["survey"] for f in fs}
        if len(sv) == 1:
            s = sv.pop()
            pool[s].extend((f, int(info[f]["y"]), c) for f in fs)
    return pool


def equal_size_splits(pool, K=5, within_frac=0.3, seed=0, min_per_class=15):
    """For each of K random draws: hold out `within_frac` of each survey's clusters as a same-survey test part, and
    train on a random subset of the rest that has EXACTLY the same number of PNe and of mimics for both surveys.
    Each model is validated on (its own survey's held-out part) + (ALL of the other survey), so one training run gives
    both the within-survey and the cross-survey AUC at the same training size.
    Returns ({split name: [{train, val}, ...K]}, info rows)."""
    rng = np.random.default_rng(seed)
    names = {"iphas": "eq_train_iphas", "vphas": "eq_train_vphas"}
    out = {n: [] for n in names.values()}
    info = []
    for d in range(K):
        parts = {}
        for s in ("iphas", "vphas"):
            items = sorted(pool[s])
            cl = sorted({c for _, _, c in items}, key=str)
            size = Counter(c for _, _, c in items)
            target, tot, held = within_frac * len(items), 0, set()
            for i in rng.permutation(len(cl)):
                if tot >= target:
                    break
                held.add(cl[i])
                tot += size[cl[i]]
            parts[s] = ([it for it in items if it[2] not in held], [it for it in items if it[2] in held])
        n_pn = min(sum(1 for _, y, _ in parts[s][0] if y == 1) for s in parts)
        n_mi = min(sum(1 for _, y, _ in parts[s][0] if y == 0) for s in parts)
        if n_pn < min_per_class or n_mi < min_per_class:
            raise ValueError(f"draw {d}: only {n_pn} PNe / {n_mi} mimics available per survey for equal-size training "
                             f"(need {min_per_class})")
        for s, o in (("iphas", "vphas"), ("vphas", "iphas")):
            tr, te = parts[s]
            pn = sorted(f for f, y, _ in tr if y == 1)
            mi = sorted(f for f, y, _ in tr if y == 0)
            train = [str(x) for x in rng.choice(pn, n_pn, replace=False)] + \
                    [str(x) for x in rng.choice(mi, n_mi, replace=False)]
            val = [f for f, _, _ in te] + [f for f, _, _ in pool[o]]
            out[names[s]].append(dict(train=train, val=val))
            info.append(dict(draw=d, train_survey=s, n_train_pn=n_pn, n_train_mimic=n_mi,
                             within_test_pn=sum(1 for _, y, _ in te if y == 1),
                             within_test_mimic=sum(1 for _, y, _ in te if y == 0),
                             cross_test_pn=sum(1 for _, y, _ in pool[o] if y == 1),
                             cross_test_mimic=sum(1 for _, y, _ in pool[o] if y == 0)))
    return out, info
