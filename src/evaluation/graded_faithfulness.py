"""Graded faithfulness: how wrong is a wrong claim? Usage: python -m src.evaluation.graded_faithfulness b1 b2 main

Reads results/claims_<system>.csv (written by faithfulness.py), so it needs no parsing or API calls.
The strict score in faithfulness.py is all-or-nothing. This adds three scores per claim:

  sign_acc       the stated direction matches the sign of the anchor z (no |z| > 1 cut-off)
  weighted_sign  sign_acc weighted by |z|: a flip on a big change costs more than a flip near zero
                 (sum of |z| over right-sign claims / sum of |z| over all claims)
  graded         compares signed size bands. True band t = sign(z) * b, with b = 0 below 1 SD,
                 1 from 1 to 2 SD, 2 from 2 to 4 SD, 3 from 4 SD up (same cut points as size_band).
                 Claimed band c = direction * size word (1 somewhat, 2 clearly, 3 much).
                 Score = 1 - |c - t| / 6, so 1 is exact, 0 is "much higher" when it is much lower.
                 Example: "slightly higher" when z = -1.5 gives |1 - (-1)| = 2, score 0.67.
                 A claim with no size word is scored as size 1, the weakest claim it could be.

Invented-feature claims have no z, so they are left out here and still counted in faithfulness.py.
"""
import sys

import numpy as np
import pandas as pd

from src.features.selection_tables import OUT, speaker_ci
from src.voicelib import size_band

BINS = [0, 1, 2, 4, np.inf]
BIN_NAMES = ["<1", "1-2", "2-4", ">=4"]


def true_band(z):
    """Signed size band of the anchor z: 0 below 1 SD, otherwise +-size_band."""
    return 0 if abs(z) <= 1 else int(np.sign(z)) * size_band(abs(z))


def add_scores(claims):
    claims = claims[claims.family.notna()].copy()
    z = claims.anchor_z
    claims["sign_right"] = np.sign(z) == claims.direction
    claims["claimed_band"] = claims.direction * claims["size"].fillna(1)
    claims["true_band"] = z.apply(true_band)
    claims["band_error"] = (claims.claimed_band - claims.true_band).abs()
    claims["graded"] = 1 - claims.band_error / 6
    return claims


def summarize(group, name, claims):
    if not len(claims):
        return None
    weight = claims.anchor_z.abs()
    row = {"group": group, "name": name, "claims": len(claims),
           "strict": round(100 * claims.correct.mean(), 1),
           "sign_acc": round(100 * claims.sign_right.mean(), 1),
           "weighted_sign": round(100 * (weight * claims.sign_right).sum() / weight.sum(), 1),
           "graded": round(100 * claims.graded.mean(), 1),
           "exact_band": round(100 * (claims.band_error == 0).mean(), 1)}
    if group in ("all", "tier"):
        low, high = speaker_ci(claims.groupby("speaker").graded.mean())
        row.update(graded_ci95_low=round(100 * low, 1), graded_ci95_high=round(100 * high, 1))
    return row


def main(systems):
    rows, flips, errors = [], [], []
    for system in systems:
        claims = add_scores(pd.read_csv(OUT / f"claims_{system}.csv"))
        groups = [("all", "all", claims)]
        groups += [("tier", t, claims[claims.tier == t]) for t in claims.tier.unique()]
        groups += [("family", f, claims[claims.family == f]) for f in sorted(claims.family.unique())]
        for group, name, part in groups:
            row = summarize(group, name, part)
            if row:
                rows.append({"system": system, **row})

        # Where do the wrong-direction claims sit? Flips near zero are much milder than big ones.
        wrong = claims[~claims.sign_right]
        size_of_z = pd.cut(wrong.anchor_z.abs(), BINS, labels=BIN_NAMES, right=False)
        counts = size_of_z.value_counts().reindex(BIN_NAMES).fillna(0).astype(int)
        flips.append({"system": system, "wrong_direction": len(wrong), **{f"abs_z_{k}": v for k, v in counts.items()}})

        counts = claims.band_error.value_counts().reindex(range(7)).fillna(0).astype(int)
        errors.append({"system": system, **{f"off_by_{k}": v for k, v in counts.items()}})

    tables = {"graded_faithfulness": pd.DataFrame(rows),
              "graded_flips_by_z": pd.DataFrame(flips),
              "graded_band_errors": pd.DataFrame(errors)}
    suffix = "_".join(systems)
    for name, table in tables.items():
        table.to_csv(OUT / f"{name}_{suffix}.csv", index=False)
        print(table.to_string(index=False), "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
