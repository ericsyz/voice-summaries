"""Diagnostics for Table 2: what outranks the expected family, and how firm are reference gaps?"""
import numpy as np
import pandas as pd

from src.features.selection_tables import OUT, eval_rows
from src.voicelib import EXPECTED, families, family_scores, feature_columns, load_features, z_scores

RATE_FEATURES = ["loudnessPeaksPerSec", "VoicedSegmentsPerSec", "MeanVoicedSegmentLengthSec",
                 "StddevVoicedSegmentLengthSec", "MeanUnvoicedSegmentLength", "StddevUnvoicedSegmentLength"]


def speaker_hits(target, z, family_map):
    """Per-speaker hit@3 with the right direction, using mean-|z| family scores."""
    ranks = family_scores(z.loc[target.index], family_map, "mean").rank(axis=1, ascending=False)
    hits = pd.Series(False, index=target.index)
    for style, (family, sign) in EXPECTED.items():
        clips = target[target.label == style]
        members = [c for c, f in family_map.items() if f == family]
        direction = np.sign(z.loc[clips.index, members].mean(axis=1))
        hits.loc[clips.index] = (ranks.loc[clips.index, family] <= 3) & (direction == sign)
    return hits.groupby(target.speaker).mean()


def paired_gap(a, b):
    """Bootstrap the mean difference between two references, resampling speakers."""
    rng = np.random.default_rng(6975)
    diff = (a - b).values
    draws = rng.choice(diff, size=(5000, len(diff))).mean(axis=1)
    return diff.mean(), *np.percentile(draws, [2.5, 97.5])


def main():
    df = load_features()
    family_map = families(feature_columns(df))
    target = eval_rows(df)
    zs = {r: z_scores(df, r) for r in ["speaker", "gender", "corpus"]}
    z = zs["speaker"]

    scores = family_scores(z.loc[target.index], family_map, "mean")
    by_style = scores.groupby(target.label).mean().round(2)
    by_style.to_csv(OUT / "diag_family_scores_by_style.csv")
    print("Mean family score (mean |z|), speaker reference:")
    print(by_style.T.to_string(), "\n")

    print("Rank-1 family share (%), speaker reference:")
    top = scores.idxmax(axis=1)
    print((pd.crosstab(top, target.label, normalize="columns") * 100).round(0).to_string(), "\n")

    print("Signed mean z for rate and pause features:")
    print(z.loc[target.index, RATE_FEATURES].groupby(target.label).mean().round(2).T.to_string(), "\n")

    print("Per-speaker probe z for 'slow' (loudnessPeaksPerSec):")
    slow = target[target.label == "slow"]
    print(z.loc[slow.index, "loudnessPeaksPerSec"].groupby(slow.speaker).mean().round(2).to_string(), "\n")

    hits = {r: speaker_hits(target, zs[r], family_map) for r in zs}
    print("Overall hit@3 right direction, mean family score, 10 dev speakers:")
    for a, b in [("speaker", "gender"), ("speaker", "corpus"), ("gender", "corpus")]:
        gap, low, high = paired_gap(hits[a], hits[b])
        print(f"  {a} - {b}: {100 * gap:+.1f} points, 95% CI [{100 * low:+.1f}, {100 * high:+.1f}]")


if __name__ == "__main__":
    main()
