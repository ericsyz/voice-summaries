"""Compare systems on the same clips. Usage: python -m src.evaluation.compare_systems <tag> <system> <system> ...
  e.g. python -m src.evaluation.compare_systems k b1 main main5 main11
       python -m src.evaluation.compare_systems rules b1 b1_rules main main11 main_rules
       python -m src.evaluation.compare_systems rules_train main_train b1_rules_train main_rules_train
       python -m src.evaluation.compare_systems rules2_train b1_train main_train b1_rules_train main_rules_train b1_rules2_train main_rules2_train

Reads results/claims_<system>.csv and results/labels_<system>.csv. No API calls. Writes:
  compare_<tag>_systems.csv  per system: claims per clip, which families it picks (share of
                             claims in the clip's top 3 by mean |z|, and by anchor |z|),
                             claims within 1 SD, size words too big, label accuracy by style,
                             and rule compliance (see below)
  compare_<tag>_paired.csv   label accuracy differences for every pair of systems, clip by clip,
                             with a 95% bootstrap interval over speakers

Rule compliance (voicing_check.py):
  low_voicing_unreliable_claims  share of low-voicing clips with a claim on a family the voicing
                                 rule says not to trust (pitch, pitch range, pitch movement,
                                 voice clarity, pauses); the rules ask for 0
  timing_included                share of other clips with speaking rate or pauses past 1 SD
                                 whose summary states it (in the right direction)
  rate_2sd_included              share of all clips with speaking rate past 2 SD whose summary
                                 states it (in the right direction); the rules2 timing rule
"""
import itertools
import sys

import pandas as pd

from src.features.selection_tables import OUT, speaker_ci
from src.features.voicing_check import TIMING, TIMING2, TIMING2_SD, UNRELIABLE, low_voicing
from src.voicelib import anchor_z, families, family_scores, feature_columns, load_features, z_scores


def clip_index(df, table):
    key = df.reset_index().set_index(["speaker", "clip"])["index"]
    return key.reindex(pd.MultiIndex.from_frame(table[["speaker", "clip"]])).values


def system_row(system, df, z, low):
    claims = pd.read_csv(OUT / f"claims_{system}.csv")
    labels = pd.read_csv(OUT / f"labels_{system}.csv")
    claims["i"] = clip_index(df, claims)
    labels["i"] = clip_index(df, labels)
    anchors = anchor_z(z.loc[labels.i])
    scores = family_scores(z.loc[labels.i], families(feature_columns(df)), "mean")
    top_mean = scores.rank(axis=1, ascending=False) <= 3
    top_anchor = anchors.abs().rank(axis=1, ascending=False) <= 3
    rated = claims[claims.family.notna()]

    row = {"system": system, "clips": len(labels), "claims_per_clip": round(len(claims) / len(labels), 2),
           "claims_top3_mean_z": round(100 * pd.Series([top_mean.loc[i, f] for i, f in zip(rated.i, rated.family)]).mean(), 1),
           "claims_top3_anchor_z": round(100 * pd.Series([top_anchor.loc[i, f] for i, f in zip(rated.i, rated.family)]).mean(), 1),
           "claims_within_1sd": int((rated.anchor_z.abs() <= 1).sum()),
           "size_word_too_big": int(((rated.error == "exaggerated_size") & rated.correct).sum())}
    for tier in ["style", "emotion"]:
        row[f"label_{tier}"] = round(100 * labels[labels.tier == tier].correct.mean(), 1)
    for style, part in labels[labels.tier == "style"].groupby("label"):
        row[f"label_{style}"] = round(100 * part.correct.mean(), 1)

    stated = set(zip(rated.i, rated.family, rated.direction))
    is_low = low.loc[labels.i].values
    row["low_voicing_clips"] = int(is_low.sum())
    unreliable = [any((i, f, d) in stated for f in UNRELIABLE for d in (1, -1)) for i in labels.i[is_low]]
    row["low_voicing_unreliable_claims"] = round(100 * pd.Series(unreliable, dtype=float).mean(), 1) if is_low.any() else None
    included = []
    for i in labels.i[~is_low]:
        for f in TIMING:
            if abs(anchors.loc[i, f]) > 1:
                included.append((i, f, 1 if anchors.loc[i, f] > 0 else -1) in stated)
    row["timing_past_1sd"] = len(included)
    row["timing_included"] = round(100 * pd.Series(included, dtype=float).mean(), 1)
    rate = [(i, TIMING2, 1 if anchors.loc[i, TIMING2] > 0 else -1) in stated
            for i in labels.i if abs(anchors.loc[i, TIMING2]) > TIMING2_SD]
    row["rate_past_2sd"] = len(rate)
    row["rate_2sd_included"] = round(100 * pd.Series(rate, dtype=float).mean(), 1)
    return row


def paired_rows(systems):
    labels = {s: pd.read_csv(OUT / f"labels_{s}.csv") for s in systems}
    rows = []
    for a, b in itertools.combinations(systems, 2):
        both = labels[a].merge(labels[b], on=["speaker", "clip", "tier", "label"], suffixes=("_a", "_b"))
        for tier in ["style", "emotion"]:
            part = both[both.tier == tier]
            diff = (part.correct_a.astype(int) - part.correct_b.astype(int)).groupby(part.speaker).mean()
            low, high = speaker_ci(diff)
            rows.append({"a": a, "b": b, "tier": tier, "clips": len(part),
                         "a_minus_b": round(100 * diff.mean(), 1),
                         "ci95_low": round(100 * low, 1), "ci95_high": round(100 * high, 1)})
    return rows


def main(tag, systems):
    df = load_features(include_test=any(s.endswith("_test") for s in systems))
    z = z_scores(df, "speaker")
    low = low_voicing(df)
    table = pd.DataFrame([system_row(s, df, z, low) for s in systems])
    paired = pd.DataFrame(paired_rows(systems))
    table.to_csv(OUT / f"compare_{tag}_systems.csv", index=False)
    paired.to_csv(OUT / f"compare_{tag}_paired.csv", index=False)
    with pd.option_context("display.width", 250):
        print(table.set_index("system").T.to_string(), "\n")
        print(paired.to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
