"""B1 with or without rules. Usage: python -m src.systems.b1_rules <dev|train|test> [b1 | b1_rules | b1_rules2 | b1_rules3]
(default b1_rules).

b1         plain B1 (b1_template.summarize), so B1 can also be run on train clips.
b1_rules   the same two rules as main_rules:
  1. low voicing (voicing_check.py): pitch, pitch range, pitch movement, voice clarity and
     pauses are dropped from the ranking, since their readings are not trustworthy;
  2. otherwise speaking rate and pauses are always stated when their anchor is past 1 SD,
     and the remaining slots are filled by the usual ranking (mean |z|, anchor past 1 SD).
b1_rules2  rule 1 as above; rule 2 changed after the train results: only speaking rate, only
     past 2 SD, and it replaces the last of the 3 claims instead of going first.
b1_rules3  as b1_rules2, but past 1.5 SD (TIMING3_SD), the last rule version.
At most 3 claims, stated in ranking order, same sentences as b1_template.py.
Writes results/summaries_<system>.csv (dev) or results/summaries_<system>_train.csv.
"""
import sys

from src.systems.b1_template import K, sentence, summarize
from src.systems.llm_systems import pick_clips
from src.features.selection_tables import OUT
from src.features.voicing_check import TIMING, TIMING2, TIMING2_SD, TIMING3_SD, UNRELIABLE, low_voicing
from src.voicelib import anchor_z, families, family_scores, feature_columns, load_features, z_scores


def finish(claims):
    if not claims:
        return "The voice stays close to usual. No feature stands out."
    if len(claims) == 1:
        claims.append("Other features stay close to usual.")
    return " ".join(claims)


def summarize_rules(scores, anchors, low, k=K):
    if low:
        scores = scores.drop(UNRELIABLE)
    ranked = [f for f in scores.sort_values(ascending=False).index if abs(anchors[f]) > 1]
    chosen = ([f for f in ranked if f in TIMING] + [f for f in ranked if f not in TIMING])[:k]
    return finish([sentence(f, anchors[f]) for f in ranked if f in chosen])


def summarize_rules2(scores, anchors, low, k=K, sd=TIMING2_SD):
    if low:
        scores = scores.drop(UNRELIABLE)
    ranked = [f for f in scores.sort_values(ascending=False).index if abs(anchors[f]) > 1]
    chosen = ranked[:k]
    if abs(anchors[TIMING2]) > sd and TIMING2 not in chosen:
        chosen = chosen[:k - 1] + [TIMING2]
    return finish([sentence(f, anchors[f]) for f in ranked if f in chosen])


def main(split, system="b1_rules"):
    df = load_features(include_test=(split == "test"))
    clips = pick_clips(df, split, None)
    z = z_scores(df, "speaker")
    scores = family_scores(z.loc[clips.index], families(feature_columns(df)), "mean")
    anchors = anchor_z(z.loc[clips.index])
    low = low_voicing(df)
    if system == "b1":
        summaries = [summarize(scores.loc[i], anchors.loc[i]) for i in clips.index]
    else:
        rule = {"b1_rules": summarize_rules, "b1_rules2": summarize_rules2,
                "b1_rules3": lambda s, a, l: summarize_rules2(s, a, l, sd=TIMING3_SD)}[system]
        summaries = [rule(scores.loc[i], anchors.loc[i], low[i]) for i in clips.index]
    name = system if split == "dev" else f"{system}_{split}"
    clips[["speaker", "clip", "tier", "label"]].assign(summary=summaries).to_csv(OUT / f"summaries_{name}.csv", index=False)
    print(f"wrote {len(clips)} summaries to summaries_{name}.csv")


if __name__ == "__main__":
    main(*sys.argv[1:3])
