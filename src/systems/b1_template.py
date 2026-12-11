"""Baseline B1: fixed-phrase summaries of the top-k families. No LLM involved.

Families are ranked by mean |z| against the speaker's regular voice. A family is only
stated if its anchor feature is past 1 SD, since otherwise there is no direction to state.

Writes results/summaries_b1.csv, which faithfulness.py scores.
"""
import pandas as pd

from src.features.selection_tables import OUT, eval_rows
from src.voicelib import PHRASES, SIZE_WORDS, anchor_z, families, family_scores, feature_columns, load_features, size_band, z_scores

K = 3


def sentence(family, value):
    noun, verb, up, down = PHRASES[family]
    text = f"{noun} {verb} {SIZE_WORDS[size_band(abs(value))]} {up if value > 0 else down} than usual."
    return text[0].upper() + text[1:]


def summarize(scores, anchors, k=K):
    """Build one summary from a clip's family scores and anchor z values (2-4 sentences)."""
    claims = []
    for family in scores.sort_values(ascending=False).index:
        if abs(anchors[family]) > 1:
            claims.append(sentence(family, anchors[family]))
        if len(claims) == k:
            break
    if not claims:
        return "The voice stays close to usual. No feature stands out."
    if len(claims) == 1:
        claims.append("Other features stay close to usual.")
    return " ".join(claims)


def eval_clips(df):
    """Dev clips every system is run on: the 600 style clips, plus the emotion tier."""
    return pd.concat([eval_rows(df), df[(df.split == "dev") & (df.tier == "emotion")]])


def main():
    df = load_features()
    z = z_scores(df, "speaker")
    clips = eval_clips(df)
    scores = family_scores(z.loc[clips.index], families(feature_columns(df)), "mean")
    anchors = anchor_z(z.loc[clips.index])

    summaries = [summarize(scores.loc[i], anchors.loc[i]) for i in clips.index]
    out = clips[["speaker", "clip", "tier", "label"]].assign(summary=summaries)
    out.to_csv(OUT / "summaries_b1.csv", index=False)
    print(f"wrote {len(out)} summaries to {OUT / 'summaries_b1.csv'}")
    print(out.groupby("label").summary.first().head(6).to_string())


if __name__ == "__main__":
    main()
