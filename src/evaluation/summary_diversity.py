"""How varied are a system's summaries? Usage: python -m src.evaluation.summary_diversity b1

Two ways to call summaries the same:
  text     identical wording
  content  identical set of (family, direction) claims, ignoring order and size words

For each label (within its tier) this reports:
  distinct_text, distinct_content  number of different summaries among the label's clips
  top_content_share                share of clips with the label's most common content set
  shared_with_other_label          share of clips whose content set also appears under
                                   another label in the same tier (high = labels look alike)

Writes results/diversity_<system>.csv.
"""
import sys

import pandas as pd

from src.evaluation.faithfulness import parse_summary
from src.features.selection_tables import OUT


def content_key(summary):
    claims, _ = parse_summary(summary)
    signs = {1: "up", -1: "down"}
    return " | ".join(sorted(f"{c['family']} {signs[c['direction']]}" for c in claims if c["family"]))


def label_rows(tier_clips):
    labels_of = tier_clips.groupby("content").label.agg(set)
    rows = []
    for label, group in tier_clips.groupby("label"):
        shared = group.content.map(lambda key: len(labels_of[key] - {label}) > 0)
        rows.append({"label": label, "clips": len(group),
                     "distinct_text": group.summary.nunique(),
                     "distinct_content": group.content.nunique(),
                     "top_content": group.content.value_counts().index[0],
                     "top_content_share": round(100 * group.content.value_counts(normalize=True).iloc[0], 1),
                     "shared_with_other_label": round(100 * shared.mean(), 1)})
    return rows


def main(system):
    clips = pd.read_csv(OUT / f"summaries_{system}.csv")
    clips["content"] = clips.summary.map(content_key)
    rows = []
    for tier, tier_clips in clips.groupby("tier"):
        for row in label_rows(tier_clips):
            rows.append({"tier": tier, **row})
        rows.append({"tier": tier, "label": "ALL", "clips": len(tier_clips),
                     "distinct_text": tier_clips.summary.nunique(),
                     "distinct_content": tier_clips.content.nunique()})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / f"diversity_{system}.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_colwidth", 70):
        print(table.to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
