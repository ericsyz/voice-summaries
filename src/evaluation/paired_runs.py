"""Paired differences in label recovery using every guesser run (results/label_noise_clips.csv).
Usage: python -m src.evaluation.paired_runs <tag> a b [a b ...]     e.g. python -m src.evaluation.paired_runs test main_rules_test b1_test

For each pair (a, b) and tier, the per-clip share of correct guesses (mean over runs) of b is
subtracted from a's on the same clips, averaged per speaker, and bootstrapped over speakers.
Writes results/paired_runs_<tag>.csv. No API calls.
"""
import sys

import pandas as pd

from src.features.selection_tables import OUT, speaker_ci


def main(tag, pairs):
    clips = pd.read_csv(OUT / "label_noise_clips.csv")
    rows = []
    for a, b in pairs:
        for tier in ["style", "emotion"]:
            x = clips[(clips.system == a) & (clips.tier == tier)].set_index(["speaker", "clip"]).share_correct
            y = clips[(clips.system == b) & (clips.tier == tier)].set_index(["speaker", "clip"]).share_correct
            diff = (x - y).dropna()
            per_speaker = diff.groupby(level="speaker").mean()
            low, high = speaker_ci(per_speaker)
            rows.append({"a": a, "b": b, "tier": tier, "clips": len(diff),
                         "a_minus_b": round(100 * diff.mean(), 1),
                         "ci95_low": round(100 * low, 1), "ci95_high": round(100 * high, 1)})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / f"paired_runs_{tag}.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    args = sys.argv[2:]
    main(sys.argv[1], list(zip(args[::2], args[1::2])))
