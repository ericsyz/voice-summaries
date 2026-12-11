"""Error analysis for the midterm. Usage: python -m src.evaluation.error_analysis b1 b2 main

Reads results/claims_<system>.csv (from faithfulness.py) and writes:
  results/error_summary.csv     per system and tier: claims, error counts and rates. Exaggerated
                                size is split into "wrong" (|z| <= 1) and "size word only" (the
                                claim still counts as correct, but the size word is too big).
  results/claim_patterns.csv    per system: how often each (family, direction) is claimed, and
                                how often that claim is correct.
  results/handcheck_50.csv      50 random LLM claims (25 B2, 25 Main) for Eric to check by hand.
                                Fill in parse_ok, verdict_ok and notes.
"""
import sys

import pandas as pd

from src.features.selection_tables import OUT

SEED = 6975


def error_summary(system, claims):
    rows = []
    for tier, group in claims.groupby("tier"):
        n = len(group)
        exaggerated = group.error == "exaggerated_size"
        counts = {"wrong_direction": (group.error == "wrong_direction").sum(),
                  "invented_feature": (group.error == "invented_feature").sum(),
                  "exaggerated_wrong": (exaggerated & ~group.correct).sum(),
                  "exaggerated_size_word_only": (exaggerated & group.correct).sum()}
        row = {"system": system, "tier": tier, "claims": n, "faithfulness": round(100 * group.correct.mean(), 1)}
        for name, count in counts.items():
            row[name] = int(count)
            row[f"{name}_pct"] = round(100 * count / n, 1)
        rows.append(row)
    return rows


def claim_patterns(system, claims):
    claims = claims.assign(direction=claims.direction.map({1: "up", -1: "down"}))
    table = claims.groupby(["family", "direction"]).agg(claims=("correct", "size"), correct_pct=("correct", "mean"))
    table["share_of_claims_pct"] = (100 * table.claims / len(claims)).round(1)
    table["correct_pct"] = (100 * table.correct_pct).round(1)
    return table.reset_index().assign(system=system).sort_values("claims", ascending=False)


def handcheck_sheet():
    parts = []
    for system in ["b2", "main"]:
        claims = pd.read_csv(OUT / f"claims_{system}.csv")
        summaries = pd.read_csv(OUT / f"summaries_{system}.csv")[["speaker", "clip", "summary"]]
        sample = claims.sample(25, random_state=SEED).merge(summaries, on=["speaker", "clip"])
        parts.append(sample.assign(system=system))
    sheet = pd.concat(parts, ignore_index=True)
    sheet = sheet[["system", "speaker", "clip", "label", "summary", "clause", "family", "direction", "size",
                   "anchor_z", "correct", "error"]]
    return sheet.assign(parse_ok="", verdict_ok="", notes="")


def main(systems):
    summary_rows, patterns = [], []
    for system in systems:
        claims = pd.read_csv(OUT / f"claims_{system}.csv")
        summary_rows += error_summary(system, claims)
        patterns.append(claim_patterns(system, claims))
    pd.DataFrame(summary_rows).to_csv(OUT / "error_summary.csv", index=False)
    pd.concat(patterns).to_csv(OUT / "claim_patterns.csv", index=False)
    if not (OUT / "handcheck_50.csv").exists():  # never overwrite the filled-in hand check
        handcheck_sheet().to_csv(OUT / "handcheck_50.csv", index=False)
    print(pd.DataFrame(summary_rows).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:])
