"""Rule-based faithfulness checker. Usage: python -m src.evaluation.faithfulness b1

Reads results/summaries_<system>.csv (speaker, clip, tier, label, summary).
Writes results/claims_<system>.csv (one row per claim) and results/faithfulness_<system>.csv.

A claim is (family, direction, size word). Using the family's anchor z for that clip:
  correct          the sign agrees and |z| > 1
  wrong_direction  the sign disagrees
  exaggerated_size the sign agrees but |z| <= 1, or the size word is above the true band
                   (with |z| > 1 this is still counted correct, and only tallied as an error type)
  invented_feature a direction is stated about something that is not one of the 11 families
Text the parser cannot read is listed as unparsed and left out of the score, so always
report the unparsed count next to the score.
"""
import re
import sys

import pandas as pd

from src.features.selection_tables import OUT, speaker_ci
from src.voicelib import ANCHOR, PHRASES, SIZE_WORDS, anchor_z, families, family_scores, feature_columns, load_features, size_band, z_scores

K = 3

# Names that count as a mention of each family. Longer names are matched first.
ALIASES = {
    "pitch_level": ["f0"],
    "pitch_range": ["pitch variation"],
    "loudness_level": ["volume"],
    "loudness_variation": ["loudness variation"],
    "rate": ["speech rate", "rate", "tempo"],
    "pauses": ["pause"],
    "formants": ["formants"],
    "timbre": ["spectral change", "spectral flux", "timbre"],
}
TERMS = sorted(((name, family) for family, phrase in PHRASES.items()
                for name in [phrase[0]] + ALIASES.get(family, [])), key=lambda t: -len(t[0]))

GENERIC_UP = {"higher", "increased", "raised"}
GENERIC_DOWN = {"lower", "decreased", "reduced"}
EXTRA_UP = {"loudness_level": {"louder"}}
EXTRA_DOWN = {"loudness_level": {"quieter", "softer"}}
ANY_DIRECTION = GENERIC_UP | GENERIC_DOWN | {w for p in PHRASES.values() for w in p[2:]} | {"louder", "quieter", "softer"}

SIZE_LOOKUP = {"slightly": 1, "somewhat": 1, "clearly": 2, "noticeably": 2, "moderately": 2,
               "much": 3, "far": 3, "greatly": 3, "substantially": 3}
NEGATION = re.compile(r"\b(not|no|never|without)\b|n't")
NO_CLAIM = re.compile(r"close to usual|stands? out")
CLAUSE_SPLIT = re.compile(r"[.!?;]\s*|,?\s+\b(?:and|but|while|whereas)\b\s+|,\s+")


def words(text):
    return set(re.findall(r"[a-z0-9']+", text))


def find_families(clause):
    """Return the families named in a clause, and the clause with those names removed."""
    found = []
    for name, family in TERMS:
        pattern = rf"\b{re.escape(name)}\b"
        if re.search(pattern, clause):
            found.append(family)
            clause = re.sub(pattern, " ", clause)
    return found, clause


def parse_clause(clause):
    """Return a claim dict, or None if the clause cannot be read as a single claim."""
    named, rest = find_families(clause)
    tokens = words(rest)
    if len(set(named)) > 1 or NEGATION.search(rest):
        return None
    if not named:
        if tokens & ANY_DIRECTION:
            return {"family": None, "direction": 0, "size": None}
        return None
    family = named[0]
    up = {PHRASES[family][2]} | GENERIC_UP | EXTRA_UP.get(family, set())
    down = {PHRASES[family][3]} | GENERIC_DOWN | EXTRA_DOWN.get(family, set())
    is_up, is_down = bool(tokens & up), bool(tokens & down)
    if is_up == is_down:
        return None
    sizes = [SIZE_LOOKUP[w] for w in tokens if w in SIZE_LOOKUP]
    return {"family": family, "direction": 1 if is_up else -1, "size": max(sizes) if sizes else None}


def parse_summary(text):
    """Split a summary into claims. Returns (claims, unparsed clauses)."""
    claims, unparsed, waiting = [], [], []
    for clause in CLAUSE_SPLIT.split(text.lower()):
        clause = clause.strip()
        if not clause or (NO_CLAIM.search(clause) and not find_families(clause)[0]):
            continue
        # "Pitch and loudness are higher": a bare family name shares the next clause's claim.
        named, rest = find_families(clause)
        if len(named) == 1 and not words(rest) - {"the"}:
            waiting.append((named[0], clause))
            continue
        claim = parse_clause(clause)
        if claim is None or claim["family"] is None:
            unparsed.extend(name for _, name in waiting)
        else:
            claims.extend({**claim, "family": family, "clause": name} for family, name in waiting)
        waiting = []
        if claim is None:
            unparsed.append(clause)
        else:
            claims.append({**claim, "clause": clause})
    unparsed.extend(name for _, name in waiting)
    return claims, unparsed


def judge(claim, value):
    """Score one claim against the family's anchor z. Returns (correct, error type or None)."""
    if claim["family"] is None:
        return False, "invented_feature"
    if value * claim["direction"] <= 0:
        return False, "wrong_direction"
    if abs(value) <= 1:
        return False, "exaggerated_size"
    if claim["size"] is not None and claim["size"] > size_band(abs(value)):
        return True, "exaggerated_size"
    return True, None


def score_clips(summaries, anchors, scores):
    """Return one row per claim and one row per clip. Indexes must match the summaries."""
    claim_rows, clip_rows = [], []
    for row in summaries.itertuples():
        claims, unparsed = parse_summary(row.summary)
        for claim in claims:
            value = anchors.loc[row.Index, claim["family"]] if claim["family"] else float("nan")
            correct, error = judge(claim, value)
            claim_rows.append({"speaker": row.speaker, "clip": row.clip, "tier": row.tier, "label": row.label,
                               **claim, "anchor_z": round(value, 2), "correct": correct, "error": error})
        top = set(scores.loc[row.Index].nlargest(K).index)
        mentioned = {c["family"] for c in claims}
        clip_rows.append({"speaker": row.speaker, "tier": row.tier, "label": row.label,
                          "unparsed": len(unparsed), "recall": len(top & mentioned) / K})
    columns = ["speaker", "clip", "tier", "label", "family", "direction", "size", "clause",
               "anchor_z", "correct", "error"]
    return pd.DataFrame(claim_rows, columns=columns), pd.DataFrame(clip_rows)


def report_row(group, name, claims, clips=None):
    row = {"group": group, "name": name, "claims": len(claims),
           "faithfulness": round(100 * claims.correct.mean(), 1) if len(claims) else None}
    if clips is not None:
        low, high = speaker_ci(claims.groupby("speaker").correct.mean()) if len(claims) else (None, None)
        row.update(clips=len(clips), unparsed=int(clips.unparsed.sum()), recall_at_3=round(100 * clips.recall.mean(), 1),
                   ci95_low=round(100 * low, 1), ci95_high=round(100 * high, 1))
    for error in ["wrong_direction", "invented_feature", "exaggerated_size"]:
        row[error] = int((claims.error == error).sum())
    return row


def main(system):
    summaries = pd.read_csv(OUT / f"summaries_{system}.csv")
    df = load_features(include_test=system.endswith("_test"))
    key = df.reset_index().set_index(["speaker", "clip"])["index"]
    summaries.index = key.reindex(pd.MultiIndex.from_frame(summaries[["speaker", "clip"]])).values
    if summaries.index.isna().any():
        raise ValueError("Summaries include clips that are not in the loaded features.")

    z = z_scores(df, "speaker")
    anchors = anchor_z(z.loc[summaries.index])
    scores = family_scores(z.loc[summaries.index], families(feature_columns(df)), "mean")
    claims, clips = score_clips(summaries, anchors, scores)
    claims.to_csv(OUT / f"claims_{system}.csv", index=False)

    rows = []
    for tier in clips.tier.unique():
        rows.append(report_row("tier", tier, claims[claims.tier == tier], clips[clips.tier == tier]))
    for label in clips[clips.tier == "style"].label.unique():
        rows.append(report_row("style", label, claims[claims.label == label], clips[clips.label == label]))
    for family in sorted(ANCHOR):
        rows.append(report_row("family", family, claims[claims.family == family]))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / f"faithfulness_{system}.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
