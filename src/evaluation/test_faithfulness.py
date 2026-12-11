"""Checks for the parser and scorer. Run: python -m src.evaluation.test_faithfulness

B1 scoring 100% only shows the parser reads B1's sentences, because both use the same
anchors. The corrupted summaries below show that the checker can also catch errors.
"""
import numpy as np
import pandas as pd

from src.systems.b1_template import sentence, summarize
from src.evaluation.faithfulness import judge, parse_summary, score_clips
from src.features.selection_tables import OUT
from src.voicelib import ANCHOR, PHRASES, anchor_z, families, family_scores, feature_columns, load_features, z_scores


def parse_one(text):
    claims, unparsed = parse_summary(text)
    assert len(claims) == 1 and not unparsed, (text, claims, unparsed)
    return claims[0]


def test_every_template_sentence_round_trips():
    for family in ANCHOR:
        for value in [1.5, -1.5, 3.0, -3.0, 5.0, -5.0]:
            claim = parse_one(sentence(family, value))
            assert claim["family"] == family, (family, claim)
            assert claim["direction"] == np.sign(value)
            assert judge(claim, value) == (True, None)


def test_parser_cases():
    assert parse_one("Pitch range is wider than usual.")["family"] == "pitch_range"
    assert parse_one("Speaking rate is much faster than usual.")["size"] == 3
    assert parse_one("Breathiness is higher than usual.")["family"] is None
    claims, unparsed = parse_summary("Pitch is higher, and pauses are shorter.")
    assert [c["family"] for c in claims] == ["pitch_level", "pauses"] and not unparsed
    assert parse_summary("Pitch is not higher than usual.") == ([], ["pitch is not higher than usual"])
    assert parse_summary("Pitch is higher or lower.")[0] == []
    claims, unparsed = parse_summary("Pitch and loudness are higher.")
    assert [(c["family"], c["direction"]) for c in claims] == [("pitch_level", 1), ("loudness_level", 1)] and not unparsed
    assert parse_summary("Pitch and breathiness are higher.")[1] == ["pitch"]
    assert parse_summary("Pitch.") == ([], ["pitch"])
    assert parse_summary("The voice stays close to usual. No feature stands out.") == ([], [])


def test_judge_rules():
    up = {"family": "pitch_level", "direction": 1, "size": None}
    assert judge(up, 2.0) == (True, None)
    assert judge(up, -2.0) == (False, "wrong_direction")
    assert judge(up, 0.5) == (False, "exaggerated_size")
    assert judge({**up, "size": 3}, 1.5) == (True, "exaggerated_size")
    assert judge({"family": None, "direction": 0, "size": None}, float("nan")) == (False, "invented_feature")


def test_summary_length_on_edge_cases():
    scores = pd.Series({family: 1.0 for family in ANCHOR})
    still = pd.Series({family: 0.0 for family in ANCHOR})
    one = still.copy()
    one["pitch_level"] = 2.0
    assert summarize(scores, still).count(".") == 2
    assert summarize(scores, one).count(".") == 2
    assert summarize(scores, pd.Series({family: 2.0 for family in ANCHOR})).count(".") == 3


def flip(text):
    """Swap each family's direction word, so every claim should now be wrong."""
    out = []
    for piece in text.split(". "):
        # Longest noun first, so "pitch range" is not mistaken for "pitch".
        for noun, _, up, down in sorted(PHRASES.values(), key=lambda p: -len(p[0])):
            if piece.lower().startswith(noun + " "):
                old, new = (up, down) if f" {up} " in piece else (down, up)
                piece = piece.replace(f" {old} ", f" {new} ")
                break
        out.append(piece)
    return ". ".join(out)


def test_checker_catches_corrupted_b1():
    """Runs only if results/summaries_b1.csv exists."""
    path = OUT / "summaries_b1.csv"
    if not path.exists():
        print("  skipped: no summaries_b1.csv")
        return
    summaries = pd.read_csv(path)
    df = load_features()
    key = df.reset_index().set_index(["speaker", "clip"])["index"]
    summaries.index = key.reindex(pd.MultiIndex.from_frame(summaries[["speaker", "clip"]])).values
    z = z_scores(df, "speaker")
    anchors = anchor_z(z.loc[summaries.index])
    scores = family_scores(z.loc[summaries.index], families(feature_columns(df)), "mean")

    claims, _ = score_clips(summaries, anchors, scores)
    assert claims.correct.all() and claims.error.isna().all()

    flipped, _ = score_clips(summaries.assign(summary=summaries.summary.map(flip)), anchors, scores)
    assert len(flipped) == len(claims)
    assert (flipped.error == "wrong_direction").all()

    inflated = summaries.summary.str.replace("somewhat", "much").str.replace("clearly", "much")
    big, _ = score_clips(summaries.assign(summary=inflated), anchors, scores)
    assert big.correct.all()
    expected = claims["size"].values < 3
    assert ((big.error == "exaggerated_size").values == expected).all()

    shuffled = summaries.assign(summary=summaries.summary.sample(frac=1, random_state=6975).values)
    mixed, _ = score_clips(shuffled, anchors, scores)
    print(f"  {len(claims)} claims. Summaries from a random other clip score {100 * mixed.correct.mean():.1f}%")
    assert mixed.correct.mean() < 0.9


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            print(name)
            test()
    print("all passed")
