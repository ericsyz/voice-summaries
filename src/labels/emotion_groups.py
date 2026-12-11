"""Grouped emotion label recovery: is the guess at least in the right emotion group?
Usage: python -m src.labels.emotion_groups b1 b2 main

Rescores the saved guesses in results/labels_<system>.csv (no API calls). The true and
guessed emotions are both mapped to groups, and a clip counts as correct if the groups match.

Groups come from the NRC VAD Lexicon v1 (Mohammad, ACL 2018), not from our results.
The rule was fixed before scoring: split valence and arousal at the median over the 23 EARS
labels, and a value equal to the median counts as high. Spelling: EARS "extasy" and
"embarassment" are looked up as "ecstasy" and "embarrassment". "cuteness" is not in the
lexicon, so "cute" is used. Only the 23 values are copied here. The lexicon itself must not
be redistributed, so it is not in the repo.

Chance: "proportional" = guessing each group at its share of true labels. The guesser favours
some labels, so this can be too low. "Shuffled"
chance keeps the guesses but shuffles them across clips (1000 times). An invalid guess is
always wrong.
"""
import sys

import numpy as np
import pandas as pd

from src.features.selection_tables import OUT, speaker_ci

# label: (valence, arousal) from NRC-VAD-Lexicon.txt
VAD = {
    "adoration": (0.885, 0.699), "amazement": (0.750, 0.800), "amusement": (0.929, 0.837),
    "anger": (0.167, 0.865), "confusion": (0.255, 0.667), "contentment": (0.875, 0.610),
    "cuteness": (0.920, 0.528), "desire": (0.896, 0.692), "disappointment": (0.115, 0.490),
    "disgust": (0.052, 0.775), "distress": (0.073, 0.840), "embarassment": (0.143, 0.685),
    "extasy": (0.796, 0.922), "fear": (0.073, 0.840), "guilt": (0.208, 0.567),
    "interest": (0.780, 0.667), "neutral": (0.469, 0.184), "pain": (0.012, 0.765),
    "pride": (0.729, 0.634), "realization": (0.554, 0.510), "relief": (0.844, 0.278),
    "sadness": (0.052, 0.288), "serenity": (0.900, 0.122),
}
VALENCE_MEDIAN = np.median([v for v, a in VAD.values()])
AROUSAL_MEDIAN = np.median([a for v, a in VAD.values()])


def group_of(label, scheme):
    if label not in VAD:
        return "invalid"
    valence = "positive" if VAD[label][0] >= VALENCE_MEDIAN else "negative"
    arousal = "high" if VAD[label][1] >= AROUSAL_MEDIAN else "low"
    return {"arousal": arousal, "valence": valence, "quadrant": f"{arousal}-{valence}"}[scheme]


def shuffled_chance(true_groups, guess_groups, repeats=1000):
    rng = np.random.default_rng(6975)
    guesses = np.asarray(guess_groups)
    hits = [(rng.permutation(guesses) == true_groups).mean() for _ in range(repeats)]
    return np.mean(hits)


def main(systems):
    rows = []
    for system in systems:
        clips = pd.read_csv(OUT / f"labels_{system}.csv")
        clips = clips[clips.tier == "emotion"]
        for scheme in ["arousal", "valence", "quadrant", "exact"]:
            if scheme == "exact":
                true, guess = clips.label, clips.guess
            else:
                true = clips.label.map(lambda l: group_of(l, scheme))
                guess = clips.guess.map(lambda l: group_of(l, scheme))
            correct = (true == guess) & (guess != "invalid")
            low, high = speaker_ci(correct.groupby(clips.speaker).mean())
            sizes = true.value_counts() / len(true)
            rows.append({"system": system, "scheme": scheme, "clips": len(clips),
                         "accuracy": round(100 * correct.mean(), 1),
                         "ci95_low": round(100 * low, 1), "ci95_high": round(100 * high, 1),
                         "chance_proportional": round(100 * (sizes ** 2).sum(), 1),
                         "chance_shuffled": round(100 * shuffled_chance(true.values, guess.values), 1)})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "emotion_groups.csv", index=False)
    print("medians: valence", VALENCE_MEDIAN, "arousal", AROUSAL_MEDIAN)
    for scheme in ["arousal", "valence", "quadrant"]:
        groups = pd.Series({l: group_of(l, scheme) for l in VAD})
        print(f"\n{scheme}:", {g: sorted(groups[groups == g].index) for g in sorted(groups.unique())})
    print()
    print(table.to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:])
