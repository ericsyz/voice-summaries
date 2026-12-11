"""Label recovery: can a model name the style or emotion from the summary alone?
Usage: python -m src.labels.label_recovery b1 b2 main

For each clip, a fresh call to the generator model sees only the summary and the list of
possible labels for that clip's tier (6 styles, or 23 emotions), and picks one.
Replies are cached in results/raw/raw_labels_<system>.jsonl like llm_systems.py.

Writes results/labels_<system>.csv (one guess per clip), results/label_confusion_<system>.csv
(style tier: true label by guessed label), and results/label_recovery.csv (all systems).
"""
import json
import sys

import pandas as pd
from openai import OpenAI

from src.systems.llm_systems import MODEL
from src.features.selection_tables import OUT, speaker_ci
from src.voicelib import EXPECTED, load_features

STYLES = sorted(EXPECTED)
# EARS misspells two emotion labels. The model sees the correct spelling.
SPELLING = {"embarassment": "embarrassment", "extasy": "ecstasy"}


def label_prompt(summary, labels, tier):
    kind = "reading style" if tier == "style" else "emotion"
    return (f"A person read a sentence aloud in one {kind}. Below is a description of how their voice "
            f"differed from their own regular reading voice.\n\nDescription: {summary}\n\n"
            f"Which {kind} was it? Choose exactly one of: {', '.join(SPELLING.get(l, l) for l in labels)}.\n"
            "Reply with the label only.")


def guess_labels(system, summaries, emotions):
    raw_path = OUT / "raw" / f"raw_labels_{system}.jsonl"
    done = {}
    if raw_path.exists():
        for line in raw_path.read_text().splitlines():
            record = json.loads(line)
            done[(record["speaker"], record["clip"])] = record

    client = OpenAI(max_retries=6)
    with raw_path.open("a") as raw:
        for row in summaries.itertuples():
            key = (row.speaker, row.clip)
            labels = STYLES if row.tier == "style" else emotions
            prompt = label_prompt(row.summary, labels, row.tier)
            if key in done and done[key]["prompt"] == prompt:
                continue
            reply = client.responses.create(model=MODEL, input=prompt, reasoning={"effort": "none"}, store=False)
            record = {"speaker": key[0], "clip": key[1], "model": MODEL, "prompt": prompt,
                      "reply": reply.output_text.strip(), "input_tokens": reply.usage.input_tokens,
                      "output_tokens": reply.usage.output_tokens}
            raw.write(json.dumps(record) + "\n")
            raw.flush()
            done[key] = record

    guesses = []
    for row in summaries.itertuples():
        reply = done[(row.speaker, row.clip)]["reply"].lower().strip(" .\"'")
        reply = {v: k for k, v in SPELLING.items()}.get(reply, reply)
        labels = STYLES if row.tier == "style" else emotions
        guesses.append(reply if reply in labels else "invalid")
    return summaries.assign(guess=guesses, correct=[g == t for g, t in zip(guesses, summaries.label)])


def summary_rows(system, clips, n_labels):
    rows = []
    for tier, group in clips.groupby("tier"):
        low, high = speaker_ci(group.groupby("speaker").correct.mean())
        rows.append({"system": system, "group": "tier", "name": tier, "clips": len(group),
                     "accuracy": round(100 * group.correct.mean(), 1),
                     "ci95_low": round(100 * low, 1), "ci95_high": round(100 * high, 1),
                     "chance": round(100 / n_labels[tier], 1), "invalid": int((group.guess == "invalid").sum())})
    for label, group in clips[clips.tier == "style"].groupby("label"):
        rows.append({"system": system, "group": "style", "name": label, "clips": len(group),
                     "accuracy": round(100 * group.correct.mean(), 1)})
    return rows


def main(systems):
    df = load_features()
    emotions = sorted(df[df.tier == "emotion"].label.unique())
    rows = []
    for system in systems:
        summaries = pd.read_csv(OUT / f"summaries_{system}.csv")
        clips = guess_labels(system, summaries, emotions)
        clips.drop(columns="summary").to_csv(OUT / f"labels_{system}.csv", index=False)
        style = clips[clips.tier == "style"]
        pd.crosstab(style.label, style.guess).to_csv(OUT / f"label_confusion_{system}.csv")
        rows += summary_rows(system, clips, {"style": len(STYLES), "emotion": len(emotions)})
    table = pd.DataFrame(rows)
    path = OUT / "label_recovery.csv"
    if path.exists():
        old = pd.read_csv(path)
        table = pd.concat([old[~old.system.isin(systems)], table], ignore_index=True)
    table.to_csv(path, index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:])
