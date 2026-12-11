"""Guesser noise and the numbers-only guesser. Usage:
    python -m src.labels.label_noise b1 b2 b2z main11 main b1_rules main_rules anchors11
    python -m src.labels.label_noise --runs 3 b1_test main_test b1_rules_test main_rules_test   (test: 3 runs)

The label recovery guesser (label_recovery.py) samples at the model's default settings, so the same
summary can get different guesses. This asks the guesser REPEATS times per clip with the summaries
unchanged. Repeat 0 is the existing reply in results/raw/raw_labels_<system>.jsonl; repeats 1..4 are cached in
results/raw/raw_labels_<system>_r<k>.jsonl, so the run can be restarted.

anchors11 is not a summary system: the guesser sees main11's input (all 11 families with their anchor z
against the speaker, most different first, same wording and SD guide) and no summary. Compared with
main11 it shows how much label information is lost by writing the summary.

Writes results/label_noise.csv (per system and tier: accuracy of each repeat, mean and SD over repeats,
majority-vote accuracy, share of clips where all repeats agree, speaker-bootstrap CI on the per-clip mean)
and results/label_noise_clips.csv (every guess).
Dev only. Needs OPENAI_API_KEY.
"""
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from openai import OpenAI

from src.systems.b1_template import eval_clips
from src.labels.label_recovery import SPELLING, STYLES, label_prompt
from src.systems.llm_systems import MODEL, pick_clips
from src.features.selection_tables import OUT, speaker_ci
from src.voicelib import PHRASES, anchor_z, families, family_scores, feature_columns, load_features, z_scores

REPEATS = 5
WORKERS = 8


def anchors_prompt(scores, anchors, labels, tier):
    kind = "reading style" if tier == "style" else "emotion"
    lines = []
    for family in scores.sort_values(ascending=False).index:
        noun, _, up, down = PHRASES[family]
        lines.append(f"- {noun}: {anchors[family]:+.1f} SD (positive means {up}, negative means {down})")
    return (f"A person read a sentence aloud in one {kind}. Below are the properties of their voice, ordered by how "
            "much they differ from their own regular reading voice, most different first. Each is in standard "
            "deviations (SD) from their regular speech.\n"
            "Between -1 and +1 SD is close to usual. Under 2 SD is slight, 2 to 4 SD is clear, 4 SD or more is much.\n\n"
            + "\n".join(lines) + "\n\n"
            f"Which {kind} was it? Choose exactly one of: {', '.join(SPELLING.get(l, l) for l in labels)}.\n"
            "Reply with the label only.")


def anchor_inputs(df, split="dev"):
    clips = eval_clips(df) if split == "dev" else pick_clips(df, split, None)
    z = z_scores(df, "speaker")
    scores = family_scores(z.loc[clips.index], families(feature_columns(df)), "mean")
    anchors = anchor_z(z.loc[clips.index])
    return clips[["speaker", "clip", "tier", "label"]].assign(
        scores=[scores.loc[i] for i in clips.index], anchors=[anchors.loc[i] for i in clips.index])


def load_cache(path):
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            record = json.loads(line)
            done[(record["speaker"], record["clip"])] = record
    return done


def parse(reply, labels):
    reply = reply.lower().strip(" .\"'")
    reply = {v: k for k, v in SPELLING.items()}.get(reply, reply)
    return reply if reply in labels else "invalid"


def run_repeat(system, k, rows, client):
    path = OUT / "raw" / (f"raw_labels_{system}.jsonl" if k == 0 else f"raw_labels_{system}_r{k}.jsonl")
    done = load_cache(path)
    todo = [r for r in rows if not ((r["speaker"], r["clip"]) in done and done[(r["speaker"], r["clip"])]["prompt"] == r["prompt"])]
    lock = threading.Lock()

    def ask(r):
        reply = client.responses.create(model=MODEL, input=r["prompt"], reasoning={"effort": "none"}, store=False)
        record = {"speaker": r["speaker"], "clip": r["clip"], "model": MODEL, "prompt": r["prompt"],
                  "reply": reply.output_text.strip(), "input_tokens": reply.usage.input_tokens,
                  "output_tokens": reply.usage.output_tokens}
        with lock:
            raw.write(json.dumps(record) + "\n")
            raw.flush()
            done[(r["speaker"], r["clip"])] = record

    with path.open("a") as raw, ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(ask, todo))
    print(f"{system} repeat {k}: {len(todo)} new calls", flush=True)
    return [parse(done[(r["speaker"], r["clip"])]["reply"], r["labels"]) for r in rows]


def build_rows(system, df, emotions):
    if system.startswith("anchors11"):
        inputs = anchor_inputs(df, "test" if system.endswith("_test") else "dev")
        rows = []
        for r in inputs.itertuples():
            labels = STYLES if r.tier == "style" else emotions
            rows.append({"speaker": r.speaker, "clip": r.clip, "tier": r.tier, "label": r.label, "labels": labels,
                         "prompt": anchors_prompt(r.scores, r.anchors, labels, r.tier)})
        return rows
    summaries = pd.read_csv(OUT / f"summaries_{system}.csv")
    rows = []
    for r in summaries.itertuples():
        labels = STYLES if r.tier == "style" else emotions
        rows.append({"speaker": r.speaker, "clip": r.clip, "tier": r.tier, "label": r.label, "labels": labels,
                     "prompt": label_prompt(r.summary, labels, r.tier)})
    return rows


def main(systems, repeats=REPEATS):
    df = load_features(include_test=any(s.endswith("_test") for s in systems))
    emotions = sorted(df[df.tier == "emotion"].label.unique())
    client = OpenAI(max_retries=6)
    table, clip_tables = [], []
    for system in systems:
        rows = build_rows(system, df, emotions)
        guesses = np.array([run_repeat(system, k, rows, client) for k in range(repeats)]).T  # clips x repeats
        clips = pd.DataFrame([{k: r[k] for k in ("speaker", "clip", "tier", "label")} for r in rows])
        for k in range(repeats):
            clips[f"guess_{k}"] = guesses[:, k]
        correct = guesses == clips.label.values[:, None]
        clips["share_correct"] = correct.mean(axis=1)
        clips["majority"] = [pd.Series(g).mode().iloc[0] for g in guesses]  # ties: alphabetical first
        clips["all_agree"] = (guesses == guesses[:, :1]).all(axis=1)
        clips.insert(0, "system", system)
        clip_tables.append(clips)
        for tier, group in clips.groupby("tier"):
            idx = group.index
            per_repeat = 100 * correct[idx].mean(axis=0)
            low, high = speaker_ci(group.groupby("speaker").share_correct.mean())
            n_labels = len(STYLES) if tier == "style" else len(emotions)
            table.append({"system": system, "tier": tier, "clips": len(group),
                          "runs": repeats, **{f"acc_r{k}": round(per_repeat[k], 1) for k in range(repeats)},
                          "acc_mean": round(per_repeat.mean(), 1), "acc_sd": round(per_repeat.std(ddof=1), 2),
                          "ci95_low": round(100 * low, 1), "ci95_high": round(100 * high, 1),
                          "majority_acc": round(100 * (group.majority == group.label).mean(), 1),
                          "all_agree_pct": round(100 * group.all_agree.mean(), 1),
                          "chance": round(100 / n_labels, 1),
                          "invalid": int((guesses[idx] == "invalid").sum())})
    out = pd.DataFrame(table)
    path = OUT / "label_noise.csv"
    if path.exists():
        old = pd.read_csv(path)
        out = pd.concat([old[~old.system.isin(systems)], out], ignore_index=True)
    out.to_csv(path, index=False)
    clip_path = OUT / "label_noise_clips.csv"
    new_clips = pd.concat(clip_tables, ignore_index=True)
    if clip_path.exists():
        old = pd.read_csv(clip_path)
        new_clips = pd.concat([old[~old.system.isin(systems)], new_clips], ignore_index=True)
    new_clips.to_csv(clip_path, index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[0] == "--runs":
        main(args[2:], int(args[1]))
    else:
        main(args)
