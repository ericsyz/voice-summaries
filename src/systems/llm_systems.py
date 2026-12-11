"""LLM systems B2 and Main. Usage:
    python -m src.systems.llm_systems b2 dev            all 830 dev clips (600 style + 230 emotion)
    python -m src.systems.llm_systems main train 50     a pilot on 50 train clips, for prompt checks
    python -m src.systems.llm_systems main5 dev         ablation: Main shown the top 5 families (main11: all 11)
    python -m src.systems.llm_systems main_rules dev    Main shown all 11 families plus the two rules below

B2   all 88 raw feature names and values, no reference.
B2z  ablation: B2 with each of the 88 values given as z against the speaker's regular voice (same
     z as Main), plus Main's line on how to read SD. B2 vs B2z isolates the reference.
Main Extension 1: the top-k families by mean |z| against the speaker's regular voice,
     each with its anchor z (the same selection and anchors as B1).
main5, main11  Main shown the top 5 or all 11 families. Everything else is the same,
     including the cap of K = 3 claims in OUTPUT_RULES, so only how much the model sees changes.
main_rules  all 11 families, with two rules (voicing_check.py):
     1. low voicing: pitch, pitch range, pitch movement, voice clarity and pauses are left out;
     2. the prompt asks to include speaking rate and pauses when they are past 1 SD.
     b1_rules.py applies the same two rules to the template, for comparison.
main_rules2  as main_rules, but rule 2 changed after the train results: only speaking rate, only
     past 2 SD, and it takes the place of the least different property (b1_rules2 is the template version).
main_rules3  last rule version: Main's prompt word for word, top 3 families again; low-voicing clips
     drop the unreliable families before ranking, and speaking rate takes the 3rd slot when past
     1.5 SD and not already shown (b1_rules3 is the template version).
Both get the same output instructions, so only the input differs.

Every reply is appended to results/raw/raw_<system>_<split>.jsonl as soon as it arrives,
and clips already in that file with the same prompt are skipped, so a stopped run can
just be restarted. If the prompt changes, the clip is asked again and the newest reply wins.
Then results/summaries_<name>.csv is written for faithfulness.py, where <name> is the
system for dev (e.g. b2) and <system>_<split> otherwise (e.g. main_train).
Needs OPENAI_API_KEY in the environment. Sends feature values only, never audio.
"""
import json
import sys

import pandas as pd
from openai import OpenAI

from src.systems.b1_template import eval_clips
from src.features.selection_tables import OUT
from src.features.voicing_check import TIMING, TIMING2, TIMING2_SD, TIMING3_SD, UNRELIABLE, low_voicing
from src.voicelib import EXPECTED, PHRASES, anchor_z, families, family_scores, feature_columns, load_features, z_scores

MODEL = "gpt-5.4-mini-2026-03-17"
K = 3  # most claims a summary may make, for every system
SHOWN = {"main": 3, "main5": 5, "main11": 11}  # families shown to each Main variant

# Shared by every system. Property names are the B1 nouns, so the parser can read them.
OUTPUT_RULES = f"""Write a summary of 2 to 4 sentences in plain English for a non-expert.
Describe only the properties that stand out, at most {K}.
Each sentence makes one claim about one property, in the form
"<property> is <slightly / clearly / much> <direction> than usual."
Use only these property names and direction words:
""" + "\n".join(f"- {noun}: {up} or {down}" for noun, _, up, down in PHRASES.values()) + """
If only one property stands out, add the sentence: "Other features stay close to usual."
If nothing stands out, write: "The voice stays close to usual. No feature stands out."
Reply with the summary only."""


def b2_prompt(row, columns):
    values = "\n".join(f"{c}: {row[c]:.4g}" for c in columns)
    return ("Below are the 88 eGeMAPSv02 acoustic features of one speech clip.\n\n"
            f"{values}\n\n{OUTPUT_RULES}")


def b2z_prompt(z_row, columns):
    values = "\n".join(f"{c}: {z_row[c]:+.1f} SD" for c in columns)
    return ("Below are the 88 eGeMAPSv02 acoustic features of one speech clip. Each is in standard deviations (SD) "
            "from this speaker's regular speech; positive means higher than usual, negative means lower.\n"
            "Between -1 and +1 SD is close to usual, so do not describe it as a change. "
            "Under 2 SD is slight, 2 to 4 SD is clear, 4 SD or more is much.\n\n"
            f"{values}\n\n{OUTPUT_RULES}")


def rules3_families(scores, anchors, low):
    if low:
        scores = scores.drop(UNRELIABLE)
    chosen = list(scores.nlargest(K).index)
    if abs(anchors[TIMING2]) > TIMING3_SD and TIMING2 not in chosen:
        chosen = chosen[:K - 1] + [TIMING2]
    return chosen


def main_prompt(scores, anchors, shown=K, chosen=None):
    lines = []
    for family in (chosen if chosen is not None else scores.nlargest(shown).index):
        noun, _, up, down = PHRASES[family]
        lines.append(f"- {noun}: {anchors[family]:+.1f} SD (positive means {up}, negative means {down})")
    return ("Below are the properties of one speech clip that differ most from this speaker's usual voice, "
            "most different first. Each is in standard deviations (SD) from the speaker's regular speech.\n"
            "Between -1 and +1 SD is close to usual, so do not describe it as a change. "
            "Under 2 SD is slight, 2 to 4 SD is clear, 4 SD or more is much.\n\n"
            + "\n".join(lines) + f"\n\n{OUTPUT_RULES}")


def rules_prompt(scores, anchors, low, version=1):
    if low:
        scores = scores.drop(UNRELIABLE)
    lines = []
    for family in scores.sort_values(ascending=False).index:
        noun, _, up, down = PHRASES[family]
        lines.append(f"- {noun}: {anchors[family]:+.1f} SD (positive means {up}, negative means {down})")
    if version == 1:
        timing = " or ".join(PHRASES[f][0] for f in TIMING if f in scores.index)
        rule = f"If {timing} is past 1 SD in either direction, include it among the properties you describe.\n\n"
    else:
        rule = (f"If {PHRASES[TIMING2][0]} is past {TIMING2_SD} SD in either direction, describe it, "
                "in place of the least different property you would otherwise describe.\n\n")
    return ("Below are the properties of one speech clip, ordered by how much they differ from this speaker's "
            "usual voice, most different first. Each is in standard deviations (SD) from the speaker's regular speech.\n"
            "Between -1 and +1 SD is close to usual, so do not describe it as a change. "
            "Under 2 SD is slight, 2 to 4 SD is clear, 4 SD or more is much.\n"
            + rule
            + "\n".join(lines) + f"\n\n{OUTPUT_RULES}")


def make_prompt(system, row, columns, scores, anchors, low, z_row=None):
    if system == "b2":
        return b2_prompt(row, columns)
    if system == "b2z":
        return b2z_prompt(z_row, columns)
    if system == "main_rules":
        return rules_prompt(scores, anchors, low)
    if system == "main_rules2":
        return rules_prompt(scores, anchors, low, version=2)
    if system == "main_rules3":
        return main_prompt(scores, anchors, chosen=rules3_families(scores, anchors, low))
    return main_prompt(scores, anchors, SHOWN[system])


def pick_clips(df, split, limit):
    if split == "dev":
        clips = eval_clips(df)
    else:
        regular_text = set(df[df.label == "regular"].text_id)
        style = df[(df.split == split) & df.label.isin(EXPECTED) & df.text_id.isin(regular_text)]
        emotion = df[(df.split == split) & (df.tier == "emotion")]
        clips = pd.concat([style.sample(frac=1, random_state=6975), emotion.sample(frac=1, random_state=6975)])
    if limit:
        style_part = clips[clips.tier == "style"].head(limit - limit // 5)
        clips = pd.concat([style_part, clips[clips.tier == "emotion"].head(limit // 5)])
    return clips


def main(system, split, limit=None):
    df = load_features(include_test=(split == "test"))
    clips = pick_clips(df, split, limit)
    columns = feature_columns(df)
    z = z_scores(df, "speaker")
    scores = family_scores(z.loc[clips.index], families(columns), "mean")
    anchors = anchor_z(z.loc[clips.index])
    low = low_voicing(df)

    raw_path = OUT / "raw" / f"raw_{system}_{split}.jsonl"
    done = {}
    if raw_path.exists():
        for line in raw_path.read_text().splitlines():
            record = json.loads(line)
            done[(record["speaker"], record["clip"])] = record

    client = OpenAI(max_retries=6)
    with raw_path.open("a") as raw:
        for i in clips.index:
            row = df.loc[i]
            key = (row["speaker"], row["clip"])
            prompt = make_prompt(system, row, columns, scores.loc[i], anchors.loc[i], low[i], z.loc[i])
            if key in done and done[key]["prompt"] == prompt:
                continue
            reply = client.responses.create(model=MODEL, input=prompt, reasoning={"effort": "none"}, store=False)
            record = {"speaker": key[0], "clip": key[1], "model": MODEL, "prompt": prompt,
                      "summary": reply.output_text.strip(), "input_tokens": reply.usage.input_tokens,
                      "output_tokens": reply.usage.output_tokens}
            raw.write(json.dumps(record) + "\n")
            raw.flush()
            done[key] = record

    summaries = [" ".join(done[(df.loc[i, "speaker"], df.loc[i, "clip"])]["summary"].split()) for i in clips.index]
    out = clips[["speaker", "clip", "tier", "label"]].assign(summary=summaries)
    name = system if split == "dev" else f"{system}_{split}"
    out.to_csv(OUT / f"summaries_{name}.csv", index=False)
    tokens_in = sum(done[k]["input_tokens"] for k in zip(out["speaker"], out["clip"]))
    tokens_out = sum(done[k]["output_tokens"] for k in zip(out["speaker"], out["clip"]))
    print(f"wrote {len(out)} summaries to summaries_{name}.csv; tokens in {tokens_in}, out {tokens_out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None)
