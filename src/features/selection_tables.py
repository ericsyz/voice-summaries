"""Tables 1-2: no LLM involved. Evaluates dev speakers on texts shared with 'regular'.

Table 1 checks that each reading instruction moves the expected feature.
Table 2 checks how often salience selection surfaces the expected family.
"""
import numpy as np
import pandas as pd

from src.voicelib import EXPECTED, PROBE, ROOT, families, family_scores, feature_columns, load_features, z_scores

OUT = ROOT / "results"
BOOTSTRAPS = 2000


def speaker_ci(values_by_speaker):
    """95% bootstrap interval, resampling speakers because clips are not independent."""
    rng = np.random.default_rng(6975)
    values = np.asarray(values_by_speaker, dtype=float)
    draws = rng.choice(values, size=(BOOTSTRAPS, len(values))).mean(axis=1)
    return np.percentile(draws, [2.5, 97.5])


def eval_rows(df):
    """Dev clips in the six non-regular styles, limited to text the speaker also read normally."""
    regular_text = set(df[df.label == "regular"].text_id)
    return df[(df.split == "dev") & df.label.isin(EXPECTED) & df.text_id.isin(regular_text)]


def table_1(df, z):
    rows = []
    target = eval_rows(df)
    for style, feature in PROBE.items():
        sign = EXPECTED[style][1]
        clips = target[target.label == style]
        values = z.loc[clips.index, feature]
        by_speaker = values.groupby(clips.speaker).mean()
        low, high = speaker_ci(by_speaker)
        rows.append({
            "style": style,
            "probe_feature": feature,
            "expected_sign": "+" if sign > 0 else "-",
            "clips": len(clips),
            "mean_z": round(values.mean(), 2),
            "ci95_low": round(low, 2),
            "ci95_high": round(high, 2),
            "pct_right_direction": round(100 * (np.sign(values) == sign).mean(), 1),
            "pct_beyond_1sd": round(100 * ((values * sign) > 1).mean(), 1),
        })
    return pd.DataFrame(rows)


def table_2(df, zs, family_map):
    rows = []
    target = eval_rows(df)
    for reference, z in zs.items():
        for how in ["mean", "max"]:
            scores = family_scores(z.loc[target.index], family_map, how)
            ranks = scores.rank(axis=1, ascending=False)
            for style, (family, sign) in EXPECTED.items():
                clips = target[target.label == style]
                members = [c for c, f in family_map.items() if f == family]
                direction = np.sign(z.loc[clips.index, members].mean(axis=1))
                top1 = (ranks.loc[clips.index, family] == 1)
                top3 = (ranks.loc[clips.index, family] <= 3)
                by_speaker = (top3 & (direction == sign)).groupby(clips.speaker).mean()
                low, high = speaker_ci(by_speaker)
                rows.append({
                    "reference": reference,
                    "family_score": how,
                    "style": style,
                    "hit_at_1": round(100 * top1.mean(), 1),
                    "hit_at_3": round(100 * top3.mean(), 1),
                    "hit_at_3_right_direction": round(100 * by_speaker.mean(), 1),
                    "ci95_low": round(100 * low, 1),
                    "ci95_high": round(100 * high, 1),
                })
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True)
    df = load_features()
    columns = feature_columns(df)
    family_map = families(columns)
    zs = {reference: z_scores(df, reference) for reference in ["speaker", "gender", "corpus"]}

    target = eval_rows(df)
    print(f"train speakers: {df[df.split == 'train'].speaker.nunique()}, "
          f"dev speakers: {target.speaker.nunique()}, eval clips: {len(target)}, "
          f"texts: {target.text_id.nunique()}, families: {len(set(family_map.values()))}")
    print(f"chance: hit@1 = {100 / len(set(family_map.values())):.1f}%, "
          f"hit@3 = {300 / len(set(family_map.values())):.1f}%\n")

    t1 = table_1(df, zs["speaker"])
    t2 = table_2(df, zs, family_map)
    t1.to_csv(OUT / "table1_instruction_check.csv", index=False)
    t2.to_csv(OUT / "table2_selection.csv", index=False)

    print(t1.to_string(index=False), "\n")
    print(t2.pivot_table(index=["reference", "family_score"],
                         values=["hit_at_1", "hit_at_3", "hit_at_3_right_direction"]).round(1).to_string(), "\n")
    print(t2.pivot_table(index="style", columns=["reference", "family_score"],
                         values="hit_at_3_right_direction").round(0).to_string())


if __name__ == "__main__":
    main()
