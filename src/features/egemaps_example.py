"""One worked eGeMAPS example for the report (the TA asked for one).

Takes one dev speaker reading the same text in regular and loud style, and writes
results/egemaps_example.csv: every one of the 88 features with its family, both raw values,
and the loud clip's speaker-relative z. Also prints the loud clip's family scores, anchors,
and the B1, B2 and Main summaries for it.
"""
import pandas as pd

from src.features.selection_tables import OUT
from src.voicelib import anchor_z, families, family_scores, feature_columns, load_features, z_scores

SPEAKER, TEXT = "p020", "rainbow_01"


def main():
    df = load_features()
    columns = feature_columns(df)
    z = z_scores(df, "speaker")
    rows = df[(df.speaker == SPEAKER) & (df.text_id == TEXT) & df.label.isin(["regular", "loud"])]
    regular, loud = rows[rows.label == "regular"].index[0], rows[rows.label == "loud"].index[0]

    family_of = families(columns)
    table = pd.DataFrame({"feature": columns, "family": [family_of[c] for c in columns],
                          "regular": df.loc[regular, columns].values.astype(float).round(4),
                          "loud": df.loc[loud, columns].values.astype(float).round(4),
                          "loud_z_vs_speaker": z.loc[loud, columns].values.astype(float).round(2)})
    table.to_csv(OUT / "egemaps_example.csv", index=False)

    scores = family_scores(z.loc[[loud]], family_of, "mean").iloc[0]
    anchors = anchor_z(z.loc[[loud]]).iloc[0]
    print(pd.DataFrame({"mean_abs_z": scores.round(2), "anchor_z": anchors.round(2)})
          .sort_values("mean_abs_z", ascending=False).to_string())
    clip = df.loc[loud, "clip"]
    for system in ["b1", "b2", "main"]:
        s = pd.read_csv(OUT / f"summaries_{system}.csv")
        summary = s[(s["speaker"] == SPEAKER) & (s["clip"] == clip)].summary.iloc[0]
        print(f"\n{system}: {summary}")


if __name__ == "__main__":
    main()
