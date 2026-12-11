"""Evidence for the family direction rule in voicelib.ANCHOR.

The rule comparison uses train speakers only. The Table 2 sensitivity uses dev speakers and
was run after the rule was chosen, to show whether the rule changes the reported numbers.
"""
import numpy as np
import pandas as pd

from src.features.selection_tables import OUT, eval_rows
from src.voicelib import ANCHOR, EXPECTED, anchor_z, families, family_scores, feature_columns, load_features, z_scores


def main():
    df = load_features()
    columns = feature_columns(df)
    family_map = families(columns)
    groups = pd.Series(family_map)
    z = z_scores(df, "speaker")

    regular_text = set(df[df.label == "regular"].text_id)
    train = df[(df.split == "train") & df.label.isin(EXPECTED) & df.text_id.isin(regular_text)]
    zt = z.loc[train.index]
    selection = family_scores(zt, family_map, "mean")
    top3 = selection.rank(axis=1, ascending=False) <= 3
    rules = {"signed_mean": zt.T.groupby(groups).mean().T,
             "signed_median": zt.T.groupby(groups).median().T,
             "anchor": anchor_z(zt)[selection.columns]}

    rows = []
    for rule, values in rules.items():
        row = {"rule": rule}
        for style, (family, sign) in EXPECTED.items():
            row[f"{style}_expected_past_1sd"] = round(100 * ((values.loc[train.label == style, family] * sign) > 1).mean(), 1)
        row["top3_slots_past_1sd"] = round(100 * ((values.abs() > 1) & top3).values.sum() / top3.values.sum(), 1)
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "direction_rule_train.csv", index=False)
    print(table.T.to_string(), "\n")

    rows = []
    for family in selection.columns:
        members = [c for c in columns if family_map[c] == family]
        positive = (zt[members] > 0).mean(axis=1)
        signed = rules["signed_mean"][family]
        correlations = {c: np.corrcoef(zt[c], signed)[0, 1] for c in members}
        strongest = max(correlations, key=correlations.get)
        rows.append({"family": family, "members": len(members),
                     "mean_sign_agreement": round(np.maximum(positive, 1 - positive).mean(), 2),
                     "strongest_member_of_signed_mean": strongest, "its_correlation": round(correlations[strongest], 2),
                     "anchor": ANCHOR[family], "anchor_correlation": round(correlations[ANCHOR[family]], 2)})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "direction_family_agreement_train.csv", index=False)
    print(table.to_string(index=False), "\n")

    target = eval_rows(df)
    ranks = family_scores(z.loc[target.index], family_map, "mean").rank(axis=1, ascending=False)
    anchors = anchor_z(z.loc[target.index])
    rows = []
    for style, (family, sign) in EXPECTED.items():
        clips = target[target.label == style]
        members = [c for c, f in family_map.items() if f == family]
        in_top3 = ranks.loc[clips.index, family] <= 3
        by_mean = np.sign(z.loc[clips.index, members].mean(axis=1)) == sign
        by_anchor = np.sign(anchors.loc[clips.index, family]) == sign
        rows.append({"style": style, "hit_at_3": round(100 * in_top3.mean(), 1),
                     "right_direction_signed_mean": round(100 * (in_top3 & by_mean).mean(), 1),
                     "right_direction_anchor": round(100 * (in_top3 & by_anchor).mean(), 1)})
    table = pd.DataFrame(rows)
    table.loc[len(table)] = ["overall", *table.iloc[:, 1:].mean().round(1)]
    table.to_csv(OUT / "table2_direction_sensitivity.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
