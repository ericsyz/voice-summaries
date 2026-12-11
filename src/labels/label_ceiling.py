"""How much style information is in the features themselves, with no summary in between?

Trains logistic regression on train speakers' style clips (speaker-relative z) and scores it
on the 600 dev style clips. A rough ceiling for label recovery: if a classifier that sees the
numbers directly cannot separate two styles, a 3-claim summary will not either.
Inputs: the 11 anchor z values (what summaries are built from) or all 88 z values.
Writes results/label_ceiling.csv and results/label_ceiling_confusion_<input>.csv. No API calls.
Usage: python -m src.labels.label_ceiling          (dev)
       python -m src.labels.label_ceiling test     (final: same model, scored on the 22 test speakers)
"""
import sys

import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.features.selection_tables import OUT, eval_rows
from src.voicelib import EXPECTED, anchor_z, feature_columns, load_features, z_scores


def main(split="dev"):
    df = load_features(include_test=(split == "test"))
    z = z_scores(df, "speaker")
    regular_text = set(df[df.label == "regular"].text_id)
    train = df[(df.split == "train") & df.label.isin(EXPECTED) & df.text_id.isin(regular_text)]
    dev = eval_rows(df) if split == "dev" else df[(df.split == split) & df.label.isin(EXPECTED) & df.text_id.isin(regular_text)]
    suffix = "" if split == "dev" else f"_{split}"
    inputs = {"anchors_11": anchor_z(z), "all_88": z[feature_columns(df)]}

    rows = []
    for name, x in inputs.items():
        model = LogisticRegression(max_iter=5000).fit(x.loc[train.index], train.label)
        guess = pd.Series(model.predict(x.loc[dev.index]), index=dev.index)
        right = guess == dev.label
        rows.append({"input": name, "train_clips": len(train), "dev_clips": len(dev),
                     "accuracy": round(100 * right.mean(), 1),
                     **{label: round(100 * right[dev.label == label].mean(), 1) for label in EXPECTED}})
        pd.crosstab(dev.label, guess).to_csv(OUT / f"label_ceiling_confusion_{name}{suffix}.csv")
    table = pd.DataFrame(rows)
    table.to_csv(OUT / f"label_ceiling{suffix}.csv", index=False)
    print(table.to_string(index=False))
    for name in inputs:
        print(f"\n{name} confusion (rows true, columns guessed):")
        print(pd.read_csv(OUT / f"label_ceiling_confusion_{name}{suffix}.csv", index_col=0).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:2])
