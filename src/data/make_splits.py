"""Create a fixed 70/10/20 speaker-disjoint split of EARS, stratified by gender.

Usage: python -m src.data.make_splits <speaker_statistics.json> <output.csv>
"""
import csv
import json
import random
import sys
from collections import defaultdict

SEED = 6975
FRACTIONS = {"train": 0.7, "dev": 0.1}  # the remainder is test


def main(stats_path, out_path):
    with open(stats_path) as f:
        stats = json.load(f)

    by_gender = defaultdict(list)
    for speaker, info in sorted(stats.items()):
        by_gender[info["gender"]].append(speaker)

    rng = random.Random(SEED)
    rows = []
    for gender, speakers in sorted(by_gender.items()):
        rng.shuffle(speakers)
        n_train = round(len(speakers) * FRACTIONS["train"])
        n_dev = round(len(speakers) * FRACTIONS["dev"])
        for i, speaker in enumerate(speakers):
            split = "train" if i < n_train else "dev" if i < n_train + n_dev else "test"
            rows.append({"speaker": speaker, "gender": gender, "split": split})

    rows.sort(key=lambda r: r["speaker"])
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["speaker", "gender", "split"])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
