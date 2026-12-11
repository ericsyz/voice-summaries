"""How often anchor z falls in each size band on dev, and which family ranks B1 draws its claims from.

Bands: |z| <= 1 no change, 1-2 slight, 2-4 clear, 4 and up much.
Writes results/band_stats.csv and results/b1_claim_ranks.csv. No API calls.
Usage: python -m src.features.band_stats
"""
import numpy as np
import pandas as pd

from src.systems.b1_template import eval_clips
from src.features.selection_tables import OUT
from src.voicelib import anchor_z, families, family_scores, feature_columns, load_features, z_scores

K = 3
BANDS = ["no change (|z| <= 1)", "slight (1-2)", "clear (2-4)", "much (4+)"]


def band(abs_z):
    return pd.cut(abs_z, [0, 1, 2, 4, np.inf], labels=BANDS, include_lowest=True)


def main():
    df = load_features()
    clips = eval_clips(df)
    z = z_scores(df, "speaker").loc[clips.index]
    scores = family_scores(z, families(feature_columns(df)), "mean")
    anchors = anchor_z(z)
    ranks = scores.rank(axis=1, ascending=False, method="first").astype(int)

    long = anchors.stack().rename("z").reset_index()
    long.columns = ["clip_index", "family", "z"]
    long["rank"] = [ranks.loc[i, f] for i, f in zip(long.clip_index, long.family)]
    long["tier"] = clips.tier.reindex(long.clip_index).values
    long["band"] = band(long.z.abs())

    rows = []
    for tier in ["style", "emotion"]:
        for name, part in [("top 3 families", long[(long.tier == tier) & (long["rank"] <= K)]),
                           ("all 11 families", long[long.tier == tier])]:
            counts = part.band.value_counts().reindex(BANDS)
            for b, n in counts.items():
                rows.append({"tier": tier, "families": name, "band": b, "n": int(n),
                             "percent": round(100 * n / counts.sum(), 1)})
    pd.DataFrame(rows).to_csv(OUT / "band_stats.csv", index=False)

    # B1 walks down the ranking until it has 3 families past 1 SD, so some claims come from rank 4 or lower.
    claims = pd.read_csv(OUT / "claims_b1.csv")
    key = df.reset_index().set_index(["speaker", "clip"])["index"]
    idx = key.reindex(pd.MultiIndex.from_frame(claims[["speaker", "clip"]])).values
    claims["rank"] = [ranks.loc[i, f] for i, f in zip(idx, claims.family)]
    out = claims.groupby(["tier", "rank"]).size().rename("claims").reset_index()
    out.to_csv(OUT / "b1_claim_ranks.csv", index=False)

    print(pd.DataFrame(rows).pivot_table(index="band", columns=["tier", "families"], values="percent", sort=False))
    print(out.pivot_table(index="rank", columns="tier", values="claims", fill_value=0))


if __name__ == "__main__":
    main()
