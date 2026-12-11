"""Shared helpers: feature families, data loading, and reference z-scores."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent  # repo root; this file is src/voicelib.py
META = ["speaker", "clip", "tier", "label", "text_id"]


def _family_of(feature):
    """Map one eGeMAPSv02 functional to its perceptual family."""
    if feature.startswith("F0semitone"):
        if "Slope" in feature:
            return "pitch_dynamics"
        if "stddevNorm" in feature or "pctlrange" in feature:
            return "pitch_range"
        return "pitch_level"
    if feature == "equivalentSoundLevel_dBp":
        return "loudness_level"
    if feature.startswith("loudness_"):
        if "Slope" in feature or "stddevNorm" in feature or "pctlrange" in feature:
            return "loudness_variation"
        return "loudness_level"
    if feature in {"loudnessPeaksPerSec", "VoicedSegmentsPerSec",
                   "MeanVoicedSegmentLengthSec", "StddevVoicedSegmentLengthSec"}:
        return "rate"
    if "UnvoicedSegmentLength" in feature:
        return "pauses"
    if feature.startswith(("jitter", "shimmer", "HNR", "logRelF0")):
        return "voice_quality"
    if feature.startswith(("F1", "F2", "F3")):
        return "formants"
    if feature.startswith(("alphaRatio", "hammarberg", "slope")):
        return "spectral_balance"
    if feature.startswith(("spectralFlux", "mfcc")):
        return "timbre"
    raise ValueError(f"No family for feature: {feature}")


# Fixed before looking at aggregate results: style -> (family, expected sign).
EXPECTED = {
    "loud": ("loudness_level", 1),
    "whisper": ("loudness_level", -1),
    "highpitch": ("pitch_level", 1),
    "lowpitch": ("pitch_level", -1),
    "fast": ("rate", 1),
    "slow": ("rate", -1),
}

# The single feature used to check that each instruction moved the voice.
PROBE = {
    "loud": "loudness_sma3_amean",
    "whisper": "loudness_sma3_amean",
    "highpitch": "F0semitoneFrom27.5Hz_sma3nz_amean",
    "lowpitch": "F0semitoneFrom27.5Hz_sma3nz_amean",
    "fast": "loudnessPeaksPerSec",
    "slow": "loudnessPeaksPerSec",
}

# Family direction rule: each family's direction and size come from one named anchor
# feature. Members of a family can disagree (timbre, formants and voice quality are
# near 60% sign agreement), so a mean of signed z would follow whichever member is an
# outlier. Chosen on train speakers. Selection still ranks families by mean |z|.
ANCHOR = {
    "pitch_level": "F0semitoneFrom27.5Hz_sma3nz_amean",
    "pitch_range": "F0semitoneFrom27.5Hz_sma3nz_pctlrange0-2",
    "pitch_dynamics": "F0semitoneFrom27.5Hz_sma3nz_meanRisingSlope",
    "loudness_level": "loudness_sma3_amean",
    "loudness_variation": "loudness_sma3_pctlrange0-2",
    "rate": "loudnessPeaksPerSec",
    "pauses": "MeanUnvoicedSegmentLength",
    "voice_quality": "HNRdBACF_sma3nz_amean",
    "formants": "F1frequency_sma3nz_amean",
    "spectral_balance": "alphaRatioV_sma3nz_amean",
    "timbre": "spectralFlux_sma3_amean",
}

# Fixed wording for each family: (noun, verb, word when z > 0, word when z < 0).
PHRASES = {
    "pitch_level": ("pitch", "is", "higher", "lower"),
    "pitch_range": ("pitch range", "is", "wider", "narrower"),
    "pitch_dynamics": ("pitch movement", "is", "faster", "slower"),
    "loudness_level": ("loudness", "is", "higher", "lower"),
    "loudness_variation": ("loudness range", "is", "wider", "narrower"),
    "rate": ("speaking rate", "is", "faster", "slower"),
    "pauses": ("pauses", "are", "longer", "shorter"),
    "voice_quality": ("voice clarity", "is", "higher", "lower"),
    "formants": ("vowel resonance", "is", "higher", "lower"),
    "spectral_balance": ("brightness", "is", "higher", "lower"),
    "timbre": ("timbre change", "is", "faster", "slower"),
}

# Rough size words, from smallest to largest band.
SIZE_WORDS = {1: "somewhat", 2: "clearly", 3: "much"}


def size_band(abs_z):
    """Size band for |z|: 1 below 2 SD, 2 from 2 to 4 SD, 3 from 4 SD up."""
    return 1 if abs_z < 2 else 2 if abs_z < 4 else 3


def load_features(include_test=False):
    """Load extracted clips for train and dev speakers. Test speakers are read only with
    include_test=True, which only the final test runs pass (split "test" or a system name
    ending in "_test"). Norms (within-speaker SD) always come from train speakers."""
    splits = pd.read_csv(ROOT / "metadata" / "splits.csv")
    splits["split"] = splits.split.str.strip()
    allowed = splits[splits.split.isin(["train", "dev"] + (["test"] if include_test else []))]
    frames = []
    for row in allowed.itertuples():
        path = ROOT / "features" / f"{row.speaker}.csv"
        if path.exists():
            frames.append(pd.read_csv(path).assign(split=row.split, gender=row.gender))
    return pd.concat(frames, ignore_index=True)


def feature_columns(df):
    return [c for c in df.columns if c not in META + ["split", "gender"]]


def families(columns):
    return {c: _family_of(c) for c in columns}


def within_speaker_sd(train_regular, columns):
    """SD of regular clips around each speaker's own mean, pooled over train speakers."""
    residuals = train_regular[columns] - train_regular.groupby("speaker")[columns].transform("mean")
    dof = len(train_regular) - train_regular.speaker.nunique()
    return np.sqrt((residuals ** 2).sum() / dof)


def z_scores(df, reference):
    """Return z-scores for every clip against 'speaker', 'gender', or 'corpus' norms.

    Means and SDs for population norms use regular clips from train speakers only.
    The speaker reference leaves out regular clips with the same text as the target.
    """
    columns = feature_columns(df)
    regular = df[(df.tier == "style") & (df.label == "regular")]
    train_regular = regular[regular.split == "train"]

    if reference == "corpus":
        return (df[columns] - train_regular[columns].mean()) / train_regular[columns].std()

    if reference == "gender":
        known = train_regular[train_regular.gender.isin(["female", "male"])]
        means = known.groupby("gender")[columns].mean()
        sds = known.groupby("gender")[columns].std()
        out = pd.DataFrame(np.nan, index=df.index, columns=columns)
        for gender in means.index:
            rows = df.gender == gender
            out.loc[rows] = ((df.loc[rows, columns] - means.loc[gender]) / sds.loc[gender]).values
        return out

    if reference == "speaker":
        sd = within_speaker_sd(train_regular, columns)
        means = []
        by_speaker = {s: g for s, g in regular.groupby("speaker")}
        for row in df[["speaker", "text_id"]].itertuples():
            pool = by_speaker[row.speaker]
            means.append(pool.loc[pool.text_id != row.text_id, columns].mean().values)
        means = pd.DataFrame(means, index=df.index, columns=columns)
        return (df[columns] - means) / sd

    raise ValueError(f"Unknown reference: {reference}")


def family_scores(z, family_map, how):
    """Score each family per clip using the mean or the max of member |z| values."""
    groups = pd.Series(family_map)
    absolute = z.abs().T.groupby(groups)
    return (absolute.mean() if how == "mean" else absolute.max()).T


def anchor_z(z):
    """One signed z per family per clip, read from that family's anchor feature."""
    return pd.DataFrame({family: z[feature] for family, feature in ANCHOR.items()})
