"""Can a voiced-fraction check find clips whose pitch and pause values are broken? Usage: python -m src.features.voicing_check

eGeMAPS has no voiced-fraction feature, so it is estimated as
    voiced fraction = VoicedSegmentsPerSec * MeanVoicedSegmentLengthSec
(voiced stretches per second times their mean length = share of time that is voiced),
then divided by the speaker's median over their regular clips ("relative": 1.0 = usual).

Whispered speech has almost no voicing, so the pitch tracker reads noise (pitch z of +10)
and every whispered stretch counts as an "unvoiced segment" (pauses z of +4). The check
marks a clip as low-voicing when relative voiced fraction <= THRESHOLD, and then pitch,
pitch range, pitch movement, voice clarity and pauses are not to be trusted.

THRESHOLD was chosen on train speakers only. Train cuts from 0.4 to 0.6 all catch about 99%
of whispered clips with a broken pitch reading (|pitch z| > 4) and flag 1 to 6 of the 1743
other train clips. Above 0.6 it starts flagging emotion clips that are merely slow or
hesitant (sadness, confusion, fear), where long pauses are real, so 0.5 is the middle of
that flat range. Dev is reported once with the threshold fixed.
Writes results/voicing_by_label.csv and results/voicing_check.csv. No API calls.
"""
import pandas as pd

from src.features.selection_tables import OUT
from src.voicelib import anchor_z, load_features, z_scores

THRESHOLD = 0.5
# Rules used by b1_rules.py and llm_systems.py (main_rules):
# 1. low voicing: these families are dropped, since their readings are not trustworthy.
UNRELIABLE = ["pitch_level", "pitch_range", "pitch_dynamics", "voice_quality", "pauses"]
# 2. otherwise: these are always included when their anchor is past 1 SD.
TIMING = ["rate", "pauses"]
# rules2 (b1_rules2, main_rules2), changed after the train results of the rules above:
# only speaking rate, only past 2 SD, and it takes the last of the 3 slots instead of going first.
TIMING2 = "rate"
TIMING2_SD = 2
# rules3 (b1_rules3, main_rules3), last version, changed after the rules2 train results: speaking rate
# only, past 1.5 SD (train: 73% of fast clips, 13% of lowpitch), takes the 3rd slot; Main gets only
# the top 3 families again (all 11 led to "voice clarity lower" on lowpitch, guessed whisper).
TIMING3_SD = 1.5
CUTS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]


def voiced_fraction(df):
    """Voiced fraction relative to the speaker's regular clips (1.0 = usual)."""
    absolute = df.VoicedSegmentsPerSec * df.MeanVoicedSegmentLengthSec
    regular = absolute[df.label == "regular"].groupby(df.speaker).median()
    return absolute / df.speaker.map(regular)


def low_voicing(df):
    return voiced_fraction(df) <= THRESHOLD


def main():
    df = load_features()
    vf = voiced_fraction(df)
    pitch_z = anchor_z(z_scores(df, "speaker"))["pitch_level"]

    by_label = pd.DataFrame({"split": df.split, "label": df.label, "vf": vf}).groupby(["label", "split"]).vf.median()
    by_label.round(3).unstack().to_csv(OUT / "voicing_by_label.csv")

    rows = []
    for cut in CUTS:
        for split in ["train", "dev"]:
            clips = df[(df.split == split) & (df.label != "regular")]
            flagged = vf.loc[clips.index] <= cut
            whisper = clips.label == "whisper"
            broken = pitch_z.loc[clips.index].abs() > 4
            rows.append({"cut": cut, "split": split,
                         "whisper_flagged": round(100 * flagged[whisper].mean(), 1),
                         "whisper_broken_pitch_caught": round(100 * flagged[whisper & broken].mean(), 1),
                         "other_clips_flagged": int(flagged[~whisper].sum()), "other_clips": int((~whisper).sum())})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "voicing_check.csv", index=False)

    print("Median relative voiced fraction by label:")
    print(by_label.round(2).unstack().to_string())
    print(f"\nCuts (THRESHOLD = {THRESHOLD}, chosen on train):")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
