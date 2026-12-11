"""Download EARS speakers one at a time, extract eGeMAPSv02 functionals, delete the audio.

The full corpus does not fit on disk, so each archive is removed as soon as its
features are saved. Speakers that already have a feature file are skipped.

Usage: python -I extract_features.py <tmp_dir> <features_dir> p001 p002 ...
"""
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import opensmile
import pandas as pd

URL = "https://github.com/facebookresearch/ears_dataset/releases/download/dataset/{}.zip"

# Read-aloud clips only: style passages and emotion sentences.
CLIP = re.compile(
    r"^(?P<clip>(?P<kind>rainbow|sentences)_(?P<segment>\d+)_(?P<style>[a-z]+)"
    r"|emo_(?P<emotion>[a-z]+)_sentences)\.wav$"
)


def parse_clip(name):
    """Return clip metadata for a wanted file name, or None for anything else."""
    match = CLIP.match(name)
    if match is None:
        return None
    if match["emotion"]:
        return {"clip": match["clip"], "tier": "emotion", "label": match["emotion"], "text_id": match["clip"]}
    return {
        "clip": match["clip"],
        "tier": "style",
        "label": match["style"],
        "text_id": f"{match['kind']}_{match['segment']}",
    }


def process_speaker(speaker, tmp_root, features_dir, smile):
    out_path = features_dir / f"{speaker}.csv"
    if out_path.exists():
        return

    work = tmp_root / speaker
    work.mkdir(parents=True, exist_ok=True)
    try:
        archive = work / "audio.zip"
        started = time.time()
        subprocess.run(
            ["curl", "-sSL", "--fail", "--retry", "3", "-o", str(archive), URL.format(speaker)],
            check=True,
        )
        downloaded = time.time()

        rows = []
        with zipfile.ZipFile(archive) as zf:
            for name in zf.namelist():
                base = name.rsplit("/", 1)[-1]
                meta = parse_clip(base)
                if meta is None:
                    continue
                # Write to a path we choose, never one taken from the archive.
                wav = work / "clip.wav"
                with zf.open(name) as src, open(wav, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                values = smile.process_file(str(wav)).iloc[0].to_dict()
                rows.append({"speaker": speaker, **meta, **values})

        if not rows:
            raise RuntimeError(f"{speaker}: no matching clips in archive")
        pd.DataFrame(rows).sort_values("clip").to_csv(out_path, index=False)
        print(
            f"{speaker}: {len(rows)} clips, download {downloaded - started:.0f}s, "
            f"extract {time.time() - downloaded:.0f}s",
            flush=True,
        )
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main():
    tmp_root, features_dir = Path(sys.argv[1]), Path(sys.argv[2])
    features_dir.mkdir(parents=True, exist_ok=True)
    smile = opensmile.Smile(
        feature_set=opensmile.FeatureSet.eGeMAPSv02,
        feature_level=opensmile.FeatureLevel.Functionals,
    )
    for speaker in sys.argv[3:]:
        process_speaker(speaker, tmp_root, features_dir, smile)


if __name__ == "__main__":
    main()
