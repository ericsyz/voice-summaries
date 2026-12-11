#!/bin/bash
# Step 1. Download EARS speakers, extract eGeMAPSv02 features into features/, delete the audio. With no arguments: the 31 train/dev speakers used here and the 22 test speakers. Or pass speaker IDs: sbatch slurm/extract.sbatch p001 p002
# Submit from the repo root: sbatch slurm/extract.sbatch. Needs OPENAI_API_KEY in the environment (except
# extract and no_llm). Safe to resubmit: every API reply is cached in results/raw/ and skipped on rerun.
#SBATCH -A edu
#SBATCH -p edu1,free
#SBATCH --qos=free
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH -J extract
#SBATCH -o slurm/logs/extract_%j.out
set -e
PY=${PY:-/insomnia001/depts/edu/users/esz2113/envs/voice-summaries/bin/python}
TMP=${TMP:-$PWD/tmp_audio}
mkdir -p "$TMP"
SPEAKERS="$*"
if [ -z "$SPEAKERS" ]; then
    SPEAKERS="p001 $(cat metadata/midterm_speakers.txt) $(awk -F, '$3 == "test" {print $1}' metadata/splits.csv)"
fi
$PY -I src/data/extract_features.py "$TMP" features $SPEAKERS
rmdir "$TMP" 2>/dev/null || true
echo finished
