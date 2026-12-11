#!/bin/bash
# Step 4. Dev speakers (all reported dev numbers): B2, B2z, Main and its k ablations, rule systems, scoring, label recovery, 5 guesser runs, numbers-only guesser, error analysis, comparison tables. Needs no_llm first (B1 dev).
# Submit from the repo root: sbatch slurm/dev.sbatch. Needs OPENAI_API_KEY in the environment (except
# extract and no_llm). Safe to resubmit: every API reply is cached in results/raw/ and skipped on rerun.
#SBATCH -A edu
#SBATCH -p edu1,free
#SBATCH --qos=free
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH -J dev
#SBATCH -o slurm/logs/dev_%j.out
set -e
PY=${PY:-/insomnia001/depts/edu/users/esz2113/envs/voice-summaries/bin/python}
$PY b1_rules.py dev b1_rules
for system in b2 b2z main main5 main11 main_rules; do
    $PY llm_systems.py $system dev
done
for system in b1_rules b2 b2z main main5 main11 main_rules; do
    $PY faithfulness.py $system
    $PY summary_diversity.py $system
done
$PY label_recovery.py b1 b2 b2z main main5 main11 b1_rules main_rules
$PY label_noise.py b1 b2 b2z main11 main b1_rules main_rules anchors11
$PY emotion_groups.py b1 b2 main
$PY error_analysis.py b1 b2 main
$PY egemaps_example.py
$PY graded_faithfulness.py b1 main main5 main11
$PY graded_faithfulness.py b1 b2 b2z main main11 b1_rules main_rules
$PY compare_systems.py k b1 main main5 main11
$PY compare_systems.py rules b1 b1_rules main main11 main_rules
$PY compare_systems.py ladder b2 b2z main11 main b1
echo finished
