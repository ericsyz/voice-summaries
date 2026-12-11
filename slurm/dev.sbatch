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
$PY -m src.systems.b1_rules dev b1_rules
for system in b2 b2z main main5 main11 main_rules; do
    $PY -m src.systems.llm_systems $system dev
done
for system in b1_rules b2 b2z main main5 main11 main_rules; do
    $PY -m src.evaluation.faithfulness $system
    $PY -m src.evaluation.summary_diversity $system
done
$PY -m src.labels.label_recovery b1 b2 b2z main main5 main11 b1_rules main_rules
$PY -m src.labels.label_noise b1 b2 b2z main11 main b1_rules main_rules anchors11
$PY -m src.labels.emotion_groups b1 b2 main
$PY -m src.evaluation.error_analysis b1 b2 main
$PY -m src.features.egemaps_example
$PY -m src.evaluation.graded_faithfulness b1 main main5 main11
$PY -m src.evaluation.graded_faithfulness b1 b2 b2z main main11 b1_rules main_rules
$PY -m src.evaluation.compare_systems k b1 main main5 main11
$PY -m src.evaluation.compare_systems rules b1 b1_rules main main11 main_rules
$PY -m src.evaluation.compare_systems ladder b2 b2z main11 main b1
echo finished
