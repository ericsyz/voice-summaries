#!/bin/bash
# Step 3. Train speakers (prompt and rule development): Main, B1, and the three rule versions, scoring, label recovery, 5 guesser runs for the rules3 decision, comparison tables.
# Submit from the repo root: sbatch slurm/train.sbatch. Needs OPENAI_API_KEY in the environment (except
# extract and no_llm). Safe to resubmit: every API reply is cached in results/raw/ and skipped on rerun.
#SBATCH -A edu
#SBATCH -p edu1,free
#SBATCH --qos=free
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH --time=08:00:00
#SBATCH -J train
#SBATCH -o slurm/logs/train_%j.out
set -e
PY=${PY:-/insomnia001/depts/edu/users/esz2113/envs/voice-summaries/bin/python}
for system in b1 b1_rules b1_rules2 b1_rules3; do
    $PY -m src.systems.b1_rules train $system
done
for system in main main_rules main_rules2 main_rules3; do
    $PY -m src.systems.llm_systems $system train
done
for system in b1 b1_rules b1_rules2 b1_rules3 main main_rules main_rules2 main_rules3; do
    $PY -m src.evaluation.faithfulness ${system}_train
    $PY -m src.evaluation.summary_diversity ${system}_train
done
$PY -m src.labels.label_recovery b1_train b1_rules_train b1_rules2_train b1_rules3_train main_train main_rules_train main_rules2_train main_rules3_train
$PY -m src.labels.label_noise main_train main_rules_train b1_rules_train main_rules3_train b1_rules3_train
$PY -m src.evaluation.compare_systems rules_train main_train b1_rules_train main_rules_train
$PY -m src.evaluation.compare_systems rules2_train b1_train main_train b1_rules_train main_rules_train b1_rules2_train main_rules2_train
$PY -m src.evaluation.compare_systems rules3_train b1_train main_train b1_rules_train main_rules_train b1_rules2_train main_rules2_train b1_rules3_train main_rules3_train
echo finished
