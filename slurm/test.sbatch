#!/bin/bash
# Step 5. Final test run on the 22 test speakers, run once with frozen systems: B1, B2, Main, b1_rules, main_rules. Scoring, 3 guesser runs, paired differences, logistic-regression upper bound, comparison table.
# Submit from the repo root: sbatch slurm/test.sbatch. Needs OPENAI_API_KEY in the environment (except
# extract and no_llm). Safe to resubmit: every API reply is cached in results/raw/ and skipped on rerun.
#SBATCH -A edu
#SBATCH -p edu1,free
#SBATCH --qos=free
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH -J test
#SBATCH -o slurm/logs/test_%j.out
set -e
PY=${PY:-/insomnia001/depts/edu/users/esz2113/envs/voice-summaries/bin/python}
$PY -m src.systems.b1_rules test b1
$PY -m src.systems.b1_rules test b1_rules
for system in main main_rules b2; do
    $PY -m src.systems.llm_systems $system test
done
for system in b1 b1_rules main main_rules b2; do
    $PY -m src.evaluation.faithfulness ${system}_test
    $PY -m src.evaluation.summary_diversity ${system}_test
done
$PY -m src.labels.label_noise --runs 3 b1_test main_test b1_rules_test main_rules_test b2_test
$PY -m src.labels.label_recovery b1_test main_test b1_rules_test main_rules_test b2_test
$PY -m src.evaluation.paired_runs test main_test b1_test main_rules_test b1_rules_test main_rules_test main_test main_rules_test b1_test b1_rules_test b1_test
$PY -m src.evaluation.paired_runs test_b2 main_test b2_test main_rules_test b2_test b1_test b2_test
$PY -m src.labels.label_ceiling test
$PY -m src.evaluation.compare_systems test b1_test main_test b1_rules_test main_rules_test
echo finished
