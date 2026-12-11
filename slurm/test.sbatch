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
$PY b1_rules.py test b1
$PY b1_rules.py test b1_rules
for system in main main_rules b2; do
    $PY llm_systems.py $system test
done
for system in b1 b1_rules main main_rules b2; do
    $PY faithfulness.py ${system}_test
    $PY summary_diversity.py ${system}_test
done
$PY label_noise.py --runs 3 b1_test main_test b1_rules_test main_rules_test b2_test
$PY label_recovery.py b1_test main_test b1_rules_test main_rules_test b2_test
$PY paired_runs.py test main_test b1_test main_rules_test b1_rules_test main_rules_test main_test main_rules_test b1_test b1_rules_test b1_test
$PY paired_runs.py test_b2 main_test b2_test main_rules_test b2_test b1_test b2_test
$PY label_ceiling.py test
$PY compare_systems.py test b1_test main_test b1_rules_test main_rules_test
echo finished
