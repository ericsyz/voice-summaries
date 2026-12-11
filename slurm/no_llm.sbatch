#!/bin/bash
# Step 2. Everything that needs no API calls: Tables 1-2, diagnostics, B1 on dev, checker tests, direction rule, size bands, voicing check, logistic-regression upper bound on dev.
# Submit from the repo root: sbatch slurm/no_llm.sbatch. Needs OPENAI_API_KEY in the environment (except
# extract and no_llm). Safe to resubmit: every API reply is cached in results/raw/ and skipped on rerun.
#SBATCH -A edu
#SBATCH -p edu1,free
#SBATCH --qos=free
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH -J no_llm
#SBATCH -o slurm/logs/no_llm_%j.out
set -e
PY=${PY:-/insomnia001/depts/edu/users/esz2113/envs/voice-summaries/bin/python}
$PY selection_tables.py > /dev/null
$PY selection_diagnostics.py > /dev/null
$PY b1_template.py
$PY faithfulness.py b1
$PY summary_diversity.py b1
$PY test_faithfulness.py
$PY direction_rule_check.py
$PY band_stats.py
$PY voicing_check.py
$PY label_ceiling.py
echo finished
