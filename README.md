# Interpretable Text Summaries of Acoustic Parameters

COMS 6975 final project (Eric Zhou). Given the 88 eGeMAPSv02 features of a speech clip, write a short
plain-English summary of what stands out compared with the speaker's usual voice. Two questions:

1. **Faithfulness:** does each claim in the summary agree with the measurements?
2. **Label recovery:** can a separate model name the speaking style (or emotion) from the summary alone?

Data: the [EARS dataset](https://github.com/facebookresearch/ears_dataset) (107 speakers, 7 reading styles
and 22 emotions). Audio is never stored or sent anywhere; only extracted feature values are kept in
`features/` and sent to the API.

## Systems

| ID | Input | Writer |
|---|---|---|
| B1 | Top 3 of 11 feature families, ranked by mean \|z\| against the speaker's regular speech | Fixed phrases |
| B2 | All 88 raw feature values, no reference | LLM |
| B2z | All 88 features as z-scores against the speaker | LLM |
| main11 / main5 / Main | All 11 / top 5 / top 3 families, each with its anchor z | LLM |
| b1_rules, main_rules | B1 / main11 plus two rules: drop pitch and voice-quality claims when voicing is low; always include rate or pauses when past 1 SD | Fixed phrases / LLM |
| rules2, rules3 | Variants of the timing rule, tried on train only (both failed and were not used) | |

LLM: `gpt-5.4-mini-2026-03-17` through the OpenAI Responses API, no reasoning. B2 and Main share the same
output instructions (`llm_systems.OUTPUT_RULES`), so only the input differs.

## Setup

```
python -m venv env && source env/bin/activate      # Python 3.11
pip install -r requirements.txt
export OPENAI_API_KEY=...                          # from the environment, never committed
```

The Slurm scripts were written for Columbia's Insomnia cluster. Elsewhere, change the `#SBATCH` lines and
set `PY` to your Python, or run the commands inside each script by hand.

## Pipeline

Run from the repo root, in order. Every API reply is cached in `results/raw/`, so rerunning a step with the
committed caches makes no API calls and rewrites the same tables.

| Step | Script | What it does |
|---|---|---|
| 0 | `make_splits.py` | Speaker split 75 train / 10 dev / 22 test by gender (`splits.csv`, already committed) |
| 1 | `slurm/extract.sbatch` | Download each speaker, extract features with openSMILE, delete the audio (`features/`, already committed) |
| 2 | `slurm/no_llm.sbatch` | Tables 1-2, B1 on dev, checker tests, voicing check, logistic-regression upper bound |
| 3 | `slurm/train.sbatch` | Main, B1 and rule versions on train speakers (used to develop prompts and rules) |
| 4 | `slurm/dev.sbatch` | All dev results: B2, B2z, Main ablations, rule systems, label recovery, 5 guesser runs |
| 5 | `slurm/test.sbatch` | Final test run, once, with frozen systems: B1, B2, Main, b1_rules, main_rules |

The 22 test speakers are only loaded when a script is asked for split `test` or a system ending in `_test`
(`voicelib.load_features(include_test=True)`).

## Code

| File | Purpose |
|---|---|
| `voicelib.py` | 11 feature families and their anchor features, data loading, speaker-relative z-scores |
| `extract_features.py` | Download, extract eGeMAPSv02 functionals, delete audio |
| `selection_tables.py`, `selection_diagnostics.py` | Tables 1-2: does the expected family stand out for each style? |
| `direction_rule_check.py`, `band_stats.py` | Evidence for the anchor direction rule; how often z falls in each size band |
| `b1_template.py` | Baseline B1 |
| `voicing_check.py` | Low-voicing detector and the rule constants |
| `b1_rules.py` | B1 with rules, on any split |
| `llm_systems.py` | Prompts and API calls for B2, B2z and all Main variants |
| `faithfulness.py`, `test_faithfulness.py` | Rule-based claim parser and scorer, and its tests |
| `graded_faithfulness.py` | How wrong the wrong claims are (size words vs z) |
| `summary_diversity.py` | Distinct summaries per label, overlap between labels |
| `label_recovery.py` | Guesser: style or emotion from the summary alone |
| `label_noise.py` | Repeated guesser runs, and the numbers-only guesser (`anchors11`) |
| `label_ceiling.py` | Logistic regression on the same numbers, as an upper bound |
| `paired_runs.py`, `compare_systems.py` | Paired differences with speaker bootstrap CIs; side-by-side tables |
| `emotion_groups.py`, `error_analysis.py`, `egemaps_example.py` | Grouped emotion scoring, error tables, one worked example |

## Results

All numbers are in `docs/results_guide.md`; section 13 has the test results. CSV outputs are in `results/`,
named `<metric>_<system>[_<split>].csv` (no split suffix means dev). `results/handcheck_50.csv` is the
manual check of 50 parsed claims.
