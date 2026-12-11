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
| 0 | `src/data/make_splits.py` | Speaker split 75 train / 10 dev / 22 test by gender (`metadata/splits.csv`, already committed) |
| 1 | `slurm/extract.sbatch` | Download each speaker, extract features with openSMILE, delete the audio (`features/`, already committed) |
| 2 | `slurm/no_llm.sbatch` | Tables 1-2, B1 on dev, checker tests, voicing check, logistic-regression upper bound |
| 3 | `slurm/train.sbatch` | Main, B1 and rule versions on train speakers (used to develop prompts and rules) |
| 4 | `slurm/dev.sbatch` | All dev results: B2, B2z, Main ablations, rule systems, label recovery, 5 guesser runs |
| 5 | `slurm/test.sbatch` | Final test run, once, with frozen systems: B1, B2, Main, b1_rules, main_rules |

The 22 test speakers are only loaded when a script is asked for split `test` or a system ending in `_test`
(`voicelib.load_features(include_test=True)`).

## Layout

```
src/
  voicelib.py        11 feature families and their anchor features, data loading, speaker-relative z-scores
  data/              make_splits (speaker split), extract_features (download, extract eGeMAPSv02, delete audio)
  features/          analyses of the features themselves, no LLM
    selection_tables, selection_diagnostics   Tables 1-2: does the expected family stand out for each style?
    direction_rule_check, band_stats          evidence for the anchor direction rule; size bands
    voicing_check                             low-voicing detector and the rule constants
    egemaps_example                           one worked example
  systems/           summary writers
    b1_template, b1_rules                     B1, with and without rules
    llm_systems                               prompts and API calls for B2, B2z and all Main variants
  evaluation/        scoring the summaries
    faithfulness, test_faithfulness           rule-based claim parser and scorer, and its tests
    graded_faithfulness, error_analysis       how wrong the wrong claims are; error tables
    summary_diversity                         distinct summaries per label, overlap between labels
    compare_systems, paired_runs              side-by-side tables; paired differences with speaker bootstrap CIs
  labels/            label recovery
    label_recovery                            guesser: style or emotion from the summary alone
    label_noise                               repeated guesser runs, and the numbers-only guesser (anchors11)
    label_ceiling                             logistic regression on the same numbers, as an upper bound
    emotion_groups                            emotion recovery scored by arousal/valence groups
slurm/               the pipeline, one script per step
metadata/            EARS transcripts and speaker statistics, our split (splits.csv), extracted speaker list
features/            extracted features, one CSV per speaker
results/             all outputs; results/raw/ holds every cached API reply
docs/                results guide (all numbers) and label recovery tables
```

Run any script from the repo root as a module, e.g. `python -m src.evaluation.faithfulness main` or
`python -m src.systems.llm_systems main dev`. The usage line at the top of each file gives its arguments.

## Results

All numbers are in `docs/results_guide.md`; section 13 has the test results. CSV outputs are in `results/`,
named `<metric>_<system>[_<split>].csv` (no split suffix means dev). `results/handcheck_50.csv` is the
manual check of 50 parsed claims.
