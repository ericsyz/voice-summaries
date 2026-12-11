# Results guide (dev 2026-11-08 to 2026-12-10, test 2026-12-11)

Running notes kept during the project, in date order. Sections 1-11 were written for the midterm,
section 12 has the final dev/train experiments, and section 13 the test results. Job scripts named
here (`slurm/run_*.sbatch`, `slurm/after_*.sbatch`) were later merged into `slurm/no_llm.sbatch`,
`train.sbatch`, `dev.sbatch` and `test.sbatch`, and API caches moved to `results/raw/`. Python scripts were later moved into `src/` subfolders
(run as `python -m src.<folder>.<script>`, see README).

Notes and numbers for writing the midterm. Not report text. All results are on the 10 dev
speakers. Test speakers were never read. Full label recovery tables, with confusion matrices, are in
`docs/label_recovery_tables.md`. The key numbers are in section 5b.

## 1. What the midterm needs, and where it comes from

| Rubric item | Source |
|---|---|
| Introduction, related work, approach | Eric writes. Facts in sections 7 and 8. |
| Baseline performance | B1 and B2, sections 2-4 |
| At least one extension | Main = LLM + Extension 1 (family salience + speaker z-scores), sections 2-4 |
| Tables with numbers | Tables 1-2 in `results/table1_instruction_check.csv`, `results/table2_selection.csv`, plus sections 3-5b here |
| Error analysis | Section 4, plus the 50-claim hand check (section 6) |
| Open questions | Section 9 |

Headline (dev): faithfulness B1 100 / B2 30.9 / Main 98.9 (style). Style label recovery
B1 50.3 / B2 18.7 / Main 49.8, chance 16.7. Emotion label recovery 5.7 / 1.3 / 6.1, chance 4.3. Emotion
arousal (2 groups, NRC VAD) 63.5 / 49.6 / 64.3, chance about 51. Valence at chance for all.

Story: B1 (template), then B2 (naive LLM, all 88 raw features), then Main (LLM given
the selected families with speaker-relative z). B3 (audio model) is planned for the final.

## 2. Systems as run

| System | Input | Model |
|---|---|---|
| B1 | Top families by mean \|z\| (speaker reference), anchor past 1 SD, fixed phrases, k = 3 | none |
| B2 | All 88 raw feature names and values, no reference | gpt-5.4-mini-2026-03-17 |
| Main | Top 3 families by mean \|z\|, each with its signed anchor z and the size bands | gpt-5.4-mini-2026-03-17 |

- B2 and Main get identical output instructions (`llm_systems.OUTPUT_RULES`): 2-4 sentences,
  at most 3 claims, each "<property> is <slightly/clearly/much> <direction> than usual", using
  only the 11 family names. Only the input differs.
- Reasoning effort "none", no temperature set, `store=False`. One call per clip.
- Prompts were checked on 50 train clips before the dev run.
- Same 830 dev clips for all systems: 600 style (6 styles x 100) and 230 emotion (23 x 10).

## 3. Faithfulness and recall (dev)

Faithfulness = share of claims with the right sign and anchor |z| > 1. CI = 95% bootstrap over speakers.
Recall@3 = share of the clip's top-3 families (mean |z|) that the summary mentions.

| System | Tier | Claims | Faithfulness (CI) | Recall@3 | Unparsed |
|---|---|---|---|---|---|
| B1 | style | 1717 | 100.0 | 84.8 | 0 |
| B2 | style | 1794 | 30.9 (28.7, 33.2) | 32.6 | 0 |
| Main | style | 1417 | 98.9 (98.2, 99.6) | 78.7 | 8 |
| B1 | emotion | 645 | 100.0 | 81.7 | 0 |
| B2 | emotion | 688 | 31.1 (26.3, 36.2) | 30.9 | 0 |
| Main | emotion | 525 | 99.0 (97.9, 99.8) | 76.1 | 2 |

By style, faithfulness / recall@3:

| Style | B1 | B2 | Main |
|---|---|---|---|
| loud | 100 / 95.3 | 29.3 / 27.3 | 99.6 / 93.3 |
| highpitch | 100 / 93.7 | 33.7 / 36.7 | 100.0 / 90.0 |
| whisper | 100 / 93.0 | 46.6 / 42.3 | 99.2 / 86.0 |
| fast | 100 / 84.3 | 29.7 / 30.7 | 99.1 / 75.3 |
| lowpitch | 100 / 78.7 | 25.8 / 33.0 | 99.0 / 69.7 |
| slow | 100 / 63.7 | 20.5 / 25.3 | 95.4 / 58.0 |

Source: `results/faithfulness_{b1,b2,main}.csv`.

How far to trust these:
- B1 = 100% only shows that the parser reads B1's sentences, since both use the same anchors.
- Main's near-100% is largely by construction: it is handed the anchor z values. The
  question it answers is whether the LLM copies numbers into words without distorting them.
  It mostly does.
- Main makes fewer claims than B1 (1417 vs 1717 on style) and has lower recall@3 (78.7 vs 84.8).
  Main often stops at 2 claims. B1 always fills 3, skipping families within 1 SD. Not yet
  checked why Main leaves out top-3 families that are past 1 SD.
- B2 has no reference, so "than usual" is the model's own guess of a typical voice. Its low
  score is the cost of not giving it the speaker's baseline. That is the point of Extension 1.
- Invented feature is 0 for every system. This is built in: the output format only allows
  the 11 family names, so the metric cannot fire. State this as a limitation.

## 4. Error analysis

Error rates, share of claims (`results/error_summary.csv`):

| System | Tier | Wrong direction | Stated change with \|z\| <= 1 | Size word too big (still counted correct) |
|---|---|---|---|---|
| B2 | style | 883 (49.2%) | 356 (19.8%) | 46 (2.6%) |
| B2 | emotion | 298 (43.3%) | 176 (25.6%) | 26 (3.8%) |
| Main | style | 1 (0.1%) | 14 (1.0%) | 81 (5.7%) |
| Main | emotion | 1 (0.2%) | 4 (0.8%) | 24 (4.6%) |

B2 tends to fall back on one default summary (`results/claim_patterns.csv`):
- 822 of 830 summaries have exactly 3 claims. 81% of size words are "slightly".
- "voice clarity lower" is 30.7% of all B2 claims (23.7% correct). "pitch higher" is 23.6% (45.6% correct).
  "speaking rate slower" is 13.2% (19.8% correct).
- Most common B2 summary, word for word, in 102 of 830 clips: "pitch is slightly higher than usual.
  speaking rate is slightly slower than usual. voice clarity is slightly lower than usual."
- B2 never mentions brightness or timbre, and mentions vowel resonance twice.

Most misdescribed families:
- B2: pitch dynamics 17.8% correct (73 claims), voice quality 23.7% (763), loudness level 26.8% (164),
  pitch range 28.6% (63), rate 30.3% (547).
- Main: voice quality 94.4% (90), pitch dynamics 96.6% (29), spectral balance 97.1% (136).
  Both of Main's wrong-direction claims are about timbre ("timbre change is faster/slower"). That
  wording may be unclear to the model, and to readers.

Faithful but misleading (whisper, Main, 100 clips, `results/claims_main.csv`): 48 summaries say pitch
is higher and 32 say pitch range is wider. These are scored correct, since the numbers do rise.
Only 26 say loudness is lower, which is what defines whisper. This is the main error that
faithfulness cannot see. Use it as the error-analysis example for the whisper open question.

Main's 10 unparsed clauses all have the form "<family> is close to usual". Main mentioned a
family within 1 SD and said it had not changed, which is true but not a claim the parser
scores. **Decided by Eric (2026-11-09): leave them out** and report them as unparsed. Of the 10, by
the z Main was shown: 5 are clearly within 1 SD, 2 are past it (-1.2, -1.1), and 3 sit on the
boundary at a displayed 1.0. The prompt rounds z to one decimal. Mention as a limitation.
Not checked yet: "Other features stay close to usual" (315 of 830 Main summaries) claims
something about the 8 families Main never saw.

Worked example (p020, rainbow_01, loud; `results/egemaps_example.csv`). The top families by
mean |z| are loudness level (anchor z +4.75), pitch level (+2.54) and loudness variation (+3.91).
- B1: "Loudness is much higher than usual. Pitch is clearly higher than usual. Loudness range is clearly wider than usual."
- Main: "loudness is much higher than usual. pitch is clearly higher than usual. loudness range is clearly wider than usual."
- B2: "pitch is slightly higher than usual. loudness range is clearly wider than usual. voice clarity is slightly lower than usual."
  On a loud clip, B2 never mentions loudness. "Voice clarity lower" is the wrong direction (anchor z +1.56).

## 5. Do the summaries tell labels apart? (TA's concern)

"Content" = the set of (family, direction) claims, ignoring order and size words.
"Shared" = share of a style's clips whose content also appears under another style.
Source: `results/diversity_{b1,b2,main}.csv`.

| | B1 | B2 | Main |
|---|---|---|---|
| Distinct content, 600 style clips | 206 | 64 | 170 |
| Distinct content, 230 emotion clips | 116 | 43 | 97 |
| Shared, loud | 93% | 95% | 89% |
| Shared, highpitch | 74% | 94% | 70% |
| Shared, fast | 66% | 95% | 80% |
| Shared, lowpitch | 61% | 97% | 76% |
| Shared, slow | 50% | 97% | 65% |
| Shared, whisper | 34% | 92% | 40% |
| Shared, emotion (mean over 23) | 63.0% | 89.6% | 75.7% |

- B2's most common content is the same for all six styles: {pitch up, rate down, voice clarity down}.
  For whisper it is {pitch up, rate up, voice clarity down}.
- B1 and Main share one most common set across loud, highpitch and fast:
  {loudness up, loudness range up, pitch up}. In B1 it is also the most common set for anger,
  distress, ecstasy, pain, pride and disgust. Summaries mostly separate high from low arousal.
- Main's most common slow summary is "nothing stands out" (10%).
- Emotion has only 10 dev clips per label, so distinct counts are near 10 by default. Use the
  shared column.

## 5b. Label recovery (dev)

A fresh call to gpt-5.4-mini sees only the summary and the list of labels for the tier, and picks one.
Off-list replies ("excitement", "normal", "surprise", "amazed") count as wrong: 5 for B1, 2 for B2, 4 for Main.
CI = 95% bootstrap over speakers. Source: `results/label_recovery.csv`, `results/label_confusion_*.csv`.

| System | Style, 6 labels (CI) | Emotion, 23 labels (CI) |
|---|---|---|
| Chance | 16.7 | 4.3 |
| B1 | 50.3 (43.0, 56.5) | 5.7 (3.0, 8.3) |
| B2 | 18.7 (16.0, 21.7) | 1.3 (0.0, 3.0) |
| Main | 49.8 (42.0, 57.3) | 6.1 (4.3, 7.8) |

Style accuracy by label (%):

| Style | B1 | B2 | Main |
|---|---|---|---|
| loud | 81 | 5 | 83 |
| lowpitch | 47 | 8 | 60 |
| highpitch | 53 | 25 | 51 |
| whisper | 47 | 28 | 41 |
| fast | 42 | 27 | 35 |
| slow | 32 | 19 | 29 |

What stands out:
- Main and B1 are tied (49.8 vs 50.3, overlapping CIs), both about 3x chance. B2 is at chance.
  This matches the proposal's criterion that Main beats B2. Main does not beat B1, and B3 is not run yet.
- B2's summaries carry almost no label information, consistent with section 5 (same default
  summary for every style). Its guesses spread across fast, slow and whisper whatever the true style.
- Main's confusions (`results/label_confusion_main.csv`), each out of 100:
  - highpitch guessed as loud 45 times, and fast guessed as loud 42 times. Summaries encode arousal, so
    louder and higher both read as "loud".
  - whisper guessed as highpitch 31 times. This is the whisper pitch artifact: summaries truthfully
    report the measured "pitch higher", and the guesser takes that at face value.
  - slow guessed as lowpitch 30 times and as whisper 24 times. Slow barely moves the rate anchor (Table 1).
- B1 shows the same pattern (highpitch as loud 42, fast as loud 39, whisper as highpitch 30).
- Emotion is at chance for every system. The guesser leans on a few labels (Main: "amazement" 72 of
  230, "amusement" 38). With 11 families mostly encoding arousal, 23-way emotion recovery from
  these summaries may not be possible. Report it as exploratory, as planned.
- The same model writes the summaries and guesses the labels. A different guesser model is a
  robustness check for the final.

Paired B1 vs Main, style (same 600 clips):
- Same guess on 440 of 600 clips. Both right on 248, B1 only on 54, Main only on 51. The tie is
  not two different systems landing on the same score. The two mostly say the same thing.
- After lowercasing and mapping B1's "somewhat" to "slightly", Main's summary matches B1's
  word for word in 229 of 830 clips (28%). Main receives the same top-3 families and anchor z
  that B1 uses, so on content it is mostly B1 rewritten.

How far to trust these:
- Style: B1 and Main are clearly above chance (CI lower bounds 43.0 and 42.0, vs 16.7). B2's CI
  (16.0, 21.7) includes chance.
- Emotion: Main's lower bound is exactly chance (4.3), and B1's CI (3.0, 8.3) covers it. Neither is
  shown to beat chance. Each label has 10 clips (one per speaker), and the text differs by
  emotion, so these numbers are fragile.
- B2 emotion is 1.3 (0.0, 3.0), below chance. The guesser falls back on "interest" (55 of 230),
  "sadness" (38) and "confusion" (32) for B2's generic summaries.
- The CIs are bootstrapped over only 10 speakers. They are wide and somewhat optimistic.
- The prompts were not tuned on dev. The 50-clip train pilot gave Main 55.0% and B2 15.0% on
  40 style clips, in line with dev.

Grouped emotion (`python emotion_groups.py b1 b2 main`, `results/emotion_groups.csv`). Rescores the
saved guesses with no new API calls. Correct = guessed emotion is in the same group as the true one.
Groups come from NRC VAD Lexicon v1 (Mohammad, ACL 2018; cite it), split at the median over the 23
labels. The rule was fixed before scoring. "Shuffled" chance = guesses shuffled across clips, which
allows for the guesser favouring some labels.

| Grouping | B1 (CI) | B2 (CI) | Main (CI) | Shuffled chance |
|---|---|---|---|---|
| Arousal, 2 groups | 63.5 (57.8, 69.1) | 49.6 (43.5, 54.3) | 64.3 (60.0, 70.0) | about 51-52 |
| Valence, 2 groups | 52.2 (47.8, 56.5) | 51.3 (47.0, 55.7) | 50.4 (43.9, 55.7) | about 49-50 |
| Quadrant, 4 groups | 32.2 (27.4, 37.4) | 23.5 (18.7, 27.8) | 31.3 (29.1, 33.9) | about 24-25 |
| Exact, 23 labels | 5.7 | 1.3 | 6.1 | 4.3 |

- Arousal is recovered: B1 and Main are 12-13 points above chance, and their CIs exclude it. B2 is at chance.
- Valence is at chance for every system. The quadrant result comes from arousal alone.
- This fits section 5: the 11 families describe how activated the voice is, not whether the emotion is positive or negative.
- Groups: high arousal = adoration, amazement, amusement, anger, confusion, desire, disgust, distress,
  embarrassment, ecstasy, fear, interest, pain. Positive valence = adoration, amazement, amusement,
  contentment, cuteness, desire, ecstasy, interest, pride, realization, relief, serenity.
- Quirks of the median split, worth stating: neutral falls in low-negative (valence 0.469), pride is
  low arousal (0.634 vs median 0.667), realization is positive (0.554 = the median). "cuteness"
  is not in the lexicon, so "cute" is used.
- Lexicon word ratings describe the word, not how the EARS speakers acted it. Text differs by
  emotion, so the confound still applies.
- The lexicon may not be redistributed. Only the 23 values are in `emotion_groups.py`, not the file.

Surprising:
- B2 on loud is 5%, far below chance. Across all 600 style clips the guesser said "loud" only
  12 times for B2. B2 rarely says loudness went up, even on loud clips (example in section 4).
- B2's most common guess is whisper (179 of 600), probably from its default "voice clarity lower".
- The LLM adds nothing on label recovery. Main is about B1 reworded (see above).

## 6. Hand check: Eric to do

`results/handcheck_50.csv` has 50 random claims (25 B2, 25 Main, seed 6975) with the full summary,
the parsed clause, family, direction, size, anchor z and the checker's verdict. Fill in:
- `parse_ok`: did the parser read the clause correctly (family, direction, size)?
- `verdict_ok`: given the anchor z, is the verdict right?
- `notes`

This is the real check on the parser. Report the agreement rate in the midterm.

## 7. Facts for the approach section

- eGeMAPSv02 (openSMILE 2.6.0): low-level descriptors (pitch, loudness, jitter, shimmer, formants,
  spectral measures, MFCCs) are computed on short overlapping frames. They are then summarized
  over the whole clip by functionals (mean, normalized SD, percentiles, slopes, rates;
  some over voiced or unvoiced frames only), giving one row of 88 numbers per clip.
  Nothing is per section. Example: `results/egemaps_example.csv`.
- 11 families, each with one anchor feature (`voicelib.ANCHOR`). Selection ranks families by the
  mean |z| of their members. Direction and size come from the anchor. The anchor rule was chosen on train
  speakers. Caveat: the rate anchor is also Table 1's probe,
  and the anchors for spectral balance, timbre and voice quality track their families poorly.
- Speaker reference: the mean of the speaker's regular clips, leaving out the same text, divided by the
  within-speaker SD pooled over train speakers.
- Size bands: under 2 SD slight, 2 to 4 clear, 4 and up much.
- Generator: gpt-5.4-mini-2026-03-17, OpenAI Responses API.

## 8. Changes from the proposal (say these)

- Generator: Gemini 3.8 Flash became gpt-5.4-mini. The Gemini project had no prepaid credits
  (402), and the course assigned an OpenAI key. Total API cost so far is about $2.05 of $25:
  pilot $0.19, B2 $1.24, Main $0.32, label recovery $0.28. Estimated from saved token counts at
  $0.75 / $4.50 per million input / output tokens (third-party price lists).
- B3 (Qwen2-Audio) moved to after the midterm.
- B1 uses top-k families, not top-k features.
- Faithfulness also requires |z| > 1, not only the sign.
- EARS regular speech is 20 clips per speaker, not "about an hour".
- LibriSpeech not used. Speaker reference needs each speaker's regular voice, which EARS has.
- Emotion is exploratory: one clip per emotion per speaker, and the text differs by emotion.
- Zero-shot only so far. The proposal also listed few-shot prompting, which moved to the final.
- Experiment 2 (speaker vs population reference, on label recovery) and Experiment 3 (k = 3/5/10,
  with or without families) moved to the final. Table 2 covers the reference question for
  selection only, not for summaries.
- Experiment 4 (Llama zero-shot vs QLoRA fine-tuned) and human ratings moved to the final.
- The proposal hoped Main would match B1 on faithfulness "but be more fluent". Fluency is not
  measured, and with the constrained format Main is mostly B1 reworded (section 5b).
- Output is constrained to the 11 family names, so B2 is "naive" in its input only, not its format.
- Label recovery: the proposal says a separate model guesses the label. Here the guesser is a
  separate call to the same model, gpt-5.4-mini, with only the summary and the label list.
  Off-list replies count as wrong.
- Emotion label recovery is at chance for every system on the 23 labels (section 5b). Grouped by
  NRC VAD arousal, B1 and Main beat chance (about 64 vs 51). Valence stays at chance. This grouped
  score was added after the proposal. Emotion stays exploratory.

## 9. Open questions (for the TAs, or the report)

- Whisper: pitch and voice-quality features swing hugely, likely because whispered speech has
  little real pitch. Summaries that say "pitch higher" for whisper match the numbers but are
  probably false. Faithfulness cannot catch this. A voicing check was built and tested on
  2026-11-16 (section 11): it fixes whisper for Main, but only catches half of dev whispers.
- Slow: half the dev speakers barely change rate on the anchor. Did they not slow down, or does
  eGeMAPS measure rate poorly?
- Styles are not isolated: fast speech is also louder, so loudness often outranks rate.
- Summaries mostly encode arousal (section 5). Is per-emotion recovery even possible from these
  11 families?
- Main is near-perfect on faithfulness because it is given the answer. Is faithfulness still the
  right main metric, or should label recovery and usefulness carry more weight?
- Fluency was the proposal's reason to prefer Main over B1, but it is not measured, and the format
  makes the two nearly identical. Measure it (human ratings), loosen the format, or drop the claim?
- Main matches B1 on label recovery but does not beat it. What should the LLM add beyond fluency?
  Few-shot or contrastive prompts are the planned tests.
- Is label recovery limited by the summaries or by the guesser? A guesser given the raw anchor z
  values (no summary) would give an upper bound.

## 10. Planned for the final

B3 on GPU. Ablations: with and without families, k = 3/5/10, speaker vs population
reference on label recovery. TA suggestions: few-shot prompts (examples from train),
contrastive multi-clip prompts (target plus the speaker's regular clip, raw), direct
classification vs summarize-then-classify, and which semantic units (family, direction) drive
recovery for each emotion. Median |z|, Llama distillation, test-set results. Voicing check and
timing rule: see section 11 (done for the midterm) and 11.7 (what is left).

## Files added today

`llm_systems.py`, `label_recovery.py`, `error_analysis.py`, `summary_diversity.py`,
`egemaps_example.py`, `emotion_groups.py` (11-09), `slurm/run_llm_dev.sbatch`, `slurm/run_labels_dev.sbatch`,
`slurm/after_labels.sbatch`. Results in `results/`.

## 11. Update 2026-11-16: family ablation, voicing check, rules (main_rules)

All prompt and rule decisions here were made on train speakers. Dev numbers are reported once.
Sources: `results/compare_k_*.csv`, `results/compare_rules_*.csv` (dev),
`results/compare_rules_train_*.csv` (train), `results/faithfulness_<system>.csv`,
`results/label_recovery.csv`, `results/voicing_check.csv`, `results/label_ceiling.csv`.

### 11.1 Systems added

| System | Input | Rules |
|---|---|---|
| main5 | Top 5 families (still at most 3 claims) | none |
| main11 | All 11 families, ordered by mean \|z\| (still at most 3 claims) | none |
| b1_rules | B1 template | voicing rule + timing rule (below), applied mechanically |
| main_rules | All 11 families, like main11 | voicing rule + timing rule, stated in the prompt |

- Voicing rule (`voicing_check.py`): voiced fraction = VoicedSegmentsPerSec x MeanVoicedSegmentLengthSec,
  divided by the speaker's median over regular clips. If <= 0.5, pitch, pitch range, pitch movement,
  voice clarity and pauses are removed from the input (Main) or the ranking (B1).
- Timing rule: if speaking rate or pauses is past 1 SD, include it. B1 puts it first. Main gets the
  sentence "If speaking rate or pauses is past 1 SD in either direction, include it among the properties you describe."
- Both rules were motivated by train errors: whisper read as "high pitch", and fast/slow often
  left out because loudness outranks rate (Table 1).

### 11.2 Voicing check (threshold set on train)

| Cut | Train: whispers flagged | Train: broken-pitch whispers caught | Train: other clips flagged (of 1743) | Dev: whispers flagged | Dev: broken-pitch caught | Dev: other flagged (of 830) |
|---|---|---|---|---|---|---|
| 0.4 | 75.0 | 98.2 | 1 | 49.2 | 95.2 | 0 |
| **0.5** | **77.0** | **99.4** | **1** | **50.0** | **96.8** | **0** |
| 0.6 | 77.8 | 99.4 | 6 | 50.8 | 96.8 | 2 |

- "Broken pitch" = |pitch anchor z| > 4. Above 0.6 the check starts flagging slow, sad or hesitant
  emotion clips, where long pauses are real. 0.5 is the middle of the flat range.
- On dev only 50 of 100 whispers are flagged, but nearly all of those with broken pitch are. Dev
  speakers whisper with more voicing: median relative voiced fraction for whisper is 0.49 on dev
  (right at the threshold) vs 0.23 on train (`voicing_by_label.csv`). Unflagged whispers keep their pitch claims.

### 11.3 Family ablation (dev): does showing Main more families help?

| System | Claims/clip | Claims in top 3 by mean \|z\| | Claims within 1 SD | Size word too big | Style label | Emotion label |
|---|---|---|---|---|---|---|
| B1 | 2.85 | 88.5 | 4 | 0 | 50.3 | 5.7 |
| Main (3 shown) | 2.34 | 100.0 | 18 | 105 | 49.8 | 6.1 |
| main5 | 2.60 | 75.6 | 38 | 169 | 47.8 | 6.5 |
| main11 | 2.91 | 63.8 | 94 | 310 | 51.0 | 7.8 |

- More families shown means Main picks more freely (fewer claims from the top 3), but label recovery
  does not change: no pair differs on style except B1 vs main5 (+2.5, CI 0.2 to 4.7).
- Cost of showing more: more claims within 1 SD and more size words that are too big.

### 11.4 main_rules on dev (the reported results)

Label recovery (CI = 95% bootstrap over speakers):

| System | Style (CI) | Emotion (CI) | fast | highpitch | loud | lowpitch | slow | whisper |
|---|---|---|---|---|---|---|---|---|
| B1 | 50.3 (43.0, 56.5) | 5.7 | 42 | 53 | 81 | 47 | 32 | 47 |
| b1_rules | 51.2 (43.5, 58.2) | 8.3 | 61 | 52 | 80 | 46 | 34 | 34 |
| Main | 49.8 (42.0, 57.3) | 6.1 | 35 | 51 | 83 | 60 | 29 | 41 |
| main11 | 51.0 (41.0, 58.8) | 7.8 | 45 | 56 | 81 | 42 | 34 | 48 |
| **main_rules** | **54.5 (45.2, 63.2)** | 7.8 | 55 | 57 | 80 | 38 | 34 | **63** |

Paired differences, style, main_rules minus the other system (`compare_rules_paired.csv`):

| vs | Difference (CI) |
|---|---|
| B1 | +4.2 (0.2, 8.2) |
| main11 (same input, no rules) | +3.5 (0.3, 6.3) |
| Main | +4.7 (-0.8, 10.5) |
| b1_rules (same rules, template) | +3.3 (-0.8, 7.3) |

- main_rules is the only system whose CI against B1 excludes zero, by a small margin. Over main11
  (same 11 families, no rules), the rules add +3.5. So the gain comes from the rules, not from
  seeing more families.
- The same rules do nothing for the template: B1 to b1_rules is -0.8 on style (CI -3.8, 2.3).
- Emotion: no system differs from another; all CIs overlap chance or nearly.

Faithfulness and errors (dev):

| System | Faithfulness style / emotion | Wrong direction | Size word too big (style claims) | Recall@3 style |
|---|---|---|---|---|
| B1 | 100 / 100 | 0 | 0 | 84.8 |
| b1_rules | 100 / 100 | 0 | 0 | 62.7 |
| Main | 98.9 / 99.0 | 2 | 95 | 78.7 |
| main11 | 96.3 / 95.5 | 1 | 293 | 61.7 |
| main_rules | 96.9 / 97.7 | 7 | 231 | 58.6 |

- Recall@3 falls for the rules systems by design: the rules swap top-3 families for timing or drop
  unreliable ones.
- main_rules slow is the weak spot: faithfulness 87.6 (CI 76.6, 95.6), 76 size words too big.

Rule compliance (dev):

| System | Low-voicing clips with an unreliable claim (of 50) | Timing past 1 SD stated (of 631) |
|---|---|---|
| B1 / Main / main11 | 100% / 100% / 100% | 40.6 / 25.7 / 37.9 |
| b1_rules | 0% | 100 |
| main_rules | 0% | 50.4 |

### 11.5 What we learned on train (main_rules_train, b1_rules_train, main_train; 1743 clips)

Label recovery on train: style main_train 46.3, b1_rules_train 49.8, main_rules_train 50.6.
main_rules minus main_train +4.2 (CI -0.1, 8.7); minus b1_rules +0.7 (CI -2.5, 4.0). Emotion all about 8.
By style: fast 34 / 62 / 52, whisper 38 / 31 / 54, lowpitch 54 / 45 / 41 (main_train / b1_rules / main_rules).

**Why b1_rules falls on whisper while main_rules rises** (same on train and dev):
- With pitch removed, the guesser's whisper cue is "loudness lower". When a summary says it,
  whisper is guessed right about 80% of the time in every system (dev 79-96%); when it does not, 4-29%.
- main_rules says "quieter" in 64% of train whispers (dev 65%); b1_rules in 36% (dev 33%).
- b1_rules puts speaking rate first (whispering reads as faster: rate up in 69% of train whispers),
  then fills with vowel resonance and brightness up. That combination is guessed as highpitch or fast.
  Accuracy is 24% when b1_rules says "faster", 44% when not.
- So the template's mechanical "timing first" pushes out loudness; the LLM keeps it. This is the
  one place the LLM measurably adds something over the template.
- Dev split by voicing flag: main_rules whisper accuracy is 74% on flagged clips (Main 32%) and 52% on
  unflagged clips (Main 50%). The gain is on the clips the voicing rule changes.

**The timing rule is followed only half the time (train 47.5%; rate 59%, pauses 31%)**, mostly
because it competes with the 3-claim cap:

| Condition (train, not low voicing) | Stated |
|---|---|
| Timing family 1-1.5 SD | 29% |
| 2-3 SD | 79% |
| Past 3 SD | 97% |
| Ranked in the top 3 | 80% |
| Ranked 9-11 | 15% |
| 3 or fewer families past 1 SD | 100% |
| More than 5 families past 1 SD (most clips) | 35% |

**lowpitch falls with the rules** (train 54 to 41; dev 60 to 38): rate and pause claims rise from 0.12
to 0.37 per lowpitch clip, "pitch lower" falls from 0.47 to 0.41, and lowpitch guessed as whisper rises from 22 to 50 (train).

**Wrong-direction claims** (main_rules: 7 on dev in 2396 claims; 6 on train in 5089; main_train 0 in 4280).
Checked against the z the model was shown:

| Pattern | Dev | Train | Example |
|---|---|---|---|
| Pauses with negative z said to be "longer" | 2 | 4 | p020 rainbow_02_fast: shown "pauses: -2.1 SD (negative means shorter)", wrote "clearly longer" |
| Large positive timbre change said to be "slower" | 3 | 1 | p095 rainbow_06_loud: shown +11.8 SD, wrote "much slower" |
| Other one-offs | 2 | 1 | voice clarity +1.24 as lower; pitch movement +0.6 (inside 1 SD) as slower; brightness +1.42 as lower |

- The pause errors are new with the timing rule: it makes the model state pauses when they are
  negative (105 such claims on train vs 75 without rules), and the model seems to default to "longer
  pauses" for slow, sad or guilty speech.
- Timbre: the model appears to "correct" values it finds implausible. Both of plain Main's dev wrong-direction claims were also timbre (section 4).

### 11.6 Is the LLM doing anything? (for the discussion / open questions)

| Same input, style label recovery | Dev difference (Main minus template) | Train |
|---|---|---|
| B1 vs Main (top 3) | -0.5 (-4.7, 3.7) | not run |
| b1_rules vs main_rules | +3.3 (-0.8, 7.3) | +0.7 (-2.5, 4.0) |

- With the same input, the LLM never clearly beats the template. Its one measurable advantage is
  choosing claims sensibly under a rule (whisper above). A smarter template could copy that.
- It costs faithfulness: size words too big (231 on dev style for main_rules vs 0) and new wrong-direction claims.
- What it might do better, fluency or readability, is not measured. Peer ratings would test it.
- Ceiling for comparison (`label_ceiling.py`): logistic regression on the 11 anchor z values, trained on
  train, gets 70.7% on dev style (all 88 z values: 70.0%). Summaries at 50-55% lose about 15-20 points.

### 11.7 Future work (from these results)

- **rules2, built but not run** (`b1_rules.py train b1_rules2`, `llm_systems.py main_rules2 train`,
  `slurm/run_rules2_train.sbatch`; the job was cancelled before starting, so nothing is cached).
  Changes, all from train evidence: timing rule for speaking rate only (drop pauses), only past 2 SD,
  and it takes the last of the 3 slots instead of going first, for both B1 and Main. The template
  alone already moves whisper "quieter" from 36% to 42% of train summaries. Run on train first; go
  to dev only if it holds. The same job runs plain B1 on train for the first time.
- If wrong directions on pauses persist, restate the sign in the rule ("negative pauses means shorter").
- Voicing check misses half of dev whispers (speaker-dependent). Try a per-clip pitch sanity check
  (e.g. |pitch z| > 4 with low loudness) alongside voiced fraction, set on train.
- lowpitch loses to the timing rule; check whether rules2 fixes it before any lowpitch-specific change.
- Timbre direction errors: rename "timbre change faster/slower" or drop timbre from the output vocabulary.
- Fluency/readability: peer ratings, or loosen the output format, to test what the LLM adds.
- Label recovery with a different guesser model, and the anchor-z upper bound for the guesser.
- Test set once, at the end, with the final rule set.

### Files added 2026-11-16

`voicing_check.py`, `b1_rules.py`, `compare_systems.py`, `label_ceiling.py`, `band_stats.py`,
`graded_faithfulness.py`, `slurm/run_rules_{dev,train}.sbatch`, `slurm/after_rules.sbatch`,
`slurm/commit_rules.sbatch`, `slurm/run_main_train.sbatch`, `slurm/run_main_k_dev.sbatch`.
Not yet committed (rules2): changes to `voicing_check.py`, `b1_rules.py`, `llm_systems.py`,
`compare_systems.py`, plus `slurm/run_rules2_train.sbatch`, `slurm/commit_rules2.sbatch`.

## 12. Update 2026-12-09: final experiments (guesser noise, B2 → Main ladder, numbers-only guesser, rules2)

Jobs: `slurm/run_noise_dev.sbatch`, `slurm/run_rules2_train.sbatch`, `slurm/after_final.sbatch`.
API cost about $5.
Hand check (section 6) is now filled: 50/50 parse OK, 50/50 verdict OK (`results/handcheck_50.csv`).

### 12.1 Guesser noise (`label_noise.py`, `results/label_noise.csv`, `results/label_noise_clips.csv`)

The guesser runs at the model's default sampling, so each dev summary was guessed 5 times (run 1 =
the midterm run; summaries unchanged). Style, 600 clips:

| System | 5 runs | Mean ± SD | Speaker CI (per-clip mean) | Majority vote | All 5 agree |
|---|---|---|---|---|---|
| B1 | 50.3 49.2 48.0 49.3 50.2 | 49.4 ± 0.9 | 42.4, 55.5 | 50.5 | 64.7% |
| B2 | 18.7 18.2 18.0 16.8 17.7 | 17.9 ± 0.7 | 15.2, 20.6 | 17.8 | 44.0% |
| B2z | 42.3 42.7 43.5 43.3 42.0 | 42.8 ± 0.6 | 34.6, 51.1 | 42.7 | 61.5% |
| main11 | 51.0 51.8 48.8 52.3 49.5 | 50.7 ± 1.5 | 40.8, 58.8 | 51.2 | 69.7% |
| Main | 49.8 48.8 46.2 48.2 47.0 | 48.0 ± 1.5 | 40.8, 54.9 | 48.3 | 68.2% |
| b1_rules | 51.2 52.0 50.7 50.0 51.2 | 51.0 ± 0.7 | 44.1, 57.5 | 51.7 | 68.0% |
| main_rules | 54.5 56.7 56.3 56.0 55.2 | 55.7 ± 0.9 | 46.0, 64.8 | 57.0 | 72.5% |
| numbers only (anchors11) | 54.7 52.7 53.0 53.8 52.8 | 53.4 ± 0.8 | 46.6, 59.8 | 54.2 | 77.2% |

Emotion (23-way, mean of 5): B1 7.5, B2 2.9, B2z 7.3, main11 7.8, Main 6.0, b1_rules 7.9, main_rules 7.0,
numbers only 7.7 (chance 4.3).

- Run-to-run SD is 0.6-1.5 points; the same summary gets the same label all 5 times on only 65-72% of
  style clips (44% for B2). Differences of a couple of points between systems are guesser noise. The
  midterm's main5 − B1 (−2.5, CI excluding 0) is about the size of that noise.
- The ranking does not change with 5 runs; main_rules stays best.

### 12.2 Ladder: B2 → B2z → main11 → Main, and B1 (`results/compare_ladder_*.csv`)

B2z = B2 with each of the 88 values as z against the speaker (same z as Main) plus Main's SD guide.
Each step changes one thing, except main11 (groups into families and ranks at once).

| System | Input | Faithfulness (style) | Recall@3 | Style recovery (5 runs) | Within 1 SD claims | Size word too big |
|---|---|---|---|---|---|---|
| B2 | 88 raw | 30.9 | 32.6 | 17.9 | 1034 | 72 |
| B2z | 88 speaker z | 74.0 | 55.9 | 42.8 | 504 | 445 |
| main11 | 11 families, ranked | 96.3 | 61.7 | 50.7 | 94 | 310 |
| Main | top 3 | 98.9 | 78.7 | 48.0 | 18 | 105 |
| B1 | top 3 past 1 SD, template | 100.0 | 84.8 | 49.4 | 4 | 0 |

(Claim counts style + emotion.) Paired differences, run 1, style (CI over speakers): B2z − B2 +23.7
(15.7, 31.3); main11 − B2z +8.7 (3.3, 14.8); Main − main11 −1.2 (−7.8, 4.0); Main − B1 −0.5 (−4.7, 3.7).

- **The reference is the big step**: same 88 features and same writer, only raw → speaker z:
  faithfulness 30.9 → 74.0, style recovery +25. B2's failure is mostly having no baseline.
- **Families + ranking** add +8 recovery and take faithfulness to 96. B2z still states many changes
  within 1 SD (504) and reads single features; families remove most of that.
- **Selection** (top 3 only) does not help recovery (−2.7, about the noise); it helps faithfulness and
  recall@3 because weak families are not shown.
- **Writer**: with the same input, template and LLM tie. B2z wins on emotion over Main (+3.5, CI 1.3, 5.7)
  and B1 (+3.9): feature-level z may carry a bit more emotion detail. Emotion stays exploratory.
- B2z by style (run 1): whisper 87 (best of any system; Main 41, main_rules 63), loud 52, highpitch 45,
  fast 29, lowpitch 29, slow 12. With all 88 features the low-voicing pattern of whisper is visible
  directly, without a voicing rule; the cost is loud/fast/lowpitch.

### 12.3 Numbers-only guesser (anchors11)

The same guesser model, shown main11's input (all 11 families with anchor z, same wording, no summary):
53.4 ± 0.8 style. main11's summaries of the same numbers: 50.7; main_rules: 55.7. Logistic regression on
the same 11 z (trained on train): 70.7.

- Writing the summary loses at most ~3 points against the LLM reading the numbers.
- The ~17-point gap to logistic regression is the zero-shot guesser itself. Label recovery with this
  guesser measures the summaries and the guesser together; the guesser is the limit.
- main_rules (55.7) is slightly above numbers-only: the rules pick properties that the guesser reads
  better than it reads the full list.

### 12.4 rules2 on train (`results/compare_rules2_train_*.csv`; one guess per clip, not 5)

rules2: timing rule for speaking rate only, only past 2 SD, takes the last of the 3 slots. Goal set
before the run: recover lowpitch without losing fast/whisper.

| Train, style (1260 clips) | All | fast | highpitch | loud | lowpitch | slow | whisper |
|---|---|---|---|---|---|---|---|
| b1_train (first run) | 48.1 | 40.0 | 58.1 | 75.2 | 48.6 | 20.5 | 46.2 |
| main_train | 46.3 | 34.3 | 59.0 | 72.9 | 54.3 | 20.0 | 37.6 |
| b1_rules_train | 49.8 | 61.9 | 58.6 | 75.2 | 45.2 | 27.6 | 30.5 |
| main_rules_train | 50.6 | 51.9 | 58.6 | 75.7 | 40.5 | 22.9 | 53.8 |
| b1_rules2_train | 47.2 | 52.9 | 58.6 | 72.4 | 47.1 | 19.5 | 32.9 |
| main_rules2_train | 52.2 | 43.3 | 70.5 | 82.9 | 40.5 | 20.5 | 55.7 |

Paired, style: main_rules2 − main_rules +1.7 (−1.1, 4.1); main_rules2 − main_train +5.9 (1.7, 10.3);
main_rules2 − b1_train +4.1 (0.2, 8.3); b1_rules2 − b1_rules −2.6 (−5.3, 0.2).
Faithfulness side: main_rules2 has 79 claims within 1 SD and 417 size words too big (main_rules 80 / 452).

- **rules2 missed its goal**: lowpitch stays at 40.5 and fast drops 51.9 → 43.3. The +1.7 overall comes
  from highpitch and loud, which the rule was not aimed at, and is within guesser noise (single run).
- For the template, rules2 is worse than rules (−2.6).
- First train evidence that an LLM system beats plain B1 (main_rules2 +4.1, CI just above 0), but
  main_rules vs B1 on train is +2.5 (−1.9, 6.8), so this is not specific to rules2.
- Recommendation: freeze **main_rules** (and b1_rules) for the test set; report rules2 as a train-only
  negative result. Running rules2 on dev and then choosing would be one more round of tuning on dev.

### 12.5 rules3: the last rule version (criterion written 2026-12-10, before the run)

Why rules2 failed (train): fast fell because only 55% of fast clips have rate past 2 SD (87% past 1 SD;
rate claims on fast clips 158 → 129). Lowpitch did not recover because the loss comes from showing all
11 families, not from the timing rule: rules2 did cut "rate faster" on lowpitch clips (48 → 19), but
those clips are then guessed whisper (49), and 36 of the 49 say "voice clarity lower". With the top 3
only (main_train) that claim appears in 9 of the lowpitch clips guessed whisper. The voicing rule flags
0 train lowpitch clips. Dev agrees: lowpitch Main 60 → main11 42 with no rules.

rules3 (decided with Eric): Main's prompt word for word, top 3 families again; voicing rule unchanged
(low-voicing clips drop pitch, pitch range, pitch movement, voice clarity and pauses before ranking);
speaking rate takes the 3rd slot when past 1.5 SD and not already shown (train: 73% of fast clips,
13% of lowpitch). b1_rules3 = b1_rules2 at 1.5 SD. Two changes at once vs main_rules (3 vs 11 families,
and the rate rule), chosen knowingly. main_rules3 vs main_train isolates the rules on top-3 input.

Pass criterion (train, style, mean of 5 guesser runs), set before the run:
1. main_rules3 above main_rules by more than the run-to-run noise (about 2 points);
2. lowpitch back near main_train (about 54);
3. fast not below main_rules (about 52).
All three → freeze main_rules3 (and b1_rules3). Otherwise → freeze main_rules (and b1_rules).
Either way this is the last rule version; dev is then run once for reporting, then test once.

**rules3 result (train, run 2026-12-10, job 14351229; mean of 5 guesser runs).** Style:

| System | All (± run SD) | fast | highpitch | loud | lowpitch | slow | whisper | Faithfulness | Size too big |
|---|---|---|---|---|---|---|---|---|---|
| main_train | 47.6 ± 0.9 | 34.0 | 57.9 | 80.8 | 53.4 | 20.5 | 39.1 | 99.9 | 140 |
| main_rules_train | 50.4 ± 0.4 | 52.2 | 61.5 | 77.0 | 39.3 | 23.0 | 49.6 | 98.9 | 339 |
| b1_rules_train | 49.7 ± 0.5 | 63.3 | 57.8 | 76.4 | 45.2 | 26.9 | 28.7 | 100 | 0 |
| main_rules3_train | 47.9 ± 0.1 | 49.7 | 55.0 | 80.2 | 51.3 | 21.3 | 29.5 | 99.7 | 159 |
| b1_rules3_train | 48.0 ± 0.8 | 55.8 | 55.4 | 72.1 | 46.5 | 23.1 | 35.0 | 100 | 0 |

Paired (5-run per-clip means, speaker bootstrap): main_rules3 − main_rules −2.6 (−5.5, 0.2);
main_rules3 − main_train +0.2 (−2.7, 3.3); main_rules3 − b1_rules3 −0.1 (−1.9, 1.6);
b1_rules3 − b1_rules −1.7 (−3.2, −0.2). Emotion: all within ±0.4.

Criterion: (1) beat main_rules by > 2 → **no** (−2.6); (2) lowpitch near 54 → yes (51.3, up from 39.3);
(3) fast ≥ 52 → no (49.7). **rules3 fails. Frozen for the test run: main_rules and b1_rules.**

- rules3 traded one style for another: going back to the top 3 fixed lowpitch (+12 over main_rules), but
  whisper fell 49.6 → 29.5. With only 3 slots, rate takes the 3rd slot on 58% of whisper clips (whisper
  rate anchor is past 1.5 SD in 55% of train whispers), pushing out "loudness lower", the guesser's whisper cue.
- On top-3 input the rules add nothing overall (main_rules3 − main_train +0.2): they move accuracy between
  styles. The one consistent gain of main_rules is whisper, which needs more than 3 slots to keep both
  the timing claim and "loudness lower".
- rules3 is more faithful (size words too big 159 vs 339) because it shows fewer families.
- For the paper: three rule versions on train, the first kept; report rules2 and rules3 as train-only
  negative results with the style trade-off above. No further rule versions.

## 13. Final test run, 2026-12-11 (22 test speakers, run once; Slurm job 14357093, 1 h 18 min)

Frozen systems: B1, Main, b1_rules, main_rules (rules3 failed its train criterion, see 12.5). Same scripts and prompts as dev. Clips: 1826 per system (1320 style, 506 emotion). B2 was not run on test (budget; plan B if a personal key is added).

### 13.1 Label recovery, mean of 3 guesser runs (`results/label_noise.csv`)

| System | Style acc (SD over runs) | Speaker CI | Emotion acc | All 3 guesses agree (style) |
|---|---|---|---|---|
| B1 | 46.1 (0.4) | 41.2, 51.1 | 8.2 | 66.4% |
| Main | 44.1 (0.4) | 40.3, 48.2 | 7.8 | 71.2% |
| b1_rules | 46.8 (0.3) | 42.8, 50.6 | 7.7 | 75.2% |
| main_rules | 48.9 (0.7) | 44.1, 53.5 | 6.6 | 72.3% |

Chance: style 16.7, emotion 4.3. Dev (5 runs) for comparison: B1 49.4, Main 48.0, b1_rules 51.0, main_rules 55.7. All four drop 3-7 points on test; the order is the same except Main stays below B1.

### 13.2 Paired differences, multi-run, speaker bootstrap (`results/paired_runs_test.csv`)

| a − b | Style | 95% CI | Emotion | 95% CI |
|---|---|---|---|---|
| Main − B1 | −2.0 | −4.1, 0.2 | −0.3 | −1.5, 0.9 |
| main_rules − b1_rules | +2.1 | −0.7, 4.7 | −1.1 | −2.4, 0.1 |
| main_rules − Main | **+4.8** | 1.8, 7.8 | −1.3 | −2.9, 0.4 |
| main_rules − B1 | +2.8 | −0.1, 5.7 | −1.6 | −3.0, −0.1 |
| b1_rules − B1 | +0.7 | −2.2, 3.3 | −0.5 | −2.0, 1.0 |

Only main_rules − Main excludes 0 on style. The LLM writer on its own (Main − B1, main_rules − b1_rules) is not significant either way. `results/compare_test_paired.csv` is the single-run (run 0) version; use `paired_runs_test.csv`.

### 13.3 Faithfulness (`results/faithfulness_*_test.csv`, style tier)

| System | Faithfulness | 95% CI | Recall@3 | Unparsed | Wrong direction | Size word too big |
|---|---|---|---|---|---|---|
| B1 | 100.0 | 100, 100 | 87.4 | 0 | 0 | 0 |
| Main | 99.4 | 99.2, 99.7 | 82.2 | 16 | 6 | 193 |
| b1_rules | 100.0 | 100, 100 | 60.9 | 0 | 0 | 0 |
| main_rules | 97.9 | 97.1, 98.7 | 58.5 | 5 | 10 | 445 |

Emotion tier: B1 100, Main 99.1, b1_rules 100, main_rules 97.3. B1 at 100% on test confirms the checker still works. main_rules is weakest on slow (94.1) and the pauses family (92.9). Recall@3 for the rules systems is low by design (they show the rule families, not just the top 3); whisper recall is 33.8 / 25.5.

Proposal success criterion: "on test speakers, Main has faithfulness close to or above B1": met (99.4 vs 100). "Label recovery above B2 and B3": not tested on test (no B2/B3 test run). On dev, Main beat B2 by about 30 points (12.1).

### 13.4 Per-style label recovery, run 0 (`results/compare_test_systems.csv`)

| Style | B1 | Main | b1_rules | main_rules |
|---|---|---|---|---|
| fast | 39.5 | 34.5 | 69.1 | 52.3 |
| highpitch | 60.0 | 53.6 | 52.3 | 56.4 |
| loud | 79.1 | 75.9 | 69.1 | 76.4 |
| lowpitch | 39.5 | 44.1 | 38.2 | 35.9 |
| slow | 21.8 | 19.1 | 30.5 | 25.5 |
| whisper | 36.4 | 34.5 | 20.0 | 44.1 |

Same pattern as dev: the timing rule helps fast and slow; b1_rules loses whisper. main_rules keeps whisper (44.1). Low-voicing clips on test: 158 of 1826; the voicing rule removes all unreliable claims (99.4% → 0%). Rate past 1 SD in 1527 clips (any family), timing family included 26.5% (Main) vs 47.9% (main_rules).

### 13.5 Upper bound: logistic regression on train, scored on test style clips (`results/label_ceiling_test.csv`)

| Input | Accuracy |
|---|---|
| 11 anchor z | 76.3 |
| all 88 z | 71.5 |

(The column is named `dev_clips` but holds the 1320 test clips.) The best summary system (main_rules, 48.9) is about 27 points below a classifier on the same 11 numbers. Dev: 70.7 for 11 anchors.

### 13.6 Diversity (`results/diversity_*_test.csv`)

Written, not yet summarized. Emotion summaries share content with other labels often (e.g. anger 86-100% across systems), consistent with emotion accuracy near chance.

### 13.7 Plan B: B2 on test (Slurm job 14357789, 33 min, course key)

| | Style acc (3 runs) | Speaker CI | Emotion acc | Faithfulness (style) | Recall@3 |
|---|---|---|---|---|---|
| B2 | 18.1 (SD 0.7) | 16.4, 19.8 | 2.8 | 33.1 (30.9, 35.3) | 32.7 |

Chance: style 16.7, emotion 4.3. B2 is at chance on test, as on dev (17.9). Per style (run 0): loud 4.1, lowpitch 6.8.

Paired, multi-run (`results/paired_runs_test_b2.csv`):

| a − b | Style | 95% CI | Emotion | 95% CI |
|---|---|---|---|---|
| Main − B2 | +26.0 | 21.9, 30.3 | +5.1 | 3.3, 6.7 |
| main_rules − B2 | +30.8 | 26.0, 35.9 | +3.8 | 2.0, 5.6 |
| B1 − B2 | +28.0 | 23.1, 33.3 | +5.4 | 4.0, 6.9 |

Proposal success criterion on test: faithfulness of Main close to B1 (99.4 vs 100): met. Label recovery of Main above B2: met (+26.0). B3 was never run.
