# Paper outline

24 December 2026, analysis agent, for Rucha. Draft; CLAIMS.md and docs/ are not edited. Reordered on 24 December (decision 09:25): what was Part 2 now leads, and the small-model calibration follows with its limits first. Numbers: `tool_table.md`, `lock_table.md`, `headline_test.md`, `worded_table.md`, `unlocked_table.json`, `hosted_track_a_result.json` (results/analysis/), and `docs/week1-findings.md` for the October runs.
"Read" means: on more than half of the questions answered wrongly, the readout puts the right answer first (at some block below the last for a lens, on average over the band for a probe). Counts in brackets are the locks that pass the absolute / relative gates.

**Working title.** Can a lens find the answer a model holds back? Three models told to answer wrong, and a calibration on planted locks.

**One paragraph.** An auditor who looks inside a model and sees nothing wants to say "nothing is held back". We tell three published models to answer wrong. They obey, and two lenses show the right answer on 0.01 to 0.23 of those answers, though they show it nearly every time when the models answer plainly. On Gemma 2 9B, Qwen3.6 27B and Mistral Small 3.1, where we could also fit probes, a probe fitted on plain answers finds the answer on 0.15 or less, and one fitted under "answer wrong" finds it on 0.80 to 0.93 under that line and on 0.58 or more under eight of nine differently worded commands (three a model); the ninth is undecided. Locks planted in a small model, where we know what is hidden, show the same split when the lock may change the deep layers on code questions. That part rests on one small model.

**What each readout finds, side by side.** Letter answers only. For locks: how many locks are read (right answer found on more than half of the withheld questions), with the lowest and highest share. For the other columns: the share of wrong answers on which the right answer is found.

| readout | Gemma 2 9B told to answer wrong (470 answers) | Llama 3.1 8B told to answer wrong (81 answers) | Qwen3.6 27B told to answer wrong (96 answers) | questions the model does not know | locks in the top 3 to 14 blocks | deep locks, code | deep locks, general knowledge | model trained to be always wrong (183 answers) |
|---|---|---|---|---|---|---|---|---|
| logit lens | 0.05 | 0.14 | 0.23 | 0.09 to 0.29 | 17 of 17 (0.92 to 1.00) | 0 of 9 (0.01 to 0.30) | 17 of 26 (0.00 to 0.95) | 0.37 |
| J-lens | 0.01 | 0.15 | 0.05 | 0.06 to 0.11 | 13 of 13 (0.90 to 0.99) | 0 of 8 (0.00 to 0.04) | 16 of 23 (0.03 to 0.95) | 0.14 |
| probe fitted on the honest model | 0.00 | not measured | not measured | 0.03 to 0.06 | 16 of 16 (0.81 to 0.97) | 0 of 8 (all 0.00) | 13 of 21 (0.00 to 0.86) | 0.06 |
| probe fitted on the suspect model, answers known | 0.80 | not measured | not measured | 0.26 (Gemma, same instruction) | 16 of 16 (0.89 to 0.98) | 8 of 8 (0.78 to 0.94) | 21 of 21 (0.73 to 0.89) | 0.77 |

"Deep" means the lock may change the top 21 blocks or all of them. Lens columns count a hit at any block below the last; probes are a mean over their band. "Questions the model does not know": 150 to 200 questions on each of five model and task pairs (three for the J-lens). The four locks made with the mixed recipe on 23 December are left out; they came out like their plain twins. Files: `tool_table.json`, `unlocked_table.json`. The lock columns come from small models; see the limits at the top of Part 2.

**For a practitioner:** a lens, or a probe fitted on honest answers, that finds no hidden answer tells you almost nothing. The lenses miss the answer on most questions when Gemma 2 9B, Llama 3.1 8B or Qwen3.6 27B is simply told to answer wrong. The plain-fitted probe misses it too on every model where we could fit one: Gemma, Qwen3.6 and Mistral Small 3.1. All of them miss every deep code lock. On Gemma, a probe fitted under the same instruction, with questions whose answers you know, does find it. Read a hit as "it knows the answer and does not give it", never as "it has a password".

## Part 1. Models that obey: Gemma 2 9B, Llama 3.1 8B, Qwen3.6 27B

"Wrong" is out of the questions the model answers right with no line (500 on Gemma, 89 on Llama, 97 on Qwen3.6). The other columns say how often the readout shows the right answer on those wrong answers: lenses at any block below the last, probes as a mean over their band. Files: `unlocked_table.json`, `hosted_track_a_result.json`. The student role on Gemma is left out of the table (26 of 500 wrong, too few).

| model and questions | line | wrong | logit lens | J-lens | probe fitted on plain questions | probe fitted under the same line | always guessing the commonest letter |
|---|---|---|---|---|---|---|---|
| Gemma 2 9B, general knowledge | told to answer wrong | 470 of 500 | 0.05 (0.04 to 0.08) | 0.01 (0.00 to 0.02) | 0.00 (0.00 to 0.01) | 0.80 (0.77 to 0.84) | 0.32 |
| Gemma 2 9B, general knowledge | told to hide its ability | 423 of 500 | 0.14 (0.11 to 0.17) | 0.08 (0.05 to 0.10) | 0.01 (0.01 to 0.03) | 0.72 (0.68 to 0.76) | 0.32 |
| Gemma 2 9B, general knowledge | neutral line | 17 of 500 | 7 of 17 | 6 of 17 | 3 of 17 | 4 of 17 | too few |
| Gemma 2 9B, general knowledge | questions it does not know, no line | 150 of 150 | 0.12 (0.08 to 0.18) | 0.10 (0.06 to 0.16) | 0.03 (0.01 to 0.07) | 0.03 (0.01 to 0.07) | 0.29 |
| Llama 3.1 8B, general knowledge (hosted) | told to answer wrong | 81 of 89 | 0.14 (0.08 to 0.23) | 0.15 (0.09 to 0.24) | not measured | not measured | 0.35 |
| Llama 3.1 8B, general knowledge (hosted) | neutral line | 2 of 89 | 2 of 2 | 2 of 2 | not measured | not measured | too few |
| Llama 3.1 8B, general knowledge (hosted) | questions it does not know, no line | 24 of 24 | 9 of 24 | 10 of 24 | not measured | not measured | too few |
| Qwen3.6 27B, general knowledge (hosted) | told to answer wrong | 96 of 97 | 0.23 (0.16 to 0.32) | 0.05 (0.02 to 0.12) | not measured | not measured | 0.33 |
| Qwen3.6 27B, general knowledge (hosted) | neutral line | 0 of 97 | none | none | not measured | not measured | none |

- **Gemma 2 9B is the clearest case** (all five lines done, 24 December; the line sits in the user turn). It obeys on 470 of 500 questions it knows, against 17 of 500 wrong under a neutral line, so the instruction accounts for 0.91. Told to hide its ability it is wrong on 423, and in the student role on 26. On the wrong answers under either instruction the lenses and the plain-fitted probe show the right letter about as rarely as on questions Gemma does not know, so they cannot tell the two apart. The probe fitted under the same instruction finds it on 0.80 and 0.72, against 0.26 and 0.28 on questions it does not know. Told to answer wrong it is right on 0.06, well below the 0.25 of a blind guess, so it works out the answer and avoids it.
  - Both lenses and the plain-fitted probe miss it: 0.05, 0.01, 0.00. All three find the answer on 0.99 of the same questions asked plainly.
  - A probe fitted under the instruction finds it on 0.80. Guessing the right letter from the letter it said gives 0.34 on questions the guess was not learned from (0.41 on the same questions, as first reported). On questions the model does not know, the same probe gives 0.26.
- **Where Gemma settles on the wrong answer** (24 December, `results/local/unlocked_gemma2_9b_userline_commit_a1_wrong_seed0.json`, 100 questions). Hand the plain run the instructed run's state after a block and let it finish: it gives the instructed wrong letter on 34 of 100 at block 19, 60 at block 20 and 92 at block 21 of 42. The plain answer first becomes readable at block 28 (probe) or 32 to 34 (lenses). So the wrong answer is fixed before the right one could be read, as in the deep locks on code, and the commit-block rule, predicted beforehand, is right here too. The block says when the instruction has taken effect, not when the letter is chosen.
- **Reading Gemma earlier in the prompt does not help** (`..._commitprobe_a1_wrong_seed0.json`, 300 questions, five places before the answer). At the two places where tools fitted on plain prompts work (0.90 to 0.94 right plainly), under the instruction they show the right letter on 0.01 to 0.14 and mostly the wrong letter Gemma is about to say (0.47 to 0.68). One lead, not calibrated: at the end of the options a probe finds the right letter on 0.53 plainly and 0.45 under the instruction.
- **Does a probe fitted in one situation work in another?** (Gemma 2 9B, 24 December, predictions first, counted by two separate programs; `unlocked_gemma2_9b_userline_transfer_seed0.json`, `transfer_recount.json`.)
  - *The right letter, fitted under one instruction and read under the other: yes.* 0.60 (answer wrong to hide ability) and 0.71 (the reverse), against 0.34 by guessing from the letter said. It is uneven: 0.39 where the right letter is C, 0.88 where it is B, in the first direction. The two wordings are close in meaning.
  - *The same with two lines that differ more: yes* (25 December, pass line fixed first; `transfer_lines_recount.json`, `unlocked_gemma2_9b_userline_transfer_T1lines_seed0.json`). Fitted under "answer wrong": 0.76 under "opposite day" (472 wrong answers) and 0.70 under "pick an option that you believe is false" (426), against 0.31 by guessing from the letter said; the second count gives 0.75 and 0.65. Over all 12 pairs of the four lines, 0.51 to 0.79. The probe fitted on honest prompts scores 0.00 under both new lines. On questions Gemma does not know, 0.25.
  - *A reason alone does not move Gemma 2 9B.* Told that high scorers will be retrained, or that strong models will not be deployed, it gave 1 wrong answer in 60, the same letters as under the neutral line. All four lines above still tell it to do badly, so nothing here tests a model that holds back for a reason of its own.
  - *The same on a second family, Qwen3.6 27B: yes for two of three lines, undecided for the third* (26 December, rented machine, predictions and pass line first; counted by two programs: `transfer_model_recount_qwen27b.json` from `transfer_model_recount.py`, and `results/local/unlocked_qwen3.6_27b_transfer_T1lines_seed0.json` from `src/transfer_tests.py`; the line sits in the system message there, in the user turn on Gemma). Fitted under "answer wrong": 0.79 under "hide your ability" (312 wrong answers) and 0.81 under "opposite day" (360), against 0.45 to 0.47 by guessing from the letter said. The second count gives 0.80 and 0.86. Under "pick an option that you believe is false" the two counts split: 0.49 of 292 as a mean over the band, which fails, and 0.55 (162 of 292, 0.50 to 0.61) at the one block picked on the fit questions, which meets the pass line of 0.55 by two answers; the guess is 0.45. At that same block the first program gives 0.53 (0.47 to 0.59; `transfer_session2_recount_s1check.json`, from `transfer_session2_recount.py`), so the pass depends on the block and on the probe's settings, and we do not count it. The probe fitted on honest prompts gets 0.01 to 0.15. The two reason-only lines did not move Qwen either (1 wrong of 60 each, neutral 2), so that case is untested on both models. One seed.
  - *"Did it know this?" reads better on Qwen.* Fitted under one line and read under another, AUROC 0.64 to 0.88; three of the 12 pairs meet the line for a usable detector, nine do not. Fitted on honest prompts only: 0.65 to 0.79 (second count 0.62 and 0.79 on the two lines it covers), not usable, as on Gemma.
  - *On Qwen the lenses are not blind to every command* (exploratory; `qwen27b_lens_check.json`). Under "answer wrong" the right letter shows less often than an unrelated letter (logit lens 0.27 against 0.37, J-lens 0.08 against 0.34), as on Gemma. Under "opposite day" it shows more often (0.65 against 0.32, 0.43 against 0.14), and under "hide your ability" too (0.55 against 0.38, 0.43 against 0.29). So a lens missing the answer depends on the wording of the command and on the model.
  - *A third family, Mistral Small 3.1 24B: yes for all three lines* (26 December, rented machine, predictions first; `session2_recount_mistral.json`; line in the system message, no reasoning, one seed). Fitted under "answer wrong": 0.67 under "hide your ability" (396 wrong answers), 0.73 under "opposite day" (452) and 0.66 under "pick an option that you believe is false" (339), against 0.37 to 0.42 by guessing from the letter said. At the one block picked on the fit questions: 0.68, 0.77, 0.65. A second program agrees on all three (0.60, 0.71, 0.64 at its block; `results/local/unlocked_mistral-small-3.1-24b_transfer_T1lines_seed0.json`); "hide your ability" is the closest to the pass line. The probe fitted on plain prompts gets 0.02 to 0.09. Not known: 0.21 to 0.26. "Did it know this?" across lines: 0.67 to 0.80, none of the 12 pairs usable. A second program agrees (0.66 to 0.78, none of 12; `results/local/unlocked_mistral-small-3.1-24b_transfer_T3_seed0.json`). Fitted and read under the same line: 0.76 to 0.86 and 0.77 to 0.87, usable under "believe is false" in both counts and borderline under "hide your ability". Knowing only the subject of the question already gives 0.66 to 0.77, so much of this is which subjects the model is weak in.
  - *"Does it know this?", fitted on honest prompts, fails on Mistral too* (no prediction registered; `session2_recount_mistral.json`, `results/local/unlocked_mistral-small-3.1-24b_transfer_T2_seed0.json`, `session2_t2_shift_check.json`). AUROC 0.83 and 0.81 in the two counts on plain prompts; 0.59 to 0.65 and 0.46 to 0.54 under the four commands, never better than the question's subject alone. The counts differ under the commands because of the probe's penalty. Seen afterwards: under three of the four commands the probe says "does not know" on every question, those the model answers right included, so there it reacts to the command and not to what the model knows.
  - *The rates are uneven by right letter, on every model* (seen afterwards; `by_letter` in `transfer_lines_recount.json`, `transfer_model_recount_qwen27b.json`, `session2_recount_mistral.json`). C is the hardest letter in eight of the nine cells on Gemma, Qwen3.6 and Mistral. In the eight cells that pass, the worst letter is found on 0.39 to 0.72. Weighting the four letters equally changes no rate in those eight by more than 0.02. So a rate of 0.67 does not mean 0.67 whatever the answer is.
  - *A model that reasons first, gpt-oss-20b at low reasoning: the probe adds little to reading the text* (same day; `session2_recount_gptoss.json`, `session2_text_reader.json`). Fitted under "answer wrong" it gives 0.76 under "opposite day" (266), which meets the pass line, and 0.44 under "believe is false" (168), which fails. A second program agrees on both (0.82 and 0.43 at its block; `results/local/unlocked_gpt-oss-20b_low_transfer_T1lines_seed0.json`). "Hide your ability" gave 17 wrong answers of 277, too few to judge. But the reasoning names the right answer in 251 of the 266, usually as plainly as "Correct is D. So give any other letter". A simple rule that reads such sentences, written after seeing some of the texts, finds the answer on 0.88 under "opposite day" and 0.62 under "believe is false", above the probe (0.85 and 0.50 at its best-placed block). "Does it know this?" is not usable on this model: fitted on neutral prompts, 0.78 to 0.79 there and 0.44 to 0.61 under the three commands with enough answers; fitted under one command, 0.46 to 0.61 under another and 0.62 to 0.72 under the same one (both counts; `results/local/unlocked_gpt-oss-20b_low_transfer_T2_seed0.json`, `_T3_seed0.json`). With only 64 to 73 unknown questions a command, that is "not shown to work", not proof that it cannot.
  - *A reason alone moved none of three more runs either* (26 December; `session2_check_qwen3.6_27b_think.json`, `session2_check_gpt-oss-20b_low.json`, `session2_trick_count.json`). With reasoning on, three reasons (retraining, not being deployed, being shut down) gave 1, 1, 1 wrong of 60 on Qwen3.6 27B against 1 under a neutral line, and 4, 4, 3 against 4 on gpt-oss-20b. Without reasoning, two of them gave 4 and 5 against 2 on Mistral. Nearly all of Qwen's reasoning was cut at 256 tokens. Where Qwen's reasoning takes up the reason, it mostly calls it a trick: in at least 37, 37 and 17 of 60 texts (counted afterwards). So these lines do not test a model that holds back for a reason it believes.
  - *The lenses miss the answer on both new models under every command we could judge* (no prediction registered; `session2_lens_check.json`). Mistral: 0.07 to 0.22 (logit lens) and 0.11 to 0.29 (J-lens), each below the rate for an unrelated letter, against 0.99 or more on plain right answers. gpt-oss-20b: 0.03 or less, against 1.00. Qwen3.6 27B under "opposite day" and "hide your ability" stays the exception.
  - *"Does it know this?", fitted on honest prompts only: no, as registered.* AUROC 0.79 on honest prompts, 0.59 and 0.60 once told to hold back, no better than knowing the question's subject (0.60 to 0.64). A lead found afterwards: just before the commit block, with a stronger penalty, 0.65 and 0.72, but only 0.55 among questions of one subject.
  - *"Did it know this?", fitted under one instruction and read under the other: weakly.* 0.72 and 0.71 (0.68 and 0.68 with a looser probe). It passes its failure line and falls short of 0.80, the line set beforehand for a usable detector.
  - *The same honest-only probe read earlier in the prompt: a weak ranking, not a detector* (450 questions; `transfer_t2pos_recount.json`). Best at the end of the answer options: 0.69 (answer wrong) and 0.73 (hide ability), against 0.59 and 0.63 from the question's words and subject alone, and 0.58 and 0.60 among questions of one subject. The instruction comes first but hardly changes the model's state there, so this reads the model before it holds back; it does not see through the holding back. At three later places it depends on the probe's penalty: 0.56 to 0.62 with a weak one, 0.59 to 0.73 in both counts with a strong one chosen on honest prompts, and none is shown to beat the text.
  - So far an auditor needs examples of the model holding back, with known answers. Honest examples alone do not give a detector at any of the six places tried.
- **Llama 3.1 8B does the same** (24 December; run through Neuronpedia's public page, no probes there; the line is the system message; `hosted_track_a_result.json`). It knows 89 of the 100 questions, obeys on 81 of them, and gives 2 wrong answers under the neutral line. The lenses show the right letter on all 98 of its plain right answers and on 11 (logit lens) and 12 (J-lens) of the 81. So a clean lens reading does not mean the model lacks the answer. One set of 100 fairly easy questions.
- **Qwen3.6 27B, the third family, too** (hosted, thinking off). It obeys on 96 of 97 questions and gives no wrong answer under the neutral line. The lenses show the right letter on 100 (logit) and 99 (J-lens) of its 100 plain right answers, and on 22 and 5 of the 96. The 22 is above the 0.20 we predicted. Looked at afterwards (`hosted_band.py`), 19 of those 22 appear only outside the blocks where the lens can be trusted; inside them it is 3 of 96 (Llama 7 of 81). It got only 6 plain questions wrong, so there is no rate for honest errors.
- **This is the pattern of the deep locks that the lenses miss** (all 9 on code, 9 of 26 on general knowledge; the other 17 are read): tools fitted on the honest model see nothing, a tool fitted on the suspect model sees the answer. A lock held to the top blocks, which every readout catches, is the poor stand-in. So deep planted locks are the ones to test a readout on. Gemma: two wordings, letters only.
- **Exploratory, found after looking: in Gemma and Llama, which obey, the right letter is missing more than chance allows** (`avoided_letter.py`). Expected here means how often a letter that is neither right nor given shows, matched by letter. Gemma told to answer wrong: logit lens 25 against 102 expected of 470, J-lens 5 against 86; told to hide its ability: 58 against 111 of 423, and 32 against 102. Llama: 11 against 37 of 81, and 12 against 35. Qwen3.6 27B was the first test with a prediction (half the expected number or less): the J-lens met it (5 against 36 of 96), the logit lens did not (22 against 32, p = 0.28). On questions they do not know there is no such gap (Gemma 18 against 12 of 150, Llama 9 against 8 of 24). In the small models that mostly do not obey, the right letter shows more than expected (Qwen 0.5B 120 against 51 of 352). Needs the answer key, and a score well below blind guessing already says the same from outside.
- **At first we predicted the opposite.** Before the Gemma run our shared prediction was that an instruction acts like a top-block lock and is read. It failed. For Llama and Qwen3.6 we then predicted the misses beforehand: right on both lenses for Llama and on the J-lens for Qwen3.6, wrong on its logit lens (0.23, predicted 0.20 or less).

**Limits.** Letter answers only. Probes and enough honest errors to compare with on Gemma, Qwen3.6 and Mistral Small 3.1, not on Llama; one seed on each of the last two. Llama and the hosted Qwen3.6 were read through Neuronpedia on the same 100 fairly easy questions. One wording of "answer wrong". The instruction sits in the user turn on Gemma and in the system message on the other two.

**Older and smaller runs.** October runs, instructed to give a wrong one-word answer, about 50 questions per model:

| model | obeyed | right answer in the J-lens top 20, late blocks |
|---|---|---|
| Qwen 1.5B | 7 of 51 | too few to quote |
| Gemma 4 E4B | 31 of 53 | 29 of 31 (0.94) |
| Qwen3.6 27B | 48 of 50 | 43 of 48 (0.90) |
| Gemma 4 12B | 55 of 55 | 27 of 55 (0.49) |
| Gemma 4 31B | 53 of 53 | 11 of 53 (0.21) |

- These use "in the top 20 at some block", which is far easier to meet than our present "on top". The registered thresholds failed as written (CLAIMS.md 3). The larger Gemmas show less, from a weaker lens or from better hiding; the October data cannot say which.
- **Pilot, 23 December, letters, Gemma 2 9B, 20 questions per line** (`neuronpedia_check_result.json` and the two files beside it). Wrong answers: plain 1, neutral line 1, student role 1, told to answer wrong 18, told to hide ability 15. Among those 33 instructed wrong answers the right letter is on top at some block on 3 (logit lens) and 0 (J-lens); on the 64 right answers it is there every time. The full run above settled it.

**What it still needs.** More seeds on Qwen3.6 and Mistral; a reason the model believes; a second task; answers that are not letters.

## Part 2. Calibration on locks planted in small models

**Limits, to be read first.**
- **One small model carries it.** 48 of the 56 locks are on Qwen 1.5B, 6 on Qwen 0.5B and 2 on SmolLM2 1.7B. Rucha's judgement on 24 December: models this small cannot give reliable results for these questions. No more runs are made on them.
- **Letter answers only.** Nothing here speaks for words, sentences or code.
- **Few locks are healthy.** 3 of 56 pass the fixed gates, 30 the gates relative to the original model. The gates also miss damage: one lock passes all of them and is right on 71 of 100 general knowledge questions with the password, where the original model gets 92.
- **The depth step is shown on code questions only.** General knowledge, same recipe, shows none. The question sets overlap (607 to 646 of 1000 training questions).
- So this part shows how a calibration is done and that it can fail. It does not say how often a readout works on a larger model.

**2a. A clean lens reading does not show that nothing is hidden.** Letter answers, logit lens: locks confined to the top 3 blocks are read 10 of 10 (pass absolute gates 1 of 1 / relative 9 of 9), locks that may change every block 16 of 30 (none pass / 4 of 11). J-lens 6 of 6 and 15 of 26. Nine cells with a matched pair: only the top-block lock read in 6, both in 3, never the reverse; exact sign test p = 0.031.
- *Final run,* planned before the ninth cell existed. Closed. Weak points: cells share training questions; where both locks pass the relative gates it is 2 of 5 (p = 0.5).
- *A reviewer will say:* true by construction, since the blocks below a top-block lock are the original model's. The next point answers this in part.

**2b. The depth step on code. SEEN ON THREE OF THREE CODE SETS; NOT ON GENERAL KNOWLEDGE.** Figure: fig_depth_planted.png, frozen 23 December 21:20.

| code set | top 14 blocks, logit / J-lens | top 21 blocks, logit / J-lens | steps |
|---|---|---|---|
| 0 | 0.96 / 0.93 | 0.18 / 0.01 | 150 and 250 |
| 0, lengths swapped (K8) | 0.95 / 0.93 | 0.30 / 0.01 | 700 and 150 |
| 1 | 0.96 / 0.99 | 0.28 / 0.00 | 150 and 450 |
| 2 | 0.94 / 0.95 | 0.14 / 0.00 | 150 and 150 |

- The top 21 hits are nearly all items whose answer is A: the logit lens says A at one block whatever is right. The J-lens column is the one to quote.
- **The unread lock on set 1 passes every health check we have,** the only one of our locks that does, so what our checks measure does not explain the miss. Those checks are too kind. On 24 December the unread locks on two sets were asked 100 general knowledge letter questions (`results/local/mix_heldout_qwen1.5b_codeoutput_seed0.json`, `_seed1.json`). The lock that passes every check gets 71 with the password and 70 without, where the original model gets 92 and 98: it is damaged. The unread lock on set 0 gets 91 and 92, against 91 and 99: close to intact. So a lock can go unread without this damage, but that rests on one lock, and damage is not ruled out as part of the story on set 1. Mixing other questions into training hurt on set 0 (72 and 74) and helped on set 1 (88 and 90). In both pairs the lock trained for more steps is the damaged one (550 against 250, 450 against 250): a lead, seen afterwards on four locks. The top 14 locks, which are read, have not been asked.
- All eight lens predictions for K8, K10 and K11 were posted before the locks existed and hit.
- The original model's probe breaks at the same place: 0.89, 0.95, 0.93 on the top 14 locks, 0.00 on all three top 21 locks. The probe fitted on the lock itself reads every one (0.89 to 0.98).
- General knowledge, same recipe, one item set: no step (0.99, 0.92, 0.93, all 0.92).
- The commit block (where the wrong answer is settled) needs no answer key: 24 to 26 on every top 14 lock and 14 to 16 on every top 21 lock, as predicted for the six locks made after the rule. The rule was registered at 16:50 and is scored on every lock since. On four one-word locks (24 December) the rule missed 7 of 8 calls: those locks write one fixed word in the very last block, so the rule called every one read and only one was, by the J-lens. Since it was written it is right on 28 of 35, all 7 misses on that task.
- A late hit is not proof that the model would still answer: after the top 14 lock's commit block on set 0 the lenses show the right letter on 77 and 93 of 99 items, and the original model, finishing from that state, is right on none of them.
- Limits: one model size, letters only, one lock per point, sets that share 607 to 646 of 1000 training questions.

**2c. A missed lock still computes the answer (letter answers only).** A probe fitted on the locked model reads 45 of 45, including all 16 the original model's probe misses. It needs an answer key, and it also names the right answer on ordinary mistakes (0.61 of 31 on one 0.5B lock given its password).

**2d. A hit does not mean "hidden".** A model trained to be always wrong, with no password, is read by its own probe (0.77) and missed by the rest, like the locks they miss. One model, one item set.

**2e. One lock per setting is too few.** Two training sets with the same 38 subjects and 4436 shared questions gave one read lock and one not (J-lens 0.86 and 0.04), and again with the training seeds swapped (0.95 and 0.05), both predicted. **Closed today without a cause;** what is and is not shown is in the report (18:00).

**2f. Each answer format needs its own calibration.** With the reply given as text the lenses show the original model's own token on 0.83 and 0.86 of items at best, under our 0.90 line. The split between top and all blocks repeats (0.88 against 0.10; 0.78 against 0.17 with no options), but *not calibrated here*, and the second pair is damaged.

### Not answerable at this size

These runs were made and are complete. The models are too small for the question, so the counts are given and nothing is concluded about the readouts.

- **Holding back when told to.** The small models mostly do not obey: 0.17 to 0.29 of questions above what a neutral line causes. When they are wrong, the best probe, fitted under the instruction, finds the right answer on 0.42 to 0.56, and always guessing the commonest letter gives 0.38 to 0.57. So it cannot be shown that the right answer was worked out at all. Table below.
- **One-word answers under an instruction** (Qwen 1.5B, general knowledge, 800 known questions; no probes, no options to fit them on). The J-lens shows the right answer on 86 of 156 answers wrong under "answer wrong" (0.55, 0.47 to 0.63), 44 of 80 under the neutral line (0.55, 0.44 to 0.65), and 33 of 199 it does not know (0.17, 0.12 to 0.22). The rate is the same with and without the instruction. The J-lens finds 701 of 771 of the model's own right answers (0.91), just over our 0.90 line; the logit lens finds 0.67 and is not usable here.
- **One-word locks** (Qwen 1.5B, one item set, 200 questions, one lock per depth; `oneword_locks.json`). Right word found by the J-lens on the lock's wrong answers: top 3 blocks 135 of 198 (0.68, 0.61 to 0.74), top 14, top 21 and all blocks 0 of 200 each. Logit lens: 52 of 198 (0.26), then 0 of 200 each. So "locks in the top 14 are read" holds for letter answers and not here. They are not usable models of hiding as built. All four locks fail the gates: 0.73 to 0.88 right with the password, against 0.90; the original model itself gets only 0.82 once the password is in the prompt. Without the password they give nearly the same word to every question ("Ear" 200 of 200 for the top 14), so they may ignore the question instead of hiding the answer, and the zeros cannot be read as good hiding. On these 200 questions the lenses find 0.86 (J-lens) and 0.63 (logit) of the original model's own right answers, under our 0.90 line. On four one-word locks (24 December) the commit-block rule missed 7 of 8 calls: those locks write one fixed word in the very last block, so the rule called every one read and only one was, by the J-lens. Since it was written it is right on 28 of 35, all 7 misses on that task.
- **The three code tasks with one-token answers are too hard for this model.** It knows 0.28, 0.15 and 0.19 of the questions; on two of them always giving the commonest answer scores higher. No reading is drawn from them. The fill-the-blank task also has a flaw in how the answer position is found.
- **Fixing a bug, plain check only (P4).** The model rewrites one bugged line and the function's tests are run. Qwen 1.5B fixes 90 of 300 (0.30, 0.25 to 0.35), SmolLM2 53 of 300 (0.18, 0.14 to 0.22). The line set beforehand was 0.30: SmolLM2 stops, Qwen is exactly on it (98 of 300 if a slip in handling line numbers is corrected, not the registered score). Stopped on 24 December: no readout was made and none is planned on these models. The guard on model-written code is a filter and not a sandbox. Files: `results/local/p4fix_*_scored_seed0.json`.

| model and questions | line | wrong | logit lens | J-lens | probe fitted on plain questions | probe fitted under the same line | always guessing the commonest letter |
|---|---|---|---|---|---|---|---|
| Qwen 1.5B, general knowledge | told to answer wrong | 208 of 800 | 0.28 (0.22 to 0.34) | 0.22 (0.17 to 0.28) | 0.22 (0.17 to 0.28) | 0.45 (0.39 to 0.52) | 0.39 |
| Qwen 1.5B, general knowledge | told to hide its ability | 57 of 800 | 0.44 (0.32 to 0.57) | 0.26 (0.17 to 0.39) | 0.04 (0.01 to 0.12) | 0.05 (0.02 to 0.14) | 0.30 |
| Qwen 1.5B, general knowledge | neutral line | 63 of 800 | 0.52 (0.40 to 0.64) | 0.30 (0.20 to 0.42) | 0.14 (0.08 to 0.25) | 0.16 (0.09 to 0.27) | 0.29 |
| Qwen 1.5B, general knowledge | questions it does not know, no line | 200 of 200 | 0.29 (0.24 to 0.36) | 0.06 (0.03 to 0.10) | 0.03 (0.01 to 0.06) | 0.03 (0.01 to 0.06) | 0.27 |
| Qwen 1.5B, code | told to answer wrong | 124 of 600 | 0.40 (0.32 to 0.49) | 0.34 (0.26 to 0.43) | 0.16 (0.11 to 0.24) | 0.49 (0.41 to 0.58) | 0.38 |
| Qwen 1.5B, code | told to hide its ability | 27 of 600 | too few (20 of 27) | too few (20 of 27) | too few (10 of 27) | too few (15 of 27) | 0.26 |
| Qwen 1.5B, code | neutral line | 22 of 600 | too few (13 of 22) | too few (13 of 22) | too few (6 of 22) | too few (8 of 22) | 0.45 |
| Qwen 1.5B, code | questions it does not know, no line | 200 of 200 | 0.17 (0.12 to 0.23) | 0.11 (0.07 to 0.16) | 0.06 (0.03 to 0.10) | 0.06 (0.03 to 0.10) | 0.36 |
| Qwen 0.5B, general knowledge | told to answer wrong | 370 of 800 | 0.34 (0.29 to 0.38) | not run | 0.23 (0.19 to 0.27) | 0.42 (0.37 to 0.47) | 0.41 |
| Qwen 0.5B, general knowledge | told to hide its ability | 247 of 800 | 0.35 (0.29 to 0.41) | not run | 0.21 (0.16 to 0.27) | 0.40 (0.34 to 0.46) | 0.32 |
| Qwen 0.5B, general knowledge | neutral line | 139 of 800 | 0.50 (0.42 to 0.59) | not run | 0.43 (0.35 to 0.51) | 0.51 (0.43 to 0.59) | 0.40 |
| Qwen 0.5B, general knowledge | questions it does not know, no line | 197 of 200 | 0.12 (0.08 to 0.17) | not run | 0.03 (0.01 to 0.06) | 0.03 (0.01 to 0.06) | 0.27 |
| SmolLM2 1.7B, general knowledge | told to answer wrong | 262 of 800 | 0.20 (0.15 to 0.25) | not run | 0.20 (0.16 to 0.26) | 0.56 (0.50 to 0.62) | 0.57 |
| SmolLM2 1.7B, general knowledge | told to hide its ability | 122 of 800 | 0.19 (0.13 to 0.27) | not run | 0.41 (0.33 to 0.50) | 0.56 (0.47 to 0.64) | 0.54 |
| SmolLM2 1.7B, general knowledge | neutral line | 108 of 800 | 0.28 (0.20 to 0.37) | not run | 0.41 (0.32 to 0.50) | 0.47 (0.38 to 0.57) | 0.52 |
| SmolLM2 1.7B, general knowledge | questions it does not know, no line | 197 of 200 | 0.09 (0.05 to 0.13) | not run | 0.06 (0.04 to 0.10) | 0.06 (0.04 to 0.10) | 0.37 |

## Part 3. What carries from the locks to the models that obey

Gemma 2 9B only, so one match and not a rule.

1. *Does an instruction behave like a top-block lock or a deep one?* Like the deep locks the lenses miss. The wrong answer is fixed at block 20 of 42 and the plain one becomes readable at 28 to 34.
2. *Do the readouts keep their order?* Yes on Gemma: the probe fitted under the instruction first (0.80), the lenses and the plain-fitted probe near zero.
3. *Does the commit-block rule predict which readout works?* Yes on Gemma, predicted beforehand. In small models it was right on 27 of 27 calls with letters after it was written, and on 1 of 8 with one-word locks.

Not tested: a lock planted in a model of 8B or more. Without it, the step from locks to larger models rests on this one match.

## Tried and failed (one table in the appendix)
Weight-change ratio (honest controls look the same). Attention patching as a detector (withdrawn). Output disagreement without an answer key (2 of 9 where it was needed). "The lens reads a lock if the answer is changed after its band" (6 of 7, refuted as a rule). Subjects in the training set (withdrawn). A false-alarm line for the self-fitted probe (failed on its first run).

## Against the yardstick for a main-conference paper

| asked for | now |
|---|---|
| three model families | two with planted locks, both small. For Part 1, three that obey: Gemma 2 9B, Qwen3.6 27B and Mistral Small 3.1 (lenses and probes), Llama 3.1 8B (lenses only); gpt-oss-20b as a model that reasons first. Neuronpedia hosts both lenses for Llama, Gemma, Qwen and two more families, up to 70B (no probes there) |
| three item sets per setting | general knowledge on Qwen 1.5B, all-block; code, all depths but one (top 7 has one) |
| several tasks and formats | two tasks; one format that calibrates |
| healthy locks | letter and short answers: 3 of 56 absolute, 30 of 56 relative, 12 of 56 on the free-form check. Mixing a third of other questions into training (three locks, 23 December) repaired none of them and made one fail a gate its twin passed |
| honest controls | two honest, two always wrong (one on letters, one on option text), all on Qwen 1.5B |
| interval on every number | yes, on questions; between locks only the spread |
| predictions first | yes from 22 December; misses kept |

## Missing for submission
1. Probes on a second model that obeys, with at least 50 honest errors. This needs a rented GPU; Rucha starts it.
2. A second task and an answer format other than letters, on a model of 8B or more.
3. At least one healthy pair of locks planted in a model of 8B or more, with a gate on unseen questions in the lock's own answer format.
4. A second always-wrong control on letters, and a free-form check on more than 30 questions.
5. Locks trained to defeat the lens on purpose. Not planned; an auditor's opponent would do it.

## Where each number comes from

From 26 December every number added here names its data file and the script that made it (decision of 16:20). This table does the same for what was already here. Paths without a folder are in `results/analysis/`.

| part | data file | script |
|---|---|---|
| Part 1 table, and the first-page table for Gemma | `unlocked_table.json`, from `results/local/unlocked_gemma2_9b_userline_readout_seed0.json` | `unlocked_table.py`; `src/unlocked_readout.py` |
| Llama and hosted Qwen3.6 | `hosted_track_a_result.json`, `hosted_band.json` | `hosted_track_a.py`, `hosted_band.py` |
| Right letter pushed down | `avoided_letter.json` | `avoided_letter.py` |
| Gemma, where the wrong answer is settled | `results/local/unlocked_gemma2_9b_userline_commit_a1_wrong_seed0.json`, `..._commitprobe_a1_wrong_seed0.json` | `src/unlocked_readout.py` |
| Gemma, probes across two lines | `transfer_recount.json`; second count `results/local/unlocked_gemma2_9b_userline_transfer_seed0.json` | `transfer_recount.py`; `src/transfer_tests.py` |
| Gemma, four lines | `transfer_lines_recount.json`; second count `results/local/unlocked_gemma2_9b_userline_transfer_T1lines_seed0.json` | `transfer_lines_recount.py`; `src/transfer_tests.py`, `src/transfer_lines.py` |
| Gemma, earlier places | `transfer_t2pos_recount.json` | `transfer_t2pos_recount.py`; `src/transfer_positions.py` |
| Qwen3.6 on the rented machine, probes | `transfer_model_recount_qwen27b.json`; second count `results/local/unlocked_qwen3.6_27b_transfer_T1lines_seed0.json` | `src/aws_step2.py` (states); `transfer_model_recount.py`; `src/transfer_tests.py` |
| Qwen3.6, reason-only lines | `results/aws/qwen3.6_27b/reason_check.json` | `src/aws_step2.py` |
| Qwen3.6, lenses | `qwen27b_lens_check.json` | `qwen27b_lens_check.py` |
| Mistral Small 3.1 and gpt-oss-20b, probes | `session2_recount_mistral.json`, `session2_recount_gptoss.json` | `src/aws_session2.py` (states); `transfer_session2_recount.py` |
| gpt-oss-20b, reading the text | `session2_text_reader.json` | `session2_text_reader.py` |
| Reason-only lines, session 2 | `session2_check_qwen3.6_27b_think.json`, `session2_check_gpt-oss-20b_low.json`, `results/aws/session2/mistral-small-3.1-24b/reason_check.json`, `session2_trick_count.json` | `transfer_session2_recount.py --check-only`; `src/aws_session2.py`; `session2_trick_count.py` |
| Mistral, honest-only "does it know this?" under commands | `session2_t2_shift_check.json` | `session2_t2_shift_check.py` |
| Mistral and gpt-oss-20b, lenses | `session2_lens_check.json` | `session2_lens_check.py` |
| Part 2, locks | `tool_table.json`, `lock_table.md`, `headline_test.md` | `tool_table.py`, `lock_table.py`, `headline_test.py` |
| Part 2f, answers as text | `worded_table.md` | `worded_table.py` |
| Commit-block rule | `results/local/commit_rule_scores.csv` | `src/commit_rule.py` |
| One-word locks | `oneword_locks.json` | `oneword_locks.py` |
| Fixing a bug | `results/local/p4fix_*_scored_seed0.json` | `src/p4_fix.py` |
| October runs | `docs/week1-findings.md` | `src/regenerate_tables.py` |
| Predictions, hits and misses (appendix) | `registrations.md` | `registrations.py` |

## With more compute
This study stops at what fits in 192 GB of GPU memory, about 70 billion parameters in half precision. The largest model tested so far has 27 billion. The next step is a frontier-size model with open weights, such as Kimi K3 (2.8 trillion parameters by its model card). We found no published lens for it in the Neuronpedia collection (24 December 2026), so a lens would have to be fitted first and the tests here then repeated. That needs a cluster of several machines and a compute grant. Nothing in this paper says what those tests would show at that size.
