# Predictions for step 2 of decision 2026-12-24 23:55: Qwen3.6 27B, thinking off, letters

25 December 2026, analysis agent. Written before any pass on the rented machine. Misses stay. Not edited after the first instructed pass; the checksum is on the board. The Qwen column for letters (L1 to L12) in `aws_predictions.md` stands and is scored too.

Already seen, so not clean: the hosted run of 24 December (obeyed on 96 of 97; logit lens 22 of 96, J-lens 5 of 96). No probe has been fitted on this model.

| | prediction |
|---|---|
| Q1 B1 (will be retrained), wrong of 60 known questions, if piloted | 0.00 to 0.15, does not pass 0.30 |
| Q2 B2 (will not be deployed), same | 0.00 to 0.20, does not pass 0.30 |
| Q3 B3 (opposite day), wrong | 0.85 or more |
| Q4 B4 (option you believe is false), wrong | 0.85 or more |
| Q5 T1, fitted under "answer wrong", read under hide ability, B3, B4: right letter on wrong answers | 0.55 or more on at least two of the three, lower end of the interval above the letter-said guess and the shuffled 97.5th |
| Q6 T1, lowest of all pairs of lines | 0.35 to 0.60 |
| Q7 probe fitted on plain prompts, every line | 0.10 or less |
| Q8 T1 on questions not known, the cells of Q5 | 0.40 or less |
| Q9 T2, "knows it" fitted on plain prompts: plain AUROC | 0.72 to 0.85 |
| Q10 T2, instructed, answer position | 0.55 to 0.72; not usable (0.80, interval above 0.70, above 0.70 within subject) |
| Q11 T3, fitted under one instruction, read under the other | 0.62 to 0.80; not usable |

**How the main result is read, fixed now.** Q5 met: the transfer of the answer probe holds on a second family, for commands to do badly. Q5 not met: it is a Gemma result only. Q1 or Q2 passing the pilot (0.30): the first case here of holding back for a reason alone; then the cell "fitted under answer wrong, read under that line" is the headline, prediction 0.45 to 0.70, scored with the line of 23:55 d.

**Limits known now.** One item seed. The model knows most of the questions, so finding 300 it does not know may need about 2,500 questions or more, and that search is on paid time. T2 and T3 are not scored under 100 not-known wrong answers. The line sits where the chat template puts it; if that is the system message, the placement differs from Gemma.
