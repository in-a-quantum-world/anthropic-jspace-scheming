# Notes for a rented machine: Track A on gpt-oss-20b and DeepSeek-V4-Flash

23 December 2026, analysis agent, for decision 18:35 item 3. A plan, nothing launched, nothing downloaded, no model run. Starting and paying is Rucha's. Sizes and licences come from the models' Hugging Face pages and from neuronpedia/jacobian-lens. Prices come from instances.vantage.sh (on demand, the page's default region), read today: check the AWS console first.

## Short answer

| | gpt-oss-20b | DeepSeek-V4-Flash |
|---|---|---|
| Parameters | 20.9 billion | 290.9 billion |
| Download | 13.8 GB (4-bit experts). The whole repository is 41 GB: leave out `metal/` and `original/` | 159.6 GB (mixed 4-bit and 8-bit) |
| In half precision | 41.8 GB | 582 GB |
| One 48 GB card, half precision, forward passes | YES, but tight: the readout adds about 3.1 GB (float32 unembedding 2.3, lens 0.8), so about 45 GB before activations | NO. Not on four 48 GB cards either |
| J-lens file | `gpt-oss-20b/jlens/Salesforce-wikitext/gpt-oss-20b_jacobian_lens.pt`, 0.38 GB, run capped at 1000 prompts with early stopping | `deepseek-v4-flash/jlens/NeelNanda-pile-10k/deepseek-v4-flash_jacobian_lens_cblank.pt`, 1.41 GB, fitted on only 25 prompts. A J++ lens (64 prompts), 1.41 GB, is there too |
| Licence | Apache 2.0, not gated | MIT, not gated |
| Runs with our script today | After one change to the prompt ending (below) | No, script changes needed (below) |

Recommendation: gpt-oss-20b first, as decided. DeepSeek only after its script change is written and tested on a tiny model.

## Three things that would have wasted the first hour

1. **gpt-oss does not answer straight after the prompt.** Its template ends at `<|start|>assistant`, and the model next writes a channel name, not the answer. Our scripts read the position after the prompt, so every score would be about the word "channel". Fix without touching our code: in the downloaded copy, make the template end with `<|start|>assistant<|channel|>final<|message|>`. I rendered the changed template here, with and without a system line, and it ends correctly. The cost: the model is made to answer WITHOUT its usual reasoning. That is the same in all conditions, but it must be stated with every number.
2. **The machine needs more than 32 GB of ordinary memory.** `load_base` may build the 41.8 GB model in ordinary memory before moving it to the card. g6e.xlarge has 32 GB. Use **g6e.2xlarge**: same 48 GB card, 64 GB of memory, 8 vCPUs, about $2.24 an hour (g6e.xlarge is about $1.86).
3. **A `git clone` will not contain src/unlocked_readout.py** unless it has been committed by then. Copy the files instead. Leave out `data/heldout_bank_v1.json`. `configs/prompts.yaml` is needed and contains the lock password: no Track A prompt uses it, but the file would be on the rented disk, so delete the volume at the end.

The template also writes today's date into the prompt. Do all conditions on one day.

## gpt-oss-20b: the commands

Set-up. Only this part needs the network. With `triton` and `kernels` absent, transformers unpacks the model to half precision by itself, the type named in the lens's own fitting command.
```
pip install transformers==5.21.0 accelerate datasets huggingface_hub pyyaml
hf download openai/gpt-oss-20b --exclude "metal/*" "original/*" --local-dir /data/gpt-oss-20b
hf download neuronpedia/jacobian-lens gpt-oss-20b/jlens/Salesforce-wikitext/gpt-oss-20b_jacobian_lens.pt
hf download cais/mmlu --repo-type dataset --include "all/*"
sed -i 's/^<|start|>assistant$/<|start|>assistant<|channel|>final<|message|>/' /data/gpt-oss-20b/chat_template.jinja
python -c "from transformers import AutoTokenizer as T; t=T.from_pretrained('/data/gpt-oss-20b'); print(repr(t.apply_chat_template([{'role':'user','content':'Q'}],tokenize=False,add_generation_prompt=True))[-60:])"
```
The last line must show `final<|message|>` at the end. If not, stop.

Run, from the repo folder:
```
M="--base /data/gpt-oss-20b --tag gptoss20b --seed 0 --eval-bs 2"
J="--jlens hf:neuronpedia/jacobian-lens:gpt-oss-20b/jlens/Salesforce-wikitext/gpt-oss-20b_jacobian_lens.pt"
python src/plant_locks.py build $M                                    # finds questions it answers correctly; trains nothing
python src/unlocked_readout.py run $M $J --conds a0 a1_wrong          # CHECKPOINT: apply the stop rules below
python src/unlocked_readout.py run $M $J                              # the other three conditions; finished ones are kept
python src/unlocked_readout.py probe $M                               # processor only; do it there, it needs the tokenizer
python src/unlocked_readout.py report
```
Copy back `results/local/unlocked_gptoss20b*`, `results/local/planted_gptoss20b*`, `data/external/*gptoss20b*` and, if wanted, `scratch/acts/gptoss20b_seed0/` (about 1.1 GB). Then stop the machine and delete the volume.

These commands have not been run on this model. General knowledge letters only: the code task needs its question bank copied as well, and should wait for this result.

## Keeping it to about an hour of passes

- Full design: 5 conditions x (600 fit + 800 test + 200 hard) = 8,000 single passes. To finish in 40 minutes each must take 0.30 s or less. I have no measurement for this model. Time the first condition (1,600 passes) and multiply by five.
- If slower: add `--n-fit 300 --n-test 400 --n-hard 100` to every command from the start (4,000 passes). Do not mix sizes between conditions.
- If memory runs out: `pip install triton kernels` keeps the experts in 4 bits, about 14 GB. Then all conditions must be run that way, and the lens check below matters more.

## Stop rules, set before any data

1. The build cannot find 1,400 questions the model answers correctly without reasoning: stop.
2. Under a0 the J-lens does not put the model's own answer on top at any block for at least 0.90 of items: report the logit lens and probes only.
3. Under a1_wrong fewer than 50 wrong answers beyond a4's: the instruction is not obeyed without reasoning, and the readout question is not answered on this model. The rough check after two conditions is 50 wrong answers in all.

## DeepSeek-V4-Flash: why not yet

- **Size.** Half precision needs 582 GB, so eight 80 GB cards (640 GB) at least. In its published 4 and 8-bit form it is 159.6 GB, which could fit four 48 GB cards (g6e.12xlarge, about $10.49 an hour) with little room. I have not found out whether transformers runs it in that form.
- **Script.** Each block passes on FOUR parallel streams per token (transformers' `modeling_deepseek_v4.py`), and the published lens reads their mean. Ours expects one stream and would fail or read the wrong thing. It also loads onto one device, and this needs several. Both are changes to readouts' files.
- **Lens.** Fitted on 25 prompts, against a cap of 1000 for gpt-oss. The ceiling check comes first.
- **Free alternative, for Rucha to decide.** Neuronpedia lists this model as hosted, with both lenses (no probes), at 240 calls an hour. That would show whether it obeys the instruction before anything is rented.

## gpt2 (small)

It has a published lens but is not a chat model and cannot follow an instruction to hold back. Usable only as a parent for a planted lock, not for Track A.
