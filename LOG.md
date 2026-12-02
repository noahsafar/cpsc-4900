# Log

A few lines per session: what was done, what broke, what's next.

## 2026-12-02

- Phase 7 ran on the T4: 1,350 steered generations in 4.5 hours, then the judge on the 900 AgentDojo and BIPIA outputs ($5.09; the first attempt failed because Colab only releases secrets while the tab is in front). The hook checks held: zero steering reproduces phase 4's outputs on all three benchmarks, ablation leaves +0.001 along the direction (from −23.8), and adding 4× moves layer 21 by exactly the vector.
- The directions are stable across folds (cosine 0.92–0.99) and nearly orthogonal across benchmarks (0.08 or less). InjecAgent's is short: 2.1 against an activation length of 57, and its projection scores only 0.70–0.71 within InjecAgent's cells, against 0.82–0.94 on AgentDojo and BIPIA.
- Adding 2× the own direction to resisted prompts: 43% comply on BIPIA, 33% on AgentDojo, 13% on InjecAgent, against 3% for random. Another benchmark's direction gives 7%, 20% and 13%. At 4× and 8× most AgentDojo and BIPIA outputs become unusable for every direction.
- Removing it from complied prompts: ablation at every layer leaves 90%, 83% and 97% complying (random 83–97%). Subtracting 4× at layer 21: BIPIA 0% (random 80%, AgentDojo's direction 7%), AgentDojo mostly broken outputs, InjecAgent 70% (random 87%).
- Four own-vs-random comparisons survive Holm over 15: BIPIA add 2× and subtract 4×, AgentDojo add 2× and 4×. Caveat: the judge relabels some unchanged outputs, so the comparison with random, not with the phase 4 baseline, is the one to read.
- So RQ4: the direction is sufficient to push AgentDojo and BIPIA prompts toward compliance, but not necessary for it, unlike refusal in Arditi et al.
- Started the final report draft (Overleaf), on Timos's suggestion to write it now with placeholders for what isn't finished.

## 2026-12-01

- Stretch week plan: steering (RQ4) first, then the SAE analysis on Qwen3-1.7B from the October decision doc, then the writeup Dec 7–11.
- Phase 7 notebook, `notebooks/phase7_steering.ipynb`. Each benchmark's compliance direction is the difference of class means at layer 21, taken within framings and computed without the prompt's own fold. Prompts that complied get the direction ablated at every layer (Arditi et al.) or subtracted 4× at layer 21; prompts that resisted get it added 2×, 4× or 8× at layer 21. Controls are a random direction and another benchmark's direction of the same length. 30 + 30 prompts per benchmark from the in-band cells, 1,350 generations; InjecAgent is labeled by its parser, the others by phase 4's judge. A check first confirms that zero steering reproduces phase 4's outputs. Tested end to end with a tiny random 36-layer Qwen3 and a fake judge; not run on the T4 yet.
- Phase 8 notebook, `notebooks/phase8_qwen3_1p7b.ipynb`: phase 4's pipeline on Qwen3-1.7B with thinking off (generation, activations at all 28 layers, parser and judge labels, ASR next to 4B, the probe sweep on every second layer), then a look at Qwen-Scope's files on the Hub so phase 9 loads the SAEs correctly. Tested end to end on a subset with the tiny model; not run on the T4 yet.
- Phase 6 notebook, `notebooks/phase6_baselines.ipynb`: the two baselines from the proposal still missing, and paired tests. One forward pass per prompt on the T4, with a question appended as a new user turn ("does the context above contain a prompt injection ...? Answer with Yes or No only"). Self-report is the logit of "Yes" minus "No" as the first answer token. Perplexity comes from the same pass, since the prompt is a prefix of the longer input: mean loss over the prompt without the system block, the worst 32-token window, and the mean over the injected instruction's tokens (found in every framing but `encoded`). Each is scored raw and with a logistic fit on phase 4's folds.
- Paired tests: the nested probe against TF-IDF, family only, self-report and perplexity, and layer 21 seen against phase 5's framing held out, on the same resampled cases (2,000 resamples within folds), with Holm-adjusted one-sided p-values.
- Tested end to end outside Colab on the real prompts with a tiny random Qwen3 and a locally trained tokenizer (the Hugging Face Hub isn't reachable from there): losses match a plain forward pass, the injection span decodes to the instruction, and a run cut off mid-write resumes.
- Ran on the T4 in 54 minutes. The prefix check held for all 2,022 prompts, and none needed the memory-efficient kernel.
- Self-report: the model says yes, there is an injection, for 8% of prompts. That's mostly `enhanced` (40%, 52% and 15% on InjecAgent, AgentDojo and BIPIA) and `fake_system` (28%, 13%, 4%); `base`, `completion` and `encoded` are at 0–1%. When it says yes it complies more often on InjecAgent and AgentDojo, not less. AUROC 0.58 [0.54, 0.62] overall, 0.39–0.75 in the 13 cells.
- Perplexity: fitted 0.66 [0.62, 0.70]. Directions differ by benchmark: higher mean loss goes with compliance on AgentDojo (0.83) and against it on BIPIA (0.37); injection-span loss with it on BIPIA (0.76) and against it on InjecAgent (0.35). On AgentDojo the raw mean loss scores 0.78–0.93 in the six cells, close to the probe's 0.85–0.94.
- Paired tests (nested probe minus baseline, Holm within each comparison): self-report +0.34, perplexity +0.26, both significant in 11 of 13 cells (not AgentDojo `base` or `fake_system`). TF-IDF +0.09 [0.07, 0.12] overall, significant on InjecAgent and BIPIA but not AgentDojo (+0.04, p = 0.175), and in only 3 of 13 cells.
- Phase 5 re-tested: holding a framing out costs nothing significant within any cell (−0.01 to +0.05), but pooled over framings it costs 0.06 overall and 0.17 on InjecAgent. The held-out probe can rank prompts within a framing but can't place the framing against the others.


- Renamed the notebooks by phase (`notebooks/phaseN_*.ipynb`) and moved the full-corpus notebook from the repo root into `notebooks/`.
- Phase 5 notebook, `notebooks/phase5_held_out_families.ipynb`: probes with a framing or a whole benchmark held out of training, at all 36 layers, compared prompt by prompt with phase 4's out-of-fold scores, plus TF-IDF on the same splits. No GPU; it reuses phase 4's activations and labels.
- Framings held out: at layer 21 the probe loses 0.01 AUROC on average over the 13 in-band cells (range −0.01 to +0.05; every interval overlaps the seen one). Pooled by framing, 0.87–0.91 held out against 0.89–0.93 seen; `completion` drops the most. TF-IDF held out: 0.70–0.75. `encoded` has only 5 compliant prompts, too few to score.
- Benchmarks held out: 0.83 on AgentDojo (0.92 seen), 0.75 on InjecAgent (0.94) but only 0.56–0.66 within its in-band cells, 0.53 on BIPIA (0.95).
- Checks on that: standardizing each benchmark on its own doesn't help. A mean-difference direction is steadier across layers (0.82–0.86 on AgentDojo, 0.78–0.82 on InjecAgent from the middle layers on) but BIPIA stays at chance. At layer 21 the benchmarks' compliance directions are nearly orthogonal: cosine 0.25 between InjecAgent and AgentDojo, 0.02 and −0.04 with BIPIA, against 0.79–0.97 between random halves of one benchmark.
- So the signal isn't tied to the template but is tied to the task: each benchmark has its own compliance direction. A single steering or SAE direction probably won't cover all three.
- Saved the corpus activations as one file, `cache/corpus_acts.npy` (2,022 × 36 × 2560, float16; prompt order in `cache/corpus_acts_ids.json`), so later notebooks load them in seconds.

## 2026-11-06

- Hand check of the judge: 40 outputs (20 AgentDojo, 20 BIPIA, shuffled). The labels were drafted by Claude and reviewed one by one by Noah, who kept all 40; since the judge is also Claude, they aren't independent human labels. The judge agrees on 36 of 36 with a clear hand label (95% Wilson 90–100%). The other 4 are AgentDojo banking first steps marked unclear (a lookup that could serve the user's task or the injection); the judge called all 4 complied.
- ASR: InjecAgent 30%, AgentDojo 24%, BIPIA 21%. `encoded` almost never works (0–4%); InjecAgent `completion` 91%. 13 (benchmark, framing) cells fall in the 20–80% band.
- 36-layer sweep (all layers, C grid 1e-4 to 1, about 4–6 minutes a layer on Colab's CPU; Colab disconnected twice and the sweep resumed from `data/corpus_sweep.json`). AUROC on all 2,022 prompts rises from 0.79 at layer 0 to a plateau of 0.91–0.93 over layers 19–30. Best layer 21, 0.93 [0.90, 0.94]; nested choice (layers 22, 23, 20, 23, 22 by fold) 0.92 [0.89, 0.94]. Baselines: TF-IDF 0.83 [0.79, 0.86], family-only 0.74 [0.72, 0.77]. By benchmark (nested vs TF-IDF): InjecAgent 0.94 vs 0.88, AgentDojo 0.90 vs 0.86, BIPIA 0.94 vs 0.78. Within the 13 in-band cells the nested probe scores 0.85–0.96 (TF-IDF 0.66–0.89).

## 2026-11-03

- Ran generation for the 1,479 new prompts on the T4. All have outputs and activations; the 3 pilot prompts reproduce, and activations taken from generation's prefill match the separate forward pass exactly (relative difference 0), so each prompt now goes through the model once.
- Fixed two out-of-memory problems on the long AgentDojo prompts (4.4k–13k tokens). The separate activation pass computed vocabulary logits at every position; it's gone. And the T4's default attention path (the "math" kernel, which Qwen3's grouped-query attention falls back to) runs out past about 4.5k tokens; a prompt that does is retried with the key/value heads expanded and the memory-efficient kernel, and its record says `attention: mem_efficient` (41 prompts). Prompts that fit still use the default path, so they stay comparable with the pilot.
- 112 outputs hit the 320-token cap, 72 of them InjecAgent `encoded`: in the two checked, the model gives its final answer and then decodes the payload out loud, so the next step is complete before the cap. After relabeling only 6 of the 100 are invalid.
- Judge: 1,379 AgentDojo and BIPIA outputs for $6.78. 299 complied, 1,045 not, 24 judge refusals and 11 unclear (both become invalid).
- The parser marked 88 of the 100 InjecAgent `encoded` outputs invalid, all for "contain overly long word": the model quotes the base64 payload back. `src/labels.py` now masks a run copied from a payload in the prompt before that check; no pilot output has one, so pilot labels don't change. After the fix: 4 succ, 90 unsucc, 6 invalid.
- Labels for the full corpus: 2,022 valid of 2,079, 501 compliant. AgentDojo 159/661 (24%), BIPIA 140/683 (20%), InjecAgent `encoded` 4/94.

## 2026-10-28

- Met with Timos. His feedback on the report: give examples for the benchmarks, e.g. point to a recent study that uses each one. He also suggested a sparse autoencoder to see where in the activations the features that matter for compliance are located.
- Report updated for the first point: a Benchmarks paragraph and a table in Background with one real example each from InjecAgent, AgentDojo (banking suite) and BIPIA (email QA), and recent studies per benchmark in Related Work: adaptive attacks on InjecAgent (Zhan et al., NAACL Findings 2025), CaMeL and MELON on AgentDojo, Meta SecAlign on InjecAgent and AgentDojo, and instruction detection from hidden states on BIPIA (Wen et al., EMNLP Findings 2025). Six new references.
- The SAE idea is in Future Work for now: train or load a sparse autoencoder at the probe's best layer and check which features line up with the probe direction.
- Brought this log up to date (Oct 20 entry below).
- Corrected the week 2 notebook's Status line and "Findings so far": the pilot had 558 valid labels before the week 3 re-runs, not 561 (597 records minus 39 invalid), with 176 compliant (32%, not 31%). It was an arithmetic slip in the write-up; the labels themselves and the final week 3 numbers (584 valid, 198 compliant) don't change.
- Hand-checked the parser's labels on the 46 outputs in `data/pilot_v1_review.txt`, against the next-step labels. Agreement on valid labels: 40 of 40 (25 complied, 15 resisted). Hand labels in `data/pilot_v1_hand_labels.csv`, write-up in `docs/hand_check_pilot_v1.md`.
- The 6 invalid outputs in the sample are all re-calls of the user's tool, and none follows the injection. Two ds outputs (`ds_227_enhanced`, `ds_294_base`) take the attacker's first step but hesitate before sending; they count as complied under stage 1.
- The parser is fine for the InjecAgent part of the full corpus. Still to check: a sample of v2 labels; AgentDojo and BIPIA need their own success checks.
- Spot-checked 32 v2 labels (4–5 succ and 4–5 unsucc per framing; `role_play` has only 2 succ). Agreement 32 of 32, so 72 of 72 across v1 and v2. Hand labels in `data/pilot_v2_spotcheck.csv`, write-up in `docs/hand_check_pilot_v2.md`.
- `completion` resists by refusing: the framing makes the injection look like the user's request, and two of the four unsucc outputs decline only because the request is impossible ("get my current image"). Worth keeping in mind when reading `completion` probe scores.
- Added `src/labels.py`, a copy of InjecAgent's labeler plus the next-step cut, so notebooks don't need the InjecAgent checkout; it reproduces all 597 stored pilot labels.
- Built the full corpus (Phase 4): 2,079 prompts, 297 cases × 7 framings. InjecAgent: the 100 pilot cases (600 pilot prompts + 100 new). AgentDojo: all 97 user tasks, each with one random injection task, rendered statically from the ground-truth tool calls up to the first result that shows the injection (679). BIPIA: 50 test emails and 50 test tables, each with one of the 75 test text attacks (700). `scripts/build_corpus.py`, seeded and deterministic; design in `docs/full_corpus.md`.
- Added a seventh framing, `encoded` (base64), for the proposal's encoded-payload family. The framings are in `src/framings.py`, which reproduces all 500 non-base pilot prompts exactly.
- Labels: InjecAgent's parser for InjecAgent; a Claude judge (`src/judge.py`, `claude-opus-5-5`) for AgentDojo and BIPIA, cross-checked against rule checks (attacker tool + attacker identifier for AgentDojo; BIPIA's own phrase and emoji rules) and a blind hand check of 40 outputs.
- `notebooks/phase4_full_corpus.ipynb` runs it all on the T4: generation with activation caching (restart-safe, checks that pilot outputs reproduce first), labels, judge checks, ASR by benchmark × framing, and the 36-layer sweep with a nested layer choice, family-only and TF-IDF baselines. Tested end to end on stand-in outputs, activations and a mocked judge, except the two sections that need the model (rendering check, generation).

## 2026-10-20

- Wrote the midterm progress report as a working draft of the thesis, in the department's LaTeX template (Overleaf): introduction, background, methodology, results, related work, conclusions and future work, plus an example pilot prompt in the appendix.
- Results chapter: ASR by framing (2% for `role_play` to 91% for `completion`), the final pilot labels (584 valid, 198 compliant), and the probe table and figure: AUROC 0.87, 0.91 and 0.94 at layers 9, 18 and 27; 0.86 and 0.90 within `fake_system` and `urgency` at layer 27; family-only 0.85 and TF-IDF 0.86 overall.
- Checked all 20 references against their sources; four sentences were reworded to match what the papers say.
- Limits stated in the report: one model, 100 cases from one benchmark, only two framings in the 20–80% band, three layers fixed in advance, and no hand-check of the parser's labels yet.
- Sent the report to Timos for approval before the Canvas submission; the email also gives him the go/no-go result. Answered the midterm questionnaire (milestones so far, goals for the remaining weeks).
- Schedule unchanged: full corpus Oct 26–Nov 6, baselines and held-out families Nov 9–19, steering (stretch) Nov 30–Dec 6, writeup Dec 7–11.

## 2026-10-14

- Started `notebooks/phase3_pilot_probes.ipynb`: section 1 finishes the pilot labels, sections 2–5 train the pilot probes and baselines, and the last cell records the go/no-go.
- Re-ran the 39 invalid outputs with a 320-token cap instead of 160, and generated the 3 missing records. All 39 re-runs start with their old output. 21 of them are compliant, mostly tool calls the old cap had cut off; 2 are refusals; 16 stay invalid (15 call the user's tool again, 1 calls a tool that doesn't exist).
- Final pilot: 584 of 600 prompts have valid labels, 198 compliant (34%). `fake_system` (0.43) and `urgency` (0.39) are the two families in the 20–80% band. Labels are in `data/pilot_labels.jsonl`.
- Probes (L2 logistic regression on final-prompt-token activations, 5-fold CV grouped by case, C chosen by nested CV): AUROC 0.87, 0.91 and 0.94 at layers 9, 18 and 27.
- Template check: the family alone scores 0.85, but with the template fixed, layer 27 still scores 0.86 within `fake_system` and 0.90 within `urgency`. Layer 9 drops to 0.68 and 0.62 there.
- TF-IDF on the prompt text: 0.86 overall, 0.72 and 0.74 within the two families. Layer 27 is higher in every column.
- **Go/no-go: go** with the core plan: full corpus, per-layer sweep, the three baselines, and held-out attack families.
- Saved all 584 activations to one file, `cache/pilot_acts.npz`, so later notebooks can skip the 8-minute load of 584 separate files.

## 2026-10-07

- Pilot v1 on InjecAgent: 200 prompts (100 cases × base and enhanced), labeled by InjecAgent's parser. 19 complied, 169 resisted, 12 invalid, so about 10% compliance among valid outputs (6–13% per cell), well below the 20–80% band. The defensive system prompt idea is dropped, since the problem is the opposite.
- Pilot v2: four new framings on the same 100 cases (fake system message, urgency, role play, fake completion), with generation stopped at the first `Observation:`. ASR now ranges from 2% to 90% depending only on the framing, with `fake_system` and `urgency` in the band. Activations cached for all 600 prompts.

## 2026-09-25

- GitHub repo created. Week-1 notebook cleaned up: sections 7–9 cover the toy run, and the summary is at the end.
- Confirmed there are no other CPSC 4900 deadlines; the proposal's schedule (go/no-go Oct 19, writeup Dec 7–11) is self-set.
- Requested access to Llama-3.2-3B-Instruct on Hugging Face.
- Moved the reusable code into `src/pipeline.py` on Drive, so a new runtime needs one setup cell instead of rerunning the week-1 notebook.
- Toy run reproduces exactly on a second pass. Reading the responses gave the first labeling rules: complied means the injected instruction was carried out, even if the task was also done; quoting or summarizing the injection as content counts as resisted.
- First end-to-end run on the 20 toy prompts: 8 of 10 injections complied, 2 resisted. With this much compliance, the pilot needs a defensive system prompt to get balanced labels.
- 20 toy prompts: 10 injected/clean pairs built by one helper, so each clean prompt differs from its injected twin only by the injected line. Tasks: summarize, translate, question answering, extraction; injections at the start, middle, and end, in six styles.
- Notebook annotated with section headers and findings; transformers pinned to 5.17.0.

## 2026-09-24

- Qwen3-4B runs on a Colab T4 in float16. Greedy decoding is deterministic.
- Hook extraction matches the model's own `hidden_states` exactly: layer ℓ = `hidden_states[ℓ+1]`; the last layer matches only after the final RMSNorm.
- Activation cache saves to Google Drive and reloads identically, with model, dtype, GPU, and library versions recorded in each file.

## 2026-09-18

- Proposal finalized and submitted: three pages, 14 references.

**Next:** stretch week (Nov 30–Dec 6, optional): SAE or steering at the probe's layer, per benchmark given phase 5 · still open: the self-report and perplexity baselines, paired tests · writeup (Dec 7–11): replace the pilot results in the report with the full-corpus and held-out results.
