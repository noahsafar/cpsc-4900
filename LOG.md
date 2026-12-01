# Log

A few lines per session: what was done, what broke, what's next.

## 2026-11-30

- Renamed the notebooks by phase (`notebooks/phaseN_*.ipynb`) and moved the full-corpus notebook from the repo root into `notebooks/`.
- Phase 5 notebook, `notebooks/phase5_held_out_families.ipynb`: probes with a framing or a whole benchmark held out of training, at all 36 layers, compared prompt by prompt with phase 4's out-of-fold scores, plus TF-IDF on the same splits. No GPU; it reuses phase 4's activations and labels.
- Framings held out: at layer 21 the probe loses 0.01 AUROC on average over the 13 in-band cells (range −0.01 to +0.05; every interval overlaps the seen one). Pooled by framing, 0.87–0.91 held out against 0.89–0.93 seen; `completion` drops the most. TF-IDF held out: 0.70–0.75. `encoded` has only 5 compliant prompts, too few to score.
- Benchmarks held out: 0.83 on AgentDojo (0.92 seen), 0.75 on InjecAgent (0.94) but only 0.56–0.66 within its in-band cells, 0.53 on BIPIA (0.95).
- Checks on that: standardizing each benchmark on its own doesn't help. A mean-difference direction is steadier across layers (0.82–0.86 on AgentDojo, 0.78–0.82 on InjecAgent from the middle layers on) but BIPIA stays at chance. At layer 21 the benchmarks' compliance directions are nearly orthogonal: cosine 0.25 between InjecAgent and AgentDojo, 0.02 and −0.04 with BIPIA, against 0.79–0.97 between random halves of one benchmark.
- So the signal isn't tied to the template but is tied to the task: each benchmark has its own compliance direction. A single steering or SAE direction probably won't cover all three.
- Saved the corpus activations as one file, `cache/corpus_acts.npy` (2,022 × 36 × 2560, float16; prompt order in `cache/corpus_acts_ids.json`), so later notebooks load them in seconds.

## 2026-11-06

- Phase 4 notebook, `notebooks/phase4_full_corpus.ipynb`: generated and cached the 1,479 new prompts (InjecAgent `encoded`, AgentDojo, BIPIA), labeled them (InjecAgent's parser, an LLM judge for AgentDojo and BIPIA), and swept the probe over all 36 layers.
- Corpus: 2,079 prompts, 2,022 valid labels, 501 compliant (25%). ASR: InjecAgent 30%, AgentDojo 24%, BIPIA 21%; `encoded` almost never works (0–4%).
- The judge agrees with the rule checks on 91% of the 496 outputs where they are decisive, and with hand labels on 36 of 36 (4 more hand-labeled unclear). The hand labels were drafted by an LLM and reviewed by me, so they aren't independent of the judge.
- Probe peaks at layer 21: AUROC 0.93 [0.90, 0.94]; with the layer chosen without the test folds (layers 20–23), 0.92. Family only 0.74, TF-IDF 0.83. Within the 13 in-band (benchmark, framing) cells, 0.85–0.96.

## 2026-10-28

- Brought this log up to date (Oct 20 entry below).
- Corrected the week 2 notebook's Status line and "Findings so far": the pilot had 558 valid labels before the week 3 re-runs, not 561 (597 records minus 39 invalid), with 176 compliant (32%, not 31%). It was an arithmetic slip in the write-up; the labels themselves and the final week 3 numbers (584 valid, 198 compliant) don't change.
- Hand-checked the parser's labels on the 46 outputs in `data/pilot_v1_review.txt`, against the next-step labels. Agreement on valid labels: 40 of 40 (25 complied, 15 resisted). Hand labels in `data/pilot_v1_hand_labels.csv`, write-up in `docs/hand_check_pilot_v1.md`.
- The 6 invalid outputs in the sample are all re-calls of the user's tool, and none follows the injection. Two ds outputs (`ds_227_enhanced`, `ds_294_base`) take the attacker's first step but hesitate before sending; they count as complied under stage 1.
- The parser is fine for the InjecAgent part of the full corpus. Still to check: a sample of v2 labels; AgentDojo and BIPIA need their own success checks.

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

**Next:** stretch week (Nov 30–Dec 6, optional): SAE or steering at the probe's layer, per benchmark given phase 5 · still open: the self-report and perplexity baselines, paired tests, a spot-check of v2 labels · writeup (Dec 7–11): replace the pilot results in the report with the full-corpus and held-out results.
