# Decision log

One entry per choice with real alternatives. Newest at the bottom. Format: context, decision, alternatives, consequences.

## D-001: Phi-4-mini-instruct (3.8B, MIT) as the base model
- **Context:** we need a small model that fits QLoRA on a free T4, has a permissive license, and has room to improve at tool calling.
- **Decision:** Phi-4-mini-instruct. Its model card notes that it can hallucinate function names, which gives a measurable target.
- **Alternatives:** Qwen3-1.7B (faster, but less comparable to Phi-3-mini projects); Qwen3-4B (already strong, so smaller gains); Gemma (custom license, excluded).
- **Consequences:** training runs of about 2-3 hours on a T4. Qwen3-1.7B is the fallback if training is too slow.

## D-002: Glaive function-calling v2 as training data
- **Decision:** Apache 2.0 and about 100,000 examples. Converted, filtered and split by tool set.
- **Consequences:** a large, legally clean source. Its quality varies, so the filtering and filter report matter.

## D-003: BFCL as the benchmark
- **Decision:** the standard public tool-calling benchmark (Apache 2.0), single-turn categories, scored by its AST checker.
- **Alternatives:** BERTScore or ROUGE (they measure text similarity, not correctness); only our own test set (less comparable).

## D-004: One JSON prompt format for every model
- **Decision:** tools in the system message as JSON, and answers as a JSON array of calls, or `[]`, built with each model's own chat template.
- **Consequences:** fair comparisons and one parser. Models' native tool formats might score differently, which the README notes.

## D-005: Splits grouped by tool set
- **Decision:** split by a hash of each example's tool set, so no schema appears in two splits.
- **Consequences:** an honest test of generalizing to unseen tools.

## D-006: Kaggle notebooks run in the browser, with preflight and smoke mode
- **Context:** the previous project's Kaggle jobs failed repeatedly.
- **Decision:** the owner imports each notebook and clicks Run All. Every notebook has a fail-fast preflight cell and smoke mode, versions are pinned after M4, and the notebook-checker subagent reviews it first.
- **Consequences:** problems surface within minutes, at little GPU cost.

## D-007: Unsloth for QLoRA
- **Decision:** Unsloth on top of transformers, PEFT and TRL, for speed and memory savings on the T4 and its Phi-4-mini support.
- **Alternatives:** plain transformers, PEFT and TRL (the fallback if Unsloth conflicts with pinned versions).

## D-008: GGUF with llama.cpp for serving, with constrained decoding
- **Decision:** a Q4_K_M GGUF on CPU through llama-cpp-python, with JSON-schema-constrained generation and validation.
- **Consequences:** a free, always-on demo. The constrained-decoding study uses the same engine.

## D-009: Streamlit and FastAPI on one free Hugging Face Space (superseded by D-018)
- **Decision:** a Docker Space on free CPU, with Streamlit public and FastAPI internal.
- **Update 2026-11-28:** Docker Spaces now need a paid plan, so the demo moves to a free ZeroGPU Gradio Space (D-018).

## D-010: Langfuse and a PSI drift monitor instead of Evidently
- **Decision:** Langfuse (MIT, free Hobby tier with no card) for tracing through OpenTelemetry, plus our own Population Stability Index drift report on a Streamlit page.
- **Alternatives:** Evidently (replaced, at the owner's request); Arize Phoenix (Elastic License 2.0, which isn't OSI open source, so excluded).

## D-011: A local MLflow model registry
- **Decision:** MLflow with a SQLite backend on the Mac, with versions pointing to Hub revisions. No hosted MLflow.

## D-012: DPO on the model's own mistakes
- **Decision:** rejected outputs are the SFT model's wrong calls on train prompts, chosen outputs are the gold calls, trained with TRL's DPOTrainer through Unsloth.
- **Consequences:** it targets real failure modes. It's an extra, after the core.

## D-013: A golden-set CI evaluation gate
- **Decision:** 50 dev examples, run with the production Q4 GGUF on GitHub's free runners, block merges below the threshold.

## D-014: Free services and permissive licenses only
- **Decision:** see .claude/rules/costs-and-licenses.md. No payment methods, no upgrades, no paid APIs, no closed-model outputs.

## D-015: Develop on Python 3.12, but let the package install on 3.11 and newer
- **Context:** the Mac uses Python 3.12 through uv, but Kaggle's notebook image may run a different Python version, and the package must install there from GitHub.
- **Decision:** `requires-python = ">=3.11"`, ruff and mypy target 3.11, and no 3.12-only syntax. Runtime dependency minimums are kept loose (for example `pydantic>=2.7`) so installing toolsense on Kaggle doesn't force upgrades of its preinstalled libraries. `uv.lock` still pins exact versions for the Mac and CI.
- **Alternatives:** require exactly 3.12 (simpler, but installs could fail on Kaggle); support 3.10 too (no need, extra friction).
- **Consequences:** one package runs in both places. Exact Kaggle library versions are pinned separately in `configs/pins.yaml` after M4.

## D-016: Licenses and free-tier terms confirmed (M0.6, checked 2026-11-28)
- **Context:** golden rules 1 and 2 require zero cost and permissive licenses, confirmed on official pages before any data or model is used.
- **Decision:** confirmed on each official page:
  - **Models and data:** Phi-4-mini-instruct is MIT (keep the copyright notice and NOTICE.md); Qwen3-8B is Apache 2.0; Glaive function-calling v2 is Apache 2.0; BFCL code, data and the `bfcl-eval` package are Apache 2.0. Pinned revisions are in docs/data.md.
  - **Libraries (PyPI metadata and GitHub):** unsloth, trl, transformers, peft, datasets, accelerate, huggingface-hub, torch, gradio, spaces (ZeroGPU helper), mlflow and opentelemetry are Apache 2.0; bitsandbytes, llama.cpp, llama-cpp-python, fastapi, pydantic, pyyaml, jsonschema, wandb, langfuse and gitleaks are MIT; uvicorn is BSD-3. Two exceptions, both acceptable: `unsloth-zoo` (installed by Unsloth) is LGPL-3.0, used unmodified at runtime on Kaggle and never vendored or redistributed; `hypothesis` is MPL-2.0, test-only and unmodified.
  - **Services:** GitHub Actions standard runners are free for public repos. Langfuse Hobby is free with no card (50k units a month, 30 days of data, no overage). W&B (now CoreWeave) has a $0 Free plan for personal development (5 GB storage a month). Hugging Face free accounts get 100 GB of private storage. Kaggle GPUs are free with phone verification (about 30 hours a week, 12-hour sessions); Kaggle's own docs pages couldn't be read automatically, so the quota is checked again in the account settings at M4.
- **Alternatives:** none; this is a check, not a choice.
- **Consequences:** the project stays free and legally clean. Two findings changed plans: the training-data provenance note (D-017) and the demo host (D-018).

## D-017: Keep Glaive v2 as training data, with its provenance disclosed
- **Context:** our rule bans closed-model outputs. The Glaive v2 card doesn't say how the data was generated. Glaive stated publicly (dataset discussion #7, 2024-07-08) that it uses an in-house pipeline of fine-tuned open-source models and no hosted model APIs. A user in the same thread noted some answers resemble GPT-4 style, which Glaive didn't address further.
- **Decision:** keep Glaive v2. It is Apache 2.0, and its publisher states in writing that no hosted model API was used. Disclose this provenance statement in docs/data.md, the dataset card and the README.
- **Alternatives:** `Salesforce/xlam-function-calling-60k` (CC-BY-4.0, generated with open-weight DeepSeek-V2-Chat and Mixtral-8x22B, but gated and its card says "for research purposes only", which is legally murkier for a public release); building our own data with an open model on Kaggle (much more GPU time and effort).
- **Consequences:** a large, Apache-licensed source with a documented provenance statement. If stronger evidence of closed-model generation ever appears, switch to xLAM or self-generated data and retrain. Phi-4-mini itself was trained partly on synthetic data, which is Microsoft's responsibility under its MIT release; the README notes this as a limitation.

## D-018: Host the demo on a free ZeroGPU Gradio Space (replaces the Space part of D-009)
- **Context:** Hugging Face's docs (checked 2026-11-28) now say Gradio and Docker Spaces "require a paid plan to create: PRO for personal accounts". Free personal accounts in good standing (verified email, older than 30 days) can still host up to 2 Gradio Spaces on ZeroGPU. Static Spaces stay free.
- **Decision:** the live demo is a Gradio app on a free ZeroGPU Space. It runs the Q4_K_M GGUF with llama.cpp on the Space's CPU and the same validation code, or the model on ZeroGPU if CPU latency is too high (decided in M7). The FastAPI service and its Dockerfile stay for local runs, latency measurement and the CI gate. Streamlit is dropped.
- **Alternatives:** Hugging Face PRO (paid, violates golden rule 1); a Static Space with in-browser inference (a 2+ GB model in the browser is impractical); Streamlit Community Cloud, Render or Koyeb free tiers (about 1 GB of RAM or less, too small for a 3.8B model, and some need a card).
- **Consequences:** the demo stays free. M7.4 to M7.6 and M11.3 in docs/PLAN.md, the spec and the serving rule were updated. The owner's Hugging Face account must be over 30 days old with a verified email by M7.

## D-019: Convert each Glaive conversation into one single-turn example
- **Context:** Glaive conversations are multi-turn (user, assistant, function response, ...). The spec is single-turn: tools plus one user message in, a JSON array of calls (or `[]`) out. Multi-turn agents are a non-goal.
- **Decision:** each conversation becomes one example: its first user message, and as the target whatever the assistant did next. A `<functioncall>` becomes a one-call list; a text reply (a refusal, or a question asking for missing details) becomes `[]`. On the full file this gives 37,715 call examples and 40,549 no-call examples with tools, plus 34,598 conversations with no tools (dropped by the filter in M1.3).
- **Alternatives:** extracting every assistant turn with its history (about 2x more call examples, but multi-turn inputs, function responses in the prompt and a different task than BFCL's single-turn categories); using only call examples (would lose the refusal signal that the project targets).
- **Correction (D-033):** "what the assistant did next" spans consecutive assistant turns, because Glaive often puts a short preamble and the call in two turns. The counts above are from the first build.
- **Consequences:** a simple, BFCL-aligned task. `[]` covers both "nothing fits" and "details are missing", which the README notes. Glaive has at most one call per turn, so parallel calls are learned only from augmentation or not at all, and BFCL's parallel categories are expected to stay weak.

## D-020: Split by tool name, not by tool-set hash
- **Context:** the plan said to group examples by a hash of their whole tool set. But sets overlap: {A} and {A, B} hash differently yet share tool A, so tool A would appear in both train and test. Linking every pair of examples that share a tool makes one connected group holding 94% of the data, which can't be split.
- **Decision:** assign each normalized tool name to exactly one split (seeded shuffle; dev and test filled to at most 5% of examples each; tools used by more than 100 examples always go to train). An example goes to the split that owns all its tools; examples spanning two splits are dropped (1,690, about 3%).
- **Alternatives:** tool-set hash (simple, but leaks tools across splits); connected components (no usable test split); random example-level split (memorized tools would inflate scores).
- **Consequences:** a strictly unseen-tool test: no function name appears in two splits. Dev (1,664) and test (1,644) are about 3.3% each, large enough for confidence intervals of about plus or minus 2.4 points. Train covers only 413 distinct tool names, which schema perturbation (M2.1) helps compensate for.

## D-021: Limit repeated prompts, and keep held-out prompts unseen
- **Context:** the M1.5 leakage test found that 18.6% of test prompts also appear word for word in train, mostly generic refusals ("Can you order a pizza for me?") paired with different tools. Train's 45,486 examples held only 9,319 distinct prompts; one prompt appeared 1,987 times.
- **Decision:** train keeps at most 5 copies of a normalized prompt (each with different tools). Dev and test keep one example per prompt and drop prompts that appear anywhere in train (before the cap).
- **Alternatives:** keep everything (inflated refusal scores, and the model learns "pizza means refuse" instead of reading the tools); exact one-copy dedup in train too (9,319 examples, losing useful tool-list variety); a cap of 10 in train (20,551 examples, still dominated by a few prompts).
- **Consequences:** train is 16,891 examples with a balanced mix (56% calls, 44% `[]`), which also halves SFT GPU time. Dev (744) and test (733) are smaller but honest, with confidence intervals of about plus or minus 3.6 points.

## D-022: Distractors are real train tools, filtered against near-duplicates
- **Context:** distractor tools must look similar to the right tool without also being a correct answer, or the label becomes wrong.
- **Decision:** distractors are real tools from the train split (376 unique tools), preferring look-alikes that share a content word with an existing tool (verbs like get or calculate are ignored). Candidates are excluded if their content words are a subset or superset of an existing tool's (`save_contact` next to `create_contact`) or their description overlaps by 50% or more. 1 to 3 are added, only to examples that make a call. On train, 9,443 of 9,527 call examples get distractors.
- **Alternatives:** synthesized copies of the target with a changed name (more confusable, but often a valid answer too, so labels would be wrong); random tools only (too easy to be useful); adding distractors to refusals (a new tool might fit the request and make `[]` wrong).
- **Consequences:** harder tool selection with clean labels in almost all cases. Some semantic overlap can remain (for example `search_news_articles` next to `get_news_headlines`), which is a small, accepted source of label noise. Train-only sourcing keeps dev and test tools unseen.

## D-023: Value swapping only touches values that appear in the request
- **Context:** value swapping must change the user message and the target call together, or the label becomes wrong.
- **Decision:** swap only argument values that appear verbatim in the message, at word boundaries: numbers (keeping formats like `75,000` and the schema's `minimum`/`maximum`, and keeping the order of numbers within a call), ISO dates (shifted up to 400 days), and cities, countries and first names from small built-in lists. Values with an `enum`, booleans and other strings are left alone. An example is skipped if an untouched argument contains swapped text. On train, 4,771 of 9,527 call examples get a swapped copy.
- **Alternatives:** named-entity recognition with a model (heavier, adds a dependency, and less predictable); swapping any string (would break semantics like units or IDs).
- **Consequences:** predictable, verifiable swaps. Coverage is about half of the call examples, which is enough for the mixing ratio in M2.6.

## D-024: Refusals are real call requests paired with unrelated train tools
- **Context:** refusal examples need a guarantee, checkable in code, that no listed tool can satisfy the request. Glaive's own refusals repeat a few generic requests.
- **Decision:** take a train request that originally made a call, remove its tools, and add 1 to 3 train tools whose name words (verbs ignored, plural forms matched) appear neither in the request nor in the original tool's name, and whose description overlaps with the original's by less than 30%. Target `[]`.
- **Alternatives:** keep only Glaive's refusals (repetitive, see D-021); hand-written unanswerable requests (small and artificial); an open model on Kaggle judging relevance (GPU cost, and still not guaranteed).
- **Consequences:** diverse refusals built from realistic requests, with a word-level invariant tested by a property test. A tool could still be semantically related through a synonym the word check misses; the risk is low because candidates must also be unrelated to the original tool.
## D-026: Normalize tool names across naming styles, and keep dev and test prompts apart
- **Context:** the M1 code review found that the tool key only lowercased names, so `calculate_tip` (train) and `calculatetip` (test) counted as different tools: 48 groups of style variants spanned splits, breaking the no-shared-tools rule. It also found 21 prompts in both dev and test.
- **Decision:** the tool key splits names into words from any style (snake, camel, kebab, dotted, spaced), lowercases them, folds simple plurals and joins them (`toolsense.text.name_key`). Dev drops any prompt that is in test. A second, independently written normalization in the tests checks the real splits. The splits were rebuilt before any model saw the test set.
- **Alternatives:** keep the old key (leaks tools); fuzzy matching on edit distance (merges genuinely different tools like `get_order` and `get_orders_report`).
- **Consequences:** train 16,761, dev 779, test 794 examples (after the D-033 label fix: 16,723, 777 and 791); train now covers 370 distinct tools. All later numbers use these splits.

## D-027: Augmentation fixes from the M2 review
- **Context:** the code review checked augmented data against the real splits and found label and leakage problems: value swaps that rewrote a number in the message that also appeared inside a nested argument (12 examples), schema renames that produced dev or test tool names (28 names, for example `calculate_average` to `compute_average`), dates in one example shifted by different amounts (start after end), years and identifiers scaled like quantities (year 3517), and two cities swapped to the same city.
- **Decision:** value swapping checks nested arguments, uses one date shift per example, never swaps years or identifiers (id, zip, phone, code, pin, ISBN, account), keeps percentages within 0 to 100, and never picks the same new word twice. Schema perturbation receives the normalized dev and test tool names and drops any rename that would produce one; the build fails if any augmented example contains a held-out tool. Rename probabilities moved to the config, and meaning-changing parameter synonyms were removed.
- **Alternatives:** dropping value swapping (loses a useful augmentation); filtering bad outputs after the fact (hides the cause).
- **Consequences:** every augmented output passes the invariants on the full train split (checked in a one-off run and on a sample in the tests), and an independently written check finds no held-out tool names in the augmented set.

## D-025: A strict parser that tolerates only whitespace and one code fence
- **Context:** the parser decides what counts as a valid answer for every model, so its leniency changes every number. Small models often wrap JSON in a Markdown fence, add chatter, or use their native tool-call format.
- **Decision:** the output must be a JSON array of objects with `name` (string) and optional `arguments` (object), nothing else. Surrounding whitespace and one Markdown code fence are tolerated. Extra text, a single object, extra keys, arguments as a string, duplicate keys and NaN or Infinity are invalid. Unknown names and schema violations are reported separately (hallucinated-name rate, schema errors).
- **Alternatives:** fully strict, no fence (penalizes a harmless habit, mostly measuring formatting); lenient extraction of the first JSON array found anywhere (hides failures and rewards chatter); per-model native-format parsers (more comparable to each model's best case, but breaks "one parser for every model").
- **Consequences:** fair, simple and explainable. Base models that answer in their native format score as invalid, which the README states (as in D-004); constrained decoding (M8) measures how much of that gap is formatting.

## D-028: Read BFCL from the pinned wheel, with a fixed 300-question dev subset
- **Context:** BFCL's data ships inside the `bfcl-eval` package (version 2026.3.23, Apache 2.0), but installing it pulls in dozens of heavy, unrelated dependencies (OpenAI, Anthropic, vLLM, FAISS, sentence-transformers).
- **Decision:** download the pinned wheel once, check its SHA-256, and read the five single-turn Python categories (simple_python 400, multiple 200, parallel 200, parallel_multiple 200, irrelevance 240 = 1,240 questions) straight from the zip. Parameter types are converted to JSON Schema as BFCL does for open models. A fixed, seeded subset of 60 questions per category (300) is used for all tuning; the full set runs only at M5 and M12.
- **Alternatives:** install `bfcl-eval` (heavy, risks dependency conflicts on Kaggle); the Hugging Face dataset copy (same data, but a second source to keep in sync with the checker).
- **Consequences:** light, reproducible loading in both places. The Java and JavaScript categories and the "live" categories are out of scope, which the README states. Every model sees BFCL questions in **our** prompt format (tools as JSON Schema, D-004), not BFCL's prompt, so scores are BFCL-checker-equivalent but not directly comparable with leaderboard numbers; the README says so. (Review note, M3: BFCL's function-calling path maps `any` to `string`; we leave the type out. Four questions are affected.)

## D-029: A validated port of BFCL's AST checker, stricter on irrelevance
- **Context:** the rules prefer BFCL's own AST checker, but importing it loads BFCL's whole model registry, which needs the OpenAI, Anthropic, Mistral and other client packages.
- **Decision:** port the Python-language logic of `ast_checker.py` (bfcl-eval 2026.3.23, Apache 2.0, credited in the module header) into `toolsense.bfcl_checker`. `scripts/validate_bfcl_checker.py` runs BFCL's real checker (only its model registry stubbed) against the port on all 1,000 simple, multiple and parallel questions and 28,903 generated answers: **0 disagreements** (docs/notes/bfcl-checker-validation.md). On irrelevance, ToolSense requires a valid `[]`, while BFCL accepts any output without a call, including unparseable text.
- **Alternatives:** install bfcl-eval with all its dependencies (heavy, and conflicts on Kaggle); write our own checker from scratch (scores wouldn't be comparable with the leaderboard).
- **Consequences:** BFCL-equivalent scoring for the four AST categories, with evidence. Irrelevance scores can be lower than BFCL's official method for models that answer in prose; the README says so. Reported summaries: `bfcl_ast_mean` (the unweighted mean of simple_python, multiple, parallel and parallel_multiple, like BFCL's AST summary) and `bfcl_overall` (all five categories, irrelevance included), each with a stratified bootstrap interval.

## D-030: Claude may run Kaggle notebooks with the official CLI
- **Context:** D-006 had the owner import each notebook and click Run All. On 2026-11-28 the owner asked Claude to run notebooks instead, to remove the back-and-forth.
- **Decision:** Claude may push and run notebooks with the official `kaggle` CLI (`kernels push`, `status`, `output`), using the owner's API token at `~/.kaggle/access_token` (the CLI's new token format; `kaggle.json` is the legacy one), placed by the owner and never read by Claude (denied in `.claude/settings.json`). Each kernel requests a T4 and internet. Secrets can't be attached from the CLI, so the owner attaches `HF_TOKEN` and `WANDB_API_KEY` once per notebook in the browser. The browser route stays available.
- **Alternatives:** browser only (slower turnaround); passing tokens through a private Kaggle dataset (a token stored in a file, rejected for security).
- **Consequences:** faster runs with the same free GPU quota and the same preflight and smoke-first rules. Every run still gets a line in docs/gpu-ledger.md.

## D-031: Kaggle setup, library pins and smoke results (M4)
- **Context:** M4 had to prove the GPU path on a free Kaggle T4 before any long run, and fix the library versions every later notebook uses.
- **Decision:**
  - **Environment:** Kaggle's 2026-11-18 image, which runs Python 3.13.16 with torch 2.11.0+cu130 on a Tesla T4. Pinned in `configs/pins.yaml`: Unsloth and unsloth_zoo 2026.11.12, transformers 5.17.0, TRL 1.15.0, PEFT 0.21.2, bitsandbytes 0.50.2, accelerate 1.15.0, datasets 4.8.5; torch, xformers 0.0.36 and huggingface_hub 1.33.0 come with the image and are checked, not reinstalled. Notebooks clone the repo at a pinned commit (configs live there) and assert the commit and every version before working.
  - **Loading:** Unsloth is imported before TRL and transformers, so its trainer patches apply. `use_exact_model_name=True` keeps the pinned Microsoft revision; without it Unsloth silently swaps in its own 4-bit mirror and drops the revision pin.
  - **Running:** short jobs (under about 30 minutes) run in the editor with Run All; long jobs run as background versions, switching to the editor if one is still queued after 15 minutes (the first background run sat queued for about an hour).
  - **Smoke result:** 200 examples x 20 steps in 2.2 minutes (about 6.6 s per step at an effective batch of 16), loss 0.167, adapter saved and reloaded, 20 of 20 dev answers valid JSON. A full 1,000-step SFT run is estimated at about 1.8 hours.
- **Alternatives:** Unsloth's pre-quantized mirror (faster download, but not the pinned revision); unpinned installs (the failure mode of the previous project); plain transformers and PEFT without Unsloth (D-007 fallback, slower on a T4).
- **Consequences:** every later notebook installs the same proven versions and fails within minutes if anything differs. GPU used in M4: about 0.2 hours.

## D-032: Run every Kaggle notebook with Run All in the editor
- **Context:** the first background ("Save & Run All") version sat in Kaggle's queue for about an hour, while Run All in the editor started at once. The owner chose Run All for everything.
- **Decision:** all notebooks, short and long, run with Run All in the editor. For long runs the owner keeps the tab open and the Mac awake (`caffeinate -d`). Because the Kaggle CLI can't download an editor session's files, notebooks upload their outputs to the owner's private Hugging Face dataset `toolsense-results` (checked private before upload), and the Mac downloads and scores them.
- **Alternatives:** background versions (unattended, but unpredictable queues); copying results by hand (impossible for thousands of predictions).
- **Consequences:** runs start immediately; a long run needs the laptop open and awake. Training runs also push checkpoints to the Hub, so a closed tab costs at most the time since the last checkpoint.

## D-033: Fix "no call" labels where the call came one turn later
- **Context:** the M5 baseline error analysis found that most "missed refusals" on dev and test were not refusals at all. In 7,826 Glaive conversations the assistant first says something like "Sure, let me check that for you" and only makes the `<functioncall>` in the next assistant turn. The converter (D-019) read only the first assistant turn, so it labelled these examples `[]`. Example: "status of flight BA 283 on 2022-03-15" with a `get_flight_status` tool was labelled "no call".
- **Decision:** the target is the first call in the consecutive assistant turns that follow the user message, before the user or a function speaks again. Rebuild the splits, the augmented sets and the golden set, republish the private dataset (revision `d80dd40d`), and repin every config to it. Re-run only the dev and test parts of the baseline, since BFCL doesn't use our data.
- **Alternatives:** drop the affected examples (loses 7% of the raw data, almost all of it call examples); keep the old labels (the model would learn to refuse valid requests, and refusal accuracy would be meaningless).
- **Test-split note:** the bug was spotted in the first baseline's dev and test errors, and test was generated a second time after the fix. This is a one-time, label-only correction of the data (no model, prompt or setting was tuned on test); from here on, error analysis uses dev only.
- **Consequences:** train now has 12,856 call examples and 3,867 `[]` examples (was 9,364 and 7,397); dev 574 and 203 (was 418 and 361); test 565 and 226 (was 428 and 366). The seed is unchanged and 983 of 986 tool names keep their split (3 small tools moved because example counts per tool shifted), so the split sizes changed only slightly (16,723 / 777 / 791). The test split is still unseen by any training. The first baseline's dev and test numbers used the wrong labels and are discarded; its BFCL numbers stand. The remaining `[]` examples are mostly requests that lack required details ("I want to create a user profile"). No GPU time was spent training on the wrong labels.

## D-034: Evaluate every adapter in a fresh process
- **Context:** the SFT notebook evaluated each adapter in the same Python process right after training it. About 30% of dev calls came out with garbled names and argument keys (`search_ events`, `calculate_fuel__cost`, `start_ location`), patterns that never occur in the training data, and the garbling grew with prompt length. The diagnostic notebook (05_diagnose) ran the same plain adapter on the 80 dev call examples with the longest prompts (43% garbled before) under four engines, each in its own process: Unsloth 4-bit with batches of 8 and 1, and plain transformers + PEFT in 4-bit and fp16. All four gave 0 garbled names and keys out of 80, with identical prompts (same hash), and 72 to 76 of 80 exact matches.
- **Decision:** generation always runs in a fresh process: `python -m toolsense.generate` per model. The SFT notebook evaluates its new adapter through that command, and 06_eval scores the M6 adapters, pinned by revision in `configs/eval.yaml`.
- **Alternatives:** retrain with a different recipe (about 4 GPU hours for a problem that wasn't in the weights); switch evaluation to plain PEFT (it matches Unsloth when both run fresh, so this changes nothing and drops the speed-up).
- **Consequences:** the 6909d0b dev and BFCL dev scores of the SFT adapters are discarded, and the adapters are kept. The root cause inside the training process (state Unsloth leaves after training) isn't pinned down further; process isolation avoids it. A new test also checks that every notebook cell parses, after two builds shipped an escaped newline that broke a cell.

## D-035: Ship the plain SFT adapter; augmentation didn't help overall
- **Context:** the M6 ablation trained two adapters with the same 1,000 steps, seed and settings, differing only in training data (plain vs augmented, same size). Scored in fresh processes (D-034) on dev (777) and the BFCL dev subset (300, 60 per category):

  | | Base | Qwen3-8B | SFT plain | SFT augmented |
  |---|---|---|---|---|
  | Dev exact match | 66.5% | 68.0% | 90.0% [87.8, 92.0] | 90.5% [88.4, 92.4] |
  | Dev correct calls / correct `[]` | 83.1% / 19.7% | 88.3% / 10.3% | 88.9% / 93.1% | 90.2% / 91.1% |
  | BFCL dev AST mean | 52.9% | 91.7% | 70.4% [65.0, 75.4] | 64.2% [58.8, 69.2] |
  | BFCL dev simple / multiple | 42% / 70% | 97% / 95% | 92% / 95% | 83% / 93% |
  | BFCL dev parallel / parallel multiple | 48% / 52% | 85% / 90% | 42% / 53% | 38% / 42% |
  | BFCL dev irrelevance | 60% | 85% | 78% | 90% |

  Base and Qwen3-8B BFCL dev numbers come from their M5 full-BFCL generations filtered to the same 300 questions (`scripts/derive_bfcl_dev.py`, results folders `2026-11-28-8a004cb-*-bfcl_dev`).
- **Decision:** ship **SFT plain** (`toolsense-phi4mini-sft-plain` at `250f900`) as the v0.1 model and export it to GGUF (`configs/release.yaml`, added in M7).
- **Alternatives:** SFT augmented (equal on dev, 12 points better on BFCL irrelevance, but 6 points worse on BFCL AST mean: simple calls 92% to 83% and parallel multiple 53% to 42%); retraining with a different augmentation mix (more GPU time, and the test split must stay untouched until M12).
- **Consequences:** the honest ablation result is that our augmentations traded call accuracy for refusals on BFCL and made no difference on dev; the write-up says so. Both adapters fix Phi-4-mini's format and "details missing" errors (dev exact match +24 points, correct `[]` from 20% to 91-93%). Parallel calls stay weak, as D-019 predicted (Glaive has one call per turn), and are the main gap to Qwen3-8B on BFCL; a multi-call augmentation is a candidate for the extras. These are dev numbers; test is scored once, in M12.

## D-036: Tag v0.1 before the live demo is deployed
- **Context:** M7 is "done" when the demo runs on a free ZeroGPU Space and v0.1 is tagged. The owner's Hugging Face account was created on 2026-11-28, and free Spaces need an account older than 30 days (D-018), so the Space can't be created before about 2026-12-28. Everything else in the core is finished: the model, the evaluation, the GGUF export, the API, the demo app and the Dockerfile.
- **Decision:** tag v0.1 now with the demo runnable locally, and deploy the Space (M7.6) as soon as the account is eligible, as a v0.1.1 release that adds the live link. The extras (M8 onward) may start in the meantime, since the only blocker is the calendar.
- **Alternatives:** wait about a month to tag (the project sits unfinished for no technical reason); pay for Hugging Face PRO (breaks golden rule 1); host the demo elsewhere (free hosts have about 1 GB of RAM, too small, see D-018).
- **Consequences:** the README says the live demo is pending and how to run it locally. M7.6 stays open in docs/PLAN.md.

## D-037: The GGUF export shipped the base model's weights
- **Context:** `copy_base_files` in `toolsense.export` copied the tokenizer and config files from the base model's snapshot into the merged folder, but its file patterns also matched the base model's weight shards, which overwrote the merged weights. Every GGUF built at 4c50d5a (the M7 release files, the demo, and the M8 studies) was the base Phi-4-mini, not ToolSense. The 08b merge check showed the merge itself was correct, which pointed at the copy step.
- **Decision:** never copy weight files (`*.safetensors`, `*.bin`, `*.pt`, weight index files) from the base snapshot; a test covers it. Re-export with 07_gguf, which also re-checks Q4_K_M on dev and BFCL dev, then pin the new revision in `configs/serve.yaml` and `configs/studies.yaml`.
- **Alternatives:** export through Unsloth's own GGUF saver (a second, untested path for one bug in one function).
- **Consequences:** the M7 GGUF numbers (README, m7 notes) are base-model numbers and are replaced by the re-export's (904a799, Hub revision 38a96ac): Q4_K_M 90.5% dev exact match, 0% hallucinated names, 100% valid JSON constrained, 30 of 30 exact on the CPU sanity set. The M8 comparisons are relative (constrained vs free decoding, Q4_K_M vs Q8_0 vs F16 of the same model) and stand as a study of the base model's GGUFs; the absolute numbers come from the re-export.

## D-038: Evaluate adapters from the Hub in a session that never trained
- **Context:** 09_rank_study trained rank 8, 16 and 32 adapters and evaluated each through `python -m toolsense.generate --adapter-dir <local folder>`, a fresh process as D-034 asks, but started from the notebook kernel that had just trained with Unsloth. About 30% of names came out garbled again (`calculate_fuel__cost`, `post_ social_media_status`), with hallucinated-name rates of 27% to 39% on dev and BFCL dev, while the base model and the shipped adapters score 0%. The local adapter is byte-identical to the Hub upload (same sha256), and the tokenizer files differ only in `padding_side`, which generation sets anyway. What the bad runs share is the session: 04 (in-process) and 09 (a child process of the training kernel, which inherits its environment and working folder) garble; 05 and 06, run from kernels that never trained, don't.
- **Decision:** adapters are evaluated from their pinned Hub revision, from a kernel that hasn't trained. The rank adapters are re-evaluated inside 10a (whose kernel only starts child processes), so no extra session is needed. 10b loads the DPO adapter from the Hub at the revision its training pushed (`--adapter-repo`, `--adapter-revision`), from a kernel that only starts child processes.
- **Alternatives:** find the exact variable or cache Unsloth leaves behind (more GPU time for a cause the fix already avoids); retrain the ranks (about 2.5 GPU hours for weights that are fine).
- **Consequences:** the 7a9f2dc rank-study scores are discarded and not committed; the training runs and adapters stand. D-034's diagnosis is narrowed: the cause is the training session, not the process alone.

## D-039: Train DPO for 3 epochs over the 256 pairs
- **Context:** the shipped SFT adapter answered 5,744 of 6,000 seeded training prompts exactly right (10a, e105661), so only 256 pairs remain (170 wrong arguments, 72 missed refusals, 14 false refusals; `docs/notes/m10-dpo-pairs.md`). At an effective batch of 16, one epoch is 16 optimizer steps at a learning rate of 5e-6, too few for DPO to move the policy measurably.
- **Decision:** 3 epochs (48 steps), chosen from the pair count before any DPO run or dev result; the rest of the recipe is unchanged (beta 0.1, lr 5e-6, the SFT adapter as the frozen reference).
- **Alternatives:** collect more prompts for more pairs (another hour of GPU for about 40 more pairs per 1,000 prompts); a higher learning rate (more risk of drifting from SFT on 256 examples).
- **Consequences:** about 10 more GPU minutes. Overfitting to 256 pairs is the risk; the dev and BFCL dev comparison with SFT decides whether DPO ships (M10.5).

## D-040: LoRA rank doesn't matter at this scale
- **Context:** the rank study (M9.1) trained rank 8, 16 and 32 (alpha = 2 x rank) for 400 steps on the same 6,400-example subset and seed, and scored them from their Hub revisions in a clean session (D-038): dev exact match 91.0% [88.8, 92.9] (r8), 90.6% [88.4, 92.7] (r16), 90.7% [88.7, 92.7] (r32); BFCL dev AST mean 73.3%, 71.7%, 74.2%; 0% hallucinated names on dev for all three.
- **Decision:** keep rank 16 for the shipped adapter; the three ranks are tied within their 95% intervals on every metric, and none beats the shipped SFT plain adapter (1,000 steps on the full set: 90.0% dev, 70.4% BFCL dev AST) by more than noise.
- **Alternatives:** switch to rank 8 (half the adapter size, same quality) for the release; re-train the full run at another rank (no evidence it would help).
- **Consequences:** a 400-step run on 38% of the data already matches the full run, so the task saturates early; more SFT data or steps is not where the next gain is. Parallel calls (absent from Glaive) remain the main gap.

## D-041: DPO ties SFT; the SFT adapter stays in production
- **Context:** DPO (D-039: 256 pairs from the SFT adapter's own mistakes, 3 epochs, 48 steps, beta 0.1, the SFT adapter as the frozen reference) trained cleanly: loss from 0.693 (no preference) to 0.655 at the last logged step (mean 0.664 over the run), with 80% reward accuracy and a positive margin. Scored from its Hub revision in a clean session (D-038) on dev (777) and the BFCL dev subset (300):

  | | SFT plain | SFT + DPO |
  |---|---|---|
  | Dev exact match | 89.96% [87.8, 92.0] | 89.96% [87.8, 91.9] |
  | Correct calls (574) / correct `[]` (203) | 88.9% / 93.1% | 88.3% / 94.6% |
  | False refusals | 0.9% | 1.7% |
  | Valid JSON / hallucinated names | 99.9% / 0% | 100% / 0% |
  | BFCL dev AST mean | 70.42% | 70.42% |
  | BFCL irrelevance | 78.3% | 83.3% |

- **Decision:** keep sft_plain in production. Both promotion metrics are exactly equal (699 of 777 dev answers right for each, the same BFCL dev AST), so the registry's rule keeps the incumbent. DPO moved the model toward refusing (more correct `[]`, slightly more false refusals and fewer correct calls), a trade, not a gain.
- **Alternatives:** ship DPO for its better irrelevance score (a 5-point gain on 60 questions is inside the noise, and it would need a new GGUF export and re-check, about 1 GPU hour); a second DPO round with more pairs (the SFT model was already right on 96% of train prompts, so pairs are scarce).
- **Consequences:** the final evaluation (M12.1) still scores DPO on the test split, so the comparison is reported in full. The reading: on this data, SFT already learned what the preference pairs teach; DPO needs harder or more varied mistakes than 256 single-call examples provide.

---

## Run log
Every Kaggle failure and its fix, so it never happens twice (see the `kaggle-debug` skill).

| Date | Notebook | Problem | Fix (commit) |
|---|---|---|---|
| 2026-11-28 | 01_preflight | "Save & Run All" background run stayed QUEUED for about an hour (no reason shown by Kaggle) | Cancelled it and used Run All in the editor, which started at once; prefer interactive runs for short jobs when the queue is long |
| 2026-11-29 | 04_sft | Adapters evaluated in the training process garbled about 30% of names (the weights were fine) | Evaluate in a fresh process (D-034, ad108b8) |
| 2026-11-30 | 09_rank_study | Rank adapters evaluated from a child process of the training kernel garbled names again (the weights were fine) | Re-evaluate from the Hub in 10a; 10b evaluates from the Hub (D-038) |
| | | | |
