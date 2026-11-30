# GPU hours ledger

Every Kaggle run gets one line, added right after it ends. Everything here is free.

## Budget
- Kaggle: about 30 free GPU hours a week on T4s (check the exact quota in your Kaggle settings).
- Planned total: about 25 GPU hours over 2-3 weeks (docs/PLAN.md).
- Rule: never start a full run if the week's remaining quota would drop below 5 hours. Wait for the reset instead.

## Runs
| Date | Task | Notebook | Mode (smoke or full) | Hours | Quota left this week | Result | Commit |
|---|---|---|---|---|---|---|---|
| 2026-11-28 | M4.2 | 01_preflight | interactive (no training) | ~0.1 | ~24.5 h (5:20 used before this run) | Passed: T4, secrets, Hub, disk; Python 3.13, torch 2.11.0+cu130, transformers 5.17.0, trl 1.15.0, peft 0.21.2, bitsandbytes 0.50.2, unsloth 2026.11.12 import together. A background (commit) run sat queued for about an hour and was cancelled; ran in the editor instead | e4d0acc |
| 2026-11-28 | M4.3 | 02_smoke | smoke (interactive) | ~0.1 | ~24.4 h | Passed: 200 examples x 20 steps in 2.2 min (~6.6 s/step, so 1,000 steps is about 1.8 h), loss 0.167, adapter saved and reloaded, 20/20 dev answers valid JSON; versions now in configs/pins.yaml | 12ca47f |
| 2026-11-28 | M5.1 | 03_baselines | smoke (interactive) | ~0.25 | ~24.1 h | Passed: 20 answers per set and model, 0 errors; projected full run about 1.75 h | 8a004cb |
| 2026-11-28 | M5.2, M5.3 | 03_baselines | full (interactive) | ~1.9 | ~22.2 h | Phi-4-mini and Qwen3-8B on dev, test and full BFCL, 0 errors. Dev and test labels turned out wrong (D-033), so only the BFCL results are kept | 8a004cb |
| 2026-11-29 | M6.1 | 04_sft | smoke (interactive) | ~0.2 | ~22.0 h | Passed: both variants trained 20 steps, pushed to private -smoke repos, W&B logged | 9a8501d |
| 2026-11-29 | M6.2, M6.3 | 04_sft | full (interactive) | ~3.8 | ~18.2 h | Both adapters trained 1,000 steps (about 1.5 h each, final loss about 0.01); the in-process evaluation garbled names, so its scores are discarded (D-034) | 6909d0b |
| 2026-11-29 | M5.2, M5.3 | 03_baselines | full, dev and test only (interactive) | ~0.9 | ~17.3 h | Re-run on the relabelled dev and test splits, 0 errors | e87ed15 |
| 2026-11-29 | M6.4 | 05_diagnose | full (interactive) | ~0.25 | ~17.0 h | 0 of 80 garbled names under all four engines in fresh processes; adapters are fine | e38c3fd |
| 2026-11-29 | M6.4 | 06_eval | smoke (interactive) | ~0.1 | ~16.9 h | Passed: 0 errors, 0 garbled names | b2381eb |
| 2026-11-29 | M6.4 | 06_eval | full (interactive) | ~0.55 | ~16.4 h | Both adapters on dev and BFCL dev in fresh processes: dev exact match 90.0% (plain) and 90.5% (augmented), 0 garbled names on dev | b2381eb |
| 2026-11-29 | M7.1 | 07_gguf | smoke (interactive) | ~0.2 | ~16.2 h | Passed in 10 min: Q4_K_M exported and uploaded to a private -smoke repo, 5/5 valid JSON | 4c50d5a |
| 2026-11-29 | M7.1 | 07_gguf | full (interactive) | ~0.3 | ~15.9 h | Q4_K_M (2.49 GB) and Q8_0 (4.08 GB) in the private GGUF repo; Q4_K_M on CPU: 30/30 valid JSON, 25/30 exact, 0 garbled names, about 10 s per answer | 4c50d5a |
| 2026-11-29 | M8.2, M8.3 | 08_studies | smoke (interactive, twice) | ~0.6 | ~15.3 h | First smoke failed a GPU check (llama.cpp b12373 no longer prints "offloaded"); switched to a GPU-memory check, second smoke passed | 61901d6 |
| 2026-11-29 | M8.2, M8.3 | 08_studies | full (interactive) | ~1.7 | ~13.6 h | F16, Q8_0, Q4_K_M on dev and BFCL dev, free and constrained, plus CPU latency, 0 errors. Later found to be base-model GGUFs (D-037); relative findings kept | 61901d6 |
| 2026-11-29 | M8 | 08b_merge_check | full (interactive) | ~0.35 | ~13.2 h | The fp16 merge itself is correct, which pointed at the export's file copy (D-037) | 5690ab6 |
| 2026-11-29 | M9.1 | 09_rank_study | smoke (interactive) | ~0.3 | ~12.9 h | Passed: three ranks, 20 steps each | 7a9f2dc |
| 2026-11-30 | M9.1 | 09_rank_study | full (interactive) | ~3.4 | ~9.5 h | Three ranks trained 400 steps (48 min each); their scores garbled names and are discarded (D-038), re-scored in 10a | 7a9f2dc |
| 2026-11-30 | M7.1 | 07_gguf | full (interactive) | ~0.65 | ~8.9 h | Fixed export (D-037), Hub revision 38a96ac: CPU sanity 30/30 exact; Q4_K_M dev 90.5% exact, 100% valid JSON constrained | 904a799 |
| 2026-11-30 | M10.1, M9.1 | 10a_dpo_collect | smoke (interactive) | ~0.25 | ~8.65 h | Passed: 40 prompts, 0 errors; rank re-check 0 garbled names in 120 answers (D-038 fix confirmed) | e105661 |
| 2026-11-30 | M10.1, M9.1 | 10a_dpo_collect | full (interactive) | ~2.4 | ~6.25 h | 6,000 train prompts, 0 errors: 5,744 exact, 256 DPO pairs; ranks 8/16/32 re-scored cleanly: dev 91.0 / 90.6 / 90.7%, 0% hallucinated names | e105661 |
| 2026-11-30 | M10.3 | 10b_dpo_train | smoke (interactive) | ~0.2 | ~6.05 h | Passed: 32 pairs, 4 steps, loss below 0.693; DPO adapter evaluated from the Hub, 0 garbled names | 94d8276 |
| 2026-11-30 | M10.4 | 10b_dpo_train | full (interactive) | ~0.8 | ~5.25 h | 256 pairs, 3 epochs (48 steps, 19 min), loss 0.664; dev 89.96% and BFCL dev AST 70.42%, the same as SFT (D-041) | 94d8276 |
| 2026-11-30 | M12.1 | 11_final_eval | smoke (interactive) | ~0.2 | ~5.05 h | Passed: three adapters from pinned Hub revisions, 0 errors, 0 garbled names | f1867a0 |
| 2026-11-30 | M12.1 | 11_final_eval | full (interactive) | ~0.95 | ~4.1 h | 53 min, 0 errors: test exact match 92.9% (SFT), 93.3% (augmented), 92.7% (DPO); BFCL full AST 69.5% | f1867a0 |
| | | | | | | | |
