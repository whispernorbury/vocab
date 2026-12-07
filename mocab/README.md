# mocab Suite

DNN final project

GPT-6.2 Sol generated the synthetic learner queries and drafted the expected concepts. The author manually reviewed the dataset and selectively checked external sources.

| Split | Inputs | Structure |
| --- | ---: | --- |
| mocab-200 | 200 | 10 categories × 20 |
| mocab-Robustness-60 | 60 | 20 groups × 3 |
| mocab-Context-20 | 20 | 10 pairs × 2 |

Read UTF-8 JSONL from `datasets/` and submit each row's `input` verbatim to the model. For the context split, use the same instruction for every row, such as “Explain what the expression «expression» means in this context,” with `expression` as the target and `input` as the context. Record the split, ID, model, settings, and response. Keep `references/` out of inference prompts and few-shot examples. Join each output to the matching reference file by string `id`. See [RUBRIC.md](RUBRIC.md) for scoring.

Core IDs retain their leading zeroes. The robustness source group numbers and A/B/C labels are preserved in `group_id` and `variant`, with combined IDs such as `R01A`. Context IDs such as `C01A` use the source pair order and A/B labels. Input and core reference wording are transcribed from the source tables, with HTML entities decoded for plain text. The core reference field `expected_concept` also holds expected behaviors from the uncertainty category.

The robustness reference file maps each variant to a core item. Group 14 and group 17 use adapted criteria to match the intended rating sense and the question about adult usage, respectively. The context table supplied the paired inputs, and this bundle adds a drafted sense for each. Every reference is marked `unverified` with an empty `reference_sources` array. The conversation is the transcription source. Core IDs 161–180 need dated usage checks, and 181–186 need attestation checks.

The 280 input rows include intentional overlap across splits. Report results by split.

## Reproduce the evaluation

From a clone with Python 3.11, run `python -m pip install -e ".[inference]"` with a compatible llama-cpp-python build. Put the three Q4_K_M GGUF weights in `models/` and run the models sequentially.

```sh
python -m evaluation.mocab qwen3-1.7b --output results/local-mocab
python -m evaluation.mocab llama-3.2-3b --output results/local-mocab
python -m evaluation.mocab qwen3-8b --output results/local-mocab
python -m evaluation.review --output results/mocab/review.html
```

The review command uses the committed results in `results/mocab/`. The runner records raw responses, timing, and settings. Use a fresh output directory if you change the settings.

To run the app's regression tests without model weights, install `.[test]` and run `python -m pytest`.
