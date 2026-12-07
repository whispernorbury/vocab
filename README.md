# vocab

`vocab` is a terminal-based English vocabulary tutor project. Run lookups interactively or benchmark dictionary generation.

The first local model is **Llama 3.2 3B Instruct Q4_K_M**. Qwen3 1.7B and 8B are the other mocab models. [Meta model card](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct), [Llama Q4_K_M GGUF](https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/blob/main/Llama-3.2-3B-Instruct-Q4_K_M.gguf)

## Install from GitHub

Install from the public GitHub repository with Python 3.11 or newer.

```sh
curl -fsSL https://raw.githubusercontent.com/whispernorbury/vocab/main/install.sh | bash -s -- whispernorbury/vocab
export PATH="$HOME/.local/bin:$PATH"
vocab
```

You can also [view the installer](install.sh) or [download it directly](https://raw.githubusercontent.com/whispernorbury/vocab/main/install.sh) on GitHub. Clone
the repository to get the tests and evaluation materials. The source archive
used by the installer excludes those files.

The installer creates an isolated environment in
`~/.local/share/vocab/venv` and installs the command in
`~/.local/bin`. A source build of llama-cpp-python requires a C/C++ toolchain.
On Apple Silicon the script enables Metal and requires native arm64 Python.
Set `VOCAB_PYTHON` to select a Python interpreter, or `VOCAB_INSTALL_REF` to
install a particular GitHub tag or commit.

Open `/model`, select one of the three models and press Enter. If it is missing
locally, vocab downloads the GGUF from Hugging Face into `~/.vocab/models/`.
The selected row shows progress and the model becomes current after SHA-256
verification. The installation itself does not download any weights.

## Run from a clone

From the repository root, run `bash install.sh` for an isolated installation,
or install into an active Python 3.11 environment for development.

```sh
python -m pip install -e ".[inference]"
vocab
```

In an interactive terminal, the composer stays at the bottom, between two divider lines. Drag over a visible result to select and copy text. Use the mouse wheel or PgUp and PgDn to scroll. Begin typing to see up to six muted suggestions from saved expressions. Spaces are optional when matching. Use ↑/↓ to browse and Tab to insert the selected expression. The session uses a separate terminal screen and restores the previous screen on exit. An expression supplied on the command line is looked up first. In a noninteractive shell, the process prints one result and exits.

The app uses `llama.cpp` with `llama-cpp-python` and the local Llama GGUF. The model loads on the first uncached lookup and stays loaded for the session. It reuses the KV cache for unchanged prompt prefixes between model calls. The default settings are a 1024-token context and a 320-token output limit.

### Model files

Place the default model at `~/.vocab/models/Llama-3.2-3B-Instruct-Q4_K_M.gguf`. The editable development install also looks in the repository's `models/` directory. Override the model with an absolute path via `--model` or `VOCAB_MODEL`. Model weights are distributed separately from the wheel.

Inside a session, `/model` opens a selector with installed models. Move with ↑/↓, press Enter to switch, or press Esc to go back. You can also use
`/model qwen3-1.7b`, `/model qwen3-8b`, or `/model llama-3.2-3b` to switch when
the corresponding Q4_K_M file is in `~/.vocab/models/` or the development `models/`
directory. The choice lasts for the session, and lookup caches are model-specific.

### Saved expressions

Obvious spelling mistakes are corrected locally before the definition is shown. When a correction is made, the corrected expression is saved. Natural-language searches save the expression, and comparisons save each expression separately. The combined comparison stays available in the lookup cache. Successful lookups are saved to `~/.vocab/history.sqlite3`, shared by all terminals and environments for the same OS account. Set `VOCAB_DB` or use `--db` to choose a different database. List or delete expressions inside the session:

- `/list` opens saved expressions by most recent lookup. Move with ↑/↓, look up the selected expression with Enter, delete it with `d`, or return with Esc or `q`. The order and selection stay stable during the session, and newly saved expressions appear at the end. When output is redirected, `/list` prints the expressions.
- `/test` starts continuous practice from saved definitions. A separate practice screen shows one question at a time. Press Enter to reveal flashcard answers, or press O/X or 1–4 to answer graded questions. After checking the answer, press Enter to open the next question. Four-option questions appear when enough distinct definitions are saved. Esc or `/stop` returns to lookup. Five upcoming questions are prepared locally.
- Press Esc to dismiss suggestions, then press Esc again within 1.5 seconds to erase the input. Typing resumes suggestions.
- `/exit` or Ctrl+D closes the session.

The same expression shares one history entry across models. Complete definitions are cached per model and inference settings, so you can compare models and repeat lookups without regenerating the same answer.

## Run mocab

From the repository root, use the Python 3.11 environment with a compatible
`llama-cpp-python` build. Put the three Q4_K_M GGUF files in `models/`.
Run the models in separate, sequential processes.

```sh
python -m evaluation.mocab qwen3-1.7b --output results/local-mocab
python -m evaluation.mocab llama-3.2-3b --output results/local-mocab
python -m evaluation.mocab qwen3-8b --output results/local-mocab
```

These commands write to `results/local-mocab/<profile>/`. Each split has raw JSONL
responses. `timings.json` contains aggregate latency and throughput.
`manifest.json` pins the decoding, model and dataset settings, and
`session-*.json` records load, warm-up and per-split wall times.
Repeat a command to resume from saved samples with the same settings.
Use a new `--output` directory for a different configuration.
See [mocab](mocab/README.md) for the input datasets and scoring rubric.

The earlier microbenchmark is available through `python -m evaluation.benchmark --help`.
The earlier pilot measurements used different protocols. The final results live in `results/mocab/`.

## Evaluation artifacts

The interactive [mocab response review](https://whispernorbury.github.io/vocab/)
is generated from the saved responses and verdicts on GitHub Pages.

- `mocab/` contains inputs, references, and the evaluation rubric.
- `results/mocab/` contains the complete timing rerun,
  raw JSONL, model manifests, and the comparison with the original run.
- `results/mocab/report/` contains the verdict CSVs and final category counts.
  The detailed rubric CSV covers the Core pilot. The additional Core CSV holds
  categorical verdicts. Context and Robustness use concept correctness.
  [Adjudication](results/mocab/report/adjudication.csv) records targeted
  post hoc decisions, keyed to exact stored responses. The review page uses
  the adjudicated verdicts.

All 840 texts and finish reasons matched the initial run. The consolidated
results retain the rerun's raw outputs and both runs' timing comparison.
Generate the mocab review with `python -m evaluation.review --output results/mocab/review.html`.
Weights, local databases, logs, individual checkpoints, judging packets, and
generated review pages are ignored.

## Run the tests

From a clone, install the test extra and run pytest. The tests cover lookup
routing and formatting, spelling, SQLite history and migration, and quiz
behavior. They run without model weights.

```sh
python -m pip install -e ".[test]"
python -m pytest
```
