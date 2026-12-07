# vocab

A local English vocabulary tutor for your terminal. Look up words and phrases, save them, and practice with quizzes.

## Install

On macOS or Linux, with Python 3.11+ and a C/C++ toolchain installed:

```sh
curl -fsSL https://raw.githubusercontent.com/whispernorbury/vocab/main/install.sh | bash
```

Open a new Bash or Zsh session and run `vocab` from any directory. To start in the current session, run `~/.local/bin/vocab`. Inside the app, use `/model` to download or switch models, `/list` to see saved expressions, and `/test` to practice.

## Evaluation

[Report (PDF)](paper/vocab-mocab.pdf) · [Interactive response review](https://whispernorbury.github.io/vocab/) · [mocab dataset and reproduction steps](mocab/README.md) · [Results](results/mocab/)
