# vocab

A local English vocabulary tutor for your terminal. Look up words and phrases, save them, and practice with quizzes.

## Install

On macOS or Linux, with Python 3.11+ and a C/C++ toolchain installed:

```sh
curl -fsSL https://raw.githubusercontent.com/whispernorbury/vocab/main/install.sh | bash -s -- whispernorbury/vocab && export PATH="$HOME/.local/bin:$PATH"
```

Run `vocab` from any directory. Inside the app, use `/model` to download or switch models, `/list` to see saved expressions, and `/test` to practice. The installer adds the command to new Bash and Zsh sessions if needed.

## Evaluation

[Report (PDF)](paper/vocab-mocab.pdf) · [Interactive response review](https://whispernorbury.github.io/vocab/) · [mocab dataset and reproduction steps](mocab/README.md) · [Results](results/mocab/)
