"""Run an interactive English dictionary in the terminal."""
import argparse
import asyncio
import json
import os
import secrets
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from functools import partial
from http.client import HTTPException
from pathlib import Path

from rich.text import Text

from vocab.inference import (
    DEFAULT_CONTEXT, DEFAULT_MAX_TOKENS, LOOKUP_EXAMPLES, LOOKUP_INSTRUCTIONS,
    format_lookup_response, get_stop_tokens, is_spelling_correction,
    measure, render_prompt, split_correction, split_lookup_terms,
)
from vocab.query import lookup_terms
from vocab.models import download_model
from vocab.quiz import entries_from, practice
from vocab.spelling import correction_for_lookup
from vocab.storage import Store, normalize
from vocab.terminal import Terminal, format_lookup_body, lookup_definition


DEFAULT_PROFILE = "llama-3.2-3b"
LOOKUP_TEMPERATURE = 0.15
MODEL_FILES = {
    DEFAULT_PROFILE: "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
    "qwen3-8b": "Qwen3-8B-Q4_K_M.gguf",
    "qwen3-1.7b": "Qwen3-1.7B-Q4_K_M.gguf",
}
HELP = "Look up an English expression · /list · /test · /model · /exit\nSaved matches: ↑/↓ to browse · Tab to complete"


def open_backend(stack, args, path):
    if not path.is_file():
        raise ValueError(f"GGUF not found at {path}. Open /model to download it, or pass --model with a local file.")
    from llama_cpp import Llama

    model = Llama(
        model_path=str(path), n_ctx=args.context, n_gpu_layers=args.gpu_layers,
        n_threads=4, n_threads_batch=4, verbose=False,
    )
    stack.callback(model.close)
    stop_tokens = get_stop_tokens(model, args.profile)

    def generate(prompt):
        return measure(
            model, prompt, stop_tokens, args.max_tokens, secrets.randbelow(2**32 - 1),
            reuse_prefix=True, temperature=LOOKUP_TEMPERATURE,
        )

    return generate


def cache_variant(args, path):
    weights = []
    if path.is_file():
        stat = path.stat()
        weights.append((path.name, stat.st_size, stat.st_mtime_ns))
    return json.dumps(("llama.cpp", args.profile, str(path.resolve()), weights,
                       args.context, args.max_tokens, LOOKUP_TEMPERATURE, LOOKUP_INSTRUCTIONS, LOOKUP_EXAMPLES))


def default_model_path(data_dir, profile=DEFAULT_PROFILE):
    filename = MODEL_FILES[profile]
    installed = data_dir / "models" / filename
    development = Path(__file__).resolve().parents[1] / "models" / filename
    if not installed.is_file() and development.is_file():
        return development
    return installed


async def run_session(stack, store, args, path, expression, interactive, terminal):
    def emit(text, *, error=False):
        if terminal:
            terminal.write(Text(text, style="red" if error else ""))
        else:
            print(text, file=sys.stderr if error else sys.stdout)

    generate = None
    backend_stack = ExitStack()
    stack.callback(backend_stack.close)
    executor = stack.enter_context(ThreadPoolExecutor(max_workers=1))
    loop = asyncio.get_running_loop()

    def generate_on_worker(prompt):
        nonlocal generate
        if generate is None:
            generate = open_backend(backend_stack, args, path)
        return generate(prompt)

    def release_on_worker():
        nonlocal generate
        backend_stack.close()
        generate = None

    async def infer(prompt):
        return await loop.run_in_executor(executor, generate_on_worker, prompt)

    async def ask():
        return await terminal.submissions.get() if terminal else input("vocab> ").strip()

    async def ask_quiz(keys, hint):
        if terminal:
            return await terminal.read_quiz(keys, hint)
        print(hint)
        return await ask()

    def quiz_message(message, role=None):
        if terminal:
            terminal.quiz_message(message, role)
        else:
            emit(message)

    def show_question(question, number):
        if terminal:
            terminal.show_question(question, number)
        else:
            emit(f"{question.kind}  {number}\n{question.prompt}")

    variant = None
    while True:
        if not expression:
            expression = await ask()
            if not expression:
                continue
        command, _, argument = expression.partition(" ")
        command = command.casefold()
        status = 0
        if command == "/exit":
            return 0
        if command == "/help":
            emit(HELP)
        elif command == "/model":
            requested = argument.strip().casefold()
            if not requested:
                availability = {
                    profile: (path if profile == args.profile else
                              default_model_path(Path.home() / ".vocab", profile)).is_file()
                    for profile in MODEL_FILES
                }
                if terminal:
                    terminal.browse_models(availability, args.profile)
                else:
                    emit(f"Current model: {args.profile} ({path.name})")
                    for profile, exists in availability.items():
                        emit(f"  {profile} · {'available' if exists else 'missing GGUF'}")
                    emit("Use /model <profile> to switch.")
            elif requested not in MODEL_FILES:
                emit("Unknown model profile. Use /model to see the options.", error=True)
                status = 1
            else:
                candidate = (path if requested == args.profile and path.is_file()
                             else default_model_path(Path.home() / ".vocab", requested))
                in_model_list = bool(terminal and terminal.downloading_model == requested)
                try:
                    if not candidate.is_file():
                        if not in_model_list:
                            emit(f"Downloading {requested} to {candidate}…")

                        def progress(received, total):
                            if in_model_list:
                                loop.call_soon_threadsafe(
                                    terminal.model_download_progress, requested, received, total
                                )

                        await loop.run_in_executor(executor, download_model, requested, candidate, progress)
                except (OSError, ValueError, HTTPException) as exc:
                    if in_model_list:
                        terminal.finish_model_download(requested, str(exc))
                    else:
                        emit(f"Download failed: {exc}", error=True)
                    status = 1
                    if not interactive:
                        return status
                    expression = ""
                    continue
                if requested != args.profile or path != candidate:
                    await loop.run_in_executor(executor, release_on_worker)
                    args.profile = requested
                    path = candidate
                    variant = None
                if in_model_list:
                    terminal.finish_model_download(requested)
                else:
                    emit(f"Current model: {requested} ({candidate.name})")
        elif command == "/list":
            if terminal:
                terminal.browse_saved()
            else:
                emit("\n".join(store.recent()) or "No saved expressions.")
        elif command == "/test":
            entries = entries_from(store.review_entries())
            if not interactive:
                emit("Run /test in an interactive terminal.", error=True)
                status = 1
            elif not entries:
                emit("Look up an expression before starting /test.")
            else:
                if terminal:
                    terminal.testing = True
                else:
                    emit("Practice started. Use /stop to return to lookup.")
                try:
                    if await practice(entries, ask_quiz, quiz_message, show_question):
                        return 0
                finally:
                    if terminal:
                        terminal.testing = False
                        terminal.quiz_hint = ""
                        terminal.quiz_view.reset()
                        terminal.app.invalidate()
        elif expression.startswith("/"):
            emit("Unknown command. Use /help.", error=True)
            status = 1
        else:
            try:
                if variant is None:
                    variant = cache_variant(args, path)
                lookup = correction_for_lookup(expression)
                terms = lookup_terms(lookup)
                cached_query = store.get_query(lookup, variant)
                if cached_query:
                    terms, text = cached_query
                else:
                    text = store.get(terms[0], variant) if len(terms) == 1 else None
                if text is None:
                    async with terminal.looking_up() if terminal else nullcontext():
                        result = await infer(render_prompt(args.profile, lookup))
                    corrected, text = split_correction(result["text"].strip())
                    if corrected and lookup == expression and is_spelling_correction(lookup, corrected):
                        heading, _, definition = text.partition("\n")
                        if normalize(heading.strip("*")) == normalize(lookup) and definition.strip():
                            text = definition.strip()
                        lookup = corrected
                    declared, text = split_lookup_terms(text)
                    terms = tuple(dict.fromkeys(lookup_terms(lookup, declared)))
                    text = format_lookup_response(text)
                    if text:
                        complete = text if result["finish_reason"] == "stop" else None
                        if len(terms) == 1 and normalize(terms[0]) == normalize(lookup):
                            store.save(terms[0], variant, complete)
                        else:
                            store.save_query(lookup, terms, variant, complete)
                    if result["finish_reason"] == "length":
                        emit("vocab: Response reached the token limit.", error=True)
                if not text:
                    raise ValueError("The model returned an empty response.")
                title = terms[0] if len(terms) == 1 else " vs ".join(terms)
                if terminal:
                    terminal.lookup_heading(title)
                if normalize(lookup) != normalize(expression):
                    emit(f"Did you mean: {lookup}?")
                body = format_lookup_body(text, title)
                if terminal:
                    terminal.write(lookup_definition(body))
                else:
                    emit(body)
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                emit(f"vocab: {exc}", error=True)
                status = 1
        if not interactive:
            return status
        expression = ""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("expression", nargs="*", help="Word or phrase to look up first")
    parser.add_argument("--model", type=Path, help="Local model path (or set VOCAB_MODEL)")
    parser.add_argument("--profile", choices=MODEL_FILES, default=DEFAULT_PROFILE)
    parser.add_argument("--gpu-layers", type=int, default=-1, help="Use 0 for CPU only with llama.cpp")
    parser.add_argument("--context", type=int, default=DEFAULT_CONTEXT)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--db", type=Path, help="SQLite path (or set VOCAB_DB)")
    args = parser.parse_args()
    if args.gpu_layers < -1:
        parser.error("GPU layers must be -1 or greater.")
    if not 0 < args.max_tokens < args.context:
        parser.error("Require 0 < --max-tokens < --context.")
    data_dir = Path.home() / ".vocab"
    model_path = args.model or os.getenv("VOCAB_MODEL")
    path = Path(model_path).expanduser() if model_path else default_model_path(data_dir, args.profile)
    db_path = Path(args.db or os.getenv("VOCAB_DB") or data_dir / "history.sqlite3").expanduser()
    expression = " ".join(args.expression).strip()
    interactive = sys.stdin.isatty()
    if not interactive and not expression:
        parser.error("Provide an expression or /list when running without an interactive terminal.")
    styled = interactive and sys.stdout.isatty() and os.getenv("TERM") not in {"dumb", None}
    try:
        with ExitStack() as stack:
            store = Store(db_path)
            stack.callback(store.close)
            terminal = Terminal(store, HELP) if styled else None
            if interactive and not terminal:
                print(HELP)

            session = partial(run_session, stack, store, args, path, expression, interactive, terminal)
            return asyncio.run(terminal.run(session) if terminal else session())
    except EOFError:
        return 0
    except KeyboardInterrupt:
        return 130
    except (OSError, sqlite3.Error) as exc:
        print(f"vocab: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
