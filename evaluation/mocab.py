"""Run unscored mocab inference for one local GGUF model."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter, time

from evaluation.benchmark import peak_rss_bytes
from vocab.inference import get_stop_tokens, measure, render_prompt

ROOT = Path(__file__).resolve().parents[1]
SPLITS = {"mocab_200": 200, "robustness_60": 60, "context_20": 20}
MODELS = {
    "llama-3.2-3b": (
        "bartowski/Llama-3.2-3B-Instruct-GGUF", None,
        "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
        "6c1a2b41161032677be168d354123594c0e6e67d2b9227c84f296ad037c728ff",
    ),
    "qwen3-1.7b": (
        "unsloth/Qwen3-1.7B-GGUF", "cc27747d7419139e44ba97777c2f2fd5dca92ee1",
        "Qwen3-1.7B-Q4_K_M.gguf",
        "ba491cf470c3cadc624e4c8d6c9a27c998809e8ba8eb938d1689ae87e024b6b7",
    ),
    "qwen3-8b": (
        "Qwen/Qwen3-8B-GGUF", "7c41481f57cb95916b40956ab2f0b139b296d974",
        "Qwen3-8B-Q4_K_M.gguf",
        "d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785",
    ),
}
PROMPT = (
    "You are an English vocabulary tutor. Answer the request directly in clear English. "
    "Explain the intended expression or sentence in context. If the request asks for a comparison, "
    "explain the relevant difference. Include natural examples when useful. Distinguish genuinely "
    "different common senses and note register when relevant. If an input appears misspelled or "
    "ambiguous, explain likely interpretations and qualify uncertainty. Avoid inventing meanings."
)
CONTEXT_REQUEST = 'Explain what the expression «{expression}» means in this context:\n{input}'
SEED = 2612
METRICS = ("input_tokens", "output_tokens", "ttft_seconds", "latency_seconds",
           "decode_tokens_per_second", "finish_reason")


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def summarize(rows):
    successful = [row for row in rows if row["error"] is None]
    result = {
        "samples": len(rows),
        "errors": len(rows) - len(successful),
        "token_limit_hits": sum(row["finish_reason"] == "length" for row in successful),
        "inference_seconds_sum": sum(row["latency_seconds"] for row in successful),
        "attempt_seconds_sum": sum(row["attempt_seconds"] for row in rows),
    }
    for metric in ("ttft_seconds", "latency_seconds", "decode_tokens_per_second"):
        values = [row[metric] for row in successful if row[metric] is not None]
        result[metric] = {
            "count": len(values),
            "median": median(values) if values else None,
            "p95": (quantiles(values, n=100, method="inclusive")[94]
                    if len(values) > 1 else next(iter(values), None)),
        }
    return result


def run(args):
    import llama_cpp

    model_id, revision, filename, expected_sha = MODELS[args.profile]
    weights = args.model_dir / filename
    with weights.open("rb") as file:
        sha = hashlib.file_digest(file, "sha256").hexdigest()
    if sha != expected_sha:
        raise ValueError(f"Weight checksum mismatch for {weights.name}")
    datasets = {}
    hashes = {}
    for split, expected_count in SPLITS.items():
        data = (args.datasets / f"{split}.jsonl").read_bytes()
        rows = [json.loads(line) for line in data.decode("utf-8").splitlines()]
        ids = {row["id"] for row in rows}
        if len(rows) != expected_count or len(ids) != expected_count:
            raise ValueError(f"{split} must contain {expected_count} unique rows")
        if any(not isinstance(key, str) or not key.isascii() or not key.isalnum() for key in ids):
            raise ValueError(f"{split} contains an invalid sample ID")
        datasets[split] = rows
        hashes[split] = hashlib.sha256(data).hexdigest()

    output = args.output / args.profile
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    settings = {
        "model_id": model_id, "revision": revision, "gguf": weights.name, "sha256": sha,
        "backend": "llama.cpp", "binding_version": llama_cpp.__version__,
        "hardware_backend": "Metal" if platform.system() == "Darwin" and args.gpu_layers != 0 else None,
        "platform": platform.platform(), "quantization": "Q4_K_M",
        "profile": args.profile, "thinking": False if args.profile.startswith("qwen") else None,
        "context": args.context, "max_tokens": args.max_tokens,
        "threads": args.threads, "gpu_layers": args.gpu_layers,
        "temperature": 0.0, "seed": SEED, "reuse_prefix": False,
        "peak_rss_scope": "process lifetime high-water mark",
        "system_prompt": PROMPT, "context_request": CONTEXT_REQUEST, "dataset_sha256": hashes,
        "template_example": render_prompt(args.profile, "<user input>", system_prompt=PROMPT, examples=()),
        "runner_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (Path(__file__), ROOT / "vocab" / "inference.py")
        },
    }
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != settings:
            raise ValueError("Existing run has different settings. Choose a new --output directory.")
    else:
        write_json(manifest_path, settings)

    def remaining(split):
        return [row for row in datasets[split]
                if not (output / "samples" / split / f"{row['id']}.json").exists()]

    if any(remaining(split) for split in SPLITS):
        started = perf_counter()
        model = llama_cpp.Llama(
            model_path=str(weights), n_ctx=args.context, n_gpu_layers=args.gpu_layers,
            n_threads=args.threads, n_threads_batch=args.threads, seed=SEED,
            no_perf=False, verbose=False,
        )
        load_seconds = perf_counter() - started
        session = {"model_load_seconds": load_seconds, "splits": {}}
        session_path = output / f"session-{time():.6f}.json"
        try:
            stop = get_stop_tokens(model, args.profile)
            context = model._ctx.ctx

            def generate(request):
                prompt = render_prompt(args.profile, request, system_prompt=PROMPT, examples=())
                llama_cpp.llama_perf_context_reset(context)
                result = measure(model, prompt, stop, args.max_tokens, SEED)
                timing = llama_cpp.llama_perf_context(context)
                result["decode_tokens_per_second"] = (
                    timing.n_eval * 1000 / timing.t_eval_ms if timing.t_eval_ms > 0 else None
                )
                return result

            started = perf_counter()
            generate("What does attentive mean?")
            session["warmup_seconds"] = perf_counter() - started
            write_json(session_path, session)
            for split in SPLITS:
                pending = remaining(split)
                if not pending:
                    continue
                folder = output / "samples" / split
                folder.mkdir(parents=True, exist_ok=True)
                started = perf_counter()
                progress = {"completed": 0, "elapsed_seconds": 0}
                session["splits"][split] = progress
                try:
                    for index, row in enumerate(pending, 1):
                        request = CONTEXT_REQUEST.format(**row) if split == "context_20" else row["input"]
                        attempt = perf_counter()
                        error = None
                        try:
                            result = generate(request)
                        except (ValueError, RuntimeError) as exc:
                            result = dict.fromkeys((*METRICS, "text"))
                            error = f"{type(exc).__name__}: {exc}"
                        attempt_seconds = perf_counter() - attempt
                        write_json(folder / f"{row['id']}.json", {
                            **row, "split": split, "request": request, **result, "error": error,
                            "attempt_seconds": attempt_seconds,
                            "process_peak_rss_bytes": peak_rss_bytes(),
                            "peak_device_memory_bytes": None,
                        })
                        progress["completed"] = index
                        if index == 1 or index % 20 == 0 or index == len(pending):
                            print(f"{args.profile} {split} {index}/{len(pending)} new rows", flush=True)
                finally:
                    progress["elapsed_seconds"] = perf_counter() - started
                    session["process_peak_rss_bytes"] = peak_rss_bytes()
                    write_json(session_path, session)
        finally:
            model.close()

    sessions = [json.loads(path.read_text(encoding="utf-8"))
                for path in sorted(output.glob("session-*.json"))]
    summary = {}
    for split, rows in datasets.items():
        saved = [json.loads((output / "samples" / split / f"{row['id']}.json").read_text(encoding="utf-8"))
                 for row in rows]
        export = output / f"{split}.jsonl"
        if not export.exists():
            temporary = export.with_suffix(".jsonl.tmp")
            with temporary.open("w", encoding="utf-8") as stream:
                for row in saved:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            temporary.replace(export)
        summary[split] = summarize(saved)
        summary[split]["elapsed_seconds_sum"] = sum(
            session["splits"].get(split, {}).get("elapsed_seconds", 0)
            for session in sessions
        )
    write_json(output / "timings.json", summary)
    print(f"Saved all splits to {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=MODELS)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--datasets", type=Path, default=ROOT / "mocab" / "datasets")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "mocab")
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--max-tokens", type=int, default=320)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--gpu-layers", type=int, default=-1)
    args = parser.parse_args()
    if not 0 < args.max_tokens < args.context or args.threads < 1 or args.gpu_layers < -1:
        parser.error("Require 0 < max-tokens < context, positive threads, and gpu-layers >= -1")
    try:
        run(args)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"mocab failed: {exc}\n")


if __name__ == "__main__":
    main()
