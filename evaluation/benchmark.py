"""Measure local dictionary generation without downloading any model."""
import argparse
import json
import platform
from contextlib import ExitStack
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter

from vocab.inference import (
    DEFAULT_CONTEXT, DEFAULT_MAX_TOKENS, LOOKUP_EXAMPLES, LOOKUP_INSTRUCTIONS, PROFILES,
    get_stop_tokens, measure, render_prompt,
)

try:
    import resource
except ImportError:
    resource = None


WORDS = (
    "reluctant", "abundant", "resilient", "obfuscate", "ostensibly",
    "meticulous", "put up with", "brush off", "get around to",
    "take for granted", "bite the bullet", "under the weather",
    "sanction", "strike", "bear",
)


def peak_rss_bytes():
    if resource is None or platform.system() not in {"Darwin", "Linux"}:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if platform.system() == "Darwin" else peak * 1024


def run(args):
    with ExitStack() as stack:
        import llama_cpp

        start = perf_counter()
        model = llama_cpp.Llama(
            model_path=str(args.model), n_ctx=args.context, n_gpu_layers=args.gpu_layers,
            n_threads=args.threads, n_threads_batch=args.threads,
            seed=args.seed, verbose=args.verbose, no_perf=False,
        )
        stack.callback(model.close)
        load_seconds = perf_counter() - start
        stop_tokens = get_stop_tokens(model, args.profile)
        backend_info = {
            "llama_cpp_python": llama_cpp.__version__,
            "model_metadata": model.metadata,
            "weights_bytes": args.model.stat().st_size,
        }

        def generate(prompt):
            context = model._ctx.ctx
            llama_cpp.llama_perf_context_reset(context)
            result = measure(
                model, prompt, stop_tokens, args.max_tokens, args.seed,
                reuse_prefix=args.reuse_prefix,
            )
            timings = llama_cpp.llama_perf_context(context)
            result.update(
                prefill_tokens=timings.n_p_eval,
                prefill_tokens_per_second=(
                    timings.n_p_eval * 1000 / timings.t_p_eval_ms if timings.t_p_eval_ms > 0 else None
                ),
                decode_tokens=timings.n_eval,
                decode_tokens_per_second=(
                    timings.n_eval * 1000 / timings.t_eval_ms if timings.t_eval_ms > 0 else None
                ),
            )
            return result
        words = args.word or WORDS
        prompts = {word: render_prompt(args.profile, word) for word in words}
        warmup = generate(prompts[words[0]])
        trials = []
        for repetition in range(1, args.repetitions + 1):
            for word in words:
                result = generate(prompts[word])
                trials.append({"word": word, "repetition": repetition, **result})
        first_tokens = [trial["ttft_seconds"] for trial in trials if trial["ttft_seconds"] is not None]
        latencies = [trial["latency_seconds"] for trial in trials]
        return {
            "settings": {
                **vars(args), "backend": "llama.cpp", "model": args.model.name, "output": str(args.output),
                **backend_info, "platform": platform.platform(), "temperature": 0.0, "warmups": 1,
                "system_prompt": LOOKUP_INSTRUCTIONS, "examples": LOOKUP_EXAMPLES,
            },
            "model_load_seconds": load_seconds,
            "warmup": {"word": words[0], **warmup},
            "process_peak_rss_bytes": peak_rss_bytes(),
            "median_ttft_seconds": median(first_tokens) if first_tokens else None,
            "median_latency_seconds": median(latencies),
            "p95_latency_seconds": quantiles(latencies, n=100, method="inclusive")[94] if len(latencies) > 1 else latencies[0],
            "trials": trials,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Local GGUF file")
    parser.add_argument("--profile", choices=PROFILES, default="llama-3.2-3b")
    parser.add_argument("--word", action="append", help="Repeat to override the default word list")
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--context", type=int, default=DEFAULT_CONTEXT)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--gpu-layers", type=int, default=-1, help="-1 offloads all layers, 0 uses CPU")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reuse-prefix", action="store_true",
                        help="Reuse llama.cpp KV state for unchanged prompt tokens between lookups")
    parser.add_argument("--verbose", action="store_true", help="Show backend load and offload logs")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error(f"GGUF file does not exist: {args.model}")
    if min(args.repetitions, args.max_tokens, args.context, args.threads) < 1:
        parser.error("Repetitions, max tokens, context and threads must be positive.")
    if args.gpu_layers < -1:
        parser.error("GPU layers must be -1 or greater.")
    if args.output.resolve() == args.model.resolve() or args.output.exists():
        parser.error("Choose a new output path to preserve existing files.")

    try:
        report = run(args)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as output:
            json.dump(report, output, ensure_ascii=False, indent=2)
            output.write("\n")
    except (ImportError, ValueError, RuntimeError, OSError) as exc:
        parser.exit(1, f"Benchmark failed: {exc}\n")
    print(f"Saved {len(report['trials'])} trials to {args.output}")


if __name__ == "__main__":
    main()
