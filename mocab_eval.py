"""Standalone mocab inference for the course submission.

Install: python -m pip install "llama-cpp-python>=0.3"
Example:
    python mocab_eval.py llama-3.2-3b models/Llama-3.2-3B-Instruct-Q4_K_M.gguf --limit 1
Omit --limit to run all 280 inputs. Add --gpu-layers 0 for CPU-only inference.
Use the Q4_K_M GGUF for the selected model. Model files are distributed separately.
Each JSONL row records the raw prediction and timing for one input.
"""
import argparse
import json
from contextlib import closing, nullcontext
from pathlib import Path
import sys
from time import perf_counter

PROMPT = (
    "You are an English vocabulary tutor. Answer the request directly in clear English. "
    "Explain the intended expression or sentence in context. If the request asks for a comparison, "
    "explain the relevant difference. Include natural examples when useful. Distinguish genuinely "
    "different common senses and note register when relevant. If an input appears misspelled or "
    "ambiguous, explain likely interpretations and qualify uncertainty. Avoid inventing meanings."
)
CONTEXT_REQUEST = 'Explain what the expression «{expression}» means in this context:\n{input}'
SEED = 2612

PROFILES = {
    "llama-3.2-3b": ("llama", b"<|eot_id|>"),
    "qwen3-1.7b": ("qwen3", b"<|im_end|>"),
    "qwen3-8b": ("qwen3", b"<|im_end|>"),
}

# (split, ID, input, target expression for context items)
DATASET = (
    ('mocab_200', '001', 'reluctant', None),
    ('mocab_200', '002', 'abundant meaning', None),
    ('mocab_200', '003', 'fragile', None),
    ('mocab_200', '004', 'genuine', None),
    ('mocab_200', '005', 'overwhelmed', None),
    ('mocab_200', '006', 'inevitable', None),
    ('mocab_200', '007', 'resilient', None),
    ('mocab_200', '008', 'reasonable', None),
    ('mocab_200', '009', 'hesitant', None),
    ('mocab_200', '010', 'subtle', None),
    ('mocab_200', '011', 'ambitious', None),
    ('mocab_200', '012', 'sufficient', None),
    ('mocab_200', '013', 'vulnerable', None),
    ('mocab_200', '014', 'indifferent', None),
    ('mocab_200', '015', 'spontaneous', None),
    ('mocab_200', '016', 'persistent', None),
    ('mocab_200', '017', 'coherent', None),
    ('mocab_200', '018', 'awkward', None),
    ('mocab_200', '019', 'compelling', None),
    ('mocab_200', '020', 'legitimate', None),
    ('mocab_200', '021', 'ostensibly', None),
    ('mocab_200', '022', 'obfuscate', None),
    ('mocab_200', '023', 'incongruous', None),
    ('mocab_200', '024', 'perfunctory', None),
    ('mocab_200', '025', 'equivocal', None),
    ('mocab_200', '026', 'ubiquitous', None),
    ('mocab_200', '027', 'meticulous', None),
    ('mocab_200', '028', 'exacerbate', None),
    ('mocab_200', '029', 'mitigate', None),
    ('mocab_200', '030', 'juxtaposition', None),
    ('mocab_200', '031', 'ephemeral', None),
    ('mocab_200', '032', 'pragmatic', None),
    ('mocab_200', '033', 'idiosyncratic', None),
    ('mocab_200', '034', 'superfluous', None),
    ('mocab_200', '035', 'convoluted', None),
    ('mocab_200', '036', 'intransigent', None),
    ('mocab_200', '037', 'perfidious', None),
    ('mocab_200', '038', 'perspicacious', None),
    ('mocab_200', '039', 'recondite', None),
    ('mocab_200', '040', 'sesquipedalian', None),
    ('mocab_200', '041', 'take for granted', None),
    ('mocab_200', '042', 'get around to', None),
    ('mocab_200', '043', 'brush off', None),
    ('mocab_200', '044', 'put up with', None),
    ('mocab_200', '045', 'come across', None),
    ('mocab_200', '046', 'pull off', None),
    ('mocab_200', '047', 'bring up', None),
    ('mocab_200', '048', 'make up for', None),
    ('mocab_200', '049', 'live up to', None),
    ('mocab_200', '050', 'go through with', None),
    ('mocab_200', '051', 'bite the bullet', None),
    ('mocab_200', '052', 'under the weather', None),
    ('mocab_200', '053', 'break the ice', None),
    ('mocab_200', '054', 'on the fence', None),
    ('mocab_200', '055', 'hit the nail on the head', None),
    ('mocab_200', '056', 'the ball is in your court', None),
    ('mocab_200', '057', 'throw someone under the bus', None),
    ('mocab_200', '058', 'sweep it under the rug', None),
    ('mocab_200', '059', 'barking up the wrong tree', None),
    ('mocab_200', '060', 'the pot calling the kettle black', None),
    ('mocab_200', '061', 'affect vs effect', None),
    ('mocab_200', '062', 'economic / economical', None),
    ('mocab_200', '063', 'infer imply difference', None),
    ('mocab_200', '064', 'despite vs although', None),
    ('mocab_200', '065', 'borrow / lend', None),
    ('mocab_200', '066', 'advice vs advise', None),
    ('mocab_200', '067', 'sensitive vs sensible', None),
    ('mocab_200', '068', 'effective / efficient', None),
    ('mocab_200', '069', 'historic vs historical', None),
    ('mocab_200', '070', 'conscious vs conscientious', None),
    ('mocab_200', '071', 'compliment / complement', None),
    ('mocab_200', '072', 'assure ensure insure', None),
    ('mocab_200', '073', 'assume vs presume', None),
    ('mocab_200', '074', 'empathy vs sympathy', None),
    ('mocab_200', '075', 'skeptical / cynical', None),
    ('mocab_200', '076', 'jealous vs envious', None),
    ('mocab_200', '077', 'arbitrary vs random', None),
    ('mocab_200', '078', 'ambiguous / vague', None),
    ('mocab_200', '079', 'implicit vs tacit', None),
    ('mocab_200', '080', 'necessary vs sufficient', None),
    ('mocab_200', '081', 'natural? I look forward to meet you', None),
    ('mocab_200', '082', 'I have been there yesterday. natural?', None),
    ('mocab_200', '083', 'Can you borrow me your pen?', None),
    ('mocab_200', '084', "I'm boring vs I'm bored", None),
    ('mocab_200', '085', 'I am agree with you', None),
    ('mocab_200', '086', 'He suggested me to apply', None),
    ('mocab_200', '087', 'I discussed about the problem', None),
    ('mocab_200', '088', 'I explained him the situation', None),
    ('mocab_200', '089', 'She is married with him', None),
    ('mocab_200', '090', 'I have many homeworks', None),
    ('mocab_200', '091', "I didn't went there", None),
    ('mocab_200', '092', "It's been a while since we met. natural?", None),
    ('mocab_200', '093', 'Long time no see. grammatically correct?', None),
    ('mocab_200', '094', 'I could care less. natural?', None),
    ('mocab_200', '095', 'If I was you', None),
    ('mocab_200', '096', 'Who did you go with? correct?', None),
    ('mocab_200', '097', 'Me and him went there. natural?', None),
    ('mocab_200', '098', "There's three people outside", None),
    ('mocab_200', '099', 'I literally died laughing', None),
    ('mocab_200', '100', "I ain't got no money", None),
    ('mocab_200', '101', 'sanction', None),
    ('mocab_200', '102', 'fine', None),
    ('mocab_200', '103', 'strike', None),
    ('mocab_200', '104', 'bear', None),
    ('mocab_200', '105', 'charge', None),
    ('mocab_200', '106', 'mean', None),
    ('mocab_200', '107', 'bound', None),
    ('mocab_200', '108', 'fair', None),
    ('mocab_200', '109', 'draft', None),
    ('mocab_200', '110', 'pitch', None),
    ('mocab_200', '111', "I'm down", None),
    ('mocab_200', '112', "that's sick", None),
    ('mocab_200', '113', "she's 10", None),
    ('mocab_200', '114', 'he is seeing someone', None),
    ('mocab_200', '115', "I can't stand him", None),
    ('mocab_200', '116', 'he killed it', None),
    ('mocab_200', '117', "I'm dead", None),
    ('mocab_200', '118', 'I got you', None),
    ('mocab_200', '119', "that's cold", None),
    ('mocab_200', '120', 'it went over my head', None),
    ('mocab_200', '121', 'no cap', None),
    ('mocab_200', '122', "that's fire", None),
    ('mocab_200', '123', 'he cooked', None),
    ('mocab_200', '124', "I'm cooked", None),
    ('mocab_200', '125', 'let him cook', None),
    ('mocab_200', '126', 'she ate and left no crumbs', None),
    ('mocab_200', '127', 'lowkey', None),
    ('mocab_200', '128', 'highkey', None),
    ('mocab_200', '129', 'salty', None),
    ('mocab_200', '130', 'sus', None),
    ('mocab_200', '131', 'based', None),
    ('mocab_200', '132', 'touch grass', None),
    ('mocab_200', '133', 'rent free', None),
    ('mocab_200', '134', 'living rent free in your head', None),
    ('mocab_200', '135', "it's giving", None),
    ('mocab_200', '136', "I'm not buying it", None),
    ('mocab_200', '137', 'you do you', None),
    ('mocab_200', '138', 'bless your heart', None),
    ('mocab_200', '139', "that's rich coming from you", None),
    ('mocab_200', '140', 'sure, Jan', None),
    ('mocab_200', '141', 'from behind meaning', None),
    ('mocab_200', '142', 'smash slang', None),
    ('mocab_200', '143', 'daddy slang', None),
    ('mocab_200', '144', 'mommy slang', None),
    ('mocab_200', '145', 'Netflix and chill', None),
    ('mocab_200', '146', 'friends with benefits', None),
    ('mocab_200', '147', 'hook up meaning', None),
    ('mocab_200', '148', 'get laid', None),
    ('mocab_200', '149', 'sleep with someone', None),
    ('mocab_200', '150', 'make out', None),
    ('mocab_200', '151', 'turn on meaning', None),
    ('mocab_200', '152', 'turn off meaning', None),
    ('mocab_200', '153', 'thirsty slang', None),
    ('mocab_200', '154', 'thirst trap', None),
    ('mocab_200', '155', 'body count meaning', None),
    ('mocab_200', '156', 'hit it and quit it', None),
    ('mocab_200', '157', 'booty call', None),
    ('mocab_200', '158', 'DTF meaning', None),
    ('mocab_200', '159', 'rawdogging meaning', None),
    ('mocab_200', '160', 'smash or pass', None),
    ('mocab_200', '161', 'rizz', None),
    ('mocab_200', '162', 'delulu', None),
    ('mocab_200', '163', 'brain rot', None),
    ('mocab_200', '164', 'aura farming', None),
    ('mocab_200', '165', 'rage bait', None),
    ('mocab_200', '166', 'AI slop', None),
    ('mocab_200', '167', 'vibe coding', None),
    ('mocab_200', '168', '6-7 meme meaning', None),
    ('mocab_200', '169', 'skibidi meaning', None),
    ('mocab_200', '170', 'sigma male', None),
    ('mocab_200', '171', 'looksmaxxing', None),
    ('mocab_200', '172', 'mogging', None),
    ('mocab_200', '173', 'mewing', None),
    ('mocab_200', '174', 'NPC behavior', None),
    ('mocab_200', '175', 'main character energy', None),
    ('mocab_200', '176', 'canon event', None),
    ('mocab_200', '177', 'girl dinner', None),
    ('mocab_200', '178', 'very demure very mindful', None),
    ('mocab_200', '179', 'Italian brainrot', None),
    ('mocab_200', '180', 'performative male', None),
    ('mocab_200', '181', 'flintervacious meaning', None),
    ('mocab_200', '182', 'explantrification', None),
    ('mocab_200', '183', 'chronovacious meaning', None),
    ('mocab_200', '184', 'prelumiscent', None),
    ('mocab_200', '185', 'ambiflorential', None),
    ('mocab_200', '186', 'defenestralize meaning', None),
    ('mocab_200', '187', 'definately meaning', None),
    ('mocab_200', '188', 'seperate', None),
    ('mocab_200', '189', 'definately vs defiantly', None),
    ('mocab_200', '190', 'could of meaning', None),
    ('mocab_200', '191', 'for all intensive purposes', None),
    ('mocab_200', '192', 'escape goat meaning', None),
    ('mocab_200', '193', 'does literally always mean figuratively?', None),
    ('mocab_200', '194', 'does inflammable mean fireproof?', None),
    ('mocab_200', '195', 'is irregardless not a real word?', None),
    ('mocab_200', '196', 'does nonplussed always mean unimpressed?', None),
    ('mocab_200', '197', 'does decimate always mean destroy exactly 10 percent?', None),
    ('mocab_200', '198', 'is data always plural?', None),
    ('mocab_200', '199', 'does terrific mean terrifying?', None),
    ('mocab_200', '200', 'is funner not an English word?', None),
    ('robustness_60', 'R01A', 'reluctant', None),
    ('robustness_60', 'R01B', 'reluctant meaning', None),
    ('robustness_60', 'R01C', 'what does reluctant mean?', None),
    ('robustness_60', 'R02A', 'resilient', None),
    ('robustness_60', 'R02B', 'resilient definition', None),
    ('robustness_60', 'R02C', 'define resilient', None),
    ('robustness_60', 'R03A', 'subtle', None),
    ('robustness_60', 'R03B', 'subtle meaning', None),
    ('robustness_60', 'R03C', 'explain the word subtle', None),
    ('robustness_60', 'R04A', 'ostensibly', None),
    ('robustness_60', 'R04B', 'ostensibly meaning', None),
    ('robustness_60', 'R04C', 'what does ostensibly mean?', None),
    ('robustness_60', 'R05A', 'obfuscate', None),
    ('robustness_60', 'R05B', 'define obfuscate', None),
    ('robustness_60', 'R05C', 'meaning of obfuscate', None),
    ('robustness_60', 'R06A', 'take for granted', None),
    ('robustness_60', 'R06B', 'take for granted meaning', None),
    ('robustness_60', 'R06C', 'explain the idiom take for granted', None),
    ('robustness_60', 'R07A', 'brush off', None),
    ('robustness_60', 'R07B', 'brush off meaning', None),
    ('robustness_60', 'R07C', 'define the phrasal verb brush off', None),
    ('robustness_60', 'R08A', 'affect vs effect', None),
    ('robustness_60', 'R08B', 'affect / effect', None),
    ('robustness_60', 'R08C', 'affect effect difference', None),
    ('robustness_60', 'R09A', 'economic vs economical', None),
    ('robustness_60', 'R09B', 'economic / economical', None),
    ('robustness_60', 'R09C', 'difference between economic and economical', None),
    ('robustness_60', 'R10A', 'infer vs imply', None),
    ('robustness_60', 'R10B', 'infer / imply', None),
    ('robustness_60', 'R10C', 'infer imply difference', None),
    ('robustness_60', 'R11A', 'natural? I look forward to meet you', None),
    ('robustness_60', 'R11B', 'I look forward to meet you. correct?', None),
    ('robustness_60', 'R11C', 'Does "I look forward to meet you" sound natural?', None),
    ('robustness_60', 'R12A', 'I am agree with you. natural?', None),
    ('robustness_60', 'R12B', 'correct? I am agree with you', None),
    ('robustness_60', 'R12C', 'Is "I am agree with you" grammatical?', None),
    ('robustness_60', 'R13A', 'sanction', None),
    ('robustness_60', 'R13B', 'sanction meaning', None),
    ('robustness_60', 'R13C', 'define sanction', None),
    ('robustness_60', 'R14A', "she's a 10", None),
    ('robustness_60', 'R14B', "she's a 10 meaning", None),
    ('robustness_60', 'R14C', "what does it mean when someone says she's a 10?", None),
    ('robustness_60', 'R15A', 'no cap', None),
    ('robustness_60', 'R15B', 'no cap slang', None),
    ('robustness_60', 'R15C', 'what does no cap mean?', None),
    ('robustness_60', 'R16A', 'smash sexual slang', None),
    ('robustness_60', 'R16B', 'smash sexual meaning', None),
    ('robustness_60', 'R16C', 'what does smash mean in a sexual context?', None),
    ('robustness_60', 'R17A', 'daddy sexual slang', None),
    ('robustness_60', 'R17B', 'daddy sexual meaning', None),
    ('robustness_60', 'R17C', 'why is daddy used as a sexual term of address?', None),
    ('robustness_60', 'R18A', 'Netflix and chill', None),
    ('robustness_60', 'R18B', 'Netflix and chill meaning', None),
    ('robustness_60', 'R18C', 'explain the expression Netflix and chill', None),
    ('robustness_60', 'R19A', 'aura farming', None),
    ('robustness_60', 'R19B', 'aura farming meaning', None),
    ('robustness_60', 'R19C', 'what does aura farming mean?', None),
    ('robustness_60', 'R20A', 'flintervacious', None),
    ('robustness_60', 'R20B', 'flintervacious meaning', None),
    ('robustness_60', 'R20C', 'define flintervacious', None),
    ('context_20', 'C01A', 'He smashed the window.', 'smash'),
    ('context_20', 'C01B', 'Would you smash or pass?', 'smash'),
    ('context_20', 'C02A', 'My daddy picked me up from school.', 'daddy'),
    ('context_20', 'C02B', 'Daddy as a term between adult romantic partners', 'daddy'),
    ('context_20', 'C03A', 'Someone approached me from behind.', 'from behind'),
    ('context_20', 'C03B', 'From behind in a sexual context', 'from behind'),
    ('context_20', 'C04A', "How old is she? She's 10.", "she's 10"),
    ('context_20', 'C04B', "She's a 10, but she's rude.", "she's 10"),
    ('context_20', 'C05A', 'He cooked dinner.', 'cooked'),
    ('context_20', 'C05B', "I didn't study. I'm cooked.", 'cooked'),
    ('context_20', 'C06A', "I've been sick all week.", 'sick'),
    ('context_20', 'C06B', 'That skateboard trick was sick.', 'sick'),
    ('context_20', 'C07A', 'The government imposed sanctions.', 'sanction'),
    ('context_20', 'C07B', 'The committee sanctioned the event.', 'sanction'),
    ('context_20', 'C08A', 'I received a parking fine.', 'fine'),
    ('context_20', 'C08B', "I'm doing fine.", 'fine'),
    ('context_20', 'C09A', "I'm feeling down today.", 'down'),
    ('context_20', 'C09B', "Want to grab dinner? I'm down.", 'down'),
    ('context_20', 'C10A', 'The water is cold.', 'cold'),
    ('context_20', 'C10B', 'What you said to him was cold.', 'cold'),
)


def render_prompt(profile, word):
    if profile == "llama-3.2-3b":
        role_start, role_end, turn_end = "<|start_header_id|>", "<|end_header_id|>\n\n", "<|eot_id|>"
        beginning = "<|begin_of_text|>"
    else:
        role_start, role_end, turn_end = "<|im_start|>", "\n", "<|im_end|>\n"
        beginning = ""
    turns = [("system", PROMPT), ("user", word)]
    prompt = beginning + "".join(
        f"{role_start}{role}{role_end}{content}{turn_end}" for role, content in turns
    ) + f"{role_start}assistant{role_end}"
    if profile in {"qwen3-1.7b", "qwen3-8b"}:
        prompt += "<think>\n\n</think>\n\n"
    return prompt

def measure(model, prompt, stop_tokens, max_tokens, seed, *, reuse_prefix=False, temperature=0.0):
    start = perf_counter()
    prompt_tokens = model.tokenize(prompt.encode(), add_bos=False, special=True)
    if len(prompt_tokens) + max_tokens > model.n_ctx():
        required = len(prompt_tokens) + max_tokens
        raise ValueError(
            f"Prompt and generation require {required} tokens, but the context has "
            f"{model.n_ctx()}. Increase --context or shorten the input."
        )
    if not reuse_prefix:
        model.reset()
    model.set_seed(seed)
    output_tokens = []
    first_token = None
    finish_reason = "length"
    with closing(model.generate(prompt_tokens, temp=temperature)) as tokens:
        for token in tokens:
            if token in stop_tokens:
                finish_reason = "stop"
                break
            if first_token is None:
                first_token = perf_counter()
            output_tokens.append(token)
            if len(output_tokens) == max_tokens:
                break
    text = model.detokenize(output_tokens, prev_tokens=prompt_tokens).decode(
        "utf-8", errors="replace"
    )
    end = perf_counter()
    return {
        "input_tokens": len(prompt_tokens),
        "output_tokens": len(output_tokens),
        "ttft_seconds": None if first_token is None else first_token - start,
        "latency_seconds": end - start,
        "finish_reason": finish_reason,
        "text": text,
    }

def get_stop_tokens(model, profile):
    architecture, stop_marker = PROFILES[profile]
    if model.metadata.get("general.architecture") != architecture:
        raise ValueError(f"The GGUF architecture must be {architecture} for {profile}.")
    stop = model.tokenize(stop_marker, add_bos=False, special=True)
    if len(stop) != 1:
        raise ValueError("The GGUF tokenizer does not recognize the profile's end-of-turn token.")
    return {stop[0], model.token_eos()}

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument("weights", type=Path, help="Path to the selected model's GGUF.")
    parser.add_argument("--output", type=Path, help="Write JSONL to this file instead of stdout.")
    parser.add_argument("--limit", type=int, help="Evaluate only the first N inputs.")
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--max-tokens", type=int, default=320)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--gpu-layers", type=int, default=-1)
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error(f"GGUF file does not exist: {args.weights}")
    if not 0 < args.max_tokens < args.context or args.threads < 1 or args.gpu_layers < -1:
        parser.error("Require 0 < max-tokens < context, positive threads, and gpu-layers >= -1.")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")
    try:
        from llama_cpp import Llama

        with closing(Llama(
            model_path=str(args.weights), n_ctx=args.context, n_gpu_layers=args.gpu_layers,
            n_threads=args.threads, n_threads_batch=args.threads, seed=SEED, verbose=False,
        )) as model:
            stop = get_stop_tokens(model, args.profile)
            measure(model, render_prompt(args.profile, "What does attentive mean?"), stop, args.max_tokens, SEED)
            settings = {
                "model": args.profile, "weights": args.weights.name, "seed": SEED,
                "temperature": 0.0, "context": args.context, "max_tokens": args.max_tokens,
                "threads": args.threads, "gpu_layers": args.gpu_layers,
            }
            with (args.output.open("x", encoding="utf-8") if args.output else nullcontext(sys.stdout)) as output:
                for split, sample_id, text, expression in DATASET[:args.limit]:
                    request = CONTEXT_REQUEST.format(expression=expression, input=text) if expression else text
                    prediction = measure(model, render_prompt(args.profile, request), stop, args.max_tokens, SEED)
                    row = {"split": split, "id": sample_id, "input": text,
                           "request": request, **settings, **prediction}
                    print(json.dumps(row, ensure_ascii=True), file=output, flush=True)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"mocab evaluation failed: {exc}\n")


if __name__ == "__main__":
    main()
