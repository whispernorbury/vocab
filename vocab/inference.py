"""Dictionary prompting and local token generation."""
import re
from contextlib import closing
from difflib import SequenceMatcher
from time import perf_counter


DEFAULT_CONTEXT = 1024
DEFAULT_MAX_TOKENS = 320

PROFILES = {
    "qwen3-8b": ("qwen3", b"<|im_end|>"),
    "qwen3-4b": ("qwen3", b"<|im_end|>"),
    "qwen3-1.7b": ("qwen3", b"<|im_end|>"),
    "llama-3.2-3b": ("llama", b"<|eot_id|>"),
}


LOOKUP_INSTRUCTIONS = (
    "Answer the final English vocabulary request in English. Read it like a search "
    "query: 'fill out meaning' and 'what does fill out mean?' look up fill out. "
    "For a sentence or lyric fragment, paraphrase the whole line in plain English "
    "and explain the sense used there. Omit unrelated senses and forced examples. "
    "If the meaning depends on surrounding lines, give a likely reading and say what is uncertain. "
    "Questions asking how two expressions differ, vs, and shared-word slash forms "
    "ask for comparison. Start only comparisons with a brief Comparison: line, "
    "then one entry per expression. For ordinary lookups, group by genuinely distinct "
    "common senses. Give each sense a short usage heading, a natural explanation, "
    "and one or two examples that actually use the expression. Omit rare or invented senses. "
    "Write each group as Meaning N: Short heading — explanation, followed by Example N: "
    "on separate lines. Repeat the same number for a second example. "
    "Do not add an Explanation line or a made-up third sense. Do not rewrite a valid request. "
    "Use Correction: only to fix spelling. Before definitions, give Terms: followed "
    "by the exact expression or two expressions separated with |. After each sense's "
    "examples, optionally add Synonyms N: and Antonyms N: with one or two comma-separated "
    "terms for that sense (e.g. Antonyms 1: willing). Omit lines without a natural match."
)

LOOKUP_EXAMPLES = (
    (
        "fill out meaning",
        "Terms: fill out\n"
        "Meaning 1: Complete a form — add the required information to a form or application.\n"
        "Example 1: Please fill out this form before your appointment.\n"
        "Example 1: I filled out the application online.\n"
        "Synonyms 1: complete, fill in\n"
        "Meaning 2: Become fuller — grow bigger or less thin, especially as a person grows.\n"
        "Example 2: He filled out after he started playing rugby.",
    ),
    (
        "break off/apart",
        "Terms: break off | break apart\n"
        "Comparison: Break off is about detaching or ending something. Break apart is about separating into pieces.\n"
        "Meaning 1: Break off — detach a part or end an activity.\n"
        "Example 1: They broke off the talks.\n"
        "Meaning 2: Break apart — separate into pieces.\n"
        "Example 2: The old chair broke apart.",
    ),
    (
        '"The room went cold when she spoke" meaning',
        "Terms: The room went cold when she spoke\n"
        "Meaning 1: The mood changed — when she spoke, the people in the room "
        "likely became tense or unfriendly. The line describes the atmosphere.",
    ),
)
NEW_INPUT_LINE = re.compile(r"(?im)^[ \t]*\*{0,2}input\*{0,2}:[^\n]*")


LOOKUP_FIELD = re.compile(
    r"(?i)(?:^|(?<=\s))\*{0,2}((?:meaning|example|synonyms?|antonyms?)[ \t]+[0-9]+|comparison|difference|correction)"
    r"(?:\*{0,2}:\*{0,2}[ \t]*|\*{2}[ \t]*\n)"
)
INLINE_EXAMPLE = re.compile(
    r"(?i)(?<=\S)[ \t]+(?=\*{0,2}(?:examples?)(?:[ \t]+[1-3])?\*{0,2}:)"
)


def split_lookup_terms(text):
    first, _, body = text.partition("\n")
    label, separator, value = first.replace("**", "").partition(":")
    if separator and label.strip().casefold() == "terms" and body.strip():
        terms = tuple(term.strip() for term in value.split("|"))
        if 1 <= len(terms) <= 2 and all(terms):
            return terms, body.lstrip()
    return (), text


def format_lookup_response(text):
    """Pair numbered examples with their meanings and preserve a plain-text fallback."""
    text = text.strip()
    new_input = NEW_INPUT_LINE.search(text)
    if new_input and new_input.start() == 0:
        text = text[new_input.end():].lstrip()
        new_input = NEW_INPUT_LINE.search(text)
    if new_input:
        text = text[:new_input.start()].rstrip()

    fields = list(LOOKUP_FIELD.finditer(text))
    meanings = {}
    examples = {}
    relations = {}
    comparison = ""
    active = ""
    first_example = next((i for i, field in enumerate(fields) if field[1].lower().startswith("example")), len(fields))
    interleaved = any(field[1].lower().startswith("meaning") for field in fields[first_example:])
    for index, match in enumerate(fields):
        end = fields[index + 1].start() if index + 1 < len(fields) else len(text)
        value = text[match.end():end].strip()
        if text.startswith("**", match.start()) and match[0].endswith(": "):
            value = re.sub(r"\*\*(?=\n|$)", "", value, count=1)
        if not value:
            continue
        kind, _, number = match[1].casefold().partition(" ")
        if kind == "meaning":
            active = number.strip()
            meanings[active] = value
        elif kind == "example":
            key = active if interleaved and active else number.strip()
            examples.setdefault(key, []).append(value)
        elif kind in {"synonym", "synonyms", "antonym", "antonyms"}:
            candidates = [term.strip(" *.;") for term in re.split(r"[,;]", value.splitlines()[0])]
            terms = list(dict.fromkeys(
                term for term in candidates
                if term and term.casefold() not in {"none", "n/a", "not applicable", "no direct antonym", "no direct synonym", "—"}
            ))
            if terms:
                relations.setdefault(number.strip(), {})[kind.rstrip("s") + "s"] = ", ".join(terms[:2])
        elif kind == "comparison" and not meanings:
            comparison = value.lstrip("—– ").partition("\n")[0]
        elif kind == "difference":
            # A trailing contrast is not part of a dictionary entry.
            break
    if not meanings:
        end = next(
            (field.start() for field in fields if field[1].casefold() == "difference"),
            len(text),
        )
        return INLINE_EXAMPLE.sub("\n\n", text[:end].rstrip())

    blocks = [f"**Comparison:** {comparison}"] if comparison and len(meanings) > 1 else []
    senses = list(meanings.items())[:2 if comparison else 3]
    for number, meaning in senses:
        heading, separator, definition = meaning.partition(" — ")
        if separator and heading.strip("* ") and definition.strip():
            title = f"**{heading.strip('* ')}** — {definition.strip()}"
        else:
            title = f"**{number}.** {meaning}" if len(senses) > 1 else meaning
        if len(senses) == 1:
            selected = [sentence for group in examples.values() for sentence in group][:2]
        else:
            selected = examples.get(number, [])[:2]
        sentences = [f"**Example:** {sentence}" for sentence in selected]
        related = [
            f"**{kind.title()}:** {value}"
            for kind, value in relations.get(number, {}).items()
        ]
        blocks.append("\n\n".join([title, *sentences, *related]))
    return "\n\n".join(blocks)


CORRECTION_LINE = re.compile(r"(?:\*\*)?Correction:(?:\*\*)?[ \t]*(.+)", re.IGNORECASE)


def split_correction(text):
    first, _, body = text.partition("\n")
    match = CORRECTION_LINE.fullmatch(first)
    if match and body.strip():
        corrected = match[1].strip(" *`\"'“”")
        if corrected and corrected[0].isalpha() and len(corrected) <= 120:
            return corrected, body.strip()
    return None, text


def is_spelling_correction(original, candidate):
    original = " ".join(original.casefold().split())
    candidate = " ".join(candidate.casefold().split())
    if any(character in candidate for character in ".!?") and not any(
        character in original for character in ".!?"
    ):
        return False
    return SequenceMatcher(None, original, candidate, autojunk=False).ratio() >= 0.65


def render_prompt(profile, word, *, system_prompt=LOOKUP_INSTRUCTIONS, examples=LOOKUP_EXAMPLES):
    if profile == "llama-3.2-3b":
        role_start, role_end, turn_end = "<|start_header_id|>", "<|end_header_id|>\n\n", "<|eot_id|>"
        beginning = "<|begin_of_text|>"
    else:
        role_start, role_end, turn_end = "<|im_start|>", "\n", "<|im_end|>\n"
        beginning = ""
    turns = [("system", system_prompt)]
    for example, response in examples:
        turns.extend((("user", example), ("assistant", response)))
    turns.append(("user", word))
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
