"""Build a portable mocab review page from finished or in-progress runs."""
import argparse
import csv
import hashlib
import json
import re
from html import escape
from itertools import groupby
from pathlib import Path
from statistics import median, quantiles

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"qwen3-1.7b": "Qwen3 1.7B", "llama-3.2-3b": "Llama 3.2 3B", "qwen3-8b": "Qwen3 8B"}
SPLITS = {"mocab_200": "Core · 200 prompts", "robustness_60": "Robustness · 60 prompts",
          "context_20": "Context · 20 prompts"}
SECTION_IDS = {"mocab_200": "core", "robustness_60": "robustness", "context_20": "context"}


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def load_responses(folder, split):
    export = folder / f"{split}.jsonl"
    if export.is_file():
        return {row["id"]: row for row in read_jsonl(export)}
    return {path.stem: json.loads(path.read_text(encoding="utf-8"))
            for path in (folder / "samples" / split).glob("*.json")}


def identity(split, row, model, response):
    payload = [split, row["id"], row["input"], row.get("expression"), row["reference"],
               model, response["text"], response["finish_reason"], response.get("error")]
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()


def metrics(responses):
    delays = [r["latency_seconds"] for r in responses if r["latency_seconds"] is not None]
    first = [r["ttft_seconds"] for r in responses if r["ttft_seconds"] is not None]
    speed = [r["decode_tokens_per_second"] for r in responses if r["decode_tokens_per_second"] is not None]
    return {
        "n": len(responses),
        "errors": sum(bool(r.get("error")) for r in responses),
        "limited": sum(r["finish_reason"] == "length" for r in responses),
        "median": median(delays) if delays else None,
        "p95": quantiles(delays, n=100, method="inclusive")[94] if len(delays) >= 2 else next(iter(delays), None),
        "ttft": median(first) if first else None,
        "speed": median(speed) if speed else None,
        "sum": sum(delays) if delays else None,
    }


def build(previous, rerun):
    audit = {}
    audit_path = previous / "report" / "adjudication.csv"
    if audit_path.is_file():
        with audit_path.open(encoding="utf-8", newline="") as file:
            audit = {r["review_key"]: r for r in csv.DictReader(file)}
    pilot = {}
    for filename, split in [
        ("core_pilot_scores.csv", "mocab_200"),
        ("core_additional_verdicts.csv", "mocab_200"),
        ("aux_pilot_scores.csv", None),
        ("aux_additional_scores.csv", None),
    ]:
        path = previous / "report" / filename
        if path.is_file():
            with path.open(encoding="utf-8", newline="") as file:
                for row in csv.DictReader(file):
                    pilot[row["split"] if split is None else split, row["id"], row["model"]] = row
    rows = []
    for split in SPLITS:
        inputs = read_jsonl(ROOT / "mocab" / "datasets" / f"{split}.jsonl")
        references = {r["id"]: r for r in read_jsonl(ROOT / "mocab" / "references" / f"{split}.jsonl")}
        old = {m: load_responses(previous / m, split) for m in MODELS}
        new = {m: load_responses(rerun / m, split) for m in MODELS}
        for sample in inputs:
            ident = sample["id"]
            row = {**sample, "split": split, "reference": references[ident], "models": {}}
            for model in MODELS:
                original = old[model].get(ident)
                response = new[model].get(ident)
                if any(r["input"] != sample["input"] for r in (original, response) if r is not None):
                    raise ValueError(f"Input mismatch: {split} {ident} {model}")
                prior = pilot.get((split, ident, model))
                suggestion = None
                if prior:
                    if "verdict" in prior:
                        suggestion = {"mark": prior["verdict"], "pending": False,
                                      "note": prior.get("note", "")}
                    elif split == "mocab_200":
                        sem, comp = int(prior["semantic_accuracy"]), int(prior["completeness"])
                        mark = "correct" if sem == 3 and comp == 2 else "partial" if sem >= 2 or comp >= 1 else "incorrect"
                        suggestion = {"mark": mark, "quality": float(prior["quality"]),
                                      "semantic_accuracy": sem, "completeness": comp,
                                      "intent_alignment": int(prior["intent_alignment"]),
                                      "note": prior.get("note", ""),
                                      "pending": prior["reference_review_pending"] == "1"}
                    else:
                        suggestion = {"mark": "correct" if prior["correct"] == "1" else "incorrect",
                                      "pending": prior["reference_review_pending"] == "1",
                                      "note": prior.get("note", "")}
                for datum in (original, response):
                    if datum is not None:
                        datum["review_key"] = identity(split, row, model, datum)
                same = original is not None and response is not None and original["review_key"] == response["review_key"]
                if original is not None:
                    original["pilot"] = suggestion
                if response is not None:
                    response["pilot"] = suggestion if same else None
                for datum in (original, response):
                    if datum is not None and datum["review_key"] in audit:
                        decision = audit[datum["review_key"]]
                        datum["pilot"] = {"mark": decision["revised"], "note": decision["note"],
                                          "original": decision["original"],
                                          "expected": decision["expected"]}
                row["models"][model] = {"previous": original, "rerun": response, "same": same}
            rows.append(row)
    summaries = {}
    for run in ("previous", "rerun"):
        summaries[run] = {}
        for split in SPLITS:
            summaries[run][split] = {}
            for model in MODELS:
                entries = [r["models"][model][run] for r in rows
                           if r["split"] == split and r["models"][model][run] is not None]
                data = metrics(entries)
                if run == "rerun":
                    comparable = [r["models"][model] for r in rows if r["split"] == split
                                  and all(r["models"][model][key] is not None for key in ("previous","rerun"))]
                    data["matched"] = len(comparable)
                    data["same"] = sum(r["same"] for r in comparable)
                timing_path = (previous if run == "previous" else rerun) / model / "timings.json"
                data["wall"] = (json.loads(timing_path.read_text(encoding="utf-8"))[split]["elapsed_seconds_sum"]
                                if timing_path.exists() else None)
                summaries[run][split][model] = data
    return {"rows": rows, "models": MODELS, "splits": SPLITS, "summaries": summaries,
            "rerun": rerun.name}


STYLES = """
body { margin: 0 auto; max-width: 860px; padding: 24px; color: #20262d;
       background: #f7f8fa; font: 16px/1.55 system-ui, sans-serif; }
h1, h2, h3 { line-height: 1.25; }
h2 { margin-top: 38px; border-bottom: 1px solid #cfd6dc; padding-bottom: 8px; }
.correct { background: #e7f5e9; }
.incorrect { background: #fbe9e8; }
.partial { background: #fcf3d9; }
.adjudicate { background: #f0edf6; }
small { color: #505963; }
a { color: #215787; }
.comparison table { width: 100%; border-collapse: collapse;
                    table-layout: fixed; background: white; }
.comparison col:first-child { width: 34%; }
.comparison th, .comparison td { border: 1px solid #d5dae0; padding: 8px;
                                 vertical-align: top; text-align: left; overflow-wrap: anywhere; }
.comparison thead { background: #edf1f5; }
.comparison td { position: relative; }
.comparison .response-cell { cursor: pointer; }
.response-toggle { background: none; border: 0; padding: 0; color: inherit; font: inherit;
                   cursor: pointer; text-align: left; }
.response-preview { display: none; position: absolute; z-index: 5; top: 100%; right: 0;
                    cursor: auto;
                    box-sizing: border-box; width: min(38rem, calc(100vw - 3rem));
                    max-height: min(65vh, 32rem); overflow: auto; background: white;
                    padding: 16px 20px; border: 1px solid #aab7c4; border-radius: 8px;
                    box-shadow: 0 8px 28px #172b4033; font-size: 1rem; }
.comparison td:nth-child(2) .response-preview { right: auto; left: -60%; }
.response-toggle[aria-expanded="true"] + .response-preview { display: block; }
.response-preview p, .response-preview ul, .response-preview ol { margin: .45em 0; }
.response-preview h4 { margin: .8em 0 .25em; }
.response-preview .verdict-explanation { color: #a11b22; border-top: 1px solid #e6c6c7;
                                         padding-top: .65em; margin-top: .8em; }
@media (max-width: 650px) {
  .comparison td:nth-child(n) .response-preview { position: fixed; top: auto; bottom: 1rem;
                                                   left: 1rem; right: 1rem; width: auto; }
}
.category-links { display: flex; flex-wrap: wrap; gap: 6px 16px; }
"""

VERDICTS = {"correct": "Correct", "incorrect": "Incorrect", "partial": "Partially correct",
            "adjudicate": "Pending review"}


def verdict_explanation(mark, reference, finish_reason):
    if not mark or ("original" not in mark and mark["mark"] not in {"partial", "incorrect", "adjudicate"}):
        return ""
    verdict = mark["mark"]
    note = mark.get("note")
    if note:
        explanation = note
    elif verdict == "adjudicate":
        explanation = "The reference needs further verification."
    elif verdict == "partial":
        explanation = "The response only partly conveys the expected meaning or behavior."
    else:
        explanation = "The response did not satisfy the expected meaning or behavior."
    expected = mark.get("expected") or reference["expected_concept"]
    details = [explanation, f"Expected: {expected}"]
    if "original" in mark and mark["original"] != verdict:
        details.append(f'Original verdict: {VERDICTS[mark["original"]]}.')
    if "semantic_accuracy" in mark:
        details.append(
            f'Pilot scores: meaning {mark["semantic_accuracy"]}/3, '
            f'coverage {mark["completeness"]}/2, intent {mark["intent_alignment"]}/2.'
        )
    if not note and verdict != "adjudicate":
        details.append("The grading record has no item-specific rationale.")
    if finish_reason == "length":
        details.append("Generation reached the output limit. The verdict covers the text shown.")
    return '<p class="verdict-explanation">' + "<br>".join(map(escape, details)) + "</p>"


def page(title, body):
    return (
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{escape(title)}</title><style>{STYLES}</style><main>{body}</main></html>"
    )


def formatted_response(text):
    def inline(value):
        return re.sub(
            r"\*\*(.+?)\*\*|\*([^*]+)\*|`([^`]+)`",
            lambda match: (
                f"<strong>{match[1]}</strong>" if match[1] else
                f"<em>{match[2]}</em>" if match[2] else f"<code>{match[3]}</code>"
            ),
            escape(value),
        )

    blocks = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        heading = re.fullmatch(r"#{1,6}\s+(.+)", line)
        item = re.fullmatch(r"([-*]|\d+[.)])\s+(.+)", line)
        if heading:
            blocks.append(("h4", inline(heading[1])))
        elif item:
            kind = "ol" if item[1][0].isdigit() else "ul"
            start = re.match(r"\d+", item[1])
            attr = f' value="{start[0]}"' if start else ""
            blocks.append((kind, f"<li{attr}>{inline(item[2])}</li>"))
        elif line == "---":
            blocks.append(("hr", ""))
        else:
            blocks.append(("p", inline(line)))
    formatted = []
    for tag, group in groupby(blocks, key=lambda block: block[0]):
        if tag in {"ul", "ol"}:
            formatted.append(f"<{tag}>" + "".join(value for _, value in group) + f"</{tag}>")
        else:
            formatted.extend("<hr>" if tag == "hr" else f"<{tag}>{value}</{tag}>" for _, value in group)
    return "".join(formatted)


def comparison_page(data, run, edition):
    sections = [
        "<h1>mocab Response Comparison</h1>",
        f'<p>{escape(edition)} · {len(data["rows"])} prompts per model</p>',
        "<p>Click a verdict cell to open the full response. Click outside the response to close it.</p>",
    ]
    for split, label in SPLITS.items():
        section_id = SECTION_IDS[split]
        sections.append(f"<h2>{escape(label)}</h2>")
        rows = (row for row in data["rows"] if row["split"] == split)
        groups = [
            (category or label, list(items))
            for category, items in groupby(rows, key=lambda row: row.get("category"))
        ]
        if len(groups) > 1:
            links = "".join(
                f'<a href="#{section_id}-{i}">{escape(category)}</a>'
                for i, (category, _) in enumerate(groups, 1)
            )
            sections.append(f'<nav class="category-links" aria-label="Categories">{links}</nav>')
        for i, (category, items) in enumerate(groups, 1):
            marks = [
                [(row["models"][model][run] or {}).get("pilot") for model in MODELS]
                for row in items
            ]
            shared = sum(
                all(mark and mark["mark"] != "correct" for mark in row_marks)
                for row_marks in marks
            )
            if len(groups) > 1:
                sections.append(f'<h3 id="{section_id}-{i}">{escape(category)}</h3>')
            sections.append(
                f"<p><small>No fully correct response from any model: {shared} of {len(items)} prompts</small></p>"
                '<div class="comparison"><table><colgroup><col><col><col><col></colgroup>'
                '<thead><tr><th scope="col">Input</th>'
                + "".join(f'<th scope="col">{escape(name)}</th>' for name in MODELS.values())
                + "</tr></thead><tbody>"
            )
            for row, row_marks in zip(items, marks):
                sections.append(
                    f'<tr><th scope="row"><small>{escape(row["id"])}</small> {escape(row["input"])}</th>'
                )
                for model, mark in zip(MODELS, row_marks):
                    verdict = mark["mark"] if mark else ""
                    content = VERDICTS.get(verdict, "Ungraded")
                    response = row["models"][model][run]
                    if response:
                        preview_id = f'output-{section_id}-{escape(row["id"], quote=True)}-{model}'
                        output = response["text"] or response.get("error") or "Empty response"
                        explanation = verdict_explanation(mark, row["reference"], response["finish_reason"])
                        content = (
                            f'<button type="button" class="response-toggle" aria-expanded="false" '
                            f'aria-controls="{preview_id}">{content}</button>'
                            f'<div id="{preview_id}" class="response-preview" tabindex="0">'
                            f'{formatted_response(output)}{explanation}</div>'
                        )
                    cell_class = f"{verdict} response-cell" if response else verdict
                    sections.append(f'<td class="{cell_class}">{content}</td>')
                sections.append("</tr>")
            sections.append("</tbody></table></div>")
    sections.append("""<script>
const openResponse = '.response-toggle[aria-expanded="true"]';
document.addEventListener('click', event => {
  if (event.target.closest('.response-preview')) return;
  const previous = document.querySelector(openResponse);
  const next = event.target.closest('.response-cell')?.querySelector('.response-toggle');
  previous?.setAttribute('aria-expanded', 'false');
  if (next && next !== previous) next.setAttribute('aria-expanded', 'true');
});
document.addEventListener('keydown', event => {
  if (event.key !== 'Escape') return;
  const button = document.querySelector(openResponse);
  if (!button) return;
  button.setAttribute('aria-expanded', 'false');
  if (button.nextElementSibling.contains(event.target)) button.focus();
});
</script>""")
    return page("mocab Response Comparison", "".join(sections))


def write_page(path, content):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, default=ROOT / "results" / "mocab")
    parser.add_argument("--rerun", type=Path, help="Optional separate run to compare and display")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = build(args.previous, args.rerun or args.previous)
    total = len(data["rows"])
    complete = all(
        sum(block[model]["n"] for block in data["summaries"]["rerun"].values()) == total
        for model in MODELS
    )
    run = "rerun" if complete else "previous"
    edition = "Final run" if args.rerun is None else ("Rerun" if complete else "Initial run")
    write_page(args.output, comparison_page(data, run, edition))
    print(args.output)


if __name__ == "__main__":
    main()
