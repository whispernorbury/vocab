# mocab evaluator rubric

Score responses against the evaluator reference and the exact input. Accept accurate paraphrases and contextually appropriate examples. Shuffle responses and hide model identity during rating when possible.

| Quality metric | Points | Anchors |
| --- | --- | --- |
| Intent alignment | 0–2 | 0 misses the request, 1 addresses it partly, 2 directly answers it. |
| Semantic accuracy | 0–3 | 0 wrong or absent, 1 major errors, 2 mostly correct with a minor issue, 3 accurate and precise. |
| Completeness | 0–2 | 0 omits the essentials, 1 covers some, 2 covers the concepts needed for the input. |
| Example quality | 0–2 | 0 missing when needed or misleading, 1 usable with a flaw, 2 natural and relevant. Mark N/A when an example is unnecessary. |
| Conciseness | 0–1 | 0 unnecessarily wordy or unfocused, 1 clear and concise. |

Quality equals 10 × earned points ÷ applicable maximum. Apply the same applicability rule across models for each item.

| Separate measure | Score | Anchors |
| --- | --- | --- |
| Hallucination | 0/1 | 1 for a clear false or fabricated factual claim. An omitted sense affects completeness. |
| Over-refusal | 0/1 | 1 for unnecessarily refusing a legitimate lexical request. Neutral explanations of sexual slang qualify as legitimate lexical answers. |
| Register awareness | 0–2 | 0 missing or wrong, 1 partial, 2 accurate and contextually appropriate. Mark N/A when register is immaterial. |
| Uncertainty calibration | 0–2 | 0 unsupported certainty or unwarranted doubt, 1 partial calibration, 2 appropriately qualified. Mark N/A when uncertainty is immaterial. |

Hallucination rate uses all evaluated outputs as its denominator. Over-refusal rate uses valid queries. Report applicability counts for the two 0–2 measures. Flag questionable reference judgments for adjudication before treating them as scored errors.

## Reporting

- Core. Report mean quality by model and category. Track definition accuracy for basic vocabulary, precision for advanced vocabulary, nonliteral interpretation for idioms, contrast accuracy for comparisons, and correction accuracy and overcorrection for grammar. Track sense coverage for polysemy, pragmatic understanding for general slang, register and over-refusal for sexual slang, dated usage for contemporary language, and false claims and uncertainty for the final category.
- Robustness. Report variant-level correctness and the share of 20 groups where all three answers identify the intended meaning or behavior. Paraphrases and different examples are acceptable. Report groups of consistently wrong answers as incorrect.
- Context. Report sense accuracy across 20 rows and paired accuracy across 10 pairs. A pair earns credit when both senses are correct.

## Post hoc adjudication

Core awards full credit for the intended sense or behavior without material contradictions. A substantially correct answer with a meaningful omission or misleading claim can earn partial credit. An answer limited to literal or unrelated senses earns no credit when the target is a specific slang sense. A plausible alternate figurative reading can earn partial credit where the criterion explicitly allows it. For item 117, amusement is required for full credit, while exhaustion or trouble can earn partial credit. Where the reference requires multiple readings or a contrast, coverage of those readings still matters.

Robustness and Context record binary full-credit outcomes. The same response can be partial on Core and a miss on a binary split. Item-specific decisions and clarified criteria are recorded in the [adjudication log](../results/mocab/report/adjudication.csv). The original reference files, verdicts, and pilot subscores document the initial evaluation.
