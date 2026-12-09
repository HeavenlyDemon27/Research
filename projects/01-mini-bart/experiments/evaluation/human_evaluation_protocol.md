# Mini-BART Human Evaluation Protocol

## 1. Purpose

This evaluation compares the quality and behavior of summaries produced by three systems:
- E0: the original `facebook/bart-large-cnn` teacher
- E1: the 6-encoder/6-decoder Mini-BART student trained with supervised cross-entropy
- E2: the 6-encoder/6-decoder Mini-BART student trained with cross-entropy plus teacher-guided knowledge distillation

The dataset is CNN/DailyMail v3.0.0, test split. Human judgments complement ROUGE and lexical novelty metrics; they are not replaced by them.

## 2. Sample and materials

Use 50 unique test articles selected with a fixed, recorded random seed. Each sample packet contains the source article, four summaries, and the sample ID:
- three generated summaries (E0, E1, E2)
- the dataset reference summary

The four summaries are labelled A–D. The label-to-source mapping is concealed from evaluators and varies across samples, with label positions balanced as closely as possible. Keep the research mapping key separate and confidential; do not distribute it with the evaluator packet or raw ratings.

Begin with a pilot on samples S01–S05 with 3–4 evaluators. Review clarity and workload before proceeding to the full 50-sample rating. The pilot may be used to refine instructions; document any changes and whether pilot ratings are retained or excluded from the final analysis.

## 3. Evaluators and blinding

Recruit 3–4 independent evaluators for the planned study. Evaluators should not be told which label corresponds to E0, E1, E2, or the reference. They should not discuss scores until their individual ratings are submitted.

For factual consistency, compare each summary directly with the source article. Do not use the reference summary as the factuality authority: it may omit details that are present in the article.

Record evaluator IDs as pseudonyms (e.g., R1, R2). Do not collect unnecessary personal information.

## 4. Rating dimensions

Rate each of the four summaries independently on a 1–5 scale for each dimension:

| Score | General anchor |
|---|---|
| 1 | Very poor / serious problems |
| 2 | Poor / substantial problems |
| 3 | Adequate / noticeable limitations |
| 4 | Good / minor problems |
| 5 | Excellent / no meaningful problems |

Dimensions:

1. **Factual consistency:** Are the summary's claims supported by the article, without contradictions or invented facts?
2. **Content coverage:** Does it preserve the article's important information?
3. **Coherence and readability:** Is it clear, grammatical, and logically connected?
4. **Conciseness:** Does it avoid unnecessary repetition or detail while remaining informative?
5. **Overall quality:** How useful is the summary as a standalone summary of the article?

Use the scale anchors consistently. A high conciseness score means appropriately concise—not merely short.

## 5. Factual-error annotation

For every summary, record whether it contains at least one factual error. If yes, mark all applicable categories:

- Entity error: wrong person, organization, or location
- Numerical error: wrong date, quantity, statistic, or count
- Relationship error: incorrect relation between entities or events
- Unsupported claim: information not supported by the article
- Contradiction: a claim conflicts with the article
- Other: another factual issue

Record severity for the most serious error:
- **Minor:** small imprecision that does not materially change the story
- **Major:** materially misleading claim
- **Critical:** substantially changes the article's meaning

If no factual error is found, mark `has_factual_error = no` and leave error categories/severity blank. Evaluators may add a brief evidence note quoting or pointing to the relevant article claim; avoid copying large passages.

## 6. Pairwise preference / ranking

After rating all four summaries for a sample, rank them from most preferred to least preferred (1 = best). Ties are allowed only if the form explicitly supports them; otherwise provide a strict ranking.

For analysis, report each model pair (E0–E1, E0–E2, E1–E2) separately. Calculate win, loss, and tie counts when available. If using a preference rate that awards half a tie, define it as:

`(wins + 0.5 * ties) / (wins + losses + ties)`

Report the reference-summary comparisons separately and descriptively; the reference is not a model.

## 7. Data recording

Store raw ratings in long format: one row per evaluator × sample × summary-label. Include:
- evaluator_id
- sample_id
- blind_label (A/B/C/D)
- factual_consistency
- content_coverage
- coherence_readability
- conciseness
- overall_quality
- has_factual_error
- error categories (separate boolean columns)
- error_severity
- preference_rank
- optional evidence/comment

Do not put the blinding key in the raw ratings file. Keep the evaluator packet and research key access-controlled and separate.

## 8. Analysis plan

For each model and rating dimension, report mean, median, standard deviation, and interquartile range. Preserve and inspect individual evaluator ratings; do not collapse disagreements into a single score without reporting variability.

Report:
- model-wise ratings by dimension
- pairwise preference rates, wins/losses/ties
- proportion of summaries with at least one factual error
- factual errors per 100 summaries
- error categories and severity by model
- inter-rater agreement, with the chosen statistic and rationale documented

Treat the 50-example study as a modest human evaluation and report its sample size and evaluator count clearly. Do not claim population-level certainty from a small evaluator pool.

## 9. Ethics and reporting

Before formal data collection or publication, check applicable consent, privacy, and institutional/ethics requirements. Participation should be voluntary, and evaluators should understand the task and how their anonymized ratings will be used.

Report deviations from this protocol, missing ratings, exclusions, and any changes made after the pilot. Human ratings should be interpreted alongside automated metrics and qualitative examples.
