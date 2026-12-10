# E0 — Teacher Baseline

## Objective
Establish the full-size pretrained BART summarization baseline against which the compressed student experiments (E1 and E2) are compared.

## Model
- Experiment: E0
- Model: `facebook/bart-large-cnn`
- Role: pretrained teacher / baseline
- Dataset: `abisee/cnn_dailymail`, version `3.0.0`
- Evaluation split: complete test split (11,490 examples)

## Evaluation configuration
All three experiments used the same deterministic decoding policy:
- 4-beam search
- Maximum 128 new tokens; minimum 0
- Length penalty 1.0
- No repeated 3-grams
- Sampling disabled
- Early stopping enabled

## Final ROUGE results
The canonical values below use the aggregate scores from the finalized paired-significance analysis:
- ROUGE-1: 0.435999
- ROUGE-2: 0.210980
- ROUGE-L: 0.309291
- ROUGE-Lsum: 0.374858

## Other observations
- Macro novelty: 1-gram 0.824%; 2-gram 9.638%; 4-gram 24.497%.
- Extractive density: 19.394; fragment count: 5.921.
- Mean compression ratio: 0.09846.
- Generation runtime: 8,171.59 seconds; throughput: 1.406 examples/second.
- Peak GPU memory: 3.535 GB.

## Statistical comparison
In paired comparisons, E0 scored significantly higher than E1 and E2 on ROUGE-1, ROUGE-2 and ROUGE-L after Holm-Bonferroni correction. E0 scored significantly lower on ROUGE-Lsum. The reported differences and confidence intervals are in `evaluation/statistical_significance.json`.

## Interpretation and limitations
E0 provides the quality/efficiency reference point. ROUGE measures reference overlap and does not independently establish factual consistency, usefulness, or human preference. The higher ROUGE-Lsum value of the students should not be interpreted in isolation as proof of better summaries. Human evaluation and factual-error analysis remain necessary.

## Reproducibility notes
ROUGE aggregates were reproduced with `evaluate.load('rouge')`, `use_stemmer=True` (Evaluate 0.4.6). The significance analysis used 20,000 paired bootstrap resamples and 20,000 paired sign-flip permutation resamples, with Holm-Bonferroni correction across 12 ROUGE hypotheses. A permutation result with zero extreme resamples is reported using the plus-one finite-resampling floor, not as an exact zero probability. Unknown metadata (including exact parameter count and postprocessing runtime) is left unspecified rather than inferred.
