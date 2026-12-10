# E1 — Supervised Mini-BART Student

## Objective
Measure the effect of compressing BART into a smaller student architecture and training it with supervised cross-entropy, without teacher-guided knowledge distillation.

## Model and training
- Experiment: E1
- Model: Mini-BART 6 encoder / 6 decoder layers
- Training objective: supervised cross-entropy
- Dataset: `abisee/cnn_dailymail`, version `3.0.0`
- Evaluation split: complete test split (11,490 examples)
- Parameter count recorded in the consolidated results: 229,933,056
- Best checkpoint filename recorded for evaluation: `best_checkpoint.pt`

## Evaluation configuration
E1 used the same deterministic generation settings as E0 and E2:
- 4-beam search
- Maximum 128 new tokens; minimum 0
- Length penalty 1.0
- No repeated 3-grams
- Sampling disabled
- Early stopping enabled

The evaluation reports ROUGE, source-overlap novelty/copy rates, extractive-fragment metrics, compression, generation runtime, throughput, and peak GPU memory. See `eval_results.json` for the full record and `metrics.csv` for the compact metric row.

## Final ROUGE results
The canonical values below use the aggregate scores from the finalized paired-significance analysis:
- ROUGE-1: 0.429845
- ROUGE-2: 0.200771
- ROUGE-L: 0.296265
- ROUGE-Lsum: 0.400708

## Other observations
- Macro novelty: 1-gram 1.204%; 2-gram 13.350%; 4-gram 33.477%.
- Extractive density: 14.337; fragment count: 8.641.
- Mean compression ratio: 0.10270.
- Generation runtime: 4,643.61 seconds; throughput: 2.474 examples/second.
- Peak GPU memory: 1.941 GB.

## Statistical comparison
E1 was significantly below E0 on ROUGE-1, ROUGE-2 and ROUGE-L, and significantly above E0 on ROUGE-Lsum, after Holm-Bonferroni correction. E1 and E2 were not statistically distinguishable on any of the four ROUGE measures in the paired analysis. See `evaluation/statistical_significance.json`.

## Main observations
- E1  ROUGE performance compared with the full-size E0 teacher: ROUGE-1, ROUGE-2, and ROUGE-L were lower; ROUGE-Lsum was higher.
- E1 showed higher source n-gram novelty than E0, particularly for 2-grams and 4-grams.
- Extractive density was lower and fragment count higher than E0, consistent with less continuous copying from the source.
- E1 used less peak GPU memory and generated faster than E0 in this evaluation

## Interpretation and limitations
E1 shows a more novel lexical profile and lower extractive density than E0, while using less GPU memory and achieving higher throughput in the recorded runs. These observations describe copying behaviour and measured efficiency; they do not prove improved factuality or overall summary quality. The ROUGE-Lsum increase must be interpreted alongside the declines in ROUGE-1/2/L and future human evaluation.

These results indicate a quality–efficiency and copying-behaviour trade-off under model compression. Higher lexical novelty is not by itself evidence of better abstraction or factual correctness. ROUGE and source-overlap metrics do not establish factual consistency; human evaluation and paired statistical analysis are needed for stronger conclusions

## Reproducibility notes
ROUGE aggregates were reproduced with `evaluate.load('rouge')`, `use_stemmer=True` (Evaluate 0.4.6). The significance analysis used 20,000 paired bootstrap resamples and 20,000 paired sign-flip permutation resamples, with Holm-Bonferroni correction across 12 ROUGE hypotheses. Missing training-run metadata and timing details are intentionally left unspecified where not verified in the current source artifacts.

The evaluation used the shared E0/E1/E2 generation configuration. The full checkpoint path is recorded in `eval_results.json`; the portable checkpoint filename is recorded here and in `config.json`. Any missing training hyperparameters should be added only from the original training log/config, not inferred.
