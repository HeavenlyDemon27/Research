# E2 — Knowledge-Distilled Mini-BART Student

## Objective
Evaluate whether teacher-guided knowledge distillation changes the performance and generation behaviour of the compressed Mini-BART student compared with supervised-only E1.

## Model and training
- Experiment: E2
- Architecture: 6 encoder layers + 6 decoder layers
- Parameter count: 229,933,056
- Teacher: `facebook/bart-large-cnn`
- Training objective: cross-entropy plus knowledge distillation
- Dataset: `abisee/cnn_dailymail`, version `3.0.0`
- Training completed: 2 epochs, 71,750 successful optimizer updates
- Per-device batch size: 1; gradient accumulation: 8; effective batch size: 8
- Learning rate: 5e-5; weight decay: 0.01; warmup ratio: 0.06; KD lambda: 0.5
- Best checkpoint: `best_kd_checkpoint.pt`

## Evaluation
E2 was evaluated on the complete test split (11,490 examples) using the same deterministic generation settings as E0 and E1:
- 4-beam search
- Maximum 128 new tokens; minimum 0
- Length penalty 1.0
- No repeated 3-grams
- Sampling disabled
- Early stopping enabled

The evaluation includes ROUGE, source-overlap novelty/copy rates, extractive-fragment metrics, compression, prediction length, generation runtime, throughput, peak GPU memory, and separately recorded postprocessing time. See `eval_results.json` and `metrics.csv`.

## Final ROUGE results
The canonical values below use the aggregate scores from the finalized paired-significance analysis:
- ROUGE-1: 0.429651
- ROUGE-2: 0.200663
- ROUGE-L: 0.295640
- ROUGE-Lsum: 0.400079

## Other observations
- Macro novelty: 1-gram 1.026%; 2-gram 12.241%; 4-gram 31.332%.
- Extractive density: 15.108; fragment count: 8.212.
- Mean compression ratio: 0.10339; median: 0.09192.
- Mean prediction length: 57.603 tokens; median: 56 tokens.
- Generation runtime: 8,436.05 seconds; throughput: 1.362 examples/second.
- Mean latency: 0.7342 seconds/example.
- Peak GPU memory: 3.378 GB.
- Postprocessing runtime: 63.38 seconds (reported separately from generation).

## Statistical comparison
E2 was significantly below E0 on ROUGE-1, ROUGE-2 and ROUGE-L, and significantly above E0 on ROUGE-Lsum, after Holm-Bonferroni correction. E1 and E2 were not statistically distinguishable on any of the four ROUGE measures. Therefore, these results do not demonstrate a statistically significant ROUGE benefit from adding KD to E1. See `evaluation/statistical_significance.json`.

## Main observations
- E2's ROUGE scores were very close to E1's, with small differences across the four ROUGE measures.
- E2 showed higher n-gram novelty than E0, but lower novelty than E1.
- E2's extractive density and fragment count indicate a different source-copying pattern from E0.
- Generation throughput and memory use should be compared alongside quality; the runtime in this file is generation runtime, while postprocessing is reported separately.

## Interpretation and limitations
The results suggest that KD retained ROUGE performance close to the supervised student, while E2's lexical novelty was between E0 and E1. Novelty is not a direct measure of factuality or abstraction. Human ratings and factual-error analysis are needed to assess summary quality beyond reference overlap.

In other words, the results suggest that knowledge distillation preserved performance close to the supervised student while producing a somewhat less novel lexical profile than E1. The small ROUGE differences should not be interpreted as meaningful without paired confidence intervals using the exact evaluation implementation. Novelty is not a direct measure of factuality or abstraction. Human ratings and factual-error analysis are needed to assess summary quality beyond reference overlap.


## Reproducibility notes
ROUGE aggregates were reproduced with `evaluate.load('rouge')`, `use_stemmer=True` (Evaluate 0.4.6). The significance analysis used 20,000 paired bootstrap resamples and 20,000 paired sign-flip permutation resamples, with Holm-Bonferroni correction across 12 ROUGE hypotheses. The training record reports 71,750 successful optimizer updates versus 71,780 planned. Generation runtime and postprocessing runtime are kept separate.

The evaluation used the shared E0/E1/E2 generation configuration. The best model checkpoint is identified by filename and its full run path is stored in `eval_results.json`. The training record reported 71,750 successful optimizer updates; the planned count was 71,780. Keep generation runtime and postprocessing runtime separate when reporting efficiency.

