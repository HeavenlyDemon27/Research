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
- Maximum 128 new tokens
- No sampling
- Length penalty 1.0
- No repeated 3-grams

The evaluation includes ROUGE, source-overlap novelty/copy rates, extractive-fragment metrics, compression, prediction length, generation runtime, throughput, peak GPU memory, and separately recorded postprocessing time. See `eval_results.json` and `metrics.csv`.

## Main observations
- E2's ROUGE scores were very close to E1's, with small differences across the four ROUGE measures.
- E2 showed higher n-gram novelty than E0, but lower novelty than E1.
- E2's extractive density and fragment count indicate a different source-copying pattern from E0.
- Generation throughput and memory use should be compared alongside quality; the runtime in this file is generation runtime, while postprocessing is reported separately.

## Interpretation and limitations
The results suggest that knowledge distillation preserved performance close to the supervised student while producing a somewhat less novel lexical profile than E1. The small ROUGE differences should not be interpreted as meaningful without paired confidence intervals using the exact evaluation implementation. Novelty is not a direct measure of factuality or abstraction. Human ratings and factual-error analysis are needed to assess summary quality beyond reference overlap.

## Reproducibility notes
The evaluation used the shared E0/E1/E2 generation configuration. The best model checkpoint is identified by filename and its full run path is stored in `eval_results.json`. The training record reported 71,750 successful optimizer updates; the planned count was 71,780. Keep generation runtime and postprocessing runtime separate when reporting efficiency.
