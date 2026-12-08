# E1 — Supervised Mini-BART Student

## Objective
Evaluate a compressed BART student trained with supervised summarization learning, using the CNN/DailyMail reference summaries and cross-entropy loss.

## Model
- Experiment: E1
- Architecture: 6 encoder layers + 6 decoder layers
- Training objective: supervised cross-entropy
- Dataset: `abisee/cnn_dailymail`, version `3.0.0`
- Evaluation split: complete test split (11,490 examples)
- Checkpoint: `best_checkpoint.pt`

## Evaluation
E1 was evaluated using the same deterministic generation settings as E0 and E2:
- 4-beam search
- Maximum 128 new tokens
- No sampling
- Length penalty 1.0
- No repeated 3-grams

The evaluation reports ROUGE, source-overlap novelty/copy rates, extractive-fragment metrics, compression, generation runtime, throughput, and peak GPU memory. See `eval_results.json` for the full record and `metrics.csv` for the compact metric row.

## Main observations
- E1 retained relatively close ROUGE performance compared with the full-size E0 teacher, although ROUGE-1, ROUGE-2, and ROUGE-L were lower; ROUGE-Lsum was higher.
- E1 showed higher source n-gram novelty than E0, particularly for 2-grams and 4-grams.
- Extractive density was lower and fragment count higher than E0, consistent with less continuous copying from the source.
- E1 used less peak GPU memory and generated faster than E0 in this evaluation.

## Interpretation and limitations
These results indicate a quality–efficiency and copying-behaviour trade-off under model compression. Higher lexical novelty is not by itself evidence of better abstraction or factual correctness. ROUGE and source-overlap metrics do not establish factual consistency; human evaluation and paired statistical analysis are needed for stronger conclusions.

## Reproducibility notes
The evaluation used the shared E0/E1/E2 generation configuration. The full checkpoint path is recorded in `eval_results.json`; the portable checkpoint filename is recorded here and in `config.json`. Any missing training hyperparameters should be added only from the original training log/config, not inferred.
