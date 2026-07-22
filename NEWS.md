# textscale (development version)

* `annotate_comparisons()` gains a `model_provider` argument, and `textscale()`
  gains `llm_provider`, allowing annotation through any of 20 providers
  supported by `ellmer` (Anthropic, Google Gemini, Groq, Ollama, OpenRouter,
  Mistral, and others) rather than only OpenAI. An unrecognised provider
  raises an error listing every valid option.
* `model` and `llm_model` now default to `NULL`, resolving to a provider-specific
  default. Behaviour is unchanged for OpenAI users, who still get `"gpt-5.4-mini"`.
* Providers without Batch API support automatically use
  `ellmer::parallel_chat_text()`, with a message explaining the switch.
* Cost estimates are printed only for OpenAI, whose published prices the estimate
  is based on.

* `textscale()`, `get_embeddings()`, and `annotate_comparisons()` gain a
  `document_type` argument (`"text"` or `"image"`) for scaling image
  documents. When `document_type = "image"`, `documents` are local image
  file paths: `get_embeddings()` retrieves multimodal embeddings from
  OpenRouter's `google/gemini-embedding-2` (requires an
  `OPENROUTER_API_KEY` environment variable), and `annotate_comparisons()`
  attaches the two images directly to the LLM judge's turn via
  `ellmer::content_image_file()` instead of interpolating text.
  `generate_comparisons()`, `fit_model()`, `score_documents()`, and
  `validate_model()` are unchanged, since they already operate purely on
  the embedding matrix and document indices.

* Calibration plot now pools observations using P(A wins) = 1 − P(B wins),
  folding all pairs into the [50%, 100%] range. This doubles the effective
  sample size per bin and restricts the plot to predicted probabilities ≥ 50%.

* `validate_model()` now handles small test sets. The metrics tibble
  includes an Agresti-Coull CI on accuracy, and a new `min_test_pairs`
  argument (default `50`) skips the ICI step when the test set is too
  small to fit the calibration smooth reliably.

* Default annotator model changed from `gpt-4.1-mini` to `gpt-5.4-mini` in
  `textscale()` and `annotate_comparisons()`.

* Added `gpt-5.4-mini` and `gpt-5.4-nano` to the built-in cost-estimate
  pricing table.

* Softened the default system prompt for tie-allowed annotations. The previous
  wording ("genuinely indistinguishable") discouraged ties too aggressively;
  the prompt now presents "tie" as a neutral option alongside "A" and "B".

* Fixed `print.textscale_validation()` to handle validation objects created
  before the `n_ties_dropped` field was added.

* `annotate_comparisons()` now reports a summary after annotation completes,
  including the total number of annotations and the number/percentage of ties
  (when any are present). Tie-dropping messages have been removed from
  `fit_model()` and `validate_model()`; tie counts are instead surfaced in
  `print.textscale_validation()` and the calibration plot caption.

* Fixed a test that incorrectly assumed `doc_id_a < doc_id_b`, which has not
  held since the A/B randomization fix in the previous version.

* `annotate_comparisons()` gains an `allow_ties` argument (default `TRUE`). When enabled, the LLM may respond with `"tie"` for pairs that are indistinguishable on the dimension of interest. Ties are recorded in the `winner` column and automatically dropped by `fit_model()`, `validate_model()`, and the bootstrap path in `score_documents()`. Set `allow_ties = FALSE` to restore the previous forced-choice behaviour. `textscale()` passes this argument through via its own new `allow_ties` parameter.

* `annotate_comparisons()` gains an `instructions` argument for describing the
  comparison task in plain language (e.g., `"Which text is more conservative?"`).
  Instructions are prepended to the system prompt automatically, and `prompt`
  now defaults to `"A: {{text_a}}\nB: {{text_b}}"`, so users no longer need to
  embed the document template themselves. `textscale()` now passes its `prompt`
  argument through as `instructions`.

* `generate_comparisons()`: fixed bias in rejection sampling that always placed
  earlier document IDs in the `doc_id_a` column. Pair assignment is now random,
  preventing spurious correlation when documents are ordered by the measure of
  interest.

* `textscale()` gains a `ci_method` argument (`"laplace"` or `"bootstrap"`) passed to `score_documents()`. `comparisons` is now forwarded automatically so `ci_method = "bootstrap"` works without extra steps.

* `textscale()` now defaults to `ci = TRUE` (scores are returned as a tibble with `score`, `lower`, and `upper` columns). The `embeddings_cache` and `annotations_cache` arguments now default to `"textscale_embeddings.rds"` and `"textscale_annotations.rds"` in the working directory, enabling caching without any configuration.

* New `textscale()` function runs the full pipeline in a single call:
  generates comparisons, retrieves embeddings, annotates with an LLM,
  validates on a train/test split, refits on all comparisons, and returns
  document scores. The `prompt` argument accepts plain instruction text —
  the `A: {{text_a}} / B: {{text_b}}` formatting is handled automatically.
  Returns a `textscale_result` object with scores, both fitted models,
  validation metrics, comparisons, and the embedding matrix.

* `fit_model()` gains a `refit` argument. When `refit = TRUE`, the `split`
  column is ignored and all comparisons are used for fitting. The recommended
  workflow is to call `fit_model()` (training split only) and
  `validate_model()` to evaluate performance, then call
  `fit_model(refit = TRUE)` on all comparisons before scoring documents.

* `fit_model()` gains a `method` argument (`"ridge"`, `"lasso"`, `"enet"`, `"svm"`) to select the fitting method used to identify the latent dimension. The default remains `"ridge"` (L2-regularized logistic regression). The new `"svm"` option fits a linear support vector machine via `e1071::svm()` and an `alpha` argument controls the elastic net mixing parameter for `method = "enet"`. For glmnet methods, the fitted model now includes a `sigma_post` component (the Laplace posterior covariance of `beta`) used by `score_documents()` to compute confidence intervals.

* `score_documents()` gains `ci`, `level`, `ci_method`, `n_boot`, and `comparisons` arguments for computing per-document 95% confidence intervals. The default `ci_method = "laplace"` derives intervals analytically from the Laplace posterior covariance stored in the model (fast; treats `lambda` as fixed). Setting `ci_method = "bootstrap"` resamples training pairs and refits the model `n_boot` times, returning empirical quantile intervals (slower but works for all model types). When `ci = FALSE` (the default), a plain numeric vector is returned as before.

# textscale 0.0.0.9000

* Initial package scaffold. Added `annotate_comparisons()`,
  `fit_model()`, `generate_comparisons()`, `score_documents()`, and
  `validate_model()` as stubs defining the core five-step pipeline API.
