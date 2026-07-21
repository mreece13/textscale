# Multi-provider LLM support for `annotate_comparisons()`

**Date:** 2026-07-21
**Status:** Approved, not yet implemented

## Problem

`annotate_comparisons()` is hardwired to OpenAI. `R/annotate_comparisons.R:252` calls
`.chat_openai()`, and there is no way for a user to route annotations through Anthropic,
a local Ollama model, or any of the other twenty-odd providers `ellmer` supports.

## Goal

Add a `model_provider` argument to `annotate_comparisons()` (and a matching `llm_provider`
to `textscale()`) that selects an `ellmer` chat backend, with `model` selecting a model
within that provider. Current OpenAI users must see no behavior change.

## Non-goals

- **Embeddings.** `get_embeddings()` routes through `fuzzylink` (text) and OpenRouter
  (image), neither of which is `ellmer`. It stays as it is.
- **Model-name validation.** Only the provider name is validated. `model` passes through
  and the provider's API rejects bad names.
- **Multi-provider cost estimation.** The `.model_prices` table stays OpenAI-only.

## Design

### 1. Provider registry — new `R/providers.R`

A single internal table is the source of truth. `ellmer::chat("provider/model")` already
dispatches by name, but we keep our own registry because we need two pieces of metadata
`ellmer` does not expose: Batch API support, and a default model.

```r
.providers <- list(
  openai            = list(fn = "chat_openai",            batch = TRUE,  default = "gpt-5.4-mini"),
  anthropic         = list(fn = "chat_anthropic",         batch = TRUE,  default = "claude-haiku-4-5"),
  google_gemini     = list(fn = "chat_google_gemini",     batch = TRUE,  default = NULL),
  groq              = list(fn = "chat_groq",              batch = TRUE,  default = NULL),
  aws_bedrock       = list(fn = "chat_aws_bedrock",       batch = FALSE, default = NULL),
  azure_openai      = list(fn = "chat_azure_openai",      batch = FALSE, default = NULL),
  cloudflare        = list(fn = "chat_cloudflare",        batch = FALSE, default = NULL),
  databricks        = list(fn = "chat_databricks",        batch = FALSE, default = NULL),
  deepseek          = list(fn = "chat_deepseek",          batch = FALSE, default = NULL),
  github            = list(fn = "chat_github",            batch = FALSE, default = NULL),
  google_vertex     = list(fn = "chat_google_vertex",     batch = FALSE, default = NULL),
  huggingface       = list(fn = "chat_huggingface",       batch = FALSE, default = NULL),
  lmstudio          = list(fn = "chat_lmstudio",          batch = FALSE, default = NULL),
  mistral           = list(fn = "chat_mistral",           batch = FALSE, default = NULL),
  ollama            = list(fn = "chat_ollama",            batch = FALSE, default = NULL),
  openai_compatible = list(fn = "chat_openai_compatible", batch = FALSE, default = NULL),
  openrouter        = list(fn = "chat_openrouter",        batch = FALSE, default = NULL),
  perplexity        = list(fn = "chat_perplexity",        batch = FALSE, default = NULL),
  portkey           = list(fn = "chat_portkey",           batch = FALSE, default = NULL),
  posit             = list(fn = "chat_posit",             batch = FALSE, default = NULL),
  snowflake         = list(fn = "chat_snowflake",         batch = FALSE, default = NULL),
  vllm              = list(fn = "chat_vllm",              batch = FALSE, default = NULL)
)
```

`batch = TRUE` for exactly the four providers `ellmer` documents as supporting
`batch_chat()`: "batch_chat() and batch_chat_structured() currently only work with
chat_openai(), chat_anthropic(), chat_google_gemini(), and chat_groq()."

`default = NULL` means "pass no `model` argument; let `ellmer` use its own default."

Curated defaults ship for exactly two providers — the ones where `ellmer`'s own default is
materially more expensive than the cheap tier. Verified against `ellmer` 0.4.2:

| Provider | `ellmer` default | Our default | Why |
| --- | --- | --- | --- |
| `openai` | `gpt-5.4` | `gpt-5.4-mini` | Pin for backwards compatibility; ~3x cheaper |
| `anthropic` | `claude-sonnet-4-6` | `claude-haiku-4-5` | Sonnet is mid-tier, not a cheap default |
| `google_gemini` | `gemini-3.5-flash` | `NULL` | `ellmer`'s default is already the cheap tier |
| `groq` | `openai/gpt-oss-20b` | `NULL` | `ellmer`'s default is already a small model |

Every hardcoded model name goes stale, so two to maintain beats twenty-two.

### 2. Validation — `.resolve_provider()`

```r
.resolve_provider <- function(provider) {
  if (!provider %in% names(.providers)) {
    stop("Unknown `model_provider`: \"", provider, "\".\n",
         "Valid options are:\n  ",
         paste(strwrap(paste(sort(names(.providers)), collapse = ", "),
                       width = 70), collapse = "\n  "),
         call. = FALSE)
  }
  .providers[[provider]]
}
```

Not `match.arg()`: with twenty-two options its error message is unreadable, and we want
the list wrapped across lines.

### 3. Chat construction — `.chat_provider()`

Replaces the `.chat_openai()` shim at `R/annotate_comparisons.R:1-3`.

```r
#' @keywords internal
#' @export
.chat_provider <- function(provider, system_prompt, model) {
  fn   <- getExportedValue("ellmer", .resolve_provider(provider)$fn)
  args <- list(system_prompt = system_prompt)
  if (!is.null(model)) args$model <- model
  do.call(fn, args)
}
```

Arguments are passed **by name**. Verified against `ellmer` 0.4.2: `model` is the 5th
formal of `chat_openai()` but the 3rd of `chat_ollama()`, so the existing positional call
at `R/annotate_comparisons.R:252` would silently bind the wrong argument for other
providers.

**Model resolution happens in `annotate_comparisons()`, not here.** `.chat_provider()`
receives an already-resolved `model`. This is required because
`.cost_estimate_message()` needs the concrete model name to look up `.model_prices`; if
`NULL` were resolved inside `.chat_provider()`, the cost estimate would always miss the
price table when `model = NULL`. The caller does:

```r
spec <- .resolve_provider(model_provider)
if (is.null(model)) model <- spec$default
```

### 4. Batch fallback

Placed in `annotate_comparisons()` after `document_type` is resolved and **before** the
cost estimate is built, so the `batch = !parallel` flag passed to
`.cost_estimate_message()` stays accurate.

```r
spec <- .resolve_provider(model_provider)
if (!parallel && !spec$batch) {
  message("The Batch API is not available for provider \"", model_provider,
          "\"; using parallel_chat_text() instead. Results are immediate ",
          "but priced at standard rates.")
  parallel <- TRUE
}
```

Flipping the local `parallel` also makes the existing teardown at
`R/annotate_comparisons.R:322-324` a no-op, which is correct: no checkpoint file is
written in the parallel branch, so there is nothing to unlink.

### 5. Cost estimation

`.cost_estimate_message()` and `.cost_estimate_message_image()` each gain a `provider`
argument and an early return:

```r
if (provider != "openai") return(NULL)
```

This matches the functions' existing contract — they already return `NULL` silently for
unrecognized models — so local providers such as Ollama correctly print nothing rather
than a misleading dollar figure. The `.model_prices` table itself is unchanged.

### 6. Public API changes

| Function | Change |
| --- | --- |
| `annotate_comparisons()` | new `model_provider = "openai"`; `model` default `"gpt-5.4-mini"` → `NULL` |
| `textscale()` | new `llm_provider = "openai"`, forwarded to `annotate_comparisons()`; `llm_model` default `"gpt-5.4-mini"` → `NULL` |

Because `model = NULL` resolves to `"gpt-5.4-mini"` under the default provider, existing
OpenAI code paths behave identically. This is a backwards-compatible change.

`model_provider` is placed immediately before `model` in the signature. Both functions are
called with named arguments throughout the package, vignettes, and tests, so inserting a
parameter is safe.

### 7. Cache hash

`.prompt_hash()` (`R/annotate_comparisons.R:209-213`) covers `prompt` and `system_prompt`
but not `model`. **Provider is deliberately not added to the hash.** Adding it would
silently invalidate every existing user cache on upgrade, and the current design already
lets users swap `model` without invalidation — excluding provider is consistent with that.

The consequence is real and must be documented: switching `model_provider` against an
existing cache reuses the old provider's annotations. The `cache` parameter documentation
gains a sentence saying so, directing users to delete the cache file or point `cache` at a
new path when changing provider or model.

## Testing

The eight existing tests in `tests/testthat/test-annotate_comparisons.R` mock
`.chat_openai`; each becomes `.chat_provider`. The mock bodies are all
`function(...) NULL` and work unchanged.

New tests:

1. An unknown `model_provider` errors, and the message names at least one valid provider.
2. A non-batch provider with `parallel = FALSE` emits the fallback message and reaches
   `.parallel_chat_text()` rather than `.batch_chat_text()`.
3. A batch-capable provider with `parallel = FALSE` does not fall back and reaches
   `.batch_chat_text()`.
4. `model = NULL` with `model_provider = "openai"` resolves to `"gpt-5.4-mini"`.
5. `model = NULL` with a provider whose registry `default` is `NULL` passes no `model`
   argument through to the chat constructor.
6. The cost-estimate message is absent for a non-OpenAI provider and present for OpenAI.
7. Every `fn` in `.providers` is an exported `ellmer` function. This is the drift guard —
   it catches both typos in the registry and upstream renames.

Tests 2–5 assert against arguments captured by a mocked `.chat_provider` /
`.parallel_chat_text`, so none of them touch the network.

## Documentation

- Roxygen for `annotate_comparisons()`: document `model_provider`; revise the `model`
  entry, which currently reads "naming the OpenAI model to use"; revise the description
  paragraph at lines 96-108 that asserts batch submission and OpenAI pricing
  unconditionally, noting both are provider-dependent.
- Roxygen for `textscale()`: document `llm_provider`, revise `llm_model`.
- `NEWS.md`: a bullet under a new development heading.
- `README.md` lines 30-35 currently show only OpenAI key setup; add a sentence that other
  providers are available via `model_provider` and use their own credentials.
- Run `devtools::document()` to regenerate `man/`.

`DESCRIPTION` needs no change — `ellmer` is already in `Imports`, and every provider ships
in the same package.

## Risks

| Risk | Mitigation |
| --- | --- |
| Curated default models go stale | Only two are hardcoded; the rest defer to `ellmer` |
| `ellmer` renames or drops a `chat_*` function | A unit test asserts every registry `fn` is an `ellmer` export, so drift fails CI rather than user code |
| `batch = TRUE` set list drifts from `ellmer`'s support | Documented in a comment on the registry citing the `ellmer` docs |
| Stale cache silently reused across providers | Documented in the `cache` roxygen entry |
