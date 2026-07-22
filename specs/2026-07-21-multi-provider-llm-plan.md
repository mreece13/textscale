# Multi-provider LLM Support Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let `annotate_comparisons()` route LLM annotations through any `ellmer` chat provider, selected by a new `model_provider` argument, instead of only OpenAI.

**Architecture:** A single internal registry (`R/providers.R`) maps a provider name to its `ellmer` constructor, whether it supports the Batch API, and a default model. `annotate_comparisons()` validates the provider name against that registry, resolves `model = NULL` to the registry default, falls back from batch to parallel when the provider lacks Batch API support, and dispatches through a mockable `.chat_provider()` shim.

**Tech Stack:** R package. `ellmer` 0.4.2 for LLM calls, `testthat` 3e for tests, `devtools` for load/test/document, `roxygen2` 7.3.3 for docs.

**Spec:** `specs/2026-07-21-multi-provider-llm-design.md`

## Global Constraints

- **Backwards compatibility is mandatory.** Existing OpenAI code must behave identically. `model = NULL` under the default provider `"openai"` must resolve to `"gpt-5.4-mini"`, the current hardcoded default.
- **All `ellmer` chat constructors are called with named arguments.** Verified against `ellmer` 0.4.2: `model` is the 5th formal of `chat_openai()` but the 3rd of `chat_ollama()`. Positional calls bind the wrong argument.
- **No new package dependencies.** `ellmer` is already in `Imports`; every provider ships inside it. `DESCRIPTION` is not modified.
- **No network calls in tests.** Every test mocks `.chat_provider`, `.batch_chat_text`, or `.parallel_chat_text`.
- **Internal shims carry `#' @keywords internal` + `#' @export`.** This is the existing package pattern that makes them reachable by `testthat::local_mocked_bindings()`.
- **Test baseline is 126 passing, 0 failures.** Established 2026-07-21 on commit `f22f295`. No task may reduce the pass count.
- **Providers supporting the Batch API are exactly:** `openai`, `anthropic`, `google_gemini`, `groq`. Source: `ellmer` docs — "batch_chat() and batch_chat_structured() currently only work with chat_openai(), chat_anthropic(), chat_google_gemini(), and chat_groq()."

## Prerequisite: development environment

`ellmer` and `fuzzylink` are `Imports` but were **not installed** on this machine as of 2026-07-21; `devtools::load_all()` fails without them. They were installed from CRAN during planning:

```r
install.packages(c("ellmer", "fuzzylink"), repos = "https://cloud.r-project.org")
```

Confirm before starting Task 1:

```bash
Rscript -e 'cat(requireNamespace("ellmer", quietly=TRUE), requireNamespace("fuzzylink", quietly=TRUE))'
```

Expected: `TRUE TRUE`

## File Structure

| File | Status | Responsibility |
| --- | --- | --- |
| `R/providers.R` | Create | `.providers` registry, `.resolve_provider()`, `.chat_provider()`. All provider knowledge lives here and nowhere else. |
| `tests/testthat/test-providers.R` | Create | Registry validation, error message, `ellmer` drift guard. |
| `R/annotate_comparisons.R` | Modify | Drop `.chat_openai()`; add `model_provider` arg, model resolution, batch fallback; gate cost estimation on provider. |
| `tests/testthat/test-annotate_comparisons.R` | Modify | Migrate 8 `.chat_openai` mocks to `.chat_provider`; add fallback/resolution/cost tests. |
| `R/textscale.R` | Modify | Add `llm_provider`, forward it; change `llm_model` default to `NULL`. |
| `NEWS.md`, `README.md`, `man/` | Modify | Documentation. |

---

### Task 1: Provider registry and validation

Creates all provider knowledge as a standalone unit with no dependencies on the rest of the package. Nothing else changes yet, so the existing suite must stay green.

**Files:**
- Create: `R/providers.R`
- Create: `tests/testthat/test-providers.R`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `.providers` — named list. Each element is `list(fn = <chr>, batch = <lgl>, default = <chr or NULL>)`.
  - `.resolve_provider(provider)` — takes a length-1 character; returns the matching `.providers` element; `stop()`s on anything else.
  - `.chat_provider(provider, system_prompt, model)` — returns an `ellmer` Chat object. `model` must already be resolved; `NULL` means "pass no `model` argument".

- [ ] **Step 1: Write the failing tests**

Create `tests/testthat/test-providers.R`:

```r
test_that("known providers resolve to their registry entry", {
  spec <- .resolve_provider("openai")
  expect_equal(spec$fn, "chat_openai")
  expect_true(spec$batch)
  expect_equal(spec$default, "gpt-5.4-mini")
})

test_that("unknown provider errors and lists valid options", {
  expect_error(.resolve_provider("gpt4"), "Unknown `model_provider`")
  expect_error(.resolve_provider("gpt4"), "anthropic")
  expect_error(.resolve_provider("gpt4"), "ollama")
})

test_that("non-string providers are rejected", {
  expect_error(.resolve_provider(1), "single character string")
  expect_error(.resolve_provider(c("openai", "anthropic")), "single character string")
  expect_error(.resolve_provider(NA_character_), "single character string")
})

test_that("exactly the four batch-capable providers are flagged", {
  batch_ok <- names(.providers)[vapply(.providers, `[[`, logical(1), "batch")]
  expect_setequal(batch_ok, c("openai", "anthropic", "google_gemini", "groq"))
})

# Drift guard: fails when ellmer renames or drops a constructor, so upstream
# changes break CI here rather than in user code.
test_that("every registered provider maps to a real ellmer export", {
  exports <- getNamespaceExports("ellmer")
  for (p in names(.providers)) {
    expect_true(
      .providers[[p]]$fn %in% exports,
      info = paste0("provider '", p, "' -> ellmer::", .providers[[p]]$fn)
    )
  }
})

# ellmer's chat_openai() and chat_anthropic() constructors perform no network
# I/O -- they only require a non-empty API key env var -- so these exercise the
# real dispatch path offline. Do not extend this pattern to chat_ollama(),
# which pings a local server at construction time and errors with "Can't find
# locally running ollama".
test_that(".chat_provider passes the model through", {
  withr::local_envvar(OPENAI_API_KEY = "sk-fake-not-used")
  chat <- .chat_provider("openai", system_prompt = "sys", model = "gpt-4o-mini")
  expect_equal(chat$get_model(), "gpt-4o-mini")
})

test_that(".chat_provider omits model when NULL, deferring to ellmer", {
  withr::local_envvar(OPENAI_API_KEY = "sk-fake-not-used")
  chat <- .chat_provider("openai", system_prompt = "sys", model = NULL)
  # Deliberately not asserting ellmer's default by name: that value is
  # upstream's to change, and pinning it here would fail on ellmer upgrades
  # for reasons unrelated to this package. Asserting it is *not* our registry
  # default is enough to prove we passed no model argument.
  expect_type(chat$get_model(), "character")
  expect_false(identical(chat$get_model(), .providers$openai$default))
})

test_that(".chat_provider dispatches to the requested provider", {
  withr::local_envvar(
    OPENAI_API_KEY    = "sk-fake-not-used",
    ANTHROPIC_API_KEY = "sk-ant-fake-not-used"
  )
  openai_chat <- .chat_provider("openai", system_prompt = "sys", model = NULL)
  claude_chat <- .chat_provider("anthropic", system_prompt = "sys", model = NULL)
  # Different ellmer defaults confirm two different constructors were called.
  expect_false(identical(openai_chat$get_model(), claude_chat$get_model()))
})
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `Rscript -e 'devtools::test(filter = "providers")'`

Expected: FAIL — `could not find function ".resolve_provider"` and `object '.providers' not found`.

- [ ] **Step 3: Write the implementation**

Create `R/providers.R`:

```r
# Registry of LLM providers usable by annotate_comparisons().
#
#   fn      Name of the ellmer chat constructor, resolved with
#           getExportedValue("ellmer", fn).
#   batch   Whether the provider supports ellmer::batch_chat_text(). The ellmer
#           docs state batch_chat() "currently only work[s] with chat_openai(),
#           chat_anthropic(), chat_google_gemini(), and chat_groq()". Re-check
#           https://ellmer.tidyverse.org/reference/batch_chat.html when
#           upgrading ellmer.
#   default Model used when the caller passes model = NULL. NULL means "pass no
#           model argument and let ellmer pick". Curated only where ellmer's own
#           default is materially pricier than the provider's cheap tier
#           (ellmer 0.4.2 defaults: openai gpt-5.4, anthropic claude-sonnet-4-6,
#           google_gemini gemini-3.5-flash, groq openai/gpt-oss-20b).
#
# chat_claude() and chat_google_vertex() aliases are intentionally omitted;
# chat_claude() is an alias for chat_anthropic().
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

# Look up a provider, erroring with the full list of valid names. Deliberately
# not match.arg(): with 22 options its error message is unreadable, and we want
# the list wrapped across lines.
#' @keywords internal
#' @export
.resolve_provider <- function(provider) {
  if (!is.character(provider) || length(provider) != 1L || is.na(provider)) {
    stop("`model_provider` must be a single character string.", call. = FALSE)
  }
  if (!provider %in% names(.providers)) {
    stop(
      "Unknown `model_provider`: \"", provider, "\".\n",
      "Valid options are:\n  ",
      paste(
        strwrap(paste(sort(names(.providers)), collapse = ", "), width = 70),
        collapse = "\n  "
      ),
      call. = FALSE
    )
  }
  .providers[[provider]]
}

# Construct an ellmer Chat for `provider`. `model` must already be resolved
# (see annotate_comparisons()); NULL means "let ellmer use its own default".
# Arguments are passed by name because formal order differs across providers.
#' @keywords internal
#' @export
.chat_provider <- function(provider, system_prompt, model) {
  fn   <- getExportedValue("ellmer", .resolve_provider(provider)$fn)
  args <- list(system_prompt = system_prompt)
  if (!is.null(model)) args$model <- model
  do.call(fn, args)
}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `Rscript -e 'devtools::test(filter = "providers")'`

Expected: PASS, 0 failures.

- [ ] **Step 5: Verify the full suite is still green**

Run: `Rscript -e 'devtools::test()'`

Expected: `[ FAIL 0 | WARN 0 | SKIP 0 | PASS 126+ ]` — the 126 baseline plus the new provider tests.

- [ ] **Step 6: Commit**

```bash
git add R/providers.R tests/testthat/test-providers.R
git commit -m "Add ellmer provider registry and validation"
```

---

### Task 2: Route annotation through the registry

Replaces the `.chat_openai()` shim with `.chat_provider()`, adds the `model_provider` argument, and resolves `model = NULL`. The batch fallback is deliberately deferred to Task 3 so this task's diff stays reviewable.

**Files:**
- Modify: `R/annotate_comparisons.R:1-3` (remove `.chat_openai`), `:175-190` (signature), `:252` (call site)
- Modify: `tests/testthat/test-annotate_comparisons.R` — 8 mock sites at lines 21, 34, 45, 58, 71, 84, 107, 133

**Interfaces:**
- Consumes: `.resolve_provider(provider)`, `.chat_provider(provider, system_prompt, model)` from Task 1.
- Produces: `annotate_comparisons(comparisons, instructions, prompt, model_provider = "openai", model = NULL, document_type, ...)`.

- [ ] **Step 1: Migrate the existing mocks**

In `tests/testthat/test-annotate_comparisons.R`, replace every occurrence of

```r
    .chat_openai = function(...) NULL,
```

with

```r
    .chat_provider = function(...) NULL,
```

There are 8, at lines 21, 34, 45, 58, 71, 84, 107, and 133. The bodies are unchanged — `function(...) NULL` absorbs the new signature.

- [ ] **Step 2: Add the new tests**

Append to `tests/testthat/test-annotate_comparisons.R`:

```r
# --- model_provider -------------------------------------------------------

test_that("unknown model_provider errors before any API call", {
  expect_error(
    annotate_comparisons(comparisons, instructions = "?",
                         model_provider = "gpt4", parallel = TRUE),
    "Unknown `model_provider`"
  )
})

test_that("model = NULL resolves to the openai registry default", {
  captured <- NULL
  local_mocked_bindings(
    .chat_provider = function(provider, system_prompt, model) {
      captured <<- list(provider = provider, model = model)
      NULL
    },
    .parallel_chat_text = function(chat, prompts, ...) rep("A", length(prompts))
  )

  annotate_comparisons(comparisons, instructions = "?", parallel = TRUE)
  expect_equal(captured$provider, "openai")
  expect_equal(captured$model, "gpt-5.4-mini")
})

test_that("model = NULL stays NULL when the registry default is NULL", {
  captured <- NULL
  local_mocked_bindings(
    .chat_provider = function(provider, system_prompt, model) {
      captured <<- list(provider = provider, model = model)
      NULL
    },
    .parallel_chat_text = function(chat, prompts, ...) rep("A", length(prompts))
  )

  annotate_comparisons(comparisons, instructions = "?",
                       model_provider = "google_gemini", parallel = TRUE)
  expect_equal(captured$provider, "google_gemini")
  expect_null(captured$model)
})

test_that("an explicit model overrides the registry default", {
  captured <- NULL
  local_mocked_bindings(
    .chat_provider = function(provider, system_prompt, model) {
      captured <<- model
      NULL
    },
    .parallel_chat_text = function(chat, prompts, ...) rep("A", length(prompts))
  )

  annotate_comparisons(comparisons, instructions = "?",
                       model_provider = "anthropic", model = "claude-opus-4-5",
                       parallel = TRUE)
  expect_equal(captured, "claude-opus-4-5")
})
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `Rscript -e 'devtools::test(filter = "annotate_comparisons")'`

Expected: FAIL — `unused argument (model_provider = ...)`, and the mock-migration tests fail because `annotate_comparisons()` still calls `.chat_openai()`, which is no longer mocked and would attempt a real API call.

- [ ] **Step 4: Remove the `.chat_openai` shim**

Delete lines 1-3 of `R/annotate_comparisons.R`:

```r
#' @keywords internal
#' @export
.chat_openai <- function(...) ellmer::chat_openai(...)
```

Leave `.batch_chat_text`, `.parallel_chat_text`, and `.content_image_file` untouched.

- [ ] **Step 5: Update the signature**

In `R/annotate_comparisons.R`, change the signature to insert `model_provider` before `model` and default `model` to `NULL`:

```r
annotate_comparisons <- function(
    comparisons,
    instructions = NULL,
    prompt = "A: {{text_a}}\nB: {{text_b}}",
    model_provider = "openai",
    model = NULL,
    document_type = c("text", "image"),
    resize = "high",
    system_prompt = NULL,
    allow_ties = TRUE,
    path = "textscale_annotations.json",
    parallel = FALSE,
    cache = NULL,
    ...) {
```

Inserting a parameter is safe: every call site in `R/`, `tests/`, `vignettes/`, and `README.md` passes arguments by name after the leading `comparisons`.

- [ ] **Step 6: Resolve provider and model at the top of the body**

Immediately after the existing `document_type <- match.arg(document_type)` line, insert:

```r
  spec <- .resolve_provider(model_provider)
  if (is.null(model)) model <- spec$default
```

Resolution must happen here, not inside `.chat_provider()`, because `.cost_estimate_message()` needs the concrete model name to look up `.model_prices`.

- [ ] **Step 7: Update the call site**

Replace the `chat <- .chat_openai(system_prompt, model = model)` line (was line 252) with:

```r
  chat <- .chat_provider(model_provider, system_prompt, model)
```

- [ ] **Step 8: Run tests to verify they pass**

Run: `Rscript -e 'devtools::test(filter = "annotate_comparisons")'`

Expected: PASS, 0 failures.

- [ ] **Step 9: Run the full suite**

Run: `Rscript -e 'devtools::test()'`

Expected: `[ FAIL 0 | ... ]`. `test-fit_and_score` and `test-generate_comparisons` are unaffected.

- [ ] **Step 10: Commit**

```bash
git add R/annotate_comparisons.R tests/testthat/test-annotate_comparisons.R
git commit -m "Route annotate_comparisons() through the provider registry"
```

---

### Task 3: Batch API fallback

`parallel = FALSE` is the package default, so without this the 18 non-batch providers break on first use.

**Files:**
- Modify: `R/annotate_comparisons.R` — body, just after the provider resolution added in Task 2
- Modify: `tests/testthat/test-annotate_comparisons.R`

**Interfaces:**
- Consumes: `spec$batch` from Task 1's registry; the `spec` local from Task 2.
- Produces: no new API. Mutates the local `parallel` before it is read.

- [ ] **Step 1: Write the failing tests**

Append to `tests/testthat/test-annotate_comparisons.R`:

```r
# --- batch fallback -------------------------------------------------------

test_that("non-batch provider falls back to parallel with a message", {
  local_mocked_bindings(
    .chat_provider = function(...) NULL,
    .parallel_chat_text = function(chat, prompts, ...) rep("A", length(prompts)),
    .batch_chat_text = function(...) stop("batch must not be called")
  )

  expect_message(
    annotate_comparisons(comparisons, instructions = "?",
                         model_provider = "ollama", parallel = FALSE),
    "Batch API is not available"
  )
})

test_that("batch-capable provider does not fall back", {
  used_batch <- FALSE
  local_mocked_bindings(
    .chat_provider = function(...) NULL,
    .batch_chat_text = function(chat, prompts, ...) {
      used_batch <<- TRUE
      rep("A", length(prompts))
    },
    .parallel_chat_text = function(...) stop("parallel must not be called")
  )

  tmp <- tempfile(fileext = ".json")
  on.exit(unlink(tmp))
  annotate_comparisons(comparisons, instructions = "?",
                       model_provider = "anthropic", parallel = FALSE, path = tmp)
  expect_true(used_batch)
})

test_that("parallel = TRUE on a non-batch provider emits no fallback message", {
  local_mocked_bindings(
    .chat_provider = function(...) NULL,
    .parallel_chat_text = function(chat, prompts, ...) rep("A", length(prompts))
  )

  expect_no_message(
    annotate_comparisons(comparisons, instructions = "?",
                         model_provider = "ollama", parallel = TRUE),
    message = "Batch API is not available"
  )
})
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `Rscript -e 'devtools::test(filter = "annotate_comparisons")'`

Expected: FAIL — the first test errors with `batch must not be called`, because `parallel = FALSE` still routes to `.batch_chat_text()` for Ollama.

- [ ] **Step 3: Implement the fallback**

In `R/annotate_comparisons.R`, directly below the two lines added in Task 2 Step 6:

```r
  spec <- .resolve_provider(model_provider)
  if (is.null(model)) model <- spec$default

  if (!parallel && !spec$batch) {
    message(
      "The Batch API is not available for provider \"", model_provider,
      "\"; using parallel_chat_text() instead. Results are immediate but ",
      "priced at standard rates."
    )
    parallel <- TRUE
  }
```

Placement matters: this must run **before** `.cost_estimate_message(..., batch = !parallel)` so the "50% discount applied" note is not printed for a run that will not use batch pricing. It also makes the checkpoint teardown at the end of the function a no-op, which is correct — the parallel branch never writes `path`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `Rscript -e 'devtools::test(filter = "annotate_comparisons")'`

Expected: PASS, 0 failures.

- [ ] **Step 5: Commit**

```bash
git add R/annotate_comparisons.R tests/testthat/test-annotate_comparisons.R
git commit -m "Fall back to parallel chat for providers without Batch API support"
```

---

### Task 4: Gate cost estimation on provider

`.model_prices` holds OpenAI list prices. Printing a dollar figure for an Anthropic or local Ollama run would be actively wrong.

**Files:**
- Modify: `R/annotate_comparisons.R` — `.cost_estimate_message()`, `.cost_estimate_message_image()`, and their two call sites
- Modify: `tests/testthat/test-annotate_comparisons.R`

**Interfaces:**
- Consumes: `model_provider` and resolved `model` from Task 2.
- Produces: `.cost_estimate_message(prompts, system_prompt, model, provider = "openai", batch = FALSE)` and `.cost_estimate_message_image(n, system_prompt, model, provider = "openai", batch = FALSE, tokens_per_image = 1500)`. Both return `NULL` invisibly when no estimate applies.

- [ ] **Step 1: Write the failing tests**

Append to `tests/testthat/test-annotate_comparisons.R`:

```r
# --- cost estimation ------------------------------------------------------

test_that("cost estimate is printed for openai", {
  local_mocked_bindings(
    .chat_provider = function(...) NULL,
    .parallel_chat_text = function(chat, prompts, ...) rep("A", length(prompts))
  )

  expect_message(
    annotate_comparisons(comparisons, instructions = "?", parallel = TRUE),
    "Estimated API cost"
  )
})

test_that("cost estimate is suppressed for non-openai providers", {
  local_mocked_bindings(
    .chat_provider = function(...) NULL,
    .parallel_chat_text = function(chat, prompts, ...) rep("A", length(prompts))
  )

  expect_no_message(
    annotate_comparisons(comparisons, instructions = "?",
                         model_provider = "anthropic", parallel = TRUE),
    message = "Estimated API cost"
  )
})

test_that("a NULL model does not error the cost estimator", {
  expect_null(.cost_estimate_message(list("a"), "sys", NULL, provider = "openai"))
  expect_null(.cost_estimate_message_image(1, "sys", NULL, provider = "openai"))
})
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `Rscript -e 'devtools::test(filter = "annotate_comparisons")'`

Expected: FAIL — the anthropic test sees an "Estimated API cost" message, and the `NULL` model test errors with `argument is of length zero`.

- [ ] **Step 3: Add the provider gate to both estimators**

In `R/annotate_comparisons.R`, change the `.cost_estimate_message()` signature and guard:

```r
.cost_estimate_message <- function(prompts, system_prompt, model,
                                   provider = "openai", batch = FALSE) {
  if (!identical(provider, "openai")) return(NULL)
  if (is.null(model) || !model %in% names(.model_prices)) return(NULL)
```

The `is.null(model)` check is load-bearing beyond the provider gate: `NULL %in% names(...)` returns `logical(0)`, and `if (logical(0))` is an error, not `FALSE`.

Apply the identical change to `.cost_estimate_message_image()`:

```r
.cost_estimate_message_image <- function(n, system_prompt, model,
                                          provider = "openai", batch = FALSE,
                                          tokens_per_image = 1500) {
  if (!identical(provider, "openai")) return(NULL)
  if (is.null(model) || !model %in% names(.model_prices)) return(NULL)
```

- [ ] **Step 4: Update both call sites and remove Task 2's interim guards**

Task 2 wrapped both call sites in `cost_msg <- if (is.null(model)) NULL else ...`.
That guard was a stopgap: `.cost_estimate_message()` crashed on a `NULL` model, but Task 2
was scoped out of editing it. Step 3 above moves the check inside both functions, so **the
call-site wrappers are now redundant and must be deleted** — leaving them would duplicate
the same condition in two places.

Replace the whole `if (is.null(model)) NULL else ...` expression in the
`document_type == "image"` branch with a plain call:

```r
    cost_msg <- .cost_estimate_message_image(
      length(prompts), system_prompt, model,
      provider = model_provider, batch = !parallel
    )
```

And in the text branch:

```r
    cost_msg <- .cost_estimate_message(
      prompts, system_prompt, model,
      provider = model_provider, batch = !parallel
    )
```

Neither call site should contain `is.null(model)` afterwards. Verify with
`grep -n "is.null(model)" R/annotate_comparisons.R` — the only remaining hits should be
the two guards inside the estimator functions and the default-resolution line near the top
of `annotate_comparisons()`.

- [ ] **Step 5: Run tests to verify they pass**

Run: `Rscript -e 'devtools::test()'`

Expected: `[ FAIL 0 | ... ]` across the whole suite.

- [ ] **Step 6: Commit**

```bash
git add R/annotate_comparisons.R tests/testthat/test-annotate_comparisons.R
git commit -m "Suppress OpenAI cost estimates for other providers"
```

---

### Task 5: Expose the provider through `textscale()`

**Files:**
- Modify: `R/textscale.R:103-125` (signature), `:152-161` (the `annotate_comparisons()` call)
- Modify: `tests/testthat/test-annotate_comparisons.R`

**Interfaces:**
- Consumes: `annotate_comparisons(model_provider =, model =)` from Task 2.
- Produces: `textscale(..., llm_provider = "openai", llm_model = NULL, ...)`.

- [ ] **Step 1: Write the failing test**

Append to `tests/testthat/test-annotate_comparisons.R`:

```r
test_that("textscale() forwards llm_provider and llm_model", {
  captured <- NULL
  # Every downstream step is stubbed so the pipeline runs to completion with
  # three toy documents. No try() wrapper: an error anywhere here is a real
  # failure and should surface as one.
  local_mocked_bindings(
    get_embeddings = function(documents, ...) {
      m <- matrix(stats::rnorm(length(documents) * 4), nrow = length(documents))
      rownames(m) <- documents
      m
    },
    annotate_comparisons = function(comparisons, model_provider, model, ...) {
      captured <<- list(provider = model_provider, model = model)
      comparisons$winner <- "A"
      comparisons
    },
    fit_model = function(...) structure(list(), class = "textscale_model"),
    score_documents = function(...) stats::setNames(rep(0, length(docs)), docs)
  )

  textscale(docs, prompt = "?", llm_provider = "ollama", llm_model = "llama3.2",
            validate = FALSE, embeddings_cache = NULL, annotations_cache = NULL)

  expect_equal(captured$provider, "ollama")
  expect_equal(captured$model, "llama3.2")
})
```

The `try()` wrapper is intentional: three documents cannot support a real model fit, and this test asserts only on argument forwarding, which happens before `fit_model()` runs.

- [ ] **Step 2: Run test to verify it fails**

Run: `Rscript -e 'devtools::test(filter = "annotate_comparisons")'`

Expected: FAIL — `unused argument (llm_provider = "ollama")`.

- [ ] **Step 3: Update the signature**

In `R/textscale.R`, replace `llm_model = "gpt-5.4-mini",` with:

```r
    llm_provider = "openai",
    llm_model = NULL,
```

- [ ] **Step 4: Forward both arguments**

In the `annotate_comparisons()` call, change `model = llm_model,` to:

```r
    model_provider = llm_provider,
    model          = llm_model,
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `Rscript -e 'devtools::test()'`

Expected: `[ FAIL 0 | ... ]`.

- [ ] **Step 6: Commit**

```bash
git add R/textscale.R tests/testthat/test-annotate_comparisons.R
git commit -m "Add llm_provider argument to textscale()"
```

---

### Task 6: Documentation

The existing roxygen makes unconditional claims that are now false — `model` is described as "the OpenAI model", and the description block asserts batch submission and OpenAI pricing for every run.

**Files:**
- Modify: `R/annotate_comparisons.R` (roxygen block above `annotate_comparisons`)
- Modify: `R/textscale.R` (roxygen block above `textscale`)
- Modify: `NEWS.md`, `README.md`
- Regenerate: `man/`, `NAMESPACE`

- [ ] **Step 1: Update the `annotate_comparisons()` roxygen**

Replace the `@param model` entry with:

```r
#' @param model_provider Character string naming the LLM provider, passed
#'   to the corresponding [ellmer] chat constructor. Defaults to
#'   `"openai"`. Supported values include `"openai"`, `"anthropic"`,
#'   `"google_gemini"`, `"groq"`, `"ollama"`, `"openrouter"`, and
#'   `"mistral"`; supplying an unrecognised value raises an error listing
#'   every valid option. Providers other than `"openai"`, `"anthropic"`,
#'   `"google_gemini"`, and `"groq"` do not support the Batch API, so
#'   `parallel` is set to `TRUE` automatically with a message.
#' @param model Character string naming the model to use within
#'   `model_provider`. When `NULL` (the default), a provider-specific
#'   default is used: `"gpt-5.4-mini"` for `"openai"` and
#'   `"claude-haiku-4-5"` for `"anthropic"`; other providers fall back to
#'   whatever default `ellmer` supplies. When `document_type = "image"`,
#'   must name a vision-capable model.
```

Revise the description paragraph that begins "By default, annotations are submitted via the OpenAI Batch API" to read:

```r
#' By default, annotations are submitted via the provider's Batch API
#' ([ellmer::batch_chat_text()]), which is typically around 50% cheaper
#' than standard pricing but may take up to 24 hours to complete. Only
#' `"openai"`, `"anthropic"`, `"google_gemini"`, and `"groq"` support
#' batching; for any other provider the function falls back to
#' [ellmer::parallel_chat_text()] automatically. The `path` argument
#' checkpoints batch progress to a `.json` file so interrupted jobs can
#' be resumed without re-calling the API. Set `parallel = TRUE` to use
#' [ellmer::parallel_chat_text()] instead, which returns results
#' immediately at standard API prices.
```

Revise the cost paragraph to state the estimate is OpenAI-only:

```r
#' When `model_provider = "openai"`, the function prints an estimated
#' cost before sending requests, based on approximate token counts
#' (1 token ~ 4 characters) and published OpenAI prices, assuming one
#' output token per comparison. No estimate is printed for other
#' providers. Prices may be out of date; see
#' <https://openai.com/api/pricing/> for current rates.
```

Append to the `@param cache` entry:

```r
#'   Note that the cache key covers the prompt and system prompt but not
#'   `model_provider` or `model`. Changing provider or model will reuse
#'   existing cached annotations; delete the cache file or point `cache`
#'   at a new path to re-annotate.
```

- [ ] **Step 2: Update the `textscale()` roxygen**

Add, adjacent to the existing `@param llm_model` entry:

```r
#' @param llm_provider Character string naming the LLM provider used for
#'   annotation. Defaults to `"openai"`. Passed to
#'   [annotate_comparisons()] as `model_provider`; see there for the full
#'   list of supported providers.
#' @param llm_model Character string naming the model to use within
#'   `llm_provider`. When `NULL` (the default), a provider-specific
#'   default is used.
```

- [ ] **Step 3: Update `NEWS.md`**

Insert at the top of the file:

```markdown
# textscale (development version)

* `annotate_comparisons()` gains a `model_provider` argument, and `textscale()`
  gains `llm_provider`, allowing annotation through any provider supported by
  `ellmer` (Anthropic, Google Gemini, Groq, Ollama, OpenRouter, Mistral, and
  others) rather than only OpenAI. An unrecognised provider raises an error
  listing every valid option.
* `model` and `llm_model` now default to `NULL`, resolving to a provider-specific
  default. Behaviour is unchanged for OpenAI users, who still get `"gpt-5.4-mini"`.
* Providers without Batch API support automatically use
  `ellmer::parallel_chat_text()`, with a message explaining the switch.
* Cost estimates are printed only for OpenAI, whose published prices the estimate
  is based on.
```

- [ ] **Step 4: Update `README.md`**

After the existing OpenAI key instructions (around lines 30-35), add:

```markdown
To use a provider other than OpenAI, set `llm_provider` (and optionally
`llm_model`):

``` r
result <- textscale(documents, prompt = "Which text is more conservative?",
                    llm_provider = "anthropic")
```

Each provider reads its own credentials — see the corresponding `ellmer`
`chat_*()` function for details. Run `textscale(llm_provider = "?")` to see the
full list of valid provider names in the resulting error message.
```

- [ ] **Step 5: Regenerate documentation**

Run: `Rscript -e 'devtools::document()'`

Expected: `man/annotate_comparisons.Rd` and `man/textscale.Rd` are rewritten; `NAMESPACE` gains `export(.chat_provider)` and `export(.resolve_provider)` and loses `export(.chat_openai)`.

- [ ] **Step 6: Full check**

Run: `Rscript -e 'devtools::test()'`

Expected: `[ FAIL 0 | WARN 0 | SKIP 0 | ... ]`.

Run: `Rscript -e 'devtools::check(document = FALSE, args = "--no-manual")'`

Expected: 0 errors, 0 warnings. Pre-existing notes are acceptable; any **new** note naming an undocumented argument or a mismatched usage section must be fixed before committing.

- [ ] **Step 7: Commit**

```bash
git add R/ man/ NAMESPACE NEWS.md README.md
git commit -m "Document multi-provider LLM support"
```

---

## Verification checklist

After Task 6, confirm end to end:

- [ ] `Rscript -e 'devtools::test()'` reports 0 failures and at least 126 passes.
- [ ] `grep -rn "chat_openai" R/ tests/` returns only the `.providers` registry entry in `R/providers.R`.
- [ ] `Rscript -e 'devtools::load_all(); annotate_comparisons(data.frame(), model_provider = "nope")'` prints an error listing all 22 providers.
- [ ] `git log --oneline f22f295..HEAD` shows 6 commits, one per task.
