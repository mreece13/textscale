docs <- c("cat", "dog", "fish")
comparisons <- generate_comparisons(docs)

test_that("cache is returned immediately when file exists", {
  tmp <- tempfile(fileext = ".rds")
  on.exit(unlink(tmp))

  cached <- comparisons
  cached$winner <- "A"
  saveRDS(cached, tmp)

  result <- annotate_comparisons(comparisons, instructions = "irrelevant", cache = tmp, parallel = TRUE)
  expect_equal(result, cached, ignore_attr = TRUE)
})

test_that("cache file is written after annotation", {
  tmp_cache <- tempfile(fileext = ".rds")
  on.exit(unlink(tmp_cache))

  local_mocked_bindings(
    .chat_provider = function(...) NULL,
    .parallel_chat_text = function(chat, prompts, ...) rep("A", length(prompts))
  )

  result <- annotate_comparisons(comparisons, instructions = "?", cache = tmp_cache, parallel = TRUE)
  expect_true(file.exists(tmp_cache))
  expect_equal(readRDS(tmp_cache), result)
})

# --- annotator mismatch warning -------------------------------------------

test_that("re-reading a cache with the same provider warns nothing", {
  tmp_cache <- tempfile(fileext = ".rds")
  on.exit(unlink(tmp_cache), add = TRUE)

  local_mocked_bindings(
    .chat_provider = function(...) NULL,
    .parallel_chat_text = function(chat, prompts, ...) rep("A", length(prompts))
  )

  annotate_comparisons(comparisons, instructions = "?", model_provider = "openai",
                       cache = tmp_cache, parallel = TRUE)

  expect_no_warning(
    annotate_comparisons(comparisons, instructions = "?", model_provider = "openai",
                         cache = tmp_cache, parallel = TRUE)
  )
})

test_that("re-reading a cache with a different provider warns and names both", {
  tmp_cache <- tempfile(fileext = ".rds")
  on.exit(unlink(tmp_cache), add = TRUE)

  local_mocked_bindings(
    .chat_provider = function(...) NULL,
    .parallel_chat_text = function(chat, prompts, ...) rep("A", length(prompts))
  )

  annotate_comparisons(comparisons, instructions = "?", model_provider = "openai",
                       cache = tmp_cache, parallel = TRUE)

  expect_warning(
    annotate_comparisons(comparisons, instructions = "?", model_provider = "anthropic",
                         cache = tmp_cache, parallel = TRUE),
    "openai.*anthropic|anthropic.*openai"
  )
})

test_that("a cache with no annotator attribute (pre-fix cache) does not warn", {
  tmp_cache <- tempfile(fileext = ".rds")
  on.exit(unlink(tmp_cache), add = TRUE)

  legacy <- comparisons
  legacy$winner <- "A"
  hash <- .prompt_hash("A: {{text_a}}\nB: {{text_b}}", "Respond with 'A', 'B', or 'tie'.")
  attr(legacy, "prompt_hash") <- hash
  saveRDS(legacy, tmp_cache)

  expect_no_warning(
    annotate_comparisons(comparisons, cache = tmp_cache, parallel = TRUE)
  )
})

# --- allow_ties ---------------------------------------------------------------

test_that("allow_ties = TRUE preserves tie responses", {
  local_mocked_bindings(
    .chat_provider = function(...) NULL,
    .parallel_chat_text = function(chat, prompts, ...) c("A", "tie", "B")
  )

  result <- annotate_comparisons(comparisons, instructions = "?",
                                 allow_ties = TRUE, parallel = TRUE)
  expect_equal(result$winner, c("A", "tie", "B"))
})

test_that("annotation summary reports total and tie count", {
  local_mocked_bindings(
    .chat_provider = function(...) NULL,
    .parallel_chat_text = function(chat, prompts, ...) c("A", "tie", "B")
  )

  expect_message(
    annotate_comparisons(comparisons, instructions = "?",
                         allow_ties = TRUE, parallel = TRUE),
    "3 annotations completed.*1 ties"
  )
})

test_that("annotation summary omits tie count when none", {
  local_mocked_bindings(
    .chat_provider = function(...) NULL,
    .parallel_chat_text = function(chat, prompts, ...) c("A", "B", "A")
  )

  expect_message(
    annotate_comparisons(comparisons, instructions = "?",
                         allow_ties = TRUE, parallel = TRUE),
    "3 annotations completed\\."
  )
})

test_that("allow_ties = FALSE warns on tie responses", {
  local_mocked_bindings(
    .chat_provider = function(...) NULL,
    .parallel_chat_text = function(chat, prompts, ...) c("A", "Tie", "B")
  )

  expect_warning(
    annotate_comparisons(comparisons, instructions = "?",
                         allow_ties = FALSE, parallel = TRUE),
    "not among"
  )
})

test_that("tie variants are normalised to lowercase 'tie'", {
  local_mocked_bindings(
    .chat_provider = function(...) NULL,
    .parallel_chat_text = function(chat, prompts, ...) c("A", " Tie ", "TIE")
  )

  result <- annotate_comparisons(comparisons, instructions = "?",
                                 allow_ties = TRUE, parallel = TRUE)
  expect_equal(result$winner, c("A", "tie", "tie"))
})

# --- document_type = "image" ---------------------------------------------

img_docs <- c("a.png", "b.png", "c.png")
img_comparisons <- generate_comparisons(img_docs)

test_that("document_type = 'image' builds image prompts and skips interpolate", {
  local_mocked_bindings(
    .content_image_file = function(path, ...) {
      ellmer::ContentImageInline(type = "image/png", data = "ZmFrZQ==")
    }
  )

  captured_prompts <- NULL
  local_mocked_bindings(
    .chat_provider = function(...) NULL,
    .parallel_chat_text = function(chat, prompts, ...) {
      captured_prompts <<- prompts
      rep("A", length(prompts))
    }
  )

  result <- annotate_comparisons(img_comparisons, instructions = "?",
                                 document_type = "image", parallel = TRUE)

  expect_equal(result$winner, rep("A", nrow(img_comparisons)))
  expect_true(is.list(captured_prompts[[1]]))
  expect_true(inherits(captured_prompts[[1]][[2]], "ellmer::ContentImageInline"))
})

test_that("document_type = 'image' caching works by file path", {
  local_mocked_bindings(
    .content_image_file = function(path, ...) {
      ellmer::ContentImageInline(type = "image/png", data = "ZmFrZQ==")
    }
  )

  tmp_cache <- tempfile(fileext = ".rds")
  # add = TRUE is required here: a bare on.exit() replaces the frame's handler
  # list rather than appending, discarding the restore handler that the
  # local_mocked_bindings() call above registered and leaking .content_image_file
  # into whichever test file runs next.
  on.exit(unlink(tmp_cache), add = TRUE)

  local_mocked_bindings(
    .chat_provider = function(...) NULL,
    .parallel_chat_text = function(chat, prompts, ...) rep("A", length(prompts))
  )

  result <- annotate_comparisons(img_comparisons, instructions = "?",
                                 document_type = "image", cache = tmp_cache,
                                 parallel = TRUE)
  expect_true(file.exists(tmp_cache))

  expect_message(
    annotate_comparisons(img_comparisons, instructions = "?",
                         document_type = "image", cache = tmp_cache,
                         parallel = TRUE),
    "comparison(s) loaded from cache",
    fixed = TRUE
  )
})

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
  on.exit(unlink(tmp), add = TRUE)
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

# Isolates the provider gate from model-name coincidence: "gpt-4o-mini" IS a
# key in .model_prices, so only the provider check can suppress the estimate
# here. Removing that guard makes this test fail; the anthropic test above
# would still pass.
test_that("cost estimate is suppressed for a non-openai provider even when the model name is priced", {
  expect_true("gpt-4o-mini" %in% names(.model_prices))
  expect_null(.cost_estimate_message(list("a"), "sys", "gpt-4o-mini", provider = "openrouter"))
  expect_null(.cost_estimate_message_image(1, "sys", "gpt-4o-mini", provider = "openrouter"))
})

test_that("a NULL model does not error the cost estimator", {
  expect_null(.cost_estimate_message(list("a"), "sys", NULL, provider = "openai"))
  expect_null(.cost_estimate_message_image(1, "sys", NULL, provider = "openai"))
})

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

test_that("textscale() defaults llm_provider to openai and llm_model to NULL", {
  captured <- NULL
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

  textscale(docs, prompt = "?",
            validate = FALSE, embeddings_cache = NULL, annotations_cache = NULL)

  expect_equal(captured$provider, "openai")
  expect_null(captured$model)
})

test_that("textscale() validates llm_provider before calling get_embeddings", {
  local_mocked_bindings(
    get_embeddings = function(...) stop("get_embeddings must not be called")
  )

  expect_error(
    textscale(docs, prompt = "?", llm_provider = "not-a-real-provider",
              validate = FALSE, embeddings_cache = NULL, annotations_cache = NULL),
    "Unknown `model_provider`"
  )
})
