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
