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
#           NOTE: ellmer's chat_ollama() and chat_azure_openai() have no
#           default for their `model` formal (it is required), so
#           default = NULL does NOT mean "ellmer picks a default" for those
#           two providers -- callers must always pass an explicit `model`.
#
# chat_claude() and chat_google_vertex() aliases are intentionally omitted;
# chat_claude() is an alias for chat_anthropic().
#
# chat_openai_compatible() and chat_vllm() are intentionally NOT registered:
# both require a `base_url` constructor argument (chat_vllm() also requires
# `model`) that .chat_provider() has no way to supply, so there is no
# argument combination under which either would actually work.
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
  openrouter        = list(fn = "chat_openrouter",        batch = FALSE, default = NULL),
  perplexity        = list(fn = "chat_perplexity",        batch = FALSE, default = NULL),
  portkey           = list(fn = "chat_portkey",           batch = FALSE, default = NULL),
  posit             = list(fn = "chat_posit",             batch = FALSE, default = NULL),
  snowflake         = list(fn = "chat_snowflake",         batch = FALSE, default = NULL)
)

# Look up a provider, erroring with the full list of valid names. Deliberately
# not match.arg(): with 20 options its error message is unreadable, and we want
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
