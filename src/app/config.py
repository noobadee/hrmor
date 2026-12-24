"""01 · config — every setting, read from .env. Everything imports this.

config.py holds values only (keys, URLs, model ids, thresholds). The
system-prompt text lives next door in prompts.py (02).
"""

import os

from dotenv import find_dotenv, load_dotenv

load_dotenv()
# Local AWS credentials live here. Variables already set are not overridden.
load_dotenv(find_dotenv(".env.local"))

## GCP (Vertex AI LLM only; storage now lives on AWS)

PROJECT_ID = os.getenv("PROJECT_ID")
LOCATION = os.getenv("LOCATION")  # Vertex AI region, used by hr_assistant/llm.py

## ENV VAR / SECRETS

JINA_API_KEY = os.getenv("JINA_API_KEY")
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")

## AWS S3

# Credentials are deliberately NOT mirrored here: boto3 resolves them from
# its default chain (AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY in .env, or
# a named profile, or an IAM role when deployed).
S3_BUCKET_NAME = os.getenv("S3_BUCKET_NAME")
AWS_REGION = os.getenv("AWS_REGION")

# Raw zone: original files, untouched, in whatever format they arrived.
# The clean HR path reads only RAW_HR_PREFIX; the reliability path also
# reads RAW_NOISE_PREFIX.
RAW_HR_PREFIX = "raw/hr-policies/"
RAW_NOISE_PREFIX = "raw/other-data/"  # non-HR noise: Finance/Sales/Operations/Business

# Processed zone: one JSON record per raw file (parsed plain text +
# metadata), written by hr_assistant/processor.py. The ingestion pipeline
# (hr_assistant/ingestion.py) reads ONLY from here, so PDFs/DOCX/PPTX are
# parsed once, not on every rebuild.
PROCESSED_HR_PREFIX = "processed/hr-policies/"
PROCESSED_NOISE_PREFIX = "processed/other-data/"

## QDRANT

QDRANT_COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "hr_policies")

# Reliability path: a separate collection holding HR docs + non-HR noise
# together, so retrieval is tested against real cross-domain noise instead
# of the clean single-domain collection above.
QDRANT_NOISY_COLLECTION_NAME = os.getenv(
    "QDRANT_NOISY_COLLECTION_NAME", "hr_policies_noisy_demo"
)

## GOOGLE OAUTH — verified employees only (see app.py)
ALLOWED_EMPLOYEE_EMAILS = {
    e.strip() for e in os.getenv("ALLOWED_EMPLOYEE_EMAILS", "").split(",") if e.strip()
}

## MODELS
# All four are env-overridable so a model swap needs no code change — set
# the variable in .env (local) or the Cloud Run service config (deployed).

# "groq" (free tier, default) or "vertex_ai" (Gemini on Vertex, needs GCP billing).
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq")
LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "openai/gpt-oss-120b")
# Groq model used if the primary errors or hits a rate limit; empty disables it.
FALLBACK_MODEL_NAME = os.getenv("FALLBACK_MODEL_NAME", "openai/gpt-oss-20b")
# gpt-oss only. Reasoning tokens count toward Groq's per-minute limit.
LLM_REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT", "low")

# jina-embeddings-v5-text-small: 1024-dim, multilingual, 32K context. Changing
# the model changes the vector dimension, so run `python ingest.py --force`
# to drop and rebuild both collections.
EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL_NAME", "jina-embeddings-v5-text-small"
)

# v5 picks a task adapter per request: documents are embedded with
# retrieval.passage, queries with retrieval.query. Set either to an empty
# string for a model without adapters (e.g. v2).
EMBEDDING_DOCUMENT_TASK = os.getenv("EMBEDDING_DOCUMENT_TASK", "retrieval.passage")
EMBEDDING_QUERY_TASK = os.getenv("EMBEDDING_QUERY_TASK", "retrieval.query")

# Multilingual reranker — a superset of English, fine here. Newer options
# exist (jina-reranker-v3.5); switching one would shift the score
# distribution, so RELEVANCE_THRESHOLD below would need recalibrating.
RERANKER_MODEL_NAME = os.getenv(
    "RERANKER_MODEL_NAME", "jina-reranker-v2-base-multilingual"
)

## CHUNK / TEXT SPLITTING CONFIG

CHUNK_SIZE = 500
CHUNK_OVERLAP = 60

## RETRIEVAL RESULTS

# Broad questions ("list all maternity leave provisions") need enough
# chunks in context to answer in full; at CHUNK_SIZE=500 a single
# multi-section policy doc is often 4-5 chunks, so a small top_k can't
# return the whole thing no matter how the prompt is worded.
TOP_K_RESULTS = 5
RERANK_CANDIDATE_K = 12  # wider shortlist retrieved before re-ranking

## RELIABILITY — scope guardrail (see hr_assistant/tools.py)

# Exact values used in each policy file's "Policy Category:" line. The
# search tool hard-filters retrieval to only these categories — non-HR
# chunks (Finance/Sales/Operations/Business) are structurally unreachable,
# regardless of how confused embedding similarity gets.
HR_POLICY_CATEGORIES = {
    "Leave",
    "Work From Home",
    "Probation",
    "Notice Period",
    "Reimbursement",
    "Code of Conduct",
    "Holidays",
    "Maternity Paternity",
    "Travel Expense",
    "Exit Process",
}

# Post-rerank relevance score cutoff — below this, the tool reports "not
# found" instead of returning a stray, technically-in-scope-but-irrelevant
# chunk. Jina relevance scores are ~0-1; this is a starting point, calibrate
# empirically against real queries rather than trusting it blindly.
RELEVANCE_THRESHOLD = 0.35

## RELIABILITY — input/output safety guardrail (Amazon Bedrock Guardrails)

# "bedrock" (default) or "none".
GUARDRAIL_PROVIDER = os.getenv("GUARDRAIL_PROVIDER", "bedrock").strip().lower()
SUPPORTED_GUARDRAIL_PROVIDERS = frozenset({"bedrock", "none"})

# Both values are printed by src/scripts/create_guardrail.py. Pin a numbered
# version so that editing the draft cannot change production behavior.
BEDROCK_GUARDRAIL_ID = os.getenv("BEDROCK_GUARDRAIL_ID")
BEDROCK_GUARDRAIL_VERSION = os.getenv("BEDROCK_GUARDRAIL_VERSION")

# What to do when the guardrail PROVIDER itself errors (an API failure, not
# a content block). Input fails closed — an unscreened prompt must never
# reach the model. Output fails open — a transient screening error
# shouldn't discard an answer the model already produced. Both overridable.
# See hr_assistant/guardrails.py.
GUARDRAIL_FAIL_OPEN_INPUT = (
    os.getenv("GUARDRAIL_FAIL_OPEN_INPUT", "false").strip().lower() == "true"
)
GUARDRAIL_FAIL_OPEN_OUTPUT = (
    os.getenv("GUARDRAIL_FAIL_OPEN_OUTPUT", "true").strip().lower() == "true"
)

# The input guardrail screens the current question plus up to this many of
# the most recent *user* turns for the thread (0 disables history
# screening) — so a multi-turn attack that looks harmless message-by-message
# is still caught in aggregate. Assistant answers and tool output are never
# included. See hr_assistant/thread_memory.py's input_text_for_screening.
GUARDRAIL_HISTORY_TURNS = int(os.getenv("GUARDRAIL_HISTORY_TURNS", "6"))

## RELIABILITY — semantic cache

SEMANTIC_CACHE_THRESHOLD = 0.93  # cosine similarity above this = cache hit

# Bound the in-memory cache: a long-lived process shouldn't grow forever,
# and a stale answer (policy changed + re-ingested) shouldn't be served
# indefinitely. Past MAX_ENTRIES the oldest entry is evicted; entries older
# than TTL_SECONDS are ignored on lookup (0 = never expire).
SEMANTIC_CACHE_MAX_ENTRIES = int(os.getenv("SEMANTIC_CACHE_MAX_ENTRIES", "500"))
SEMANTIC_CACHE_TTL_SECONDS = int(os.getenv("SEMANTIC_CACHE_TTL_SECONDS", "3600"))

## LANGSMITH: tracing (the app) + datasets/experiments (evaluate.py)
# Env-var based: langchain/langgraph auto-trace when these are set. Agent
# addressing replaces the deprecated LANGSMITH_PROJECT; the two must never
# be set together. LANGSMITH_AGENT_ID is the agent's identifier (not its
# display name). Requires langsmith>=0.14.4.

LANGSMITH_TRACING = os.getenv("LANGSMITH_TRACING", "false")
LANGSMITH_ENDPOINT = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY")
LANGSMITH_AGENT_ID = os.getenv("LANGSMITH_AGENT_ID")
LANGSMITH_AGENT_ENVIRONMENT = os.getenv("LANGSMITH_AGENT_ENVIRONMENT")
VALID_LANGSMITH_ENVIRONMENTS = frozenset(
    {"local", "development", "staging", "production"}
)

## JUDGE LLM — Groq, read by hr_assistant/evaluation.py.
# A different model family from the app's Gemini, so the eval isn't the
# model grading its own answers. gpt-oss on Groq is OpenAI-API-compatible,
# so langchain-openai's ChatOpenAI talks to it directly — no new dependency.
# GROQ_API_KEY is also the credential for the app's fallback model
# (FALLBACK_MODEL_NAME, above — see hr_assistant/llm.py).

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_BASE_URL = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
JUDGE_MODEL_NAME = os.getenv("JUDGE_MODEL_NAME", "openai/gpt-oss-120b")

# System-prompt text: hr_assistant/prompts.py (02).

SUPPORTED_LLM_PROVIDERS = frozenset({"groq", "vertex_ai"})


def check_api_keys() -> None:
    """Stop early with a clear message if a required key/config is missing.

    Raises:
        ValueError: If a required .env value is missing, LLM_PROVIDER is not
            supported, or LangSmith tracing is enabled with incomplete or
            invalid agent addressing.
    """
    if LLM_PROVIDER not in SUPPORTED_LLM_PROVIDERS:
        valid = ", ".join(sorted(SUPPORTED_LLM_PROVIDERS))
        raise ValueError(f"LLM_PROVIDER must be one of: {valid}")

    required = [
        ("JINA_API_KEY", JINA_API_KEY),
        ("QDRANT_URL", QDRANT_URL),
        ("QDRANT_API_KEY", QDRANT_API_KEY),
        ("S3_BUCKET_NAME", S3_BUCKET_NAME),
        ("AWS_REGION", AWS_REGION),
    ]
    if LLM_PROVIDER == "vertex_ai":
        required.append(("PROJECT_ID", PROJECT_ID))
    else:
        required.append(("GROQ_API_KEY", GROQ_API_KEY))

    tracing_enabled = LANGSMITH_TRACING.strip().lower() == "true"
    if tracing_enabled:
        required += [
            ("LANGSMITH_API_KEY", LANGSMITH_API_KEY),
            ("LANGSMITH_AGENT_ID", LANGSMITH_AGENT_ID),
            ("LANGSMITH_AGENT_ENVIRONMENT", LANGSMITH_AGENT_ENVIRONMENT),
        ]

    missing = [name for name, value in required if not value]
    if missing:
        raise ValueError(f"Missing required .env values: {', '.join(missing)}")

    if (
        tracing_enabled
        and LANGSMITH_AGENT_ENVIRONMENT not in VALID_LANGSMITH_ENVIRONMENTS
    ):
        valid = ", ".join(sorted(VALID_LANGSMITH_ENVIRONMENTS))
        raise ValueError(f"LANGSMITH_AGENT_ENVIRONMENT must be one of: {valid}")

    if os.getenv("LANGSMITH_PROJECT") or os.getenv("LANGCHAIN_PROJECT"):
        raise ValueError(
            "LANGSMITH_PROJECT / LANGCHAIN_PROJECT conflicts with agent "
            "addressing; remove it from .env"
        )


def check_guardrail_config() -> None:
    """Stop early if the safety guardrail is misconfigured.

    Kept apart from check_api_keys() because ingestion needs no guardrail.

    Raises:
        ValueError: If GUARDRAIL_PROVIDER is not supported, or a value the
            Bedrock provider needs is missing.
    """
    if GUARDRAIL_PROVIDER not in SUPPORTED_GUARDRAIL_PROVIDERS:
        valid = ", ".join(sorted(SUPPORTED_GUARDRAIL_PROVIDERS))
        raise ValueError(f"GUARDRAIL_PROVIDER must be one of: {valid}")
    if GUARDRAIL_PROVIDER == "none":
        return

    required = [
        ("AWS_REGION", AWS_REGION),
        ("BEDROCK_GUARDRAIL_ID", BEDROCK_GUARDRAIL_ID),
        ("BEDROCK_GUARDRAIL_VERSION", BEDROCK_GUARDRAIL_VERSION),
    ]
    missing = [name for name, value in required if not value]
    if missing:
        raise ValueError(f"Missing required .env values: {', '.join(missing)}")
