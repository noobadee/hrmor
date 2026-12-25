# Hrmor

An HR policy assistant with AI security. [Live demo](https://hr-50a3786216524bf1b0ec5a391a77ec0c.ecs.ap-southeast-2.on.aws/)

## How it works

1. Users sign in with Google through Clerk.
2. Amazon Bedrock Guardrails screens the question.
3. Hybrid search (Jina embeddings and BM25) runs on Qdrant Cloud, then a Jina reranker orders the results.
4. An LLM on Groq (`gpt-oss-120b`, falling back to `gpt-oss-20b`) answers from the retrieved policy text.
5. The guardrail screens the answer. LangSmith traces the run.

Source documents are stored in Amazon S3. The app runs on Amazon ECS Express Mode in `ap-southeast-2`.

## Setup

You need [uv](https://docs.astral.sh/uv/), Python 3.12 or later, and accounts for AWS, Qdrant Cloud, Jina, Groq, Clerk and (optionally) LangSmith.

```bash
uv sync
cp .env.example .env    # fill in the values
```

Put AWS keys for local use in `.env.local`. Create a Bedrock guardrail with `src/scripts/create_guardrail.py`, then set its ID and version in `.env`.

For login, create a Clerk OAuth application with the scopes `openid`, `profile` and `email`, and add `http://localhost:8501/oauth2callback` as a redirect URI. Then create `.streamlit/secrets.toml`:

```toml
[auth]
redirect_uri = "http://localhost:8501/oauth2callback"
cookie_secret = "<long random string>"

[auth.clerk]
client_id = "<client ID>"
client_secret = "<client secret>"
server_metadata_url = "<discovery URL>"
client_kwargs = { prompt = "login" }
```

## Run locally

```bash
PYTHONPATH=src uv run python src/ingest.py
PYTHONPATH=src uv run streamlit run src/app/streamlit_app.py
```

Or with Docker, which also needs `.env.local`:

```bash
docker compose up --build
```

## Checks

```bash
uv run ruff format --check src
uv run ruff check src
uv run ty check src
PYTHONPATH=src uv run pytest -q src/tests
```

## Deploy to AWS

These commands create billable resources. Build the image and push it to an ECR repository named `hrmor`, then run:

```bash
uv run python src/scripts/put_secrets.py
uv run python src/scripts/create_ecs_roles.py
uv run python src/scripts/create_service.py <image-tag>
```

After the service has a URL, the stored copy of `secrets.toml` needs `redirect_uri = "https://<service-url>/oauth2callback"`, the same address must be added in Clerk, and the service needs a new deployment.

`put_secrets.py` uploads your local `secrets.toml` as it is. Running it with the `localhost` redirect URI breaks login on the deployed app at its next restart.

## Limitations

- Anyone with a Google account can sign in. Use sample documents only unless you restrict sign-ups.
- Chat history, agent memory and the answer cache are lost on restart, so the service runs a single task.
- The guardrail does not block every persona-change prompt.
- Questions go to Groq, and traced text goes to LangSmith.
- Groq's free plan has low rate limits.
