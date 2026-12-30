# AGENTS.md

Instructions for AI coding agents working in this repository, whichever tool runs them. This file is the single source: tool-specific files (such as `CLAUDE.md`) only point here. `README.md` covers setup, deployment and features in more detail.

**At the start of every session, read `PROGRESS.md`** (at least the latest entries). After each checkpoint, add an entry to it (date, done, next steps, learnings). It is written in Swedish. `PROGRESS.md` is gitignored and stays local because it may describe security work that is not yet released. In a git worktree the file is missing: use the one in the main checkout (the first path in `git worktree list`). In a fresh clone or a cloud environment it does not exist: say so and carry on.

## Security rules (non-negotiable)

This repository is **public**. Treat everything committed or pushed as published forever.

- **Never commit, push or publish secrets or private configuration.** That includes API keys, tokens, passwords, service-account key files, `.env` files, `google-services.json` / `GoogleService-Info.plist`, Firebase debug/App Check tokens, OAuth client secrets, signing keys and keystores.
- **Never commit private data**: database exports, backups, user data, chat logs or real user IDs/emails. Use synthetic fixtures in tests.
- **No real project-specific configuration in the repo either**: GCP project IDs, bucket names, service-account emails, internal URLs. Use placeholders (`your-gcp-project-id`) in examples and inject real values via environment variables.
- **The main chat system prompt is private.** It is loaded from `CHEF_CHAT_PROMPT_FILE`, outside the repository. The prompts in `src/chef_backend/ai/prompts/` are public.
- Secrets live in **Google Secret Manager** and reach Cloud Run as env vars. Google APIs are called via **ADC** (the Cloud Run service account; locally `gcloud auth application-default login`). Never create or download service-account key files.
- Service accounts get **least privilege**, scoped to specific resources where possible (e.g. `secretAccessor` per secret).
- Before every commit: check `git diff --cached` for anything that looks like a secret or private config. If something leaks, stop and tell the user immediately: rotating the secret is required, deleting the commit is not enough.
- Do not describe unfixed vulnerabilities in commits, PRs, issues or public docs. Keep that in the local `PROGRESS.md` until the fix has shipped.
- Never paste secret values into chat, logs, test output, PR descriptions or issue trackers.
- CI runs gitleaks on every push to `main` and on every pull request; do not weaken or bypass it.

## Cloud resources and cost

- Budget is about **200 SEK/month** for the whole GCP project, with a budget alert in place.
- **Always ask before creating or changing cloud resources** (Cloud Run, Secret Manager, IAM, Artifact Registry, Firestore, APIs, quotas) and show the estimated monthly cost.
- Prefer scale-to-zero (`min-instances=0`) and set a `max-instances` cap as a cost guard.
- Region: `europe-north2` (Stockholm), matching Firestore. Existing exceptions in `europe-north1`: the recipe pages' Cloud Run service and Vertex AI embeddings.

## Working agreements

- Respond in Swedish; code, comments, commit messages and docs in English.
- **Learning mode**: briefly explain new concepts. The user writes key parts (e.g. auth middleware, MCP tool definitions) and the agent reviews. Ask which parts the user wants to write when starting a new feature.
- Work in checkpoints: small, finishable steps that each leave the repo green and are logged in `PROGRESS.md`. Session length varies, so one session may cover several checkpoints or only part of one.
- Tests are written together with the implementation, never deferred.
- Work on a branch and merge through a pull request, not directly on `main`. Put the Linear issue ID in the commit subject when there is one, e.g. `Add public recipe pages as a separate web app (CHE-96)`.

## Project overview

Backend for **Chef**, an AI-first personal recipe assistant (Android app: `AlltidSemester1337/chef`). Planned web and iOS clients will use the same backend.

**Architecture (hybrid):**
- Clients (Android, web, later iOS) do plain CRUD directly against **Cloud Firestore** under its security rules (rules and schema live in the Android repo: `firestore.rules`, `.ai/firestore-schema.md`).
- This backend owns what must not live in a client: **AI calls, secrets, quota enforcement, system prompts, domain logic** (week planning, shopping lists) and the **MCP server** (mounted at `/mcp` in the same FastAPI app).
- The AI proxy accepts a *purpose* (e.g. `chat`, `derive_recipe_json`), never client-supplied system prompts or model parameters.
- API requests are authenticated with a Firebase ID token plus a Firebase App Check token. `/mcp` uses OAuth access tokens issued by this backend instead, because MCP clients cannot produce App Check tokens.
- The backend uses the Firebase Admin SDK, which **bypasses security rules**, so ownership checks must be enforced in backend code.

## Commands

```bash
uv sync                        # install dependencies (creates .venv)
uv run pytest                  # tests (Firestore tests are skipped without the emulator)
uv run ruff check . && uv run ruff format --check .   # lint and format check
uv run ruff format .           # format
uv run pyright                 # type check (strict for src/)
uv run uvicorn chef_backend.main:app --reload --port 8080       # run the API and MCP server
uv run uvicorn chef_backend.web.main:app --reload --port 8081   # run the recipe pages
```

All tests including Firestore, as in CI (needs Node and Java 11 or later):

```bash
npx firebase-tools@13.35.1 emulators:exec --only firestore --project demo-chef-backend "uv run pytest"
```

Before calling a change done, run the tests, lint, format check and type check. If Firestore code changed, run the emulator tests too, or say that they were skipped.

The tool evaluations (`RUN_TOOL_EVALS=1 uv run pytest tests/test_tool_evals.py -v`) call a paid API: ask before running them locally. CI runs them for pull requests that touch the MCP server, the recipe code or the evaluations.

Docker is not installed locally; the image is built in CI (`docker-build` job) and later by Cloud Build.

## Layout

- `src/chef_backend/main.py`: app factory (`create_app`) and routes
- `src/chef_backend/config.py`: settings from env vars (prefix `CHEF_`)
- `src/chef_backend/auth.py`, `quota.py`, `budget.py`: request authentication, lifetime beta quota, daily usage budget
- `src/chef_backend/ai/`: AI proxy; `purposes.py` decides prompt, model and parameters per purpose
- `src/chef_backend/recipes/`: recipe reading, search and saving, shared by the HTTP API and the MCP tools; `access.py` decides who may see what
- `src/chef_backend/mcp_server/`: MCP tools, resources, prompts and the OAuth server
- `src/chef_backend/accounts/`: account deletion
- `src/chef_backend/web/`: public recipe pages, a separate app and Cloud Run service (only allowlisted recipes without sign-in, no secrets)
- `scripts/`: one-off admin scripts, run locally with ADC. Some change production data: never run them without asking
- `tests/`: pytest tests, using FastAPI `TestClient` and fakes rather than real cloud services

## Conventions to keep

- **Recipe reads for a user go through `RecipeService`**, which applies the access policy. Missing and invisible recipes must look the same to the caller (404).
- **Never expose another user's uid.** API and MCP responses use the explicit fields in `recipes/views.py`, not the stored models.
- **External services sit behind a protocol and a FastAPI dependency.** They are created lazily, and tests replace them through `app.dependency_overrides`. Add new ones to `check_production_config` in `main.py`, so missing configuration fails at startup.
- **Tests cannot reach real cloud services**: `tests/conftest.py` blocks Google credentials and non-emulator Firestore. Do not work around it; use a fake or the emulator with a `demo-*` project.
- **`web/` must not import the AI, MCP or authenticated parts of the backend**, nor their settings.
- **MCP tool names, descriptions and parameter schemas are part of the interface**: the model decides from them when to call a tool. Treat changes to them as behaviour changes, covered by the tool evaluations.
- New settings go in the relevant `config.py` and, with a placeholder, in `.env.example`.
