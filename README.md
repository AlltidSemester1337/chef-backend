# chef-backend

Backend API and MCP server for **Chef**, an AI-first personal recipe assistant.
The Android app lives in [AlltidSemester1337/chef](https://github.com/AlltidSemester1337/chef).
The [case study](https://github.com/AlltidSemester1337/chef/blob/main/docs/case-study.md) explains the main
engineering decisions, including why this backend exists and how the MCP server is tested.

**Status:** early development. The API for the Chef clients and a remote MCP server for
Claude and other MCP clients are running.

## Stack

- Python 3.13, FastAPI, uv
- Cloud Run (scale to zero), Cloud Firestore, Secret Manager
- MCP server (Streamable HTTP, stateless) via the official MCP Python SDK, with OAuth sign-in
- Tracing with OpenTelemetry/OpenInference to Langfuse (optional): metrics for every AI call, prompts and replies only for listed test accounts

## Getting started

```bash
uv sync
cp .env.example .env            # placeholders only; never commit .env
gcloud auth application-default login   # Google credentials via ADC, no key files
uv run uvicorn chef_backend.main:app --reload --port 8080
curl localhost:8080/health
```

Run checks:

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
uv run pyright
```

The Firestore tests are skipped unless the emulator is running. CI runs them; to do the same
locally (needs Node and Java 11 or later):

```bash
npx firebase-tools@13.35.1 emulators:exec --only firestore --project demo-chef-backend "uv run pytest"
```

### Tool evaluations

Unit tests show that the MCP tools work. The evaluations show that a model *uses* them
correctly: a real Claude model gets a request in Swedish, such as "Create and save a variant
of my carbonara without onion", and the test checks which tools it called, with which
arguments, and what it answered.

- **Safe to run:** the MCP server runs inside the test with synthetic recipes, so no user
  data is involved and nothing is saved for real.
- **Models vary**, so every case runs three times and most runs must pass. Where one mistake
  is too many, such as saving a recipe nobody asked to save, every run must pass.
- **In CI** they run for pull requests that touch the MCP server, the recipe code or the
  evaluations. The job stores no API key: it exchanges GitHub's short-lived identity token
  for an Anthropic access token (Workload Identity Federation).
- **Cost:** about USD 0.03 per full run with the default model, Claude Haiku 5.5.

The first runs in CI found that the model sometimes saved a recipe variant when the user had
only asked to see one. Clearer tool descriptions fixed it.

```bash
RUN_TOOL_EVALS=1 uv run pytest tests/test_tool_evals.py -v   # needs ANTHROPIC_API_KEY
```

## Account deletion

`DELETE /v1/account` deletes the caller's account and data. It needs a Firebase ID token
from a sign-in within the last five minutes (otherwise `403 recent_sign_in_required`) and an
App Check token, takes no parameters and answers `204`. In order: the public profile
(`profiles/{uid}`), the `users/{uid}` document with its subcollections, MCP codes and tokens,
daily usage counts, the user's recipes, and last the sign-in account. Shared recipes (`isFavourite`) stay without an owner; all others are
deleted with their variants, embedding and image (unless another recipe uses
the image). If a step fails it
answers `503 deletion_incomplete`, the account still exists and the call can be repeated.

The app can still write while the deletion runs, for example from another device: a profile
written after its step has passed stays behind.

Firestore access for all of this is covered by `roles/datastore.user`.

Two permissions are needed on top of `roles/datastore.user`: `firebaseauth.users.delete` for
the sign-in account, and `storage.objects.delete` on the image bucket only. Custom roles
grant each on its own:

```bash
gcloud iam roles create chefAccountDeleter --project=YOUR_PROJECT_ID \
  --title="Chef account deleter" --permissions=firebaseauth.users.delete --stage=GA
gcloud projects add-iam-policy-binding YOUR_PROJECT_ID \
  --member="serviceAccount:YOUR_SERVICE_ACCOUNT@YOUR_PROJECT_ID.iam.gserviceaccount.com" \
  --role="projects/YOUR_PROJECT_ID/roles/chefAccountDeleter"
gcloud iam roles create chefImageDeleter --project=YOUR_PROJECT_ID \
  --title="Chef image deleter" --permissions=storage.objects.delete --stage=GA
gcloud storage buckets add-iam-policy-binding gs://YOUR_BUCKET \
  --member="serviceAccount:YOUR_SERVICE_ACCOUNT@YOUR_PROJECT_ID.iam.gserviceaccount.com" \
  --role="projects/YOUR_PROJECT_ID/roles/chefImageDeleter"
```

While images move from one bucket to another, set `CHEF_STORAGE_LEGACY_BUCKET` to the other
bucket. Image URLs in both then count as ours, and deleting an account removes its images from
both. The service account needs the second role on both buckets first; without it, deleting an
account that has images fails with the `503` above. Remove the setting when the move is done.

## Connecting to the MCP server

The MCP server lives at `/mcp` on the deployed service, e.g.
`https://<your-chef-backend>/mcp`. You sign in with your Chef account (OAuth, the client
registers itself), and choose whether Claude may only read your recipes
(`recipes:read`) or also save new ones (`recipes:write`).

**Claude.ai and the Claude apps:** Settings → Connectors → Add custom connector, and enter
the `/mcp` URL. Claude opens the Chef sign-in page the first time it uses the connector.

**Claude Code:**

```bash
claude mcp add --transport http chef https://<your-chef-backend>/mcp
```

Then run `/mcp` in Claude Code and choose `chef` to sign in.

**MCP Inspector** (Node.js 20 or later), for trying tools, resources and prompts by hand:

```bash
npx @modelcontextprotocol/inspector
```

Choose transport *Streamable HTTP*, enter the `/mcp` URL and connect in *Via Proxy*
mode. *Direct* mode calls `/mcp` from the browser, which the server only allows for
origins listed in `CHEF_MCP_ALLOWED_ORIGINS` (e.g. `["http://localhost:6274"]`).

**Locally:** run the server as in *Getting started* and use `http://localhost:8080/mcp`.
Signing in needs the Firebase web app settings (`CHEF_FIREBASE_WEB_*`) and Firestore.

### Tools, resources and prompts

- **Search** your own recipes and the community's, and read any of them in full,
  including the variants saved for your own recipes.
- **Save** a recipe you created or adapted with Claude, or save a variant (e.g. vegetarian,
  for two) of one of your own recipes. Saved recipes are shared with the Chef community,
  and variants of your shared recipes are visible too. Saving needs the `recipes:write`
  scope at sign-in and has a daily limit.
- **Attach** a recipe to the conversation as a resource, so Claude has it in full.
- **Prompts:** `plan_week` plans 1–7 dinners from your recipes with a combined shopping
  list; `shopping_list` builds one shopping list for up to 10 recipes, scaled to the
  servings you need.

#### Examples

- "Which taco recipes from the community can you recommend?"
- "Create and save a variant of my pasta carbonara without onion."
- "List the names of all my quick and easy recipes."
- Run `plan_week` with "vegetarian, under 30 minutes, 2 people".

## Public recipe pages

A second, read-only web app (`chef_backend.web.main:app`) shows a few selected recipes to
anyone with the link: a start page and `/r/{recipe_id}`. It runs from the same image as the
API, as its own Cloud Run service, with no secrets, and it is built to scale to zero. The
listed recipes need no sign-in, cookies or JavaScript.

Only the ids in `CHEF_PUBLIC_RECIPE_IDS` (comma-separated, at most 12, empty by default) are
shown to everyone. Sharing a recipe in the app does **not** make it public here, so list only
recipes you have the right to publish. Signed-in users can read more, see
[Sign-in](#sign-in). Pages are cached for 5 minutes in the service and 5 in
the browser, so allow 10 minutes for an edited or deleted recipe to change.

The pages follow the look of the Android app: its colours, type, corners and spacing are CSS
variables in `web/style.css`, and the shared parts (button, field, recipe card, tabs, icons,
wave edge) are Jinja macros in `web/templates/parts.html`. The font, Figtree, is served from
`/fonts/` with its licence (`/fonts/OFL.txt`), never from another host. A font's address
carries a digest of its content and is cached for a year, so to change one, replace the file
in `web/fonts/` and deploy.

| Variable | Meaning |
| --- | --- |
| `CHEF_GCP_PROJECT_ID` | The project with Firestore |
| `CHEF_STORAGE_BUCKET` | Only images in this bucket are shown; unset shows none |
| `CHEF_PUBLIC_RECIPE_IDS` | The public recipes, in start page order |
| `CHEF_FIREBASE_WEB_API_KEY` | Firebase web app's API key (public); turns sign-in on |
| `CHEF_FIREBASE_WEB_APP_ID` | Firebase web app id (public); turns sign-in on |
| `CHEF_WEB_ACCOUNT_CREATION` | `true` adds [account creation](#accounts); off by default, needs sign-in |

Locally: `uv run uvicorn chef_backend.web.main:app --port 8081` (same `.env` as the API).

### Deploy

Once: a service account that can only read Firestore. The role covers the whole database
(IAM cannot limit it to some documents); without sign-in the code reads only the listed
recipes.

```bash
gcloud iam service-accounts create chef-web --project=YOUR_PROJECT_ID
gcloud projects add-iam-policy-binding YOUR_PROJECT_ID \
  --member="serviceAccount:chef-web@YOUR_PROJECT_ID.iam.gserviceaccount.com" \
  --role="roles/datastore.viewer" --condition=None
```

Build the image and deploy it. The first deploy sets everything; later ones only need
`--image`, which keeps the settings.

```bash
IMAGE=europe-north2-docker.pkg.dev/YOUR_PROJECT_ID/YOUR_REPOSITORY/chef-web:$(git rev-parse --short HEAD)
gcloud builds submit --project=YOUR_PROJECT_ID --tag="$IMAGE" .
gcloud run deploy chef-web --project=YOUR_PROJECT_ID --region=europe-north1 \
  --image="$IMAGE" \
  --command=uvicorn --args=chef_backend.web.main:app,--host,0.0.0.0,--port,8080 \
  --service-account=chef-web@YOUR_PROJECT_ID.iam.gserviceaccount.com \
  --allow-unauthenticated \
  --min=0 --max=1 --min-instances=0 --max-instances=1 \
  --memory=512Mi --cpu=1 --cpu-throttling --timeout=30 --concurrency=40 \
  --set-env-vars="^;^CHEF_ENVIRONMENT=prod;CHEF_GCP_PROJECT_ID=YOUR_PROJECT_ID;CHEF_STORAGE_BUCKET=YOUR_BUCKET;CHEF_PUBLIC_RECIPE_IDS=RECIPE_ID_1,RECIPE_ID_2"
```

`--cpu-throttling` is request-based billing: CPU is only billed while a request is handled.
To change the list later:

```bash
gcloud run services update chef-web --project=YOUR_PROJECT_ID --region=europe-north1 \
  --update-env-vars="^;^CHEF_PUBLIC_RECIPE_IDS=RECIPE_ID_1,RECIPE_ID_3"
```

**Check that it scales to zero:** open the service in the Cloud Run console, *Metrics* →
*Container instance count*. After the last visit the instance turns idle (not billed) and
normally disappears within about 15 minutes. If an instance stays *active* without visitors,
something keeps sending requests: look in *Logs*.

### Sign-in

With both `CHEF_FIREBASE_WEB_*` settings, `/r/{recipe_id}` also serves every other recipe to
a signed-in Chef user who may see it in the app: their own and the ones shared with the
community. Without a session every unlisted id answers with the same sign-in page, and the
database is not read. Without the settings unlisted ids are not found, as before.

- Email and password with Firebase Authentication, in the browser. Anonymous accounts and
  unverified email addresses are refused.
- `/signin` signs in without a recipe link and leads to the start page, which then has a
  sign-out button. The page never takes a redirect target from the request.
- `/reset` sends Firebase's password reset email. After a sign-in with the right password on
  an unverified account, the page offers to send the verification email again.
- The session is a Firebase session cookie (`__Host-`, `HttpOnly`, `Secure`,
  `SameSite=Lax`) that lasts 24 hours. The service stores no sessions and has no secret.
- Cookies are checked against Google's public keys only, so a revoked, disabled or deleted
  account, or a copied cookie, keeps access until the cookie expires. Signing out removes
  the cookie from that browser.

Turning it on, in this order:

1. Let the service create session cookies, and nothing else in Firebase Auth:

   ```bash
   gcloud iam roles create chefWebSession --project=YOUR_PROJECT_ID \
     --title="Chef web session" --permissions=firebaseauth.users.createSession --stage=GA
   gcloud projects add-iam-policy-binding YOUR_PROJECT_ID \
     --member="serviceAccount:chef-web@YOUR_PROJECT_ID.iam.gserviceaccount.com" \
     --role="projects/YOUR_PROJECT_ID/roles/chefWebSession" --condition=None
   ```

2. In the Google Cloud console, *APIs & Services* → *Credentials*, open the browser API key
   and add `https://YOUR_WEB_HOST/*` to its website restrictions. A Cloud Run service can
   answer on two host names; add each one you share links with.
3. In the Firebase console, *Authentication* → *Settings*, check that *Email enumeration
   protection* is on.
4. Deploy the new image (above), then add the settings:

   ```bash
   gcloud run services update chef-web --project=YOUR_PROJECT_ID --region=europe-north1 \
     --update-env-vars="CHEF_FIREBASE_WEB_API_KEY=YOUR_WEB_API_KEY,CHEF_FIREBASE_WEB_APP_ID=YOUR_WEB_APP_ID"
   ```

5. Open a shared, unlisted recipe in a private window: sign in, check that it shows, sign
   out, and check that the sign-in page comes back.

To turn it off again:

```bash
gcloud run services update chef-web --project=YOUR_PROJECT_ID --region=europe-north1 \
  --remove-env-vars=CHEF_FIREBASE_WEB_API_KEY,CHEF_FIREBASE_WEB_APP_ID
```

That takes effect for existing sessions too. The role binding and the key restriction can
then be removed. To go back to an earlier image instead, move the traffic to the previous
revision with `gcloud run services update-traffic`.

### Accounts

With `CHEF_WEB_ACCOUNT_CREATION=true` there is also `/signup`, linked from the start page and
the sign-in pages. The browser creates the account with Firebase Auth, which emails a
verification link; the visitor opens it, comes back and signs in. Nothing is stored by this
service.

**What the pages hide.** Creating an account and resetting a password answer the same whether
or not the address has an account, and a failed sign-in does not say which part was wrong.

**What they do not hide.** The pages call Firebase Auth from the browser with the public web
API key, so anyone can call the same API directly. Its sign-up method answers `EMAIL_EXISTS`
for an address that has an account, also with *email enumeration protection* on
([documentation](https://cloud.google.com/identity-platform/docs/admin/email-enumeration-protection)).
For the same reason the switch hides the web page only: it does not change who can create an
account in the Firebase project.

Before turning it on:

1. Update the privacy policy to cover accounts created on the web.
2. Turn [sign-in](#sign-in) on, and check that *Email enumeration protection* is on.
3. In the Google Cloud console, check that the website restrictions of the browser API key
   include `https://YOUR_PROJECT_ID.firebaseapp.com/*` as well as the web host: the links in
   Firebase's emails open pages on that domain.
4. In the Firebase console, *Authentication* → *Templates*, check the sender name and text of
   the verification and password reset emails. The pages ask for them in English.
5. `gcloud run services update chef-web --project=YOUR_PROJECT_ID --region=europe-north1
   --update-env-vars=CHEF_WEB_ACCOUNT_CREATION=true`

To turn it off again, remove the variable with `--remove-env-vars=CHEF_WEB_ACCOUNT_CREATION`.

### Running against the Auth emulator

For local runs and tests without a Firebase project (needs Node and Java 11 or later). With
`FIREBASE_AUTH_EMULATOR_HOST` set, the pages and the service use the emulator; emails are not
sent, their links are printed in the emulator's output. The recipe pages refuse to start with it
when `CHEF_ENVIRONMENT` is `prod`. Set it in the shell, not in `.env`.

```bash
npx firebase-tools@13.35.1 emulators:start --only auth --project demo-chef-backend
```

```bash
FIREBASE_AUTH_EMULATOR_HOST=127.0.0.1:9099 CHEF_GCP_PROJECT_ID=demo-chef-backend \
  CHEF_FIREBASE_WEB_API_KEY=fake-api-key CHEF_FIREBASE_WEB_APP_ID=1:123:web:abc \
  CHEF_WEB_ACCOUNT_CREATION=true CHEF_PUBLIC_RECIPE_IDS= \
  uv run uvicorn chef_backend.web.main:app --port 8081
```

Then open `http://localhost:8081/`. Recipe pages also need the Firestore emulator. The tests
of the account flows are skipped unless the variable is set:

```bash
FIREBASE_AUTH_EMULATOR_HOST=127.0.0.1:9099 uv run pytest tests/test_web_auth_emulator.py
```

## Security

No secrets or private configuration are stored in this repository. Secrets are kept in
Google Secret Manager and Google APIs are reached via Application Default Credentials.
CI runs [gitleaks](https://github.com/gitleaks/gitleaks) on every push.

## AI transparency

Recipe images are generated by an AI model. Every image the backend stores says so in
machine-readable form: XMP metadata with the IPTC property `DigitalSourceType` set to
[`trainedAlgorithmicMedia`](https://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia).

Recipes and variants saved through the MCP server are stored with `aiGenerated: true`, and the
API and the MCP tools return `aiGenerated` and `aiModel` for every recipe. `null` means that the
origin is unknown, for example for older recipes.

## Releases
1.0-alpha: Backend API replacing direct integration from Android app, first MVP MCP server release, simple read MCP server read tools for recipes

## Demos / how to use

[youtube demos](https://www.youtube.com/playlist?list=PL3z3ETRVg-c4teb_hZ8OzLwx7ySJKoB1Q)


## License

Apache-2.0
