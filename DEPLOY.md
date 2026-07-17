# Deploying AI Orchestra online (use it anywhere, including your phone)

The app now has: password login, mobile layout, and PWA install support.
Recommended host: **Render.com** (free tier works; Railway/Fly.io also fine).

## 1. Push to GitHub

Create a **private** repo (e.g. `ai-orchestra`) and push all files.
`.gitignore` already excludes `.env` and your chat store — never commit keys.

## 2. Create the service on Render

1. render.com → New → Web Service → connect the repo.
2. Runtime: Python. Build command: `pip install -r requirements.txt`
3. Start command: `gunicorn app:app --bind 0.0.0.0:$PORT --timeout 300`
4. Environment variables (Settings → Environment):
   - `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `TOGETHER_API_KEY`, `GOOGLE_API_KEY`
   - `ACCESS_PASSWORD` — the password you will type on your phone (required!)
   - `SECRET_KEY` — any long random string
5. Deploy. You get `https://ai-orchestra-xxxx.onrender.com`.

## 3. Connect ai.farashah.dev

1. Render service → Settings → Custom Domains → add `ai.farashah.dev`.
2. In your DNS (where farashah.dev is managed): add a CNAME record
   `ai` → the onrender.com hostname Render shows you.
3. Wait for the certificate — then https://ai.farashah.dev opens your Orchestra.

## 4. Phone

Open the URL in Chrome/Safari on your phone, sign in, then
"Add to Home Screen" — it installs like an app (PWA), full screen.

## Notes

- Never expose the app without `ACCESS_PASSWORD` — your API keys pay for every request.
- Chat history (`orchestra_store.json`) lives on the server disk. On Render free tier
  the disk is ephemeral — history resets on redeploy. Add a Render Disk (paid) or a
  small database later if you want it permanent.
- "Project folder" attachments only see files on the server, not your PC. For local
  files, keep running it locally too — both can run at the same time.
