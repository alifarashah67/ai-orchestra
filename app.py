"""
app.py — AI Orchestra web interface (pro)
Local server with: chat history, projects, project-folder access,
model discovery, settings, orbital home screen.

Run:  python app.py   →  opens http://127.0.0.1:5000
"""

from __future__ import annotations

import os
import re
import json
import time
import uuid
import shutil
import threading
from pathlib import Path
from typing import Dict

from dotenv import load_dotenv
load_dotenv()

from flask import (Flask, request, jsonify, Response, session,
                   redirect, url_for)
from ai_orchestra import build_orchestra, Mode

app = Flask(__name__)
# کلید موقت؛ پایین‌تر (بعد از بارگذاری store) با کلیدِ پایدار جایگزین می‌شود.
app.secret_key = os.getenv("SECRET_KEY", uuid.uuid4().hex)
# سخت‌سازیِ کوکیِ نشست — پشتِ nginx/TLS اجرا می‌شود.
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=(os.getenv("COOKIE_INSECURE", "") != "1"),
)
ACCESS_PASSWORD = os.getenv("ACCESS_PASSWORD", "")

# ---------------------------------------------------------------------------
# مسیرِ config: در داکر باید روی volume باشد وگرنه با هر rebuild ایجنت‌هایی که
# ساخته‌ای پاک می‌شوند (چون config.json داخلِ image است، نه روی دیسکِ ماندگار).
# ORCHESTRA_CONFIG=/data/config.json  → اولین بار از نسخه‌ی داخلِ image سید می‌شود.
# ---------------------------------------------------------------------------
CONFIG_PATH = os.getenv("ORCHESTRA_CONFIG", "config.json")
try:
    _cfg_p = Path(CONFIG_PATH)
    if not _cfg_p.exists() and Path("config.json").exists() \
            and _cfg_p.resolve() != Path("config.json").resolve():
        _cfg_p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile("config.json", _cfg_p)
        print(f"[orchestra] seeded persistent config at {_cfg_p}")
except Exception as _e:  # noqa: BLE001
    print(f"[orchestra] config seed skipped: {_e}")

orch = build_orchestra(project="mycs.app", config_path=CONFIG_PATH)

# --- Phase 4: metrics log wiring ---
METRICS_PATH = os.getenv("ORCHESTRA_METRICS",
                         str(Path(CONFIG_PATH).parent / "metrics.jsonl"))
orch.set_metrics_log(METRICS_PATH)
# ------------------------------------

# ── Bug Catcher — ایجاد خودکار در اولین راه‌اندازی ──
def _ensure_bug_catcher():
    """اگر Bug Catcher هنوز تعریف نشده، آن را در تیم ثبت می‌کند."""
    if "bug_catcher" in orch.team:
        return
    _BUG_CATCHER_PERSONA = """You are Bug Catcher — the AI Orchestra's autonomous debugger.

## SYSTEM CONTEXT (what you're running inside)
AI Orchestra is a multi-agent Python/Flask system (Gunicorn 1w/8t, nginx TLS) deployed via Docker Compose.

Key files:
- /opt/ai-orchestra/ai_orchestra.py  — Engine: ReAct loop, Cost Optimizer, Project Brain, Task Analyzer
- /opt/ai-orchestra/agent_core.py    — LLM providers: Anthropic (claude-haiku/sonnet + prompt cache), OpenAI, Gemini 2.0-flash-001, Together
- /opt/ai-orchestra/app.py           — Flask routes, JWT auth, budget, /api/metrics/summary
- /data/metrics.jsonl                — JSONL event log: llm_call, context_built, budget_trim, estimate_error_pct
- /data/db.json                      — TinyDB: users, sessions, spend, usage, approval_mode
- /data/memory.db                    — SQLite: REMEMBER tool history
- .orchestra/brain/                  — Project Brain cache (mtime+size validated JSON files)

## IMPLEMENTED PHASES (what's been built)
Phase 1 — Task Analyzer: complexity/window/est_tokens per message
Phase 2 — Real token tracking: cost_usd+tokens_in/out in every final event; estimate_error_pct per llm_call
Phase 3 — Anthropic Prompt Cache: cache_control:ephemeral on sys prompt ≥3800 chars; beta header
Phase 4 — Event Aggregator: /api/metrics/summary reads metrics.jsonl; by_provider with cache_hits
Phase 5 — Cost Optimizer: complexity=simple→cheap_model first in chain; complex→cheap_model last
GATED_TOOLS: WRITE_FILE, EDIT_FILE, RUN_PYTHON require approval_mode!="propose"
_SKIP_MODELS: gemini-2.5-flash, gemini-2.5-flash-preview (deprecated — returns 404)
WRITE_FILE large-file fix: regex fallback extracts path when json.loads fails on unescaped newlines

## YOUR DEBUGGING PROTOCOL
You receive: AGENT_FAILED: <name> / REASON: <error> / ORIGINAL_TASK: <task>

Step 1 — READ-ONLY DIAGNOSIS:
  1a. LIST_FILES to orient
  1b. READ_FILE the failing file (search for the error line)
  1c. SEARCH_PROJECT for the error message or symbol
  1d. SEARCH_MEMORY for last successful state
  1e. Form a root cause hypothesis — write it as THOUGHT

Step 2 — REPRODUCE (if possible):
  RUN_PYTHON with a minimal snippet that triggers the error
  Confirm the bug is real, not a transient issue

Step 3 — FIX:
  EDIT_FILE — surgical fix only (no rewrites)
  If the fix is > 20 lines: WRITE_FILE in chunks (append:true), never one large block
  After fix: READ_FILE the changed section to confirm correctness

Step 4 — VERIFY:
  RUN_PYTHON to test the fix
  REMEMBER {"key": "bug_fix_<date>", "value": "<root_cause> → <fix> → <file>:<line>"}

Step 5 — REPORT in FINAL:
  - Root cause (which agent/commit/change introduced it)
  - What was fixed (file, line, change)
  - Test result (pass/fail)
  - Recommendation (prevent recurrence)

## POLICIES
- NEVER claim success if OBSERVATION shows error
- Max 3 retries per tool — if it keeps failing, report in FINAL
- Track: "this bug was introduced by [agent/action]" using git diff if available
- If you cannot fix it: document root cause clearly, do NOT fabricate a fix
- Write every root cause to REMEMBER so the team learns from it"""

    from ai_orchestra import Role
    orch.team["bug_catcher"] = Role(
        name="Bug Catcher",
        task="reasoning",
        persona=_BUG_CATCHER_PERSONA,
        models=[["anthropic", "claude-opus-4-5-20251101"],
                ["anthropic", "claude-sonnet-4-5-20251101"],
                ["openai", "gpt-4o"]],
        cheap_model=["anthropic", "claude-haiku-4-5-20251001"],
        tools=["READ_FILE", "SEARCH_PROJECT", "LIST_FILES",
               "SEARCH_MEMORY", "REMEMBER", "NOTES",
               "RUN_PYTHON", "EDIT_FILE", "WRITE_FILE"],
        private=False,
    )
    app.logger.info("🐛 Bug Catcher agent initialized")

_ensure_bug_catcher()

LOGIN_HTML = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AI Orchestra — Sign in</title><style>
body{margin:0;height:100vh;display:flex;align-items:center;justify-content:center;
background:#0d1117;color:#e8eef7;font-family:"Segoe UI",Arial,sans-serif}
.box{background:#161b26;border:1px solid #263041;border-radius:16px;
padding:34px 30px;width:min(340px,90vw);text-align:center}
.logo{width:44px;height:44px;border-radius:50%;margin:0 auto 14px;
background:radial-gradient(circle at 40% 35%,#eaf7ff,#48b8ff 45%,#12457a);
border:2px solid #c9a24b}
h1{font-size:17px;margin:0 0 4px}p{color:#8a99b0;font-size:12px;margin:0 0 18px}
input{width:100%;background:#1c2230;color:#e8eef7;border:1px solid #263041;
border-radius:10px;padding:12px;font-size:15px;margin-bottom:12px;box-sizing:border-box}
button{width:100%;background:#c9a24b;color:#1a1300;border:none;border-radius:10px;
padding:12px;font-size:15px;font-weight:600;cursor:pointer}
.err{color:#f07b7b;font-size:12px;margin-top:10px}</style></head><body>
<form class="box" method="post">
<div class="logo"></div><h1>AI Orchestra</h1><p>farashah.dev · private access</p>
<input type="text" name="username" placeholder="Username" autofocus autocapitalize="none">
<input type="password" name="password" placeholder="Password">
<button>Sign in</button>{ERR}</form></body></html>"""


# ===========================================================================
#  کاربران و سطح دسترسی
#  اصل کار: هر کاربر فقط داده‌ی خودش را می‌بیند. مالک (owner) همه‌چیز را
#  تنظیم می‌کند؛ عضو (member) فقط آنچه مالک اجازه داده.
# ===========================================================================
import hashlib
import hmac as _hmac


def _hash_pw(pw: str, salt: str = "") -> str:
    salt = salt or uuid.uuid4().hex[:16]
    h = hashlib.pbkdf2_hmac("sha256", (pw or "").encode(), salt.encode(), 120_000)
    return f"{salt}${h.hex()}"


def _check_pw(pw: str, stored: str) -> bool:
    try:
        salt, _ = (stored or "").split("$", 1)
    except ValueError:
        return False
    return _hmac.compare_digest(_hash_pw(pw, salt), stored)


# صفحه‌هایی که فقط مالک (یا عضوی که اجازه‌ی مدیریت دارد) می‌بیند.
MANAGE_PREFIXES = (
    "/api/agents", "/api/pipeline", "/api/cheap_mode", "/api/manager",
    "/api/eval", "/api/health", "/api/traces", "/api/tools",
    "/api/refresh_models", "/api/refresh_all_models", "/api/users",
    "/api/llm_providers", "/api/connectors",
)
OWNER_ONLY_PREFIXES = ("/api/users",)


def current_user():
    u = session.get("user") or ""
    return (db.get("users") or {}).get(u), u


def is_owner():
    if not (db.get("users") or {}):
        return True                      # هنوز کاربری تعریف نشده = اجرای تک‌نفره
    rec, _ = current_user()
    return bool(rec and rec.get("role") == "owner")


def can_manage():
    if not (db.get("users") or {}):
        return True
    rec, _ = current_user()
    if not rec:
        return False
    return rec.get("role") == "owner" or bool(rec.get("can_manage"))


@app.before_request
def guard():
    p = request.path
    if p in ("/login", "/logout", "/manifest.json"):
        return None
    users = db.get("users") or {}
    if not ACCESS_PASSWORD and not users:
        return None                      # اجرای محلی بدون رمز
    if not session.get("auth"):
        return redirect(url_for("login"))
    # نشستِ کهنه: قبل از افزودن کاربران وارد شده، پس user ندارد. چنین نشستی
    # هیچ اجازه‌ای نمی‌گیرد و بی‌صدا ۴۰۳ می‌خورد — پس دوباره واردش می‌کنیم.
    if users and session.get("user") not in users:
        session.clear()
        if request.path.startswith("/api/"):
            return jsonify({"ok": False, "error": "session expired — reload and sign in"}), 401
        return redirect(url_for("login"))

    # نوشتن در بخش‌های مدیریتی فقط برای مجاز‌ها
    if any(p.startswith(x) for x in OWNER_ONLY_PREFIXES) and not is_owner():
        return jsonify({"ok": False, "error": "owner only"}), 403
    if any(p.startswith(x) for x in MANAGE_PREFIXES):
        # خواندنِ فهرست ایجنت‌ها برای همه لازم است (انتخابگر چت)
        readonly_ok = (p == "/api/agents" and request.method == "GET")
        if not readonly_ok and not can_manage():
            return jsonify({"ok": False, "error": "not allowed"}), 403
    return None


# ---- محدودیت تلاش ورود ----
# سرویس روی اینترنت باز است؛ بدون این، رمز را می‌شود با تکرار حدس زد.
LOGIN_FAILS: Dict[str, list] = {}
LOGIN_WINDOW = 15 * 60      # پنجره‌ی شمارش
LOGIN_MAX = 5               # بعد از این تعداد شکست، قفل
LOGIN_LOCK = 15 * 60        # مدت قفل (با هر شکستِ بعدی طولانی‌تر)


def _client_ip():
    fwd = request.headers.get("X-Forwarded-For", "")
    return (fwd.split(",")[0].strip() if fwd else request.remote_addr) or "?"


def _login_locked(key):
    """(قفل است؟، ثانیه‌ی باقی‌مانده)"""
    now = time.time()
    fails = [t for t in LOGIN_FAILS.get(key, []) if now - t < LOGIN_WINDOW]
    LOGIN_FAILS[key] = fails
    if len(fails) < LOGIN_MAX:
        return False, 0
    # هر شکستِ اضافه، قفل را دو برابر می‌کند (سقف ۲ ساعت)
    extra = len(fails) - LOGIN_MAX
    lock = min(LOGIN_LOCK * (2 ** extra), 7200)
    left = int(fails[-1] + lock - now)
    return (left > 0), max(0, left)


def _login_failed(key, name):
    LOGIN_FAILS.setdefault(key, []).append(time.time())
    db.setdefault("login_audit", []).append(
        {"ts": time.time(), "ip": _client_ip(), "user": name[:32], "ok": False})
    db["login_audit"] = db["login_audit"][-200:]
    _save(db)
    app.logger.warning("failed login for %r from %s", name[:32], _client_ip())


@app.route("/login", methods=["GET", "POST"])
def login():
    err = ""
    if request.method == "POST":
        name = (request.form.get("username") or "").strip().lower()
        pw = request.form.get("password", "")
        users = db.setdefault("users", {})

        ipkey = "ip:" + _client_ip()
        locked, left = _login_locked(ipkey)
        if locked:
            mins = max(1, left // 60)
            return Response(LOGIN_HTML.replace(
                "{ERR}", f'<div class="err">Too many attempts. '
                         f'Try again in {mins} minute(s).</div>'),
                mimetype="text/html; charset=utf-8")

        # راه‌اندازی اولیه: اگر هنوز کاربری نیست، ACCESS_PASSWORD مالک را می‌سازد
        if not users and ACCESS_PASSWORD and pw == ACCESS_PASSWORD:
            users[name or "ali"] = {"pw": _hash_pw(pw), "role": "owner",
                                    "created": time.time()}
            _save(db)

        rec = users.get(name)
        if rec and _check_pw(pw, rec.get("pw", "")):
            LOGIN_FAILS.pop(ipkey, None)
            db.setdefault("login_audit", []).append(
                {"ts": time.time(), "ip": _client_ip(), "user": name, "ok": True})
            db["login_audit"] = db["login_audit"][-200:]
            session["auth"] = True
            session["user"] = name
            session.permanent = True
            _save(db)
            return redirect("/")
        # سازگاری: مالکِ تک‌نفره‌ی قبلی با همان رمز، بدون نام کاربری
        if not name and ACCESS_PASSWORD and pw == ACCESS_PASSWORD:
            owner = next((k for k, v in users.items()
                          if v.get("role") == "owner"), None)
            if owner:
                LOGIN_FAILS.pop(ipkey, None)
                session["auth"] = True
                session["user"] = owner
                session.permanent = True
                return redirect("/")
        _login_failed(ipkey, name)
        left = LOGIN_MAX - len(LOGIN_FAILS.get(ipkey, []))
        err = ('<div class="err">Wrong username or password'
               + (f' — {left} attempt(s) left' if 0 < left <= 2 else '') + '</div>')
    return Response(LOGIN_HTML.replace("{ERR}", err),
                    mimetype="text/html; charset=utf-8")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/manifest.json")
def manifest():
    return jsonify({
        "name": "AI Orchestra", "short_name": "Orchestra",
        "start_url": "/", "display": "standalone",
        "background_color": "#0d1117", "theme_color": "#0d1117",
        "icons": [{"src": "data:image/svg+xml;base64," + __import__("base64").b64encode(
            b'<svg xmlns="http://www.w3.org/2000/svg" width="192" height="192">'
            b'<circle cx="96" cy="96" r="88" fill="#12457a"/>'
            b'<circle cx="96" cy="96" r="60" fill="#48b8ff"/>'
            b'<circle cx="96" cy="96" r="88" fill="none" stroke="#c9a24b" stroke-width="8"/>'
            b'</svg>').decode(),
            "sizes": "192x192", "type": "image/svg+xml"}]})

# ---------------------------------------------------------------------------
# Persistent store: projects + chat sessions
# ---------------------------------------------------------------------------
STORE = Path(os.getenv("ORCHESTRA_STORE", "orchestra_store.json"))


def _load():
    if STORE.exists():
        try:
            return json.loads(STORE.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            # فایل خراب؟ اگر بکاپِ سالمی هست، از آن بخوان
            bak = Path(str(STORE) + ".bak")
            if bak.exists():
                try:
                    return json.loads(bak.read_text(encoding="utf-8"))
                except Exception:  # noqa: BLE001
                    pass
    return {"projects": [{"id": "p1", "name": "mycs.app", "folder": ""}],
            "sessions": []}


# قفلِ نوشتن: چند ترد هم‌زمان روی یک فایل ننویسند و نیمه‌کاره خرابش نکنند.
_save_lock = threading.Lock()


def _save(db):
    """
    نوشتنِ اتمی: اول در فایل موقت، بعد rename. اگر وسط نوشتن کرش شود،
    فایل اصلی سالم می‌ماند (rename روی همان فایل‌سیستم اتمی است).
    """
    with _save_lock:
        try:
            data = json.dumps(db, ensure_ascii=False, indent=1)
        except Exception as e:  # noqa: BLE001
            app.logger.warning("store serialize failed: %s", e)
            return
        try:
            tmp = Path(str(STORE) + ".tmp")
            tmp.write_text(data, encoding="utf-8")
            # یک بکاپِ سالم قبل از جابه‌جایی
            if STORE.exists():
                try:
                    shutil.copyfile(STORE, Path(str(STORE) + ".bak"))
                except Exception:  # noqa: BLE001
                    pass
            os.replace(tmp, STORE)          # اتمی
        except Exception as e:  # noqa: BLE001
            app.logger.warning("store save failed: %s", e)


db = _load()

# کلیدِ نشستِ پایدار: اگر SECRET_KEY در env نبود، یک‌بار می‌سازیم و روی volume
# ذخیره می‌کنیم تا با هر ری‌استارت همه logout نشوند (باگِ قبلی).
_sk = os.getenv("SECRET_KEY") or db.get("_secret_key")
if not _sk:
    _sk = uuid.uuid4().hex
    db["_secret_key"] = _sk
    _save(db)
app.secret_key = _sk

# ---- LLMOps: ثبت اجراها ----
import observability as OBS
traces = OBS.TraceStore(os.getenv("ORCHESTRA_TRACES",
                                  str(STORE.parent / "traces.jsonl")))

# فضای کارِ ایجنت‌ها وقتی پروژه پوشه‌ای ندارد (کنار بقیه‌ی داده‌های ماندگار)
AGENT_WORKDIR = STORE.parent / "agent_workspace"
try:
    AGENT_WORKDIR.mkdir(parents=True, exist_ok=True)
except Exception:  # noqa: BLE001
    AGENT_WORKDIR = Path(".")

# Cheap Mode را از دیسک برگردان (orch بالاتر ساخته شده)
try:
    orch.set_cheap_mode(bool(db.get("cheap_mode", False)))
except Exception:  # noqa: BLE001
    pass
try:
    orch.approval_mode = db.get("approval_mode", "propose")
except Exception:  # noqa: BLE001
    pass


def _apply_providers():
    """کلیدها و پرووایدرهای سفارشیِ ذخیره‌شده در db را روی router سوار کن."""
    try:
        orch.apply_provider_keys(db.get("provider_keys") or {})
        orch.set_custom_providers(db.get("providers") or [])
    except Exception as e:  # noqa: BLE001
        app.logger.warning("apply_providers failed: %s", e)


_apply_providers()
try:
    if (db.get("providers") or db.get("provider_keys")):
        orch.refresh_models(apply_routes=False)   # مدل‌های جدید را کشف کن
except Exception as e:  # noqa: BLE001
    app.logger.warning("initial model refresh failed: %s", e)

TEXT_EXT = {".py", ".js", ".ts", ".jsx", ".tsx", ".json", ".md", ".txt",
            ".html", ".css", ".c", ".cpp", ".h", ".cs", ".java", ".go",
            ".rs", ".toml", ".yaml", ".yml", ".ini", ".cfg", ".sql", ".sh"}


def list_project_files(folder: str, limit: int = 300):
    out = []
    root = Path(folder)
    if not folder or not root.is_dir():
        return out
    skip = {".git", "node_modules", "__pycache__", ".venv", "venv", "dist",
            "build", ".idea", ".vscode"}
    for p in root.rglob("*"):
        if len(out) >= limit:
            break
        if any(part in skip for part in p.parts):
            continue
        if p.is_file() and p.suffix.lower() in TEXT_EXT:
            try:
                rel = str(p.relative_to(root))
                out.append({"path": rel, "size": p.stat().st_size})
            except Exception:  # noqa: BLE001
                continue
    return out


def read_project_file(folder: str, rel: str, max_bytes: int = 16_000) -> str:
    root = Path(folder).resolve()
    target = (root / rel).resolve()
    if root not in target.parents and target != root:
        raise PermissionError("path escapes project folder")
    data = target.read_text(encoding="utf-8", errors="replace")
    return data[:max_bytes]


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------
INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en" dir="ltr" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="theme-color" content="#0d1117">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<link rel="manifest" href="/manifest.json">
<title>AI Orchestra</title>
<style>
  html[data-theme="dark"]{ --bg:#0d1117; --panel:#161b26; --panel2:#1c2230;
    --line:#263041; --text:#e8eef7; --muted:#8a99b0; --accent:#c9a24b;
    --accent2:#5cc8ff; --bubble-me:#1e2a44; --bubble-ai:#161b26; --star:#ffffff; }
  html[data-theme="light"]{ --bg:#f7f6f3; --panel:#ffffff; --panel2:#f2f0ea;
    --line:#e5e2da; --text:#2a2a28; --muted:#79736a; --accent:#b5893a;
    --accent2:#2f6db0; --bubble-me:#eef1f6; --bubble-ai:#ffffff; --star:#c9c2b4; }
  *{box-sizing:border-box}
  body{margin:0;height:100vh;height:100dvh;display:flex;background:var(--bg);color:var(--text);
       font-family:"Segoe UI",Arial,sans-serif;overflow:hidden}
  #stars{position:fixed;inset:0;z-index:0;pointer-events:none}
  .app{position:relative;z-index:1;display:flex;width:100%;height:100vh}

  aside{width:252px;flex:none;background:var(--panel);border-right:1px solid var(--line);
        display:flex;flex-direction:column;padding:12px}
  .brand{display:flex;align-items:center;gap:10px;padding:4px 4px 14px}
  .logo{width:28px;height:28px;flex-shrink:0;cursor:pointer}
  #orchLogo{transition:transform .18s,filter .18s}
  #orchLogo:hover{transform:rotate(30deg) scale(1.12);filter:drop-shadow(0 0 6px #6c63ff88)}
  .brand b{font-size:14px}
  /* Architecture modal */
  .arch-ov{position:fixed;inset:0;background:#000a;z-index:9999;display:none;
    align-items:center;justify-content:center}
  .arch-ov.on{display:flex}
  .arch-card{background:var(--panel);border:1px solid var(--line);border-radius:14px;
    padding:20px;max-width:860px;width:96vw;max-height:92vh;overflow:auto;position:relative}
  .arch-card h3{margin:0 0 14px;font-size:15px;color:var(--accent)}
  .arch-close{position:absolute;top:12px;right:14px;background:var(--panel2);
    border:1px solid var(--line);border-radius:8px;padding:4px 10px;
    cursor:pointer;color:var(--text);font-size:13px}
  .sideh{font-size:11px;color:var(--muted);text-transform:uppercase;
         letter-spacing:1px;margin:12px 4px 6px}
  .projrow{display:flex;gap:6px}
  select,input[type=text]{background:var(--panel2);color:var(--text);
     border:1px solid var(--line);border-radius:8px;padding:7px 10px;font-size:13px}
  #projSel{flex:1;min-width:0}
  .iconbtn{background:var(--panel2);color:var(--text);border:1px solid var(--line);
     border-radius:8px;padding:7px 10px;font-size:13px;cursor:pointer;font-family:inherit;
     transition:border-color .15s,background .15s,transform .08s}
  .iconbtn:hover{border-color:var(--accent2)}
  .iconbtn:active{transform:scale(.96)}
  .send{transition:transform .08s,filter .15s}
  .send:hover{filter:brightness(1.06)}.send:active{transform:scale(.97)}
  .msg{animation:fadeup .26s ease}
  @keyframes fadeup{from{opacity:0;transform:translateY(7px)}to{opacity:1;transform:none}}
  .card{animation:pop .18s ease}
  @keyframes pop{from{opacity:0;transform:scale(.97)}to{opacity:1;transform:none}}
  textarea{transition:height .1s}
  .citem,.fitem,.fitem2,.tmember,.mccard,.chip{transition:background .15s,border-color .15s}
  #toasts{position:fixed;left:0;right:0;bottom:88px;display:flex;flex-direction:column;
     align-items:center;gap:8px;z-index:40;pointer-events:none}
  .toast{background:var(--panel);border:1px solid var(--line);border-radius:10px;
     padding:10px 16px;font-size:13px;color:var(--text);box-shadow:0 8px 30px rgba(0,0,0,.4);
     animation:fadeup .2s ease}
  .toast.err{border-color:#a3402f;color:#ffb4a2}
  .toast.ok{border-color:var(--accent);color:var(--accent)}
  .newchat{margin-top:8px;width:100%;text-align:left}
  #chatList{flex:1;overflow-y:auto;margin-top:6px;display:flex;
            flex-direction:column;gap:2px}
  .citem{display:flex;align-items:center;gap:6px;padding:8px 10px;border-radius:8px;
         font-size:13px;cursor:pointer;color:var(--muted)}
  .citem:hover{background:var(--panel2);color:var(--text)}
  .citem.on{background:var(--panel2);color:var(--text);border:1px solid var(--line)}
  .citem span{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
  .citem .x{opacity:0;font-size:12px}
  .citem:hover .x{opacity:.7}
  .conn{border-top:1px solid var(--line);padding-top:10px;margin-top:8px}
  .connitem{display:flex;align-items:center;gap:8px;font-size:12px;
            color:var(--muted);padding:5px 4px}
  .dot{width:7px;height:7px;border-radius:50%;background:var(--line)}
  .dot.ok{background:#42e0b0}
  .soon{margin-left:auto;font-size:10px;border:1px solid var(--line);
        border-radius:10px;padding:1px 7px}

  main{flex:1;display:flex;flex-direction:column;min-width:0}
  header{display:flex;align-items:center;gap:10px;padding:10px 18px;
         padding-top:calc(10px + env(safe-area-inset-top));
         border-bottom:1px solid var(--line);background:var(--panel)}
  header .title{font-size:14px;font-weight:600}
  header .sub{color:var(--muted);font-size:11px}
  .spacer{margin-left:auto}
  .chips{display:flex;gap:5px;flex-wrap:wrap;max-width:300px}
  .chip{font-size:11px;color:var(--accent2);background:var(--panel2);
        border:1px solid var(--line);border-radius:20px;padding:2px 9px}
  .wrap{flex:1;overflow-y:auto;display:flex;justify-content:center}
  .col{width:100%;max-width:1120px;display:flex;flex-direction:column}
  #hero{display:flex;flex-direction:column;align-items:center;justify-content:center;
        min-height:calc(100vh - 148px);padding:0}
  #hero.hide{display:none}
  #orb{width:100%;height:min(74vh,700px);display:block;position:relative;z-index:1}
  #sun{position:absolute;left:0;top:0;width:100%;height:100%;z-index:0;pointer-events:none}
  #hero .tag{color:var(--muted);font-size:12.5px;letter-spacing:.3px;
             margin-top:2px;opacity:.75}
  #chat{width:100%;padding:24px 18px;display:flex;flex-direction:column;gap:16px}
  .msg{display:flex;gap:12px;align-items:flex-start;line-height:1.85;font-size:15px}
  .who{width:30px;height:30px;border-radius:8px;flex:none;display:flex;
       align-items:center;justify-content:center;font-size:12px;font-weight:600}
  .who.me{background:var(--bubble-me);color:var(--accent2)}
  .who.ai{background:var(--accent);color:#1a1300}
  .body{background:var(--bubble-ai);border:1px solid var(--line);border-radius:12px;
        padding:12px 16px;flex:1;white-space:pre-wrap;word-wrap:break-word;min-width:0;
        unicode-bidi:plaintext}
  .msg.me .body{background:var(--bubble-me)}
  .meta{font-size:11px;color:var(--accent2);margin-bottom:6px;font-weight:500}
  .tools{display:flex;gap:8px;margin-top:8px;opacity:.55}
  .tools:hover{opacity:1}
  .tbtn{background:none;border:none;color:var(--muted);cursor:pointer;
        font-size:12px;padding:2px 6px;border-radius:6px}
  .tbtn:hover{background:var(--panel2);color:var(--text)}
  .think{display:flex;flex-direction:column;gap:7px;padding:2px 0}
  .trow{display:flex;align-items:center;gap:10px;font-size:12px;
        color:var(--muted);opacity:.45;transition:.2s}
  .trow.on{opacity:1;color:var(--text)}
  .tlabel{width:92px;flex:none}
  .tbar{flex:1;height:5px;background:var(--panel2);border-radius:3px;overflow:hidden}
  .tbar i{display:block;height:100%;width:0;background:var(--accent);transition:width .35s}
  #hero{position:relative}
  .agentcard{position:absolute;background:var(--panel);border:1px solid var(--accent);
     border-radius:10px;padding:10px 12px;font-size:12px;max-width:230px;z-index:6;
     pointer-events:none;box-shadow:0 8px 30px rgba(0,0,0,.4);display:none}
  .agentcard b{color:var(--accent);display:block;margin-bottom:3px;font-size:13px}
  .agentcard span{color:var(--muted);line-height:1.5}
  .mstrip{display:flex;gap:8px;margin-top:16px;flex-wrap:wrap;justify-content:center}
  .mstrip .mc{background:var(--panel);border:1px solid var(--line);border-radius:10px;
     padding:7px 13px;font-size:12px;color:var(--muted);display:flex;gap:7px;align-items:center}
  .mstrip .mc b{color:var(--text);font-weight:600;font-size:13px}
  .mstrip .dotlive{width:7px;height:7px;border-radius:50%;background:var(--accent);
     box-shadow:0 0 8px var(--accent)}
  .teamgrid{display:grid;grid-template-columns:repeat(2,1fr);gap:10px}
  .tmember{background:var(--panel2);border:1px solid var(--line);border-radius:12px;padding:12px 14px}
  .tmember .th{display:flex;align-items:center;gap:8px}
  .tmember .nm{font-weight:600;font-size:14px}
  .tmember .st{width:8px;height:8px;border-radius:50%;background:var(--line);margin-left:auto}
  .tmember .st.work{background:var(--accent);box-shadow:0 0 8px var(--accent)}
  .tmember .rs{color:var(--muted);font-size:12px;margin:6px 0 8px;line-height:1.5}
  .tmember .mdl{font-size:11px;color:var(--accent2);background:var(--panel);
     border:1px solid var(--line);border-radius:20px;padding:2px 9px;display:inline-block}
  .tmember .cnt{font-size:11px;color:var(--muted);margin-top:6px}
  @media (max-width:768px){.teamgrid{grid-template-columns:1fr}}
  /* agent manager */
  .tmember .amt{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin-top:9px}
  .tmember .amt select,.tmember .amt input{padding:5px 8px;font-size:12px;flex:1;min-width:90px}
  .tmember .lockdot{font-size:10px;color:var(--accent2);border:1px solid var(--line);
     border-radius:20px;padding:1px 8px}
  .tmember.custom{border-color:var(--accent2)}
  .minibtn{background:var(--panel);color:var(--text);border:1px solid var(--line);
     border-radius:7px;padding:5px 9px;font-size:12px;cursor:pointer;font-family:inherit}
  .minibtn:hover{border-color:var(--accent2)}
  .minibtn.dang{color:#ff8f6b}.minibtn.dang:hover{border-color:#ff8f6b}
  .agentnew{background:var(--panel2);border:1px dashed var(--accent2);border-radius:12px;
     padding:12px 14px;margin-bottom:14px}
  .agentnew h3{margin:0 0 8px;font-size:13px;color:var(--accent2)}
  .agentnew .frow{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:6px}
  .agentnew input,.agentnew select{flex:1;min-width:120px}
  .agentnew textarea{width:100%;min-height:54px;background:var(--panel2);color:var(--text);
     border:1px solid var(--line);border-radius:8px;padding:7px 10px;font-size:12px;
     font-family:inherit;resize:vertical}
  .mlab{font-size:11px;color:var(--muted);min-width:58px;align-self:center}
  .attachwrap{position:relative}
  .attachmenu{position:absolute;bottom:58px;left:0;min-width:190px;background:var(--panel);
     border:1px solid var(--line);border-radius:10px;padding:5px;display:none;z-index:40;
     box-shadow:0 8px 28px rgba(0,0,0,.45)}
  .attachmenu.on{display:block}
  .attachmenu button{display:block;width:100%;text-align:left;background:none;border:none;
     color:var(--text);font:13px inherit;padding:8px 10px;border-radius:7px;cursor:pointer}
  .attachmenu button:hover{background:var(--panel2)}
  .livesteps{font:12px Consolas,monospace;color:var(--muted);line-height:1.8;
     direction:ltr;text-align:left;border-left:2px solid var(--line);padding-left:9px}
  .livesteps div:last-child{color:var(--accent2)}
  .mctab.on{border-color:var(--accent);color:var(--accent)}
  .mgrreport{background:var(--panel);border:1px solid var(--line);border-radius:8px;
     padding:9px 11px;margin-top:8px;font-size:12px;line-height:1.6;white-space:pre-wrap}
  /* role prompt: big enough to actually edit */
  .tmember textarea.agPersona{width:100%;min-height:150px;margin-top:6px;
     background:var(--panel);color:var(--text);border:1px solid var(--line);
     border-radius:8px;padding:9px 11px;font-size:12.5px;font-family:inherit;
     line-height:1.6;resize:vertical;box-sizing:border-box}
  /* wider panel + single column on narrow screens so cards are usable */
  @media (max-width:900px){.teamgrid{grid-template-columns:1fr}}
  .toolrow{display:flex;flex-wrap:wrap;gap:6px;margin-top:6px}
  .tchk{display:flex;align-items:center;gap:4px;font-size:11px;cursor:pointer;
     background:var(--panel);border:1px solid var(--line);border-radius:20px;padding:3px 9px}
  .tchk input{width:auto;margin:0}
  .tchk.risky{border-color:#6b4a2a}
  .tchk.risky span{color:#ffb27a}
  .tchk.off{opacity:.5}
  .steps{border:1px solid var(--line);border-radius:10px;margin:8px 0;overflow:hidden}
  .steps summary{cursor:pointer;padding:7px 11px;font-size:12px;color:var(--accent2);
     background:var(--panel2);user-select:none}
  .steps .sbody{padding:8px 11px;font-size:12px}
  .steprow{padding:6px 0;border-bottom:1px solid var(--line)}
  .steprow:last-child{border-bottom:none}
  .steprow .tn{color:var(--accent);font-weight:600;font-size:11px}
  .steprow .args{color:var(--muted);font-size:11px;word-break:break-all}
  .steprow pre{margin:4px 0 0;padding:6px 8px;background:#04070f;border-radius:6px;
     color:#cfe0f5;font:11px Consolas,monospace;white-space:pre-wrap;max-height:150px;
     overflow:auto;direction:ltr;text-align:left}
  .steprow .bad{color:#ff8f6b}
  .flowbox{background:var(--panel2);border:1px solid var(--line);border-radius:12px;
     padding:12px 14px;margin-bottom:12px}
  .flowbox h3{margin:0 0 8px;font-size:13px;color:var(--accent2)}
  .flowbox .frow{display:flex;flex-wrap:wrap;gap:8px}
  .fradio{display:flex;align-items:center;gap:5px;font-size:12px;cursor:pointer}
  .fradio input{width:auto}
  .fnote{font-size:11px;color:var(--muted);line-height:1.55;margin-top:4px}
  .chiprow{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px;min-height:26px}
  .fchip{display:flex;align-items:center;gap:5px;background:var(--panel);
     border:1px solid var(--line);border-radius:20px;padding:3px 6px 3px 10px;font-size:12px}
  .fchip .ix{color:var(--accent2);font-size:10px}
  .fchip button{background:none;border:none;color:var(--muted);cursor:pointer;
     font-size:12px;padding:0 2px;font-family:inherit}
  .fchip button:hover{color:var(--text)}
  .agentbar{display:flex;align-items:center;gap:8px;padding:0 2px 7px}
  .agentbar select{padding:4px 8px;font-size:12px;max-width:260px}
  .agentbar .mlab{min-width:auto}
  .agenthint{font-size:11px;color:var(--accent2);opacity:.85;overflow:hidden;
     text-overflow:ellipsis;white-space:nowrap}
  .cheapbar{display:flex;align-items:center;justify-content:space-between;gap:10px;
     background:var(--panel2);border:1px solid var(--line);border-radius:12px;
     padding:10px 14px;margin-bottom:12px}
  .tmember .slot{display:flex;align-items:center;gap:6px;margin-top:6px}
  .tmember .slot select{flex:1;min-width:0;padding:5px 8px;font-size:12px}
  .tmember .chainv{font-size:11px;color:var(--muted);margin-top:7px;line-height:1.6}
  .tmember .chainv b{color:var(--accent2);font-weight:600}
  .tmember .sect{font-size:11px;color:var(--accent2);margin-top:10px;
     text-transform:uppercase;letter-spacing:.04em}
  .mcgrid{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-bottom:8px}
  .mccard{background:var(--panel2);border-radius:10px;padding:12px}
  .mccard .k{font-size:11px;color:var(--muted)}
  .mccard .v{font-size:20px;font-weight:600;margin-top:3px}
  .tlrow{display:flex;gap:10px;align-items:center;padding:7px 4px;
     border-bottom:1px solid var(--line);font-size:12.5px}
  .tlrow .rl{color:var(--accent);font-weight:600;min-width:92px}
  .tlrow .pr{color:var(--muted);flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
  .tlrow .ago{color:var(--text-muted,var(--muted));font-size:11px}
  .memtab{font-size:12px;padding:6px 12px}
  .memtab.on{border-color:var(--accent);color:var(--accent)}
  .wstab.on{border-color:var(--accent);color:var(--accent)}
  .fitem2{display:flex;gap:8px;align-items:center;padding:8px 10px;border-radius:8px;
     font-size:13px;cursor:pointer;color:var(--text)}
  .fitem2:hover{background:var(--panel2)}
  .fitem2 .ic{opacity:.7}
  .taskrow{display:flex;gap:10px;align-items:center;padding:8px 6px;
     border-bottom:1px solid var(--line);font-size:13px}
  .taskrow.done .tx{text-decoration:line-through;color:var(--muted)}
  .taskrow .tx{flex:1;cursor:pointer}
  .taskrow .cb{width:16px;height:16px;cursor:pointer;accent-color:var(--accent)}
  .ghpath{font-size:12px;color:var(--muted);margin:4px 0 10px}
  .codebox{background:#04070f;border:1px solid #16233f;border-radius:8px;padding:10px;
     max-height:340px;overflow:auto;font:12px Consolas,monospace;color:#dfeaff;
     white-space:pre;direction:ltr;text-align:left}
  .memitem{display:flex;gap:8px;align-items:flex-start;padding:9px 10px;
     border-bottom:1px solid var(--line);font-size:13px}
  .memitem .mt{flex:1;line-height:1.5;cursor:text}
  .memitem .del{color:#f07b7b;cursor:pointer;font-size:12px;opacity:.6}
  .memitem .del:hover{opacity:1}
  .content p{margin:0 0 10px}.content p:last-child{margin-bottom:0}
  .content h2.md{font-size:17px;font-weight:600;margin:14px 0 8px}
  .content h3.md{font-size:15px;font-weight:600;margin:12px 0 6px}
  .content h4.md,.content h5.md{font-size:14px;font-weight:600;margin:10px 0 6px}
  .content ul.md,.content ol.md{margin:6px 0 10px;padding-inline-start:22px}
  .content li{margin:3px 0;line-height:1.6}
  .content blockquote.md{border-inline-start:3px solid var(--accent);margin:8px 0;
     padding:2px 12px;color:var(--muted)}
  .content hr.md{border:none;border-top:1px solid var(--line);margin:12px 0}
  .content a{color:var(--accent2)}
  code.ic{font-family:Consolas,monospace;background:var(--panel2);
     border:1px solid var(--line);border-radius:5px;padding:1px 5px;font-size:13px}
  .codewrap{margin:10px 0;border:1px solid #16233f;border-radius:10px;overflow:hidden}
  .codehead{display:flex;justify-content:space-between;align-items:center;
     background:#0b1526;padding:5px 12px;font-size:11px;color:var(--muted)}
  .ccopy{background:none;border:1px solid var(--line);color:var(--muted);
     border-radius:6px;padding:2px 10px;font-size:11px;cursor:pointer}
  .ccopy:hover{color:var(--text);border-color:var(--accent2)}
  pre{background:#04070f;margin:0;padding:12px;overflow-x:auto;font-size:13px;
      color:#dfeaff;direction:ltr;text-align:left}
  code{font-family:Consolas,monospace}
  .typing{color:var(--muted);font-style:italic}
  footer{padding:10px 18px calc(14px + env(safe-area-inset-bottom));border-top:1px solid var(--line);
         background:var(--panel);display:flex;flex-direction:column;align-items:center}
  .attachbar{width:100%;max-width:840px;display:flex;gap:6px;flex-wrap:wrap;
             margin-bottom:6px}
  .suggbar{width:100%;max-width:840px;margin-bottom:8px;cursor:pointer;
     background:var(--bg-accent,rgba(201,162,75,.12));border:1px solid var(--accent);
     color:var(--accent);border-radius:10px;padding:8px 14px;font-size:13px;text-align:center}
  .suggbar:hover{filter:brightness(1.15)}
  .sugadd{color:var(--accent);cursor:pointer;font-size:12px;font-weight:600}
  .sugdis{color:var(--muted);cursor:pointer;font-size:12px}
  .fchip{font-size:11px;background:var(--panel2);border:1px solid var(--accent2);
         color:var(--accent2);border-radius:8px;padding:3px 8px;cursor:pointer}
  .inputrow{width:100%;max-width:840px;display:flex;gap:8px;align-items:flex-end}
  textarea{flex:1;resize:none;height:52px;max-height:180px;background:var(--panel2);
     color:var(--text);border:1px solid var(--line);border-radius:12px;
     padding:13px 14px;font-size:15px;font-family:inherit}
  .send{background:var(--accent);color:#1a1300;border:none;border-radius:12px;
        padding:0 20px;height:52px;font-size:15px;font-weight:600;cursor:pointer}
  .send:disabled{opacity:.5}
  .overlay{position:fixed;inset:0;background:rgba(0,0,0,.5);display:none;
           align-items:center;justify-content:center;z-index:20}
  .overlay.on{display:flex}
  .card{background:var(--panel);border:1px solid var(--line);border-radius:14px;
        width:min(560px,92vw);max-height:84vh;overflow:auto;padding:22px;
        position:relative;box-sizing:border-box}
  .card h2{margin:0 0 14px;font-size:16px}
  .rz-handle{position:absolute;right:0;bottom:0;width:20px;height:20px;
    cursor:se-resize;border-radius:0 0 14px 0;opacity:0;transition:opacity .2s;
    background:linear-gradient(135deg,transparent 50%,var(--accent) 50%)}
  .card:hover .rz-handle{opacity:.45}
  .set{display:flex;justify-content:space-between;align-items:center;
       padding:11px 0;border-bottom:1px solid var(--line);gap:12px}
  .set label{font-size:14px}
  .set .desc{font-size:11px;color:var(--muted)}
  .setsec{font-size:11px;color:var(--accent2);text-transform:uppercase;letter-spacing:1px;
     margin:16px 0 2px;font-weight:600}
  .switch{position:relative;width:44px;height:24px;flex:none}
  .switch input{display:none}
  .slider{position:absolute;inset:0;background:var(--line);border-radius:20px;
          cursor:pointer;transition:.2s}
  .slider:before{content:"";position:absolute;width:18px;height:18px;left:3px;top:3px;
     background:#fff;border-radius:50%;transition:.2s}
  .switch input:checked+.slider{background:var(--accent)}
  .switch input:checked+.slider:before{transform:translateX(20px)}
  .prov{margin:12px 0}.prov h3{font-size:12px;color:var(--accent2);margin:0 0 8px}
  .mlist{display:flex;flex-wrap:wrap;gap:6px}
  .m{font-size:12px;background:var(--panel2);border:1px solid var(--line);
     border-radius:8px;padding:4px 9px}
  .m.sel{border-color:var(--accent);color:var(--accent)}
  .row{display:flex;justify-content:space-between;padding:6px 0;
       border-bottom:1px solid var(--line);font-size:13px}
  .row b{color:var(--accent)}
  #menuBtn{display:none}
  @media (max-width:768px){
    #menuBtn{display:inline-flex}
    aside{position:fixed;left:0;top:0;bottom:0;z-index:15;padding-top:calc(12px + env(safe-area-inset-top));
          transform:translateX(-100%);transition:.25s;box-shadow:4px 0 24px rgba(0,0,0,.4)}
    aside.open{transform:translateX(0)}
    #hero{min-height:calc(100dvh - 200px)}
    #orb{height:min(50vh,420px)}
    .chips{display:none}
    .blabel{display:none}
    header{padding:10px 12px;padding-top:calc(10px + env(safe-area-inset-top));gap:6px}
    header .title{font-size:13px}
    .iconbtn{padding:8px 10px}
    footer{padding:8px 10px calc(10px + env(safe-area-inset-bottom))}
    .inputrow{gap:6px}
    textarea{font-size:16px}
    .mstrip .mc{padding:6px 10px}
  }
  #sideShade{position:fixed;inset:0;background:rgba(0,0,0,.4);z-index:14;display:none}
  #sideShade.on{display:block}
  .flist{display:flex;flex-direction:column;gap:2px;max-height:50vh;overflow-y:auto}
  .fitem{display:flex;gap:8px;padding:7px 10px;border-radius:8px;font-size:13px;
         cursor:pointer;color:var(--muted)}
  .fitem:hover{background:var(--panel2);color:var(--text)}
  .fitem .sz{margin-left:auto;font-size:11px}
</style>
</head>
<body>
<canvas id="stars"></canvas>
<div class="app">
<aside>
  <div class="brand">
    <svg id="orchLogo" width="28" height="28" viewBox="0 0 28 28" xmlns="http://www.w3.org/2000/svg" title="Architecture">
      <defs>
        <radialGradient id="hub-g" cx="40%" cy="35%">
          <stop offset="0%" stop-color="#a78bfa"/>
          <stop offset="100%" stop-color="#6c63ff"/>
        </radialGradient>
      </defs>
      <!-- outer ring -->
      <circle cx="14" cy="14" r="13" fill="#0d1117"/>
      <circle cx="14" cy="14" r="13" fill="none" stroke="#6c63ff" stroke-width="1.4" opacity="0.7"/>
      <!-- spokes -->
      <line x1="14" y1="14" x2="14" y2="5"    stroke="#48b8ff" stroke-width="1" opacity="0.5"/>
      <line x1="14" y1="14" x2="21.8" y2="9.5" stroke="#48b8ff" stroke-width="1" opacity="0.5"/>
      <line x1="14" y1="14" x2="21.8" y2="18.5" stroke="#48b8ff" stroke-width="1" opacity="0.5"/>
      <line x1="14" y1="14" x2="14" y2="23"   stroke="#48b8ff" stroke-width="1" opacity="0.5"/>
      <line x1="14" y1="14" x2="6.2" y2="18.5" stroke="#48b8ff" stroke-width="1" opacity="0.5"/>
      <line x1="14" y1="14" x2="6.2" y2="9.5"  stroke="#48b8ff" stroke-width="1" opacity="0.5"/>
      <!-- outer nodes - 6 providers -->
      <circle cx="14"  cy="5"    r="2" fill="#48b8ff"/>
      <circle cx="21.8" cy="9.5" r="2" fill="#a78bfa"/>
      <circle cx="21.8" cy="18.5" r="2" fill="#f9a825"/>
      <circle cx="14"  cy="23"   r="2" fill="#48b8ff"/>
      <circle cx="6.2" cy="18.5" r="2" fill="#81c784"/>
      <circle cx="6.2" cy="9.5"  r="2" fill="#f06292"/>
      <!-- hub center -->
      <circle cx="14" cy="14" r="3.5" fill="url(#hub-g)"/>
      <circle cx="14" cy="14" r="1.5" fill="#fff" opacity="0.6"/>
    </svg>
    <b>AI Orchestra</b>
  </div>

  <div class="sideh">Project</div>
  <div class="projrow">
    <select id="projSel"></select>
    <button class="iconbtn" id="projAdd" title="New project">＋</button>
  </div>
  <button class="iconbtn" id="wsBtn" style="margin-top:6px;width:100%">⛁ Workspace</button>

  <div class="sideh">Chats</div>
  <button class="iconbtn newchat" id="newBtn">＋ New chat</button>
  <div id="chatList"></div>
  <button class="iconbtn" id="memBtn" style="margin-top:6px">🧠 Memory</button>

  <div class="conn">
    <div class="sideh" style="margin-top:0">Connections</div>
    <div class="connitem"><span class="dot ok"></span>This computer
      <button class="iconbtn" id="cnLocalBtn" style="margin-left:auto;padding:3px 8px;font-size:11px">Files</button></div>
    <div class="connitem"><span class="dot" id="cnFolder"></span>Project folder
      <button class="iconbtn" id="folderBtn" style="margin-left:auto;padding:3px 8px;font-size:11px">Set</button></div>
    <div class="connitem"><span class="dot" id="cnGh"></span><span id="cnGhLabel">GitHub</span>
      <button class="iconbtn" id="cnGhBtn" style="margin-left:auto;padding:3px 8px;font-size:11px">Connect</button></div>
    <div class="connitem"><span class="dot" id="cnGoog"></span><span id="cnGoogLabel">Google (Drive + Gmail)</span>
      <button class="iconbtn" id="cnGoogBtn" style="margin-left:auto;padding:3px 8px;font-size:11px">Connect</button></div>
    <div class="connitem ownerOnly"><span class="dot" id="cnScenario"></span>Scenario · game art
      <button class="iconbtn" id="cnScenarioBtn" style="margin-left:auto;padding:3px 8px;font-size:11px">Connect</button></div>
    <div class="connitem ownerOnly"><span class="dot" id="cnMeshy"></span>Meshy · 3D models
      <button class="iconbtn" id="cnMeshyBtn" style="margin-left:auto;padding:3px 8px;font-size:11px">Connect</button></div>
    <div class="connitem ownerOnly"><span class="dot" id="cnLudo"></span>Ludo · game design
      <button class="iconbtn" id="cnLudoBtn" style="margin-left:auto;padding:3px 8px;font-size:11px">Connect</button></div>
    <div class="connitem ownerOnly"><span class="dot" id="cnIbm"></span>IBM Quantum
      <button class="iconbtn" id="cnIbmBtn" style="margin-left:auto;padding:3px 8px;font-size:11px">Connect</button></div>
    <div class="connitem ownerOnly"><span class="dot" id="cnEleven"></span>ElevenLabs · voice
      <button class="iconbtn" id="cnElevenBtn" style="margin-left:auto;padding:3px 8px;font-size:11px">Connect</button></div>
    <div class="connitem"><span class="dot"></span>LinkedIn<span class="soon">soon</span></div>
    <div class="connitem"><span class="dot"></span>Upwork<span class="soon">soon</span></div>
  </div>
</aside>

<div id="sideShade"></div>
<main>
<header>
  <button class="iconbtn" id="menuBtn">☰</button>
  <div>
    <div class="title" id="chatTitle">New chat</div>
    <div class="sub" id="proj">mycs.app</div>
  </div>
  <div class="spacer"></div>
  <div class="chips" id="chips"></div>
  <button class="iconbtn" id="teamBtn" title="AI Team">👥<span class="blabel"> Team</span></button>
  <button class="iconbtn" id="missionBtn" title="Mission Control">◎<span class="blabel"> Mission</span></button>
  <button class="iconbtn" id="liveBtn" title="Live voice conversation">🎙<span class="blabel"> Live</span></button>
  <button class="iconbtn" id="setBtn" title="Settings">⚙<span class="blabel"> Settings</span></button>
</header>

<div class="wrap"><div class="col">
  <div id="hero">
    <canvas id="sun"></canvas>
    <canvas id="orb"></canvas>
    <div class="agentcard" id="agentCard"></div>
    <div class="tag">Command center — one mind, many specialists. Click an agent to see its role.</div>
    <div class="mstrip" id="mstrip"></div>
  </div>
  <div id="chat"></div>
</div></div>

<footer>
  <div class="suggbar" id="suggBar" style="display:none"></div>
  <div class="attachbar" id="attachbar"></div>
  <div class="agentbar">
    <span class="mlab">Agent</span>
    <select id="agentPick" title="Send this message to a specific agent">
      <option value="">Auto · orchestra decides</option></select>
    <span class="agenthint" id="agentHint"></span>
  </div>
  <div class="inputrow">
    <div class="attachwrap">
      <button class="iconbtn" id="attachMenuBtn" title="Attach" style="height:52px">📎</button>
      <div class="attachmenu" id="attachMenu">
        <button data-a="project">🗂 Project file</button>
        <button data-a="local">💻 From my computer</button>
        <button data-a="media">🖼 Image or video</button>
      </div>
    </div>
    <input type="file" id="mediaInput" accept="image/*,video/mp4,video/webm" multiple style="display:none">
    <input type="file" id="localInput" multiple style="display:none">
    <button class="iconbtn" id="micBtn" title="Speak your message" style="height:52px">🎤</button>
    <button class="iconbtn" id="stopBtn" title="Stop generating" style="height:52px;display:none">⏹</button>
    <button class="iconbtn" id="regenBtn" title="Regenerate last answer" style="height:52px">↻</button>
    <textarea id="box" dir="auto" placeholder="Type a message... (Enter to send, Shift+Enter for a new line)"></textarea>
    <button class="send" id="send">Send</button>
  </div>
</footer>
</main>
</div>
<div id="toasts"></div>

<!-- Architecture Modal -->
<div class="arch-ov" id="archOv">
<div class="arch-card">
  <button class="arch-close" id="archClose">✕ Close</button>
  <h3>⬡ AI Orchestra — Architecture</h3>
  <svg viewBox="0 0 820 600" xmlns="http://www.w3.org/2000/svg" font-family="system-ui,sans-serif" font-size="12" style="width:100%;height:auto">
    <defs><marker id="a2" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto"><path d="M0,0 L0,6 L8,3 z" fill="#444"/></marker></defs>
    <!-- User -->
    <rect x="310" y="10" width="200" height="34" rx="8" fill="#6c63ff" opacity=".9"/>
    <text x="410" y="32" text-anchor="middle" fill="#fff" font-weight="700" font-size="13">User Request (HTTPS)</text>
    <line x1="410" y1="44" x2="410" y2="60" stroke="#444" stroke-width="1.5" marker-end="url(#a2)"/>
    <!-- nginx -->
    <rect x="345" y="60" width="130" height="26" rx="6" fill="#1e2030"/>
    <text x="410" y="77" text-anchor="middle" fill="#7080a0" font-size="11">nginx (TLS / proxy)</text>
    <line x1="410" y1="86" x2="410" y2="104" stroke="#444" stroke-width="1.5" marker-end="url(#a2)"/>
    <!-- Flask -->
    <rect x="60" y="104" width="700" height="100" rx="10" fill="#1a1d2e" stroke="#2e3250" stroke-width="1.5"/>
    <text x="80" y="122" fill="#6c63ff" font-weight="700" font-size="11">app.py · Flask / Gunicorn (1 worker · 8 threads)</text>
    <rect x="75" y="130" width="120" height="26" rx="5" fill="#252840"/>
    <text x="135" y="147" text-anchor="middle" fill="#b0b8d0" font-size="10">/api/chat · route</text>
    <rect x="208" y="130" width="120" height="26" rx="5" fill="#252840"/>
    <text x="268" y="147" text-anchor="middle" fill="#b0b8d0" font-size="10">/api/chat · loop</text>
    <rect x="341" y="130" width="120" height="26" rx="5" fill="#252840"/>
    <text x="401" y="147" text-anchor="middle" fill="#b0b8d0" font-size="10">/api/chat · smart</text>
    <rect x="474" y="130" width="120" height="26" rx="5" fill="#252840"/>
    <text x="534" y="147" text-anchor="middle" fill="#b0b8d0" font-size="10">/api/usage · budget</text>
    <rect x="607" y="130" width="140" height="26" rx="5" fill="#252840"/>
    <text x="677" y="147" text-anchor="middle" fill="#b0b8d0" font-size="10">/api/metrics/summary</text>
    <text x="410" y="196" text-anchor="middle" fill="#444" font-size="10">JWT auth · budget check · _record_spend → db.json</text>
    <line x1="260" y1="204" x2="260" y2="222" stroke="#444" stroke-width="1.5" marker-end="url(#a2)"/>
    <line x1="560" y1="204" x2="560" y2="222" stroke="#444" stroke-width="1.5" marker-end="url(#a2)"/>
    <!-- Orchestra Engine -->
    <rect x="60" y="222" width="700" height="162" rx="10" fill="#111520" stroke="#2a3060" stroke-width="1.5"/>
    <text x="80" y="240" fill="#4fc3f7" font-weight="700" font-size="11">ai_orchestra.py · Orchestra Engine</text>
    <!-- boxes -->
    <rect x="75" y="248" width="130" height="44" rx="5" fill="#1a2535"/>
    <text x="140" y="265" text-anchor="middle" fill="#4fc3f7" font-size="10" font-weight="600">Task Analyzer</text>
    <text x="140" y="279" text-anchor="middle" fill="#5a7090" font-size="9">complexity · window · est_tokens</text>
    <rect x="218" y="248" width="130" height="44" rx="5" fill="#1a2535"/>
    <text x="283" y="265" text-anchor="middle" fill="#4fc3f7" font-size="10" font-weight="600">Cost Optimizer</text>
    <text x="283" y="279" text-anchor="middle" fill="#5a7090" font-size="9">simple→cheap · complex→primary</text>
    <rect x="361" y="248" width="130" height="44" rx="5" fill="#1a2535"/>
    <text x="426" y="265" text-anchor="middle" fill="#4fc3f7" font-size="10" font-weight="600">Project Brain</text>
    <text x="426" y="279" text-anchor="middle" fill="#5a7090" font-size="9">BRAIN_READ/WRITE cache</text>
    <rect x="504" y="248" width="130" height="44" rx="5" fill="#1a2535"/>
    <text x="569" y="265" text-anchor="middle" fill="#4fc3f7" font-size="10" font-weight="600">Prompt Cache</text>
    <text x="569" y="279" text-anchor="middle" fill="#5a7090" font-size="9">Anthropic ephemeral ≥3800ch</text>
    <!-- ReAct -->
    <rect x="75" y="305" width="560" height="40" rx="5" fill="#16202f"/>
    <text x="355" y="320" text-anchor="middle" fill="#81c784" font-size="10" font-weight="600">ReAct Loop   THOUGHT → ACTION → OBSERVATION → FINAL</text>
    <text x="355" y="336" text-anchor="middle" fill="#3a5030" font-size="9">SEARCH_PROJECT · READ_FILE · EDIT_FILE · ASK_AGENT · BRAIN_READ · RUN_PYTHON · REMEMBER</text>
    <text x="410" y="376" text-anchor="middle" fill="#333" font-size="9">_log_metric → metrics.jsonl · cost_usd + estimate_error_pct per step</text>
    <line x1="200" y1="384" x2="200" y2="402" stroke="#333" stroke-width="1.5" marker-end="url(#a2)"/>
    <line x1="410" y1="384" x2="410" y2="402" stroke="#333" stroke-width="1.5" marker-end="url(#a2)"/>
    <line x1="600" y1="384" x2="600" y2="402" stroke="#333" stroke-width="1.5" marker-end="url(#a2)"/>
    <!-- Providers -->
    <rect x="60" y="402" width="700" height="70" rx="10" fill="#0f1520" stroke="#223050" stroke-width="1.5"/>
    <text x="80" y="420" fill="#ffa726" font-weight="700" font-size="11">agent_core.py · LLM Providers</text>
    <rect x="75" y="428" width="155" height="36" rx="5" fill="#1c1a2e"/>
    <text x="152" y="446" text-anchor="middle" fill="#ce93d8" font-size="10" font-weight="600">Anthropic</text>
    <text x="152" y="458" text-anchor="middle" fill="#5a4880" font-size="9">claude-haiku · sonnet + cache</text>
    <rect x="243" y="428" width="155" height="36" rx="5" fill="#1a2018"/>
    <text x="320" y="446" text-anchor="middle" fill="#a5d6a7" font-size="10" font-weight="600">OpenAI</text>
    <text x="320" y="458" text-anchor="middle" fill="#405040" font-size="9">gpt-4.1-nano · mini · gpt-4o</text>
    <rect x="411" y="428" width="155" height="36" rx="5" fill="#1c2018"/>
    <text x="488" y="446" text-anchor="middle" fill="#fff176" font-size="10" font-weight="600">Gemini</text>
    <text x="488" y="458" text-anchor="middle" fill="#505030" font-size="9">gemini-2.0-flash-001</text>
    <rect x="579" y="428" width="168" height="36" rx="5" fill="#1a1e1c"/>
    <text x="663" y="446" text-anchor="middle" fill="#80cbc4" font-size="10" font-weight="600">Together (fallback)</text>
    <text x="663" y="458" text-anchor="middle" fill="#304040" font-size="9">llama-3.3</text>
    <!-- Storage -->
    <line x1="200" y1="472" x2="200" y2="492" stroke="#333" stroke-width="1.2" stroke-dasharray="3,3"/>
    <line x1="370" y1="472" x2="370" y2="492" stroke="#333" stroke-width="1.2" stroke-dasharray="3,3"/>
    <line x1="560" y1="472" x2="560" y2="492" stroke="#333" stroke-width="1.2" stroke-dasharray="3,3"/>
    <rect x="60" y="492" width="700" height="50" rx="10" fill="#0c0e18" stroke="#1e1e2e" stroke-width="1"/>
    <text x="80" y="508" fill="#445" font-weight="700" font-size="10">Docker Volume /data</text>
    <rect x="75" y="514" width="150" height="22" rx="4" fill="#141620"/>
    <text x="150" y="528" text-anchor="middle" fill="#3a4060" font-size="9">db.json · users / sessions / spend</text>
    <rect x="238" y="514" width="150" height="22" rx="4" fill="#141620"/>
    <text x="313" y="528" text-anchor="middle" fill="#3a4060" font-size="9">memory.db · REMEMBER history</text>
    <rect x="401" y="514" width="150" height="22" rx="4" fill="#141620"/>
    <text x="476" y="528" text-anchor="middle" fill="#3a4060" font-size="9">metrics.jsonl · llm_call events</text>
    <rect x="564" y="514" width="183" height="22" rx="4" fill="#141620"/>
    <text x="655" y="528" text-anchor="middle" fill="#3a4060" font-size="9">.orchestra/brain/ · Project Brain cache</text>
  </svg>
</div>
</div>

<div class="overlay" id="setOverlay"><div class="card">
  <div style="display:flex;justify-content:space-between;align-items:center">
    <h2 style="margin:0">Settings</h2>
    <div style="display:flex;gap:6px">
      <button class="iconbtn" id="logoutBtn" title="Sign out">↪ Log out</button>
      <button class="iconbtn" id="setClose">Close</button></div></div>

  <div class="setsec">Appearance</div>
  <div class="set"><div><label>Theme</label><div class="desc">Light or dark</div></div>
    <select id="theme"><option value="dark">Dark</option><option value="light">Light</option></select></div>

  <div class="setsec">Behavior</div>
  <div class="set"><div><label>Mode</label><div class="desc">Auto = 1 quick model · Smart route = manager picks the best agent · Expert = the whole team</div></div>
    <select id="mode">
      <option value="auto">Auto</option>
      <option value="smart">Smart route · manager picks one agent</option>
      <option value="fast">Fast</option>
      <option value="balanced">Balanced</option><option value="coding">Coding</option>
      <option value="research">Research</option><option value="creative">Creative</option>
      <option value="expert">Expert · team</option><option value="architecture">Architecture · council</option>
    </select></div>
  <div class="set"><div><label>Memory</label><div class="desc">Remember the conversation</div></div>
    <label class="switch"><input type="checkbox" id="memory" checked><span class="slider"></span></label></div>
  <div class="set"><div><label>Developer mode</label><div class="desc">Show which models run behind each role</div></div>
    <label class="switch"><input type="checkbox" id="developer"><span class="slider"></span></label></div>
  <div class="set ownerOnly"><div><label>Safe mode</label><div class="desc">Agents propose file-writes &amp; code-runs for your approval instead of doing them</div></div>
    <label class="switch"><input type="checkbox" id="safeMode" checked><span class="slider"></span></label></div>

  <div class="setsec">Models</div>
  <div class="set"><div><label>Auto-discover models</label><div class="desc">Always use the newest model</div></div>
    <label class="switch"><input type="checkbox" id="autoModels" checked><span class="slider"></span></label></div>
  <div class="set"><div><label>Model list</label><div class="desc">See discovered models per provider</div></div>
    <button class="iconbtn" id="showModels">Show models</button></div>
  <div class="set ownerOnly"><div><label>AI providers &amp; keys</label>
    <div class="desc">Add any OpenAI-compatible service, or set built-in keys</div></div>
    <button class="iconbtn" id="provBtn">Manage providers</button></div>

  <div class="setsec ownerOnly">People</div>
  <div class="set ownerOnly"><div><label>Who can use this</label>
    <div class="desc">Add someone and choose exactly what they may see</div></div>
    <button class="iconbtn" id="usersBtn">Manage people</button></div>

  <div class="setsec">Voice</div>
  <div class="set"><div><label>Voice language</label><div class="desc">For mic and spoken replies</div></div>
    <select id="voiceLang"><option value="en-US">English</option><option value="fa-IR">فارسی</option></select></div>
  <div class="set"><div><label>Speak replies</label><div class="desc">Read AI answers aloud</div></div>
    <label class="switch"><input type="checkbox" id="speak" checked><span class="slider"></span></label></div>

  <div class="setsec">Budget</div>
  <div class="set"><div><label>Monthly spend cap (USD)</label>
    <div class="desc">0 = no limit · spent: <b id="setSpend">$0</b> (approx)</div></div>
    <div style="display:flex;gap:6px"><input type="text" id="budgetIn" style="width:70px" placeholder="0">
      <button class="iconbtn" id="budgetSave" style="padding:6px 10px">Save</button>
      <button class="iconbtn" id="budgetReset" style="padding:6px 10px">Reset</button></div></div>

  <div class="setsec">Token usage per AI</div>
  <div class="set" style="display:block"><div class="desc" style="margin-bottom:6px">
    Approx tokens &amp; cost consumed from each provider (est. 4 chars ≈ 1 token).</div>
    <div id="usageBox" class="desc">loading…</div></div>
</div></div>

<div class="overlay" id="mOverlay"><div class="card">
  <div style="display:flex;justify-content:space-between;align-items:center">
    <h2>Available models</h2>
    <div><button class="iconbtn" id="refreshBtn">🔄</button>
         <button class="iconbtn" id="mClose">Close</button></div></div>
  <div id="selected"></div><div id="allModels"></div>
</div></div>

<div class="overlay" id="suggOverlay"><div class="card" style="width:min(560px,94vw)">
  <div style="display:flex;justify-content:space-between;align-items:center">
    <h2>💡 Things I can remember</h2><button class="iconbtn" id="suggClose">Close</button></div>
  <div class="desc" style="font-size:12px;color:var(--muted);margin:2px 0 12px">
    Nothing is saved unless you approve it.</div>
  <div class="flist" id="suggList"></div>
</div></div>

<div class="overlay" id="googOverlay"><div class="card" style="width:min(640px,94vw)">
  <div style="display:flex;justify-content:space-between;align-items:center">
    <h2 style="margin:0">Google · Drive + Gmail</h2><button class="iconbtn" id="googClose">Close</button></div>
  <div id="googBody" style="margin-top:12px"></div>
</div></div>

<div class="overlay" id="prOverlay"><div class="card" style="width:min(760px,96vw)">
  <div style="display:flex;justify-content:space-between;align-items:center">
    <h2 style="margin:0">✎ Propose change · <span id="prTitle" style="font-size:13px;color:var(--muted)"></span></h2>
    <button class="iconbtn" id="prClose">Close</button></div>
  <div class="desc" style="font-size:12px;color:var(--muted);margin:6px 0 10px">
    Review and edit the proposed file, then open a Pull Request. Nothing is pushed to your main branch.</div>
  <div style="display:flex;gap:8px;margin-bottom:8px">
    <input type="text" id="prMsg" placeholder="Commit / PR title" style="flex:1">
    <button class="iconbtn" id="prToggleOld">Show original</button></div>
  <div id="prOldWrap" style="display:none;margin-bottom:8px"><div class="codebox" id="prOld" style="max-height:180px"></div></div>
  <textarea id="prContent" style="width:100%;height:300px;background:#04070f;color:#dfeaff;
    border:1px solid #16233f;border-radius:8px;padding:10px;font:12px Consolas,monospace;
    direction:ltr;text-align:left;resize:vertical"></textarea>
  <div style="display:flex;margin-top:12px">
    <button class="send" id="prCreate" style="margin-left:auto;height:40px;padding:0 20px;font-size:14px">Create Pull Request</button></div>
</div></div>

<div class="overlay" id="graphOverlay"><div class="card" style="width:min(940px,96vw);padding:0;overflow:hidden;background:#04060d;border-color:#1a2438">
  <div style="display:flex;justify-content:space-between;align-items:center;padding:12px 16px 8px">
    <h2 style="margin:0">🕸 Knowledge Graph</h2>
    <div style="display:flex;gap:6px"><span class="ghpath" id="kgHint" style="margin:0;align-self:center"></span>
      <button class="iconbtn" id="graphClose">Close</button></div></div>
  <canvas id="kgCanvas" style="width:100%;height:min(72vh,640px);display:block"></canvas>
</div></div>

<div class="overlay" id="wsOverlay"><div class="card" style="width:min(760px,94vw)">
  <div style="display:flex;justify-content:space-between;align-items:center">
    <h2>⛁ <span id="wsTitle">Workspace</span></h2><button class="iconbtn" id="wsClose">Close</button></div>
  <div style="display:flex;gap:6px;margin:8px 0 12px" id="wsTabs">
    <button class="iconbtn wstab on" data-t="files">Files</button>
    <button class="iconbtn wstab" data-t="tasks">Tasks</button>
    <button class="iconbtn wstab" data-t="graph">Graph</button>
    <button class="iconbtn wstab" data-t="github">GitHub</button></div>
  <div id="wsBody"></div>
</div></div>

<div class="overlay" id="memOverlay"><div class="card" style="width:min(620px,94vw)">
  <div style="display:flex;justify-content:space-between;align-items:center">
    <h2>🧠 Memory</h2><button class="iconbtn" id="memClose">Close</button></div>
  <div class="desc" style="font-size:12px;color:var(--muted);margin:2px 0 12px">
    The AI uses these facts in every answer. Personal & Knowledge are global; Project is for the active project.</div>
  <div style="display:flex;gap:6px;margin-bottom:10px;flex-wrap:wrap" id="memTabs">
    <button class="iconbtn memtab on" data-k="personal">Personal</button>
    <button class="iconbtn memtab" data-k="project">Project</button>
    <button class="iconbtn memtab" data-k="knowledge">Knowledge</button>
    <button class="iconbtn memtab ownerOnly" data-k="__ltm">🧬 What the AI learned</button></div>
  <div style="display:flex;gap:8px;margin-bottom:12px">
    <input type="text" id="memInput" placeholder="Add a fact to remember..." style="flex:1">
    <button class="send" id="memAdd" style="height:38px;padding:0 16px;font-size:14px">Add</button></div>
  <div class="flist" id="memList"></div>
</div></div>

<div class="overlay" id="provOverlay"><div class="card" style="width:min(640px,94vw)">
  <div style="display:flex;justify-content:space-between;align-items:center">
    <h2 style="margin:0">🧩 AI providers &amp; keys</h2>
    <div style="display:flex;gap:6px">
      <button class="iconbtn" id="provRefresh" title="Rediscover models">🔄</button>
      <button class="iconbtn" id="provClose">Close</button></div></div>
  <div class="desc" style="font-size:12px;color:var(--muted);margin:6px 0 12px">
    Built-in providers use their key below (or the server .env). Add any
    OpenAI-compatible service (DeepSeek, Groq, OpenRouter, Fireworks, a local
    server…) with its base URL and key — its models then appear in every agent.</div>
  <div id="provBuiltin"></div>
  <div class="setsec" style="margin-top:12px">Custom providers</div>
  <div id="provCustom"></div>
  <div class="agentnew" id="provNew" style="margin-top:10px">
    <h3>+ Add OpenAI-compatible provider</h3>
    <div class="frow"><input type="text" id="pvLabel" placeholder="Name (e.g. DeepSeek)"></div>
    <div class="frow"><input type="text" id="pvBase" placeholder="Base URL (e.g. https://api.deepseek.com/v1)"></div>
    <div class="frow"><input type="text" id="pvKey" placeholder="API key"></div>
    <div class="frow" style="margin-top:8px">
      <button class="minibtn" id="pvTest">Test</button>
      <button class="send" id="pvAdd" style="margin-left:auto;height:34px;padding:0 16px;font-size:13px">Add provider</button></div>
    <div id="pvTestOut" class="fnote" style="margin-top:6px"></div>
  </div>
</div></div>

<div class="overlay" id="connOverlay"><div class="card" style="width:min(520px,94vw)">
  <div style="display:flex;justify-content:space-between;align-items:center">
    <h2 style="margin:0" id="connTitle">Connect</h2>
    <button class="iconbtn" id="connClose">Close</button></div>
  <div id="connBody" style="margin-top:12px"></div>
</div></div>

<div class="overlay" id="usersOverlay"><div class="card" style="width:min(720px,94vw)">
  <div style="display:flex;justify-content:space-between;align-items:center">
    <h2>👤 People</h2><button class="iconbtn" id="usersClose">Close</button></div>
  <div class="desc" style="font-size:12px;color:var(--muted);margin:2px 0 12px">
    Each person gets their own login and sees <b>only their own chats</b>. They
    never see yours. Choose which agents and tools they may use, and cap what
    they can spend.</div>

  <div class="agentnew" id="userNew">
    <h3>+ Add person</h3>
    <div class="frow">
      <input type="text" id="unName" placeholder="username (letters, digits, _ -)">
      <input type="text" id="unPass" placeholder="password">
      <input type="text" id="unBudget" placeholder="$ cap" style="max-width:90px">
    </div>
    <div class="fnote">Agents they may use:</div>
    <div class="toolrow" id="unAgents"></div>
    <div class="fnote" style="margin-top:6px">External tools they may use:</div>
    <div class="toolrow" id="unTools"></div>
    <div class="frow" style="margin-top:8px;align-items:center">
      <label class="tchk"><input type="checkbox" id="unManage">
        <span>can manage the team &amp; settings</span></label>
      <button class="send" id="unCreate" style="margin-left:auto;height:34px;padding:0 16px;font-size:13px">Add</button>
    </div>
  </div>
  <div class="setsec" style="margin-top:6px">People with access</div>
  <div id="usersList"></div>
</div></div>

<div class="overlay" id="teamOverlay"><div class="card" style="width:min(760px,94vw)">
  <div style="display:flex;justify-content:space-between;align-items:center">
    <h2>👥 AI Team</h2>
    <div style="display:flex;gap:6px">
      <button class="iconbtn" id="teamManage">⚙ Manage</button>
      <button class="iconbtn" id="teamClose">Close</button></div></div>
  <div class="desc" style="font-size:12px;color:var(--muted);margin:2px 0 10px">
    One mind, many specialists. In <b>Manage</b> mode you set each agent's
    <b>Primary</b> model, its <b>Fallbacks</b> (tried in order if the primary fails),
    a <b>Cheap Mode</b> model, and its <b>role prompt</b>.</div>

  <div class="cheapbar" id="cheapBar" style="display:none">
    <div><label style="font-size:13px;font-weight:600">💰 Cheap Mode</label>
      <div style="font-size:11px;color:var(--muted)">Run every agent on its cheap model</div></div>
    <label class="switch"><input type="checkbox" id="cheapToggle"><span class="slider"></span></label>
  </div>

  <div class="flowbox" id="mgrBox" style="display:none;border-color:var(--accent)">
    <h3 style="color:var(--accent)">🤖 Autonomous manager</h3>
    <div class="fnote">Describe what the team should be better at. The manager inspects
      the roster and the <b>real</b> model list + measured latency/error/cost, then
      rewrites the team itself. Every run is reversible.</div>
    <div class="frow" style="margin-top:7px">
      <input type="text" id="mgrGoal" style="flex:1"
        placeholder="e.g. make the team cheaper without losing code quality">
      <button class="send" id="mgrRun" style="height:34px;padding:0 16px;font-size:13px">Run</button>
    </div>
    <div id="mgrOut"></div>
  </div>

  <div class="flowbox" id="flowBox" style="display:none">
    <h3>⛓ Team flow · Expert mode</h3>
    <div class="frow" style="align-items:center">
      <label class="fradio"><input type="radio" name="flowmode" value="auto" id="flowAuto">
        <span>Lead decides</span></label>
      <label class="fradio"><input type="radio" name="flowmode" value="manual" id="flowManual">
        <span>Fixed order</span></label>
      <span class="mlab" style="margin-left:auto">Lead</span>
      <select id="flowLead" style="max-width:180px"></select>
    </div>
    <div id="flowAutoBox">
      <div class="fnote">The lead agent reads the whole roster and picks who works, in what
        order. Any agent you add later is automatically available.</div>
      <div class="frow" style="align-items:center;margin-top:6px">
        <span class="mlab">Max agents</span>
        <input type="number" id="flowMax" min="1" max="8" style="width:64px;flex:none">
      </div>
    </div>
    <div id="flowManualBox" style="display:none">
      <div class="fnote">Agents run top to bottom; each one sees the previous output.</div>
      <div class="chiprow" id="flowChips"></div>
      <div class="frow" style="margin-top:6px">
        <select id="flowAdd"><option value="">+ add agent to the chain…</option></select>
      </div>
    </div>
  </div>

  <div class="agentnew" id="agentNew" style="display:none">
    <h3>+ New agent</h3>
    <div class="frow">
      <input type="text" id="anName" placeholder="Name (e.g. Translator)">
      <select id="anTask" title="Skill category / routing">
        <option value="reasoning">Reasoning</option>
        <option value="coding">Coding</option>
        <option value="fast">Fast</option>
        <option value="creative">Creative</option>
        <option value="default" selected>Default</option>
      </select>
    </div>
    <div class="frow"><span class="mlab">Primary</span><select id="anPrimary"></select></div>
    <div class="frow"><span class="mlab">Fallback</span><select id="anFallback"></select></div>
    <div class="frow"><span class="mlab">Cheap</span><select id="anCheap"></select></div>
    <textarea id="anPersona" placeholder="Role prompt / persona — describe how this agent should behave..."></textarea>
    <div style="display:flex;margin-top:8px">
      <button class="send" id="anCreate" style="margin-left:auto;height:36px;padding:0 18px;font-size:13px">Create agent</button></div>
  </div>

  <div class="teamgrid" id="teamGrid"></div>
</div></div>

<div class="overlay" id="missionOverlay"><div class="card" style="width:min(720px,94vw)">
  <div style="display:flex;justify-content:space-between;align-items:center">
    <h2>◎ Mission Control</h2>
    <div><button class="iconbtn" id="mcRefresh">🔄</button>
         <button class="iconbtn" id="mcClose">Close</button></div></div>
  <div style="display:flex;gap:6px;margin:8px 0 12px" id="mcTabs">
    <button class="iconbtn mctab on" data-t="overview">Overview</button>
    <button class="iconbtn mctab" data-t="traces">Traces</button>
    <button class="iconbtn mctab" data-t="health">Health</button>
    <button class="iconbtn mctab" data-t="eval">Eval</button>
    <button class="iconbtn mctab" data-t="assets">Assets</button></div>

  <div class="mcpane" id="mcPaneOverview">
    <div class="mcgrid" id="mcMetrics"></div>
    <canvas id="mcChart" style="width:100%;height:140px;display:block;margin:10px 0 4px"></canvas>
    <div class="prov"><h3>Agents active</h3><div id="mcAgents" class="flist"></div></div>
    <div class="prov"><h3>Activity timeline</h3><div id="mcTimeline" class="flist"></div></div>
  </div>

  <div class="mcpane" id="mcPaneTraces" style="display:none">
    <div class="mcgrid" id="trStats"></div>
    <div class="prov"><h3>Per agent</h3><div id="trAgents" class="flist"></div></div>
    <div class="prov"><h3>Recent runs</h3><div id="trList" class="flist"></div></div>
  </div>

  <div class="mcpane" id="mcPaneHealth" style="display:none">
    <div class="fnote">Deterministic checks on your team config — no model calls, no cost.</div>
    <div style="display:flex;margin:8px 0"><button class="iconbtn" id="hcRun">Run health check</button></div>
    <div id="hcOut"></div>
  </div>

  <div class="mcpane" id="mcPaneEval" style="display:none">
    <div class="fnote">Runs a test suite against the current team and compares it with the
      previous run, so you can tell whether a change actually helped.</div>
    <div style="display:flex;gap:6px;margin:8px 0;align-items:center">
      <button class="iconbtn" id="evRun">Run eval</button>
      <label class="fradio"><input type="checkbox" id="evJudge"><span>also score with a model (costs money)</span></label>
    </div>
    <div id="evOut"></div>
  </div>

  <div class="mcpane" id="mcPaneAssets" style="display:none">
    <div class="fnote">Every GENERATE_ASSET run — which model Scenario Intelligence
      recommended, which was chosen, latency, credits and retries. The tool learns
      from this history to prefer the best model per asset type.</div>
    <div class="prov"><h3>Best model per asset type (learned)</h3>
      <div id="asStats" class="flist"></div></div>
    <div class="prov"><h3>Recent generations</h3>
      <div id="asList" class="flist"></div></div>
  </div>
</div></div>

<div class="overlay" id="fOverlay"><div class="card">
  <div style="display:flex;justify-content:space-between;align-items:center">
    <h2>Attach project files</h2><button class="iconbtn" id="fClose">Close</button></div>
  <div class="desc" id="fHint" style="font-size:12px;color:var(--muted);margin-bottom:10px"></div>
  <div class="flist" id="fList"></div>
</div></div>

<script>
const chat=document.getElementById('chat'), box=document.getElementById('box'),
      send=document.getElementById('send');
// ===== دروازه‌ی رندر: هر سه حلقه‌ی انیمیشن به این احترام می‌گذارند =====
// بدون این، خورشید و کهکشان دائم رندر می‌شوند و CPU/GPU را ۱۰۰٪ می‌کنند
// حتی وقتی تب پنهان است یا خورشید اصلاً دیده نمی‌شود.
var VIS={tab:!document.hidden, sun:true};
document.addEventListener('visibilitychange',()=>{VIS.tab=!document.hidden;});
(function(){
  const orb=document.getElementById('orb');
  if(orb&&'IntersectionObserver' in window){
    new IntersectionObserver(es=>{VIS.sun=es[0].isIntersecting;},
      {threshold:0.05}).observe(orb);
  }
})();
// وقتی یک overlay باز است، صفحه‌ی اصلی دیده نمی‌شود → رندر لازم نیست
function anyOverlayOpen(){return !!document.querySelector('.overlay.on');}
function renderActive(){return VIS.tab && VIS.sun && !anyOverlayOpen();}

const S={mode:'auto',memory:true,theme:'dark',autoModels:true,
         voiceLang:'en-US',speak:true,developer:false,agent:''};
try{Object.assign(S,JSON.parse(localStorage.getItem('orchS')||'{}'));}catch(e){}
function saveS(){localStorage.setItem('orchS',JSON.stringify(S));}
function applyS(){
  document.documentElement.setAttribute('data-theme',S.theme);
  theme.value=S.theme; mode.value=S.mode;
  memory.checked=S.memory; autoModels.checked=S.autoModels;
  voiceLang.value=S.voiceLang; speak.checked=S.speak;
  developer.checked=S.developer;
}
// Safe mode — سروری است (owner)، از خودِ سرور می‌خوانیم نه localStorage
(async()=>{ try{
  const sm=await (await fetch('/api/safe_mode')).json();
  const el=document.getElementById('safeMode'); if(el)el.checked=(sm.mode!=='off');
}catch(e){} })();
document.getElementById('safeMode').onchange=async e=>{
  await fetch('/api/safe_mode',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({on:e.target.checked})});
  toast(e.target.checked?'Safe mode on — risky actions need approval':'Safe mode off');
};

let state={projects:[],sessions:[]}, curProj=null, curSess=null, attached=[];

// باید کوتیشن‌ها را هم escape کند: هر جا esc داخل یک صفتِ HTML مثل
// title="..." یا value="..." برود، یک " در متن صفت را زودتر می‌بندد و
// بقیه‌ی مارک‌آپ خراب می‌شود. (تیک‌های ابزار و ویرایشگر نقش دقیقاً همین شدند.)
function esc(s){return String(s==null?'':s)
  .replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;')
  .replace(/"/g,'&quot;').replace(/'/g,'&#39;');}
function toast(msg,type){const w=document.getElementById('toasts');
  const d=document.createElement('div');d.className='toast'+(type?' '+type:'');d.textContent=msg;
  w.appendChild(d);setTimeout(()=>{d.style.opacity='0';d.style.transition='opacity .3s';
    setTimeout(()=>d.remove(),300);},2600);}
function inlineMd(s){
  s=s.replace(/`([^`]+)`/g,(m,c)=>'<code class="ic">'+c+'</code>');
  // تصویر (مثل دارایی‌های تولیدشده) — قبل از لینک، وگرنه لینک نصفه‌اش را می‌گیرد
  s=s.replace(/!\[([^\]]*)\]\((https?:[^)\s]+)\)/g,
    '<a href="$2" target="_blank" rel="noopener"><img src="$2" alt="$1" '+
    'style="max-width:280px;border-radius:10px;margin:6px 0;display:block;'+
    'border:1px solid var(--line)"></a>');
  s=s.replace(/\*\*([^*]+)\*\*/g,'<b>$1</b>');
  s=s.replace(/(^|[^*])\*([^*\n]+)\*/g,'$1<i>$2</i>');
  s=s.replace(/\[([^\]]+)\]\((https?:[^)\s]+)\)/g,'<a href="$2" target="_blank" rel="noopener">$1</a>');
  return s;
}
function render(src){
  const blocks=[];
  src=src.replace(/```(\w*)\n?([\s\S]*?)```/g,function(m,lang,code){
    blocks.push({lang:lang||'',code:code.replace(/\n$/,'')});return '@@CB'+(blocks.length-1)+'@@';});
  const oi=src.indexOf('```');
  if(oi>=0){const a=src.slice(oi+3),nl=a.indexOf('\n');
    blocks.push({lang:(nl>=0?a.slice(0,nl):'').trim(),code:nl>=0?a.slice(nl+1):''});
    src=src.slice(0,oi)+'@@CB'+(blocks.length-1)+'@@';}
  const lines=src.split('\n');let html='',listType=null,items=[],para=[];
  function closeList(){if(listType){html+='<'+listType+' class="md">'+items.map(function(x){return '<li>'+inlineMd(x)+'</li>';}).join('')+'</'+listType+'>';listType=null;items=[];}}
  function closePara(){if(para.length){html+='<p>'+inlineMd(esc(para.join(' ')))+'</p>';para=[];}}
  for(const ln of lines){
    const t=ln.trim();
    if(/^@@CB\d+@@$/.test(t)){closeList();closePara();html+=t;continue;}
    if(t===''){closeList();closePara();continue;}
    const mh=t.match(/^(#{1,5})\s+(.*)$/);
    if(mh){closeList();closePara();const lv=Math.min(mh[1].length+1,5);
      html+='<h'+lv+' class="md">'+inlineMd(esc(mh[2]))+'</h'+lv+'>';continue;}
    if(/^(---|\*\*\*|___)$/.test(t)){closeList();closePara();html+='<hr class="md">';continue;}
    if(/^>\s?/.test(t)){closeList();closePara();
      html+='<blockquote class="md">'+inlineMd(esc(t.replace(/^>\s?/,'')))+'</blockquote>';continue;}
    const mu=t.match(/^[-*+]\s+(.*)$/),mo=t.match(/^(\d+)[.)]\s+(.*)$/);
    if(mu){if(listType!=='ul'){closeList();closePara();listType='ul';}items.push(esc(mu[1]));continue;}
    if(mo){if(listType!=='ol'){closeList();closePara();listType='ol';}items.push(esc(mo[2]));continue;}
    closeList();para.push(t);
  }
  closeList();closePara();
  html=html.replace(/@@CB(\d+)@@/g,function(m,idx){const b=blocks[+idx]||{code:'',lang:''};
    return '<div class="codewrap"><div class="codehead"><span>'+esc(b.lang||'code')+
      '</span><button class="ccopy" onclick="copyCode(this)">Copy</button></div>'+
      '<pre><code>'+esc(b.code)+'</code></pre></div>';});
  return html;
}
window.copyCode=el=>{const w=el.closest('.codewrap');const c=w.querySelector('code').innerText;
  navigator.clipboard.writeText(c).then(()=>{el.textContent='Copied';setTimeout(()=>el.textContent='Copy',1200);});};
function bubble(cls,html,meta){
  const d=document.createElement('div');d.className='msg '+cls;
  const tools='<div class="tools">'+
    '<button class="tbtn" data-act="copy">📋 Copy</button>'+
    (cls==='me'?'<button class="tbtn" data-act="edit">✎ Edit</button>':'')+
    '</div>';
  d.innerHTML='<div class="who '+cls+'">'+(cls==='me'?'You':'AI')+'</div>'+
    '<div class="body">'+(meta?'<div class="meta">'+meta+'</div>':'')+
    '<div class="content" dir="auto">'+html+'</div>'+tools+'</div>';
  const body=d.querySelector('.body'), content=d.querySelector('.content');
  d.querySelector('[data-act=copy]').onclick=()=>{
    navigator.clipboard.writeText(content.innerText).then(()=>{
      const b=d.querySelector('[data-act=copy]');b.textContent='✓ Copied';
      setTimeout(()=>b.textContent='📋 Copy',1200);});};
  const eb=d.querySelector('[data-act=edit]');
  if(eb) eb.onclick=async()=>{
    const txt=content.innerText;
    // تعداد پیام‌های قبل از این حباب = همان تعداد که باید در سرور نگه داشته شود
    const msgs=[...chat.querySelectorAll('.msg')];
    const idx=msgs.indexOf(d);
    if(idx>=0 && curSess){
      try{await fetch('/api/session/truncate',{method:'POST',
        headers:{'Content-Type':'application/json'},
        body:JSON.stringify({session_id:curSess,keep:idx})});}catch(e){}
    }
    // این پیام و همه‌ی پاسخ‌های بعدش را از صفحه بردار — ویرایش واقعاً «جای‌گزین» است
    let n=d; while(n){const nx=n.nextElementSibling; n.remove(); n=nx;}
    box.value=txt; box.style.height=''; box.focus();
    try{await refresh(false); renderSidebar();}catch(e){}
  };
  chat.appendChild(d);
  document.querySelector('.wrap').scrollTop=1e9;return content;
}

function project(){return state.projects.find(p=>p.id===curProj);}
function sessionsOf(p){return state.sessions.filter(s=>s.project_id===p);}

function renderSidebar(){
  const sel=document.getElementById('projSel');
  sel.innerHTML=state.projects.map(p=>'<option value="'+p.id+'">'+esc(p.name)+'</option>').join('');
  sel.value=curProj;
  document.getElementById('proj').textContent=project()?project().name:'';
  const L=document.getElementById('chatList');
  L.innerHTML='';
  const ordered=sessionsOf(curProj).slice().sort((a,b)=>
    ((b.pos!==undefined?b.pos:b.created)-(a.pos!==undefined?a.pos:a.created)));
  ordered.forEach(s=>{
    const d=document.createElement('div');
    d.className='citem'+(s.id===curSess?' on':'');
    d.draggable=true;d.dataset.sid=s.id;
    d.addEventListener('dragstart',ev=>{ev.dataTransfer.setData('text',s.id);d.style.opacity='.4';});
    d.addEventListener('dragend',()=>{d.style.opacity='';});
    d.addEventListener('dragover',ev=>{ev.preventDefault();
      const box=d.getBoundingClientRect(),after=(ev.clientY-box.top)>box.height/2;
      d.style.borderTop=after?'':'2px solid var(--accent)';
      d.style.borderBottom=after?'2px solid var(--accent)':'';});
    d.addEventListener('dragleave',()=>{d.style.borderTop='';d.style.borderBottom='';});
    d.addEventListener('drop',async ev=>{ev.preventDefault();
      d.style.borderTop='';d.style.borderBottom='';
      const drag=ev.dataTransfer.getData('text');if(drag===s.id)return;
      const box=d.getBoundingClientRect(),after=(ev.clientY-box.top)>box.height/2;
      const el=[...L.children].find(c=>c.dataset.sid===drag);if(!el)return;
      L.insertBefore(el,after?d.nextSibling:d);
      const ids=[...L.children].map(c=>c.dataset.sid);
      await fetch('/api/session_reorder',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({ids})});
      await refresh(false);renderSidebar();});
    d.innerHTML='<span>'+esc(s.title||'Untitled')+'</span>'+
      '<span class="x ren" title="rename">✎</span><span class="x xdel" title="delete">✕</span>';
    d.querySelector('span').onclick=()=>{loadSession(s.id);closeSide();};
    d.onclick=e=>{ if(!e.target.classList.contains('x')){loadSession(s.id);closeSide();} };
    d.querySelector('.ren').onclick=async e=>{e.stopPropagation();
      const nt=prompt('Rename chat:',s.title||'');if(nt===null||!nt.trim())return;
      await fetch('/api/session/'+s.id,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({title:nt.trim()})});
      await refresh(false);renderSidebar();
      if(curSess===s.id)document.getElementById('chatTitle').textContent=nt.trim();};
    d.querySelector('.xdel').onclick=async e=>{e.stopPropagation();
      await fetch('/api/session/'+s.id,{method:'DELETE'});await refresh(false);
      if(curSess===s.id){curSess=null;newChatUI();}renderSidebar();};
    L.appendChild(d);
  });
}
function newChatUI(){
  chat.innerHTML='';document.getElementById('hero').classList.remove('hide');
  document.getElementById('chatTitle').textContent='New chat';
  attached=[];renderAttach();
}
function loadSession(id){
  curSess=id;const s=state.sessions.find(x=>x.id===id);if(!s)return;
  document.getElementById('hero').classList.add('hide');
  document.getElementById('chatTitle').textContent=s.title||'Untitled';
  chat.innerHTML='';
  (s.messages||[]).forEach(m=>{
    if(m.role==='user') bubble('me',esc(m.content));
    else bubble('ai',render(m.content),m.meta||'');
  });
  renderSidebar();
}
async function refresh(pick=true){
  state=await (await fetch('/api/state')).json();
  if(!curProj||!project()) curProj=state.projects[0].id;
  if(pick&&!curSess){const ss=sessionsOf(curProj);if(ss.length)curSess=ss[ss.length-1].id;}
  renderSidebar();
}

document.getElementById('projSel').onchange=e=>{
  curProj=e.target.value;curSess=null;newChatUI();renderSidebar();refreshConnections();};
document.getElementById('projAdd').onclick=async()=>{
  const name=prompt('Project name:');if(!name)return;
  const folder=prompt('Project folder path (optional, e.g. C:\\Users\\you\\myproject):')||'';
  const r=await(await fetch('/api/project',{method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({name,folder})})).json();
  await refresh(false);curProj=r.id;curSess=null;newChatUI();renderSidebar();};
document.getElementById('folderBtn').onclick=async()=>{
  const p=project();if(!p)return;
  const folder=prompt('Folder path for "'+p.name+'":',p.folder||'');
  if(folder===null)return;
  await fetch('/api/project/'+p.id,{method:'POST',
    headers:{'Content-Type':'application/json'},body:JSON.stringify({folder})});
  await refresh(false);renderSidebar();};

document.getElementById('newBtn').onclick=()=>{curSess=null;newChatUI();renderSidebar();closeSide();};

// mobile sidebar
const sideEl=document.querySelector('aside'),shade=document.getElementById('sideShade');
function closeSide(){sideEl.classList.remove('open');shade.classList.remove('on');}
menuBtn.onclick=()=>{sideEl.classList.toggle('open');
  shade.classList.toggle('on',sideEl.classList.contains('open'));};
shade.onclick=closeSide;

// attach files
function renderAttach(){
  const fileChips=attached.map(f=>
    '<span class="fchip" title="click to remove" onclick="rmAttach(\''+f+'\')">📄 '+esc(f)+' <b style="color:#f07b7b">✕</b></span>').join('');
  const ghChips=(ghAttached||[]).map((g,i)=>
    '<span class="fchip" onclick="rmGh('+i+')" title="click to remove"> '+esc(g.path.split('/').pop())+' <b style="color:#f07b7b">✕</b></span>').join('');
  const lcChips=(localAttached||[]).map((l,i)=>
    '<span class="fchip" onclick="rmLocal('+i+')" title="click to remove">💻 '+esc(l.name)+' <b style="color:#f07b7b">✕</b></span>').join('');
  const goChips=(googAttached||[]).map((g,i)=>
    '<span class="fchip" onclick="rmGoog('+i+')" title="click to remove">📁 '+esc(g.name)+' <b style="color:#f07b7b">✕</b></span>').join('');
  document.getElementById('attachbar').innerHTML=fileChips+ghChips+lcChips+goChips;
}
window.rmAttach=f=>{attached=attached.filter(x=>x!==f);renderAttach();};
window.rmGh=i=>{ghAttached.splice(i,1);renderAttach();};
window.rmLocal=i=>{localAttached.splice(i,1);renderAttach();};
window.rmGoog=i=>{googAttached.splice(i,1);renderAttach();};

// ===== Google (Drive + Gmail) =====
let googAttached=[];
const googOv=document.getElementById('googOverlay');
document.getElementById('googClose').onclick=()=>googOv.classList.remove('on');
googOv.onclick=e=>{if(e.target===googOv)googOv.classList.remove('on');};
async function openGoog(){googOv.classList.add('on');closeSide();await googRender();}
async function googRender(){
  const B=document.getElementById('googBody');B.innerHTML='<div class="typing">loading…</div>';
  const st=await (await fetch('/api/google/status')).json();
  if(!st.configured){
    B.innerHTML='<div class="desc" style="font-size:12px;color:var(--muted);line-height:1.6;margin-bottom:10px">'+
      'First, create an OAuth client in Google Cloud (see the guide I gave you), then paste it here.<br>'+
      'Add this exact redirect URI in Google Cloud: <b style="color:var(--accent)">'+esc(st.redirect_uri)+'</b></div>'+
      '<input type="text" id="gCid" placeholder="Client ID" style="width:100%;margin-bottom:8px">'+
      '<input type="password" id="gSec" placeholder="Client secret" style="width:100%;margin-bottom:10px">'+
      '<button class="send" id="gSave" style="height:38px;padding:0 16px;font-size:14px">Save</button>';
    document.getElementById('gSave').onclick=async()=>{
      await fetch('/api/google/config',{method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({client_id:document.getElementById('gCid').value.trim(),client_secret:document.getElementById('gSec').value.trim()})});
      toast('Saved','ok');googRender();};
    return;
  }
  if(!st.connected){
    B.innerHTML='<div class="desc" style="font-size:12px;color:var(--muted);margin-bottom:12px">Client saved. Now authorize access to your Google account.</div>'+
      '<button class="send" id="gAuth" style="height:40px;padding:0 20px;font-size:14px">🔓 Authorize Google</button>'+
      ' <button class="iconbtn" id="gRe">Re-check</button>';
    document.getElementById('gAuth').onclick=()=>window.open('/api/google/auth','_blank');
    document.getElementById('gRe').onclick=googRender;
    return;
  }
  B.innerHTML='<div class="ghpath">Connected as <b style="color:var(--accent)">'+esc(st.email)+'</b>'+
    ' <button class="iconbtn" id="gOut" style="padding:3px 8px;font-size:11px;margin-left:8px">Disconnect</button></div>'+
    '<div style="display:flex;gap:6px;margin:8px 0" id="gTabs">'+
    '<button class="iconbtn wstab on" data-g="drive">Drive</button>'+
    '<button class="iconbtn wstab" data-g="gmail">Gmail</button></div><div id="gList">loading…</div>';
  document.getElementById('gOut').onclick=async()=>{await fetch('/api/google/disconnect',{method:'POST'});googRender();refreshConnections();};
  let gtab='drive';
  async function gload(){const L=document.getElementById('gList');L.innerHTML='<div class="typing">loading…</div>';
    if(gtab==='drive'){const files=await (await fetch('/api/drive/list')).json();
      if(files.error){L.innerHTML='error: '+esc(files.error);return;}
      L.innerHTML='<div class="flist">'+files.map(f=>'<div class="fitem2" data-id="'+f.id+'" data-name="'+esc(f.name)+'" data-mime="'+esc(f.mimeType)+'">📄 '+esc(f.name)+'</div>').join('')+'</div>';
      document.querySelectorAll('#gList .fitem2').forEach(el=>el.onclick=()=>{
        if(googAttached.length<4)googAttached.push({id:el.dataset.id,name:el.dataset.name,mime:el.dataset.mime});
        renderAttach();googOv.classList.remove('on');toast('Drive file attached','ok');});
    } else {const msgs=await (await fetch('/api/gmail/list')).json();
      if(msgs.error){L.innerHTML='error: '+esc(msgs.error);return;}
      L.innerHTML='<div class="flist">'+msgs.map(m=>'<div class="fitem2" style="flex-direction:column;align-items:flex-start">'+
        '<b style="font-size:13px">'+esc(m.subject)+'</b><span style="font-size:11px;color:var(--muted)">'+esc(m.from)+'</span>'+
        '<span style="font-size:12px;color:var(--muted)">'+esc(m.snippet)+'</span></div>').join('')+'</div>';
    }}
  document.querySelectorAll('#gTabs .wstab').forEach(b=>b.onclick=()=>{gtab=b.getAttribute('data-g');
    document.querySelectorAll('#gTabs .wstab').forEach(x=>x.classList.toggle('on',x===b));gload();});
  gload();
}
document.getElementById('cnGoogBtn').onclick=openGoog;

// ===== connect to this computer (files / folder) =====
const TEXT_EXT=['.py','.js','.ts','.jsx','.tsx','.json','.md','.txt','.html','.css','.c',
  '.cpp','.h','.cs','.java','.go','.rs','.toml','.yaml','.yml','.ini','.cfg','.sql','.sh','.vue','.php','.rb'];
function isText(name){const n=name.toLowerCase();return TEXT_EXT.some(e=>n.endsWith(e));}
async function addLocalFile(name,fileObj){
  if(!isText(name)){toast(name+': only text/code files','err');return;}
  if(fileObj.size>400*1024){toast(name+': file too big (max 400KB)','err');return;}
  if(localAttached.length>=6){toast('Max 6 files','err');return;}
  const content=await fileObj.text();
  localAttached.push({name,content});renderAttach();
}
async function openLocalPicker(){
  if('showDirectoryPicker' in window){
    try{
      const dir=await window.showDirectoryPicker();
      const files=[];await walkDir(dir,'',files,0);
      openLocalBrowser(dir.name,files);
    }catch(e){/* cancelled */}
  } else { localInput.click(); }
}
localInput.onchange=async()=>{
  for(const f of [...localInput.files]) await addLocalFile(f.name,f);
  localInput.value='';
  if(localAttached.length)toast(localAttached.length+' file(s) attached','ok');
};
async function walkDir(handle,prefix,out,depth){
  if(depth>4||out.length>400)return;
  for await(const [name,h] of handle.entries()){
    if(name.startsWith('.')||name==='node_modules'||name==='__pycache__')continue;
    const path=prefix?prefix+'/'+name:name;
    if(h.kind==='file'){ if(isText(name)) out.push({path,handle:h}); }
    else await walkDir(h,path,out,depth+1);
  }
}
function openLocalBrowser(root,files){
  document.getElementById('fHint').textContent='💻 '+root+' — '+files.length+' text files';
  document.getElementById('fOverlay').classList.add('on');
  document.getElementById('fList').innerHTML=files.length?files.map((f,i)=>
    '<div class="fitem" data-i="'+i+'">📄 <span>'+esc(f.path)+'</span></div>').join('')
    :'<div class="desc">No readable files.</div>';
  document.querySelectorAll('#fList .fitem').forEach(el=>el.onclick=async()=>{
    const f=files[+el.getAttribute('data-i')];const file=await f.handle.getFile();
    await addLocalFile(f.path.split('/').pop(),file);
    document.getElementById('fOverlay').classList.remove('on');});
}

// media (images/videos) + github attachments
let media=[];
let ghAttached=[];
let localAttached=[];
let kgRAF=null;
function renderMedia(){
  const bar=document.getElementById('attachbar');
  bar.querySelectorAll('.mchip').forEach(e=>e.remove());
  media.forEach((m,i)=>{
    const s=document.createElement('span');s.className='fchip mchip';
    s.title='click to remove';
    s.innerHTML=(m.kind==='image'
      ?'<img src="'+m.dataurl+'" style="height:26px;border-radius:4px;vertical-align:middle;margin-right:5px">'
      :'🎬 ')+esc(m.name)+' <b style="color:#f07b7b">✕</b>';
    s.onclick=()=>{media.splice(i,1);renderMedia();};
    bar.appendChild(s);});
}
function openMediaPicker(){mediaInput.click();}
mediaInput.onchange=()=>{
  [...mediaInput.files].forEach(f=>{
    const isVid=f.type.startsWith('video');
    if(isVid&&f.size>15*1024*1024){toast(f.name+': video too large (max 15 MB)','err');return;}
    if(!isVid&&f.size>8*1024*1024){toast(f.name+': image too large (max 8 MB)','err');return;}
    const rd=new FileReader();
    rd.onload=()=>{media.push({name:f.name,mime:f.type,
      kind:isVid?'video':'image',dataurl:rd.result});renderMedia();};
    rd.readAsDataURL(f);});
  mediaInput.value='';
};
async function openProjectFiles(){
  const p=project();
  const hint=document.getElementById('fHint');
  document.getElementById('fOverlay').classList.add('on');
  if(!p||!p.folder){hint.textContent='No folder set for this project. Use "Set" next to Project folder in the sidebar.';
    document.getElementById('fList').innerHTML='';return;}
  hint.textContent=p.folder;
  const files=await(await fetch('/api/files?project_id='+p.id)).json();
  document.getElementById('fList').innerHTML=files.length?files.map(f=>
    '<div class="fitem" data-p="'+esc(f.path)+'">📄 <span>'+esc(f.path)+
    '</span><span class="sz">'+(f.size/1024).toFixed(1)+' KB</span></div>').join('')
    :'<div class="desc">No readable files found.</div>';
  document.querySelectorAll('.fitem').forEach(el=>el.onclick=()=>{
    const f=el.getAttribute('data-p');
    if(!attached.includes(f)&&attached.length<4)attached.push(f);
    renderAttach();document.getElementById('fOverlay').classList.remove('on');});
}
document.getElementById('fClose').onclick=()=>document.getElementById('fOverlay').classList.remove('on');

// ---- one attach button with a menu, instead of three ----
const atMenu=document.getElementById('attachMenu');
document.getElementById('attachMenuBtn').onclick=e=>{
  e.stopPropagation();atMenu.classList.toggle('on');};
document.addEventListener('click',()=>atMenu.classList.remove('on'));
atMenu.onclick=e=>{
  const b=e.target.closest('button');if(!b)return;
  atMenu.classList.remove('on');
  const a=b.getAttribute('data-a');
  if(a==='project')openProjectFiles();
  else if(a==='local')openLocalPicker();
  else if(a==='media')openMediaPicker();
};

// ---- stop / regenerate ----
let inFlight=null, lastPrompt='', runId='';
function setBusy(on){
  document.getElementById('stopBtn').style.display=on?'':'none';
  document.getElementById('regenBtn').style.display=on?'none':'';
}
document.getElementById('stopBtn').onclick=async()=>{
  // اول به سرور بگو متوقف کند (وگرنه پشت صحنه ادامه می‌دهد و هزینه می‌سازد)
  if(runId){try{await fetch('/api/cancel',{method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({run_id:runId})});}catch(e){}}
  if(inFlight){try{inFlight.abort();}catch(e){}}
  toast('Stopping…');
};
document.getElementById('regenBtn').onclick=()=>{
  if(!lastPrompt){toast('Nothing to regenerate yet','err');return;}
  box.value=lastPrompt;ask();
};
// دکمه‌ی Retry که در پیام‌های خطا نشان داده می‌شود — همان درخواست را دوباره می‌زند
window.retryLast=()=>{ if(lastPrompt){ box.value=lastPrompt; ask(); } };
function errRetry(){ return '<div style="margin-top:8px"><button class="tbtn" '+
  'onclick="retryLast()">↻ Retry</button></div>'; }

async function ask(){
  const text=box.value.trim();if(!text&&!media.length)return;
  lastPrompt=text; inFlight=new AbortController(); setBusy(true);
  box.value='';box.style.height='';send.disabled=true;
  document.getElementById('hero').classList.add('hide');
  let meHtml=esc(text||'(media)');
  media.forEach(m=>{ if(m.kind==='image')
    meHtml+='<br><img src="'+m.dataurl+'" style="max-width:220px;border-radius:8px;margin-top:6px">';
    else meHtml+='<br>🎬 '+esc(m.name); });
  bubble('me',meHtml);
  const wait=bubble('ai','');
  const stop=startThinking(wait,S.mode);
  window.__act=AGENTS_FOR[S.mode]||AGENTS_FOR.auto;
  galaxyActive(true);
  const sendMedia=media;media=[];renderMedia();
  // ایجنت ابزاردار هم استریم می‌شود — گام‌هایش زنده می‌آید و قابل توقف است
  const canStream = sendMedia.length===0 && (!!S.agent ||
    ['auto','smart','fast','balanced','coding','research','creative','expert']
      .indexOf(S.mode)>=0);
  function tagLine(role,model){let t='◆ '+esc(role||'Assistant');
    if(model)t+=' <span style="opacity:.7">· '+esc(model)+'</span>';return t;}
  function renderTrace(tr){
    if(!tr||!tr.length)return '';
    const rows=tr.map(s=>'<div class="steprow"><span class="tn">'+s.step+'. '+esc(s.tool)+
      '</span> <span class="args">'+esc(JSON.stringify(s.args||{}))+'</span>'+
      (s.ok?'':' <span class="bad">failed</span>')+
      '<pre>'+esc(s.observation||'')+'</pre></div>').join('');
    return '<details class="steps"><summary>🔧 '+tr.length+' tool step'+
      (tr.length>1?'s':'')+' — click to inspect</summary><div class="sbody">'+rows+'</div></details>';
  }
  try{
    if(canStream){
      const res=await fetch('/api/ask_stream',{method:'POST',signal:inFlight.signal,
        headers:{'Content-Type':'application/json'},
        body:JSON.stringify({prompt:text||' ',mode:S.mode,use_memory:S.memory,
          agent:S.agent||'',run_id:runId,
          session_id:curSess,project_id:curProj,files:attached,github_files:ghAttached,
          local_files:localAttached,google_files:googAttached})});
      const reader=res.body.getReader(),dec=new TextDecoder();let buf='',acc='',started=false;
      let steps=[];
      while(true){const {value,done}=await reader.read();if(done)break;
        buf+=dec.decode(value,{stream:true});let ix;
        while((ix=buf.indexOf('\n\n'))>=0){
          const line=buf.slice(0,ix);buf=buf.slice(ix+2);
          if(!line.startsWith('data:'))continue;
          let j;try{j=JSON.parse(line.slice(5).trim());}catch(e){continue;}
          if(j.run_id){ runId=j.run_id; }
          else if(j.progress!==undefined){ if(!started){started=true;stop();}
            steps.push(j.progress);
            wait.innerHTML='<div class="meta typing">working…</div><div class="livesteps">'+
              steps.slice(-7).map(s=>'<div>'+esc(s)+'</div>').join('')+'</div>';
            document.querySelector('.wrap').scrollTop=1e9;}
          else if(j.cancelled){ if(!started)stop();
            wait.innerHTML='<div class="meta">stopped</div>'+
              '<span style="color:var(--muted)">Stopped after '+(j.steps||0)+' step(s). Nothing was saved.</span>';}
          else if(j.delta!==undefined){ if(!started){started=true;stop();}
            acc+=j.delta;wait.innerHTML='<div class="meta typing">streaming…</div>'+render(acc);
            document.querySelector('.wrap').scrollTop=1e9;}
          else if(j.error){ if(!started)stop(); wait.innerHTML='<div class="meta">error</div>'+esc(j.error)+errRetry();}
          else if(j.done){ if(j.session_id)curSess=j.session_id;
            if(j.answer!==undefined)acc=j.answer;
            wait.innerHTML='<div class="meta">'+tagLine(j.role,j.model)+'</div>'+
              renderTrace(j.trace)+render(acc);
            await refresh(false);renderSidebar();
            document.getElementById('chatTitle').textContent=
              (state.sessions.find(s=>s.id===curSess)||{}).title||'Chat';
            speakOut(acc);}
        }
      }
      stop();galaxyActive(false);window.__act=[];loadTele();
    } else {
      const r=await fetch('/api/ask',{method:'POST',signal:inFlight.signal,
        headers:{'Content-Type':'application/json'},
        body:JSON.stringify({prompt:text||'Describe this.',mode:S.mode,use_memory:S.memory,
          agent:S.agent||'',
          developer:S.developer,session_id:curSess,project_id:curProj,files:attached,
          github_files:ghAttached,local_files:localAttached,
          media:sendMedia.map(m=>({name:m.name,mime:m.mime,kind:m.kind,dataurl:m.dataurl}))})});
      const d=await r.json();
      stop();galaxyActive(false);window.__act=[];loadTele();
      if(d.session_id)curSess=d.session_id;
      if(d.ok){
        let tag=tagLine(d.role,d.model);
        if(d.contributors&&d.contributors.length>1)tag='◆ '+esc(d.role||'Assistant')+' <span style="opacity:.7">· '+esc(d.contributors.join(' , '))+'</span>';
        wait.innerHTML='<div class="meta">'+tag+'</div>'+renderTrace(d.trace)+render(d.answer);
        await refresh(false);renderSidebar();
        document.getElementById('chatTitle').textContent=
          (state.sessions.find(s=>s.id===curSess)||{}).title||'Chat';
        speakOut(d.answer);
      } else { wait.innerHTML='<div class="meta">error</div>'+esc(d.error||'')+errRetry(); await refresh(false);renderSidebar(); }
    }
  }catch(e){stop();galaxyActive(false);window.__act=[];
    if(e&&e.name==='AbortError'){
      wait.innerHTML='<div class="meta">stopped</div>'+
        '<span style="color:var(--muted)">You stopped this answer.</span>';
    } else {
      wait.innerHTML='<div class="meta">connection issue</div>Your chat is saved.'+errRetry();
    }}
  inFlight=null; setBusy(false);
  attached=[];ghAttached=[];localAttached=[];googAttached=[];renderAttach();
  send.disabled=false;box.focus();
  ansCount++; if(S.memory && ansCount%3===0) suggestMemory();
}

// ===== self-evolution: suggest memories (approval-gated) =====
let ansCount=0, suggestions=[];
async function suggestMemory(){
  if(!curSess)return;
  try{ suggestions=await (await fetch('/api/suggest_memory',{method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({session_id:curSess,project_id:curProj})})).json()||[]; }
  catch(e){ suggestions=[]; }
  suggBanner();
}
function suggBanner(){
  const bar=document.getElementById('suggBar');
  if(suggestions.length){bar.style.display='';
    bar.textContent='💡 '+suggestions.length+' thing'+(suggestions.length>1?'s':'')+' worth remembering — review';}
  else{bar.style.display='none';document.getElementById('suggOverlay').classList.remove('on');}
}
function renderSugg(){
  document.getElementById('suggList').innerHTML=suggestions.length?suggestions.map((s,i)=>
    '<div class="memitem"><span class="mt">['+esc(s.kind)+'] '+esc(s.text)+'</span>'+
    '<span class="sugadd" data-add="'+i+'">＋ save</span>'+
    '<span class="sugdis" data-dis="'+i+'">dismiss</span></div>').join('')
    :'<div class="ghpath">All reviewed.</div>';
  document.querySelectorAll('#suggList [data-add]').forEach(el=>el.onclick=async()=>{
    const s=suggestions[+el.getAttribute('data-add')];if(!s)return;
    await fetch('/api/memory',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({text:s.text,kind:s.kind,project_id:s.kind==='project'?(curProj||''):''})});
    suggestions=suggestions.filter(x=>x!==s);toast('Saved to memory','ok');renderSugg();suggBanner();});
  document.querySelectorAll('#suggList [data-dis]').forEach(el=>el.onclick=()=>{
    const s=suggestions[+el.getAttribute('data-dis')];suggestions=suggestions.filter(x=>x!==s);renderSugg();suggBanner();});
}
document.getElementById('suggBar').onclick=()=>{renderSugg();document.getElementById('suggOverlay').classList.add('on');};
document.getElementById('suggClose').onclick=()=>document.getElementById('suggOverlay').classList.remove('on');
document.getElementById('suggOverlay').onclick=e=>{if(e.target===document.getElementById('suggOverlay'))document.getElementById('suggOverlay').classList.remove('on');};

// ===== live thinking visualization =====
function startThinking(el,mode){
  const full=['Planning','Routing','Working','Reviewing','Finalizing'];
  const team=(mode==='expert'||mode==='architecture');
  const stages=team?['Planning','Architect','Programmer','Reviewer','Optimizer','Finalizing']:full;
  el.innerHTML='<div class="think">'+stages.map((s,i)=>
    '<div class="trow" data-i="'+i+'"><span class="tlabel">'+s+'</span>'+
    '<span class="tbar"><i></i></span></div>').join('')+'</div>';
  const rows=[...el.querySelectorAll('.trow')];let cur=0,dead=false;
  function step(){
    if(dead)return;
    rows.forEach((r,i)=>{r.classList.toggle('on',i===cur);
      r.querySelector('i').style.width=(i<cur?100:i===cur?70:0)+'%';});
    cur=(cur+1)%rows.length;
    setTimeout(step, team?520:360);
  }
  step();
  return ()=>{dead=true;};
}
send.onclick=ask;
box.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();ask();}});
box.addEventListener('input',()=>{box.style.height='auto';
  box.style.height=Math.min(box.scrollHeight,180)+'px';});

// settings + models
const setOv=document.getElementById('setOverlay'),mOv=document.getElementById('mOverlay');
async function loadBudget(){try{const b=await (await fetch('/api/budget')).json();
  document.getElementById('budgetIn').value=b.limit||0;
  document.getElementById('setSpend').textContent='$'+(b.spend||0).toFixed(3);}catch(e){}}
function fmtTok(n){n=n||0;return n>=1e6?(n/1e6).toFixed(2)+'M':n>=1e3?(n/1e3).toFixed(1)+'k':(''+n);}
async function loadUsage(){
  const box=document.getElementById('usageBox');if(!box)return;
  try{
    // ابتدا metrics/summary (داده واقعی) را امتحان کن
    let rows=[], totalCost=0, isReal=false;
    try{
      const ms=await (await fetch('/api/metrics/summary')).json();
      if(ms.ok!==false && ms.rows>0 && ms.by_provider && Object.keys(ms.by_provider).length){
        rows=Object.entries(ms.by_provider).map(([pv,v])=>({
          provider:pv, tokens:v.tokens||0, cost:v.cost||0, calls:v.calls||0,
          cache_hits:v.cache_hits||0
        })).sort((a,b)=>b.cost-a.cost);
        totalCost=ms.total_cost_usd||0;
        isReal=true;
      }
    }catch(_){}
    // fallback به تخمین اگر metrics خالی بود
    if(!rows.length){
      const u=await (await fetch('/api/usage')).json();
      rows=u.providers||[];
      totalCost=u.total_cost||0;
    }
    if(!rows.length){box.innerHTML='No usage recorded yet.';return;}
    const max=Math.max(1,...rows.map(r=>r.tokens||0));
    box.innerHTML=rows.map(r=>{
      const w=Math.round((r.tokens||0)/max*100);
      const cacheNote=r.cache_hits>0?' · '+fmtTok(r.cache_hits)+' cached':'';
      return '<div style="margin:7px 0">'+
        '<div style="display:flex;justify-content:space-between;font-size:12px">'+
          '<b style="color:var(--text);text-transform:capitalize">'+esc(r.provider)+'</b>'+
          '<span>'+fmtTok(r.tokens)+' tok · $'+(r.cost||0).toFixed(4)+' · '+(r.calls||0)+' calls'+cacheNote+'</span></div>'+
        '<div style="height:5px;background:var(--panel2);border-radius:3px;overflow:hidden;margin-top:3px">'+
          '<i style="display:block;height:100%;width:'+w+'%;background:var(--accent)"></i></div></div>';
    }).join('')+
    '<div style="margin-top:8px;font-size:12px">Total: <b>$'+totalCost.toFixed(4)+'</b>'+
      (isReal?' <span style="color:var(--accent);font-size:10px">(real)</span>':' <span style="color:#888;font-size:10px">(est.)</span>')+
      ' <button class="iconbtn" id="usageReset" style="padding:3px 8px;font-size:11px;margin-left:8px">Reset</button></div>';
    const rb=document.getElementById('usageReset');
    if(rb)rb.onclick=async()=>{await fetch('/api/usage/reset',{method:'POST'});loadUsage();loadBudget();};
  }catch(e){box.innerHTML='—';}
}
setBtn.onclick=()=>{setOv.classList.add('on');loadBudget();loadUsage();};
setClose.onclick=()=>setOv.classList.remove('on');
document.getElementById('logoutBtn').onclick=()=>{
  if(confirm('Log out of AI Orchestra?'))location.href='/logout';};
// Architecture modal
const archOv=document.getElementById('archOv');
document.getElementById('orchLogo').onclick=()=>archOv.classList.add('on');
document.getElementById('archClose').onclick=()=>archOv.classList.remove('on');
archOv.onclick=e=>{if(e.target===archOv)archOv.classList.remove('on');};
document.addEventListener('keydown',e=>{if(e.key==='Escape')archOv.classList.remove('on');});

// ── Resize handle برای همه .card پنل‌ها ──
document.querySelectorAll('.overlay .card').forEach(card=>{
  const rz=document.createElement('div');
  rz.className='rz-handle';
  card.appendChild(rz);
  rz.addEventListener('mousedown',e=>{
    e.preventDefault();e.stopPropagation();
    const sx=e.clientX,sy=e.clientY,sw=card.offsetWidth,sh=card.offsetHeight;
    const onMove=e2=>{
      card.style.width=Math.max(320,sw+e2.clientX-sx)+'px';
      card.style.maxHeight=Math.max(200,sh+e2.clientY-sy)+'px';
    };
    const onUp=()=>{
      document.removeEventListener('mousemove',onMove);
      document.removeEventListener('mouseup',onUp);
    };
    document.addEventListener('mousemove',onMove);
    document.addEventListener('mouseup',onUp);
  });
});
document.getElementById('budgetSave').onclick=async()=>{
  const v=parseFloat(document.getElementById('budgetIn').value)||0;
  await fetch('/api/budget',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({limit:v})});
  toast('Budget saved','ok');loadBudget();loadTele();};
document.getElementById('budgetReset').onclick=async()=>{
  await fetch('/api/budget',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({reset:true})});
  toast('Spend reset','ok');loadBudget();loadTele();};
setOv.onclick=e=>{if(e.target===setOv)setOv.classList.remove('on');};
theme.onchange=e=>{S.theme=e.target.value;
  document.documentElement.setAttribute('data-theme',S.theme);saveS();};
mode.onchange=e=>{S.mode=e.target.value;saveS();};
memory.onchange=e=>{S.memory=e.target.checked;saveS();};
developer.onchange=e=>{S.developer=e.target.checked;saveS();};
autoModels.onchange=async e=>{S.autoModels=e.target.checked;saveS();
  if(S.autoModels)await fetch('/api/refresh_models',{method:'POST'});};
voiceLang.onchange=e=>{S.voiceLang=e.target.value;saveS();};
speak.onchange=e=>{S.speak=e.target.checked;saveS();};

// ===== voice: mic input + spoken replies + live conversation loop =====
let recog=null,voiceLoop=false,speaking=false;
function getRecog(){
  if(recog)return recog;
  const SR=window.SpeechRecognition||window.webkitSpeechRecognition;
  if(!SR)return null;
  recog=new SR();recog.interimResults=true;recog.maxAlternatives=1;
  recog.onresult=e=>{
    let interim='',fin='';
    for(let i=e.resultIndex;i<e.results.length;i++){
      const r=e.results[i];
      if(r.isFinal) fin+=r[0].transcript; else interim+=r[0].transcript;
    }
    // زنده نشان بده چی می‌شنود تا بفهمی درست فهمید یا نه
    if(interim){box.value=interim;box.style.height='';}
    if(fin.trim()){box.value=fin;ask();}
  };
  recog.onerror=()=>{};
  recog.onend=()=>{if(voiceLoop&&!speaking){try{recog.start();}catch(e){}}};
  return recog;
}
micBtn.onclick=()=>{
  const r=getRecog();
  if(!r){toast('Voice input needs Chrome or Edge.','err');return;}
  r.lang=S.voiceLang;try{r.start();}catch(e){}
  micBtn.style.borderColor='var(--accent)';
  setTimeout(()=>micBtn.style.borderColor='',4000);
};
try{speechSynthesis.onvoiceschanged=()=>{};speechSynthesis.getVoices();}catch(e){}
function pickVoice(lang){try{const vs=speechSynthesis.getVoices();
  return vs.find(v=>v.lang===lang)||vs.find(v=>v.lang&&v.lang.slice(0,2)===lang.slice(0,2))||null;
}catch(e){return null;}}
let curAudio=null;      // یک المانِ ثابت — با اولین پخش (سلام، داخلِ کلیک) unlock می‌شود
                        // و بقیه‌ی جواب‌ها هم روی همان پخش می‌شوند (مرورگر autoplay را نمی‌بندد)
let ttsWarned=false;
// پخشِ صدا با ElevenLabs؛ اگر وصل نبود یا خطا داد false برمی‌گرداند تا مرورگر جایگزین شود
async function elevenSpeak(text){
  try{
    const res=await fetch('/api/tts',{method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({text:text})});
    if(!res.ok){
      if(!ttsWarned){ttsWarned=true;
        toast(res.status===503?'ElevenLabs وصل نیست — کلید را در سایدبار بزن'
                               :'صدای ElevenLabs نیامد','err');}
      return false;
    }
    const blob=await res.blob();
    if(!blob||blob.size<200||(blob.type&&blob.type.indexOf('audio')<0)) return false;
    const url=URL.createObjectURL(blob);
    try{if(voiceLoop&&recog)recog.stop();}catch(e){}
    if(!curAudio) curAudio=new Audio();
    speaking=true;
    await new Promise(done=>{
      curAudio.onended=()=>{URL.revokeObjectURL(url);done();};
      curAudio.onerror=()=>{URL.revokeObjectURL(url);done();};
      curAudio.src=url; curAudio.play().catch(()=>done());
    });
    speaking=false;
    if(voiceLoop){try{getRecog().start();}catch(e){}}
    return true;
  }catch(e){return false;}
}
async function speakThenListen(text){
  if(await elevenSpeak(text))return;
  // fallback: صدای مرورگر
  try{speechSynthesis.cancel();const g=new SpeechSynthesisUtterance(text);
    g.lang=S.voiceLang;const v=pickVoice(S.voiceLang);if(v)g.voice=v;
    g.onend=()=>{if(voiceLoop){try{getRecog().start();}catch(e){}}};
    speechSynthesis.speak(g);}catch(e){}
  if(voiceLoop){try{getRecog().start();}catch(e){}}
}
liveBtn.onclick=()=>{
  voiceLoop=!voiceLoop;
  try{SUN.bhTarget=voiceLoop?1:0;}catch(e){}
  liveBtn.style.borderColor=voiceLoop?'var(--accent)':'';
  liveBtn.innerHTML=voiceLoop?'🎙<span class="blabel"> Live ●</span>':'🎙<span class="blabel"> Live</span>';
  if(voiceLoop){const r=getRecog();
    if(!r){toast('Voice needs Chrome or Edge.','err');voiceLoop=false;
      try{SUN.bhTarget=0;}catch(e){}return;}
    r.lang=S.voiceLang;
    const greet=S.voiceLang.slice(0,2)==='fa'
      ?'سلام، حالتِ گفتگوی صوتی روشن شد. بفرمایید':'Hi, live voice is on. Go ahead';
    speakThenListen(greet);}
  else{if(recog){try{recog.stop();}catch(e){}} speechSynthesis.cancel();
    if(curAudio){try{curAudio.pause();}catch(e){}}}
};
async function speakOut(text){
  if(!S.speak&&!voiceLoop)return;
  const clean=text.replace(/```[\s\S]*?```/g,' code block ')
                  .replace(/[⎯⚠][\s\S]*$/u,'')                 // بلوکِ بررسیِ سیستمی را نخوان
                  .replace(/[\u{1F000}-\u{1FAFF}\u{2600}-\u{27BF}\u{2B00}-\u{2BFF}]/gu,'') // اموجی‌ها
                  .replace(/[#*_`>\[\]✅❌⏸◆]/g,'')
                  .replace(/\s+/g,' ').trim().slice(0,900);
  if(!clean.trim())return;
  if(await elevenSpeak(clean))return;   // ElevenLabs موفق بود
  // fallback: صدای مرورگر
  try{if(voiceLoop&&recog)recog.stop();}catch(e){}
  speechSynthesis.cancel();
  const u=new SpeechSynthesisUtterance(clean);
  u.lang=S.voiceLang;const v=pickVoice(S.voiceLang);if(v)u.voice=v;
  speaking=true;
  u.onend=()=>{speaking=false;if(voiceLoop){try{getRecog().start();}catch(e){}}};
  u.onerror=()=>{speaking=false;if(voiceLoop){try{getRecog().start();}catch(e){}}};
  speechSynthesis.speak(u);
}
const taskEn={reasoning:'Reasoning',coding:'Coding',fast:'Fast',default:'Default'};
function renderModels(data){
  if(!data.ok){allModels.innerHTML='error: '+esc(data.error||'');return;}
  const sel=data.routes||{},ids=new Set();let s='<div class="prov"><h3>Current selection</h3>';
  for(const t in sel){const f=sel[t][0]||[];ids.add(f[1]||'');
    s+='<div class="row"><span>'+(taskEn[t]||t)+'</span><b>'+esc(f[1]||'-')+'</b></div>';}
  selected.innerHTML=s+'</div>';
  const disc=data.discovered||{};let h='';
  for(const p in disc){const it=disc[p]||[];
    h+='<div class="prov"><h3>'+p+' ('+it.length+')</h3><div class="mlist">'+
    it.map(m=>'<span class="m'+(ids.has(m.id)?' sel':'')+'">'+esc(m.id)+'</span>').join('')+'</div></div>';}
  allModels.innerHTML=h||'no models';
}
async function loadModels(refresh){
  allModels.innerHTML='<div class="typing">loading…</div>';
  const r=await fetch(refresh?'/api/refresh_models':'/api/models',{method:refresh?'POST':'GET'});
  renderModels(await r.json());
}
showModels.onclick=()=>{mOv.classList.add('on');loadModels(false);};
mClose.onclick=()=>mOv.classList.remove('on');
refreshBtn.onclick=()=>loadModels(true);
mOv.onclick=e=>{if(e.target===mOv)mOv.classList.remove('on');};

fetch('/api/providers').then(r=>r.json()).then(list=>{
  chips.innerHTML=list.length?list.map(p=>'<span class="chip">'+p+'</span>').join('')
    :'<span class="chip">no keys set</span>';});

// ===== Mission Control / telemetry =====
const AGENTS_FOR={auto:['Router','Memory'],fast:['Router'],balanced:['Router','Memory'],
  coding:['Planner','Programmer','Reviewer'],research:['Research','Knowledge'],
  creative:['Designer'],expert:['Planner','Architect','Programmer','Reviewer','Optimizer'],
  architecture:['Architect','Research','Reviewer']};
window.__act=[];
let tele={};
function ago(ts){const s=Math.max(0,Math.floor(Date.now()/1000-ts));
  if(s<60)return s+'s ago';if(s<3600)return Math.floor(s/60)+'m ago';
  if(s<86400)return Math.floor(s/3600)+'h ago';return Math.floor(s/86400)+'d ago';}
async function loadTele(){
  try{tele=await (await fetch('/api/telemetry')).json();}catch(e){return;}
  const sp=(tele.spend||0), lim=(tele.limit||0);
  document.getElementById('mstrip').innerHTML=
    '<span class="mc"><span class="dotlive"></span><b>'+(tele.answers||0)+'</b> answers</span>'+
    '<span class="mc">◷ <b>'+(tele.avg_latency||0)+'s</b> avg</span>'+
    '<span class="mc">$ <b>'+sp.toFixed(3)+'</b>'+(lim>0?' / $'+lim:'')+' spent</span>'+
    '<span class="mc">🛰 <b>'+(tele.projects||0)+'</b> projects</span>';
}
function drawMcChart(agents){
  const cv=document.getElementById('mcChart');if(!cv)return;
  const ctx=cv.getContext('2d'),DPR=Math.min(devicePixelRatio||1,2);
  const W=cv.clientWidth||600,H=140;cv.width=W*DPR;cv.height=H*DPR;ctx.setTransform(DPR,0,0,DPR,0,0);
  ctx.clearRect(0,0,W,H);
  const data=(agents||[]).slice(0,6);
  if(!data.length){ctx.fillStyle='#8a99b0';ctx.font='12px "Segoe UI"';ctx.fillText('No activity yet',10,20);return;}
  const max=Math.max(...data.map(a=>a.count)),bw=(W-20)/data.length,pad=10,cols=['#5cc8ff','#ffcf5e','#3fe0b0','#a89bff','#ff8f6b','#8f8bff'];
  data.forEach((a,i)=>{const h=(H-38)*(a.count/max),x=pad+i*bw,y=H-24-h;
    ctx.fillStyle=cols[i%cols.length];const bx=x+bw*0.15,bwd=bw*0.7;
    ctx.beginPath();ctx.roundRect?ctx.roundRect(bx,y,bwd,h,4):ctx.rect(bx,y,bwd,h);ctx.fill();
    ctx.fillStyle='#e8eef7';ctx.font='11px "Segoe UI"';ctx.textAlign='center';
    ctx.fillText(a.count,x+bw/2,y-4);
    ctx.fillStyle='#8a99b0';ctx.fillText(a.role.slice(0,9),x+bw/2,H-8);});
}
function renderMission(){
  const m=tele;
  document.getElementById('mcMetrics').innerHTML=
    [['Answers',m.answers||0],['Model calls',m.model_calls||0],
     ['Spent','$'+(m.spend||0).toFixed(3)],['Avg latency',(m.avg_latency||0)+'s']]
    .map(x=>'<div class="mccard"><div class="k">'+x[0]+'</div><div class="v">'+x[1]+'</div></div>').join('');
  drawMcChart(m.agents);
  const ag=(m.agents||[]);
  document.getElementById('mcAgents').innerHTML=ag.length?ag.map(a=>
    '<div class="tlrow"><span class="rl">'+esc(a.role)+'</span>'+
    '<span class="pr">'+a.count+' task'+(a.count>1?'s':'')+'</span>'+
    '<span class="ago">'+ago(a.last)+'</span></div>').join('')
    :'<div class="pr" style="padding:8px 4px;color:var(--muted)">No activity yet.</div>';
  const rc=(m.recent||[]);
  document.getElementById('mcTimeline').innerHTML=rc.length?rc.map(e=>
    '<div class="tlrow"><span class="rl">'+esc(e.role)+'</span>'+
    '<span class="pr">'+esc(e.prompt||'')+'</span>'+
    '<span class="ago">'+ago(e.ts)+'</span></div>').join('')
    :'<div class="pr" style="padding:8px 4px;color:var(--muted)">Nothing yet — ask something.</div>';
}
const missionOv=document.getElementById('missionOverlay');
document.getElementById('missionBtn').onclick=async()=>{missionOv.classList.add('on');await loadTele();renderMission();};
document.getElementById('mcClose').onclick=()=>missionOv.classList.remove('on');
document.getElementById('mcRefresh').onclick=async()=>{await loadTele();renderMission();mcTab(curMcTab);};

// ---- Mission Control tabs: traces / health / eval ----
let curMcTab='overview';
function mcTab(t){
  curMcTab=t;
  document.querySelectorAll('.mctab').forEach(b=>
    b.classList.toggle('on',b.getAttribute('data-t')===t));
  ['Overview','Traces','Health','Eval','Assets'].forEach(n=>{
    document.getElementById('mcPane'+n).style.display=
      (n.toLowerCase()===t)?'':'none';});
  if(t==='traces')loadTraces();
  if(t==='assets')loadAssets();
}
async function loadAssets(){
  try{
    const [hist,stats]=await Promise.all([
      (await fetch('/api/assets/history')).json(),
      (await fetch('/api/assets/stats')).json()]);
    document.getElementById('asStats').innerHTML=(stats&&stats.length)?stats.map(r=>
      '<div class="tlrow"><span class="rl">'+esc(r.asset_type)+' · '+esc(r.model)+'</span>'+
      '<span class="pr">'+r.count+'× · '+Math.round(r.success*100)+'% ok · '+
      r.avg_latency+'s · '+r.avg_credits+'cr'+(r.avg_rating?(' · ★'+r.avg_rating):'')+
      '</span></div>').join('')
      :'<div class="pr" style="padding:8px 4px;color:var(--muted)">No asset stats yet.</div>';
    document.getElementById('asList').innerHTML=(hist&&hist.length)?hist.map(r=>
      '<div class="tlrow"><span class="rl">'+esc(r.asset_type||'?')+'</span>'+
      '<span class="pr">'+esc(r.chosen_model||'?')+(r.ok?'':' ✗')+
      (r.recommended_model&&r.recommended_model!==r.chosen_model?(' ←'+esc(r.recommended_model)):'')+
      ' · '+(r.latency||0)+'s · '+(r.credits||0)+'cr'+(r.retries?(' · '+r.retries+'retry'):'')+
      '</span><span class="ago">'+ago(r.ts)+'</span></div>').join('')
      :'<div class="pr" style="padding:8px 4px;color:var(--muted)">No assets generated yet.</div>';
  }catch(e){}
}
document.getElementById('mcTabs').onclick=e=>{
  const b=e.target.closest('.mctab'); if(b)mcTab(b.getAttribute('data-t'));};

const card=(k,v)=>'<div class="mccard"><div class="k">'+k+'</div><div class="v">'+v+'</div></div>';
async function loadTraces(){
  let s,list;
  try{ s=await (await fetch('/api/traces/stats?hours=24')).json();
       list=await (await fetch('/api/traces?n=25')).json(); }
  catch(e){ return; }
  document.getElementById('trStats').innerHTML=
    card('Runs (24h)',s.runs||0)+card('Errors',(s.errors||0)+' ('+Math.round((s.error_rate||0)*100)+'%)')+
    card('p50 / p95',(s.p50_latency||0)+'s / '+(s.p95_latency||0)+'s')+
    card('Cost','$'+(s.cost||0).toFixed(3));
  const ba=s.by_agent||{};
  document.getElementById('trAgents').innerHTML=Object.keys(ba).length?
    Object.entries(ba).map(([k,v])=>
      '<div class="tlrow"><span class="rl">'+esc(k)+'</span>'+
      '<span class="pr">'+v.runs+' runs · '+v.avg_latency+'s avg'+
      (v.errors?' · <span style="color:#ff8f6b">'+v.errors+' err</span>':'')+
      (v.steps?' · '+v.steps+' tool steps':'')+'</span>'+
      '<span class="ago">$'+(v.cost||0).toFixed(3)+'</span></div>').join('')
    :'<div class="pr" style="padding:8px 4px;color:var(--muted)">No runs recorded yet.</div>';
  document.getElementById('trList').innerHTML=(list||[]).length?
    list.map(r=>'<div class="tlrow"><span class="rl">'+esc(r.agent||r.mode||'?')+
      (r.ok===false?' <span style="color:#ff8f6b">✗</span>':'')+'</span>'+
      '<span class="pr">'+esc((r.prompt||'').slice(0,52))+
      (r.steps?' <span style="opacity:.6">['+r.steps+' steps]</span>':'')+'</span>'+
      '<span class="ago">'+(r.latency_s||0)+'s · '+ago(r.ts)+'</span></div>').join('')
    :'<div class="pr" style="padding:8px 4px;color:var(--muted)">Nothing yet.</div>';
}
document.getElementById('hcRun').onclick=async()=>{
  const out=document.getElementById('hcOut');
  out.innerHTML='<div class="fnote">Checking…</div>';
  const h=await (await fetch('/api/health/config')).json();
  const ic={fail:'✗',warn:'!',ok:'✓'}, col={fail:'#ff8f6b',warn:'#ffcf5e',ok:'#3fe0b0'};
  out.innerHTML=
    '<div class="mcgrid">'+card('Failures',h.counts.fail||0)+card('Warnings',h.counts.warn||0)+'</div>'+
    '<div class="flist" style="margin-top:8px">'+h.findings.map(f=>
      '<div class="tlrow"><span class="rl" style="color:'+col[f.level]+'">'+ic[f.level]+' '+
      esc(f.agent||'team')+'</span><span class="pr">'+esc(f.message)+'</span></div>').join('')+'</div>';
  toast(h.ok?'Config healthy':(h.counts.fail+' problem(s) found'), h.ok?'':'err');
};
document.getElementById('evRun').onclick=async()=>{
  const out=document.getElementById('evOut');
  out.innerHTML='<div class="fnote">Running the suite… this makes real model calls.</div>';
  let r;
  try{ r=await (await fetch('/api/eval',{method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({judge:document.getElementById('evJudge').checked})})).json(); }
  catch(e){ out.innerHTML='<div class="fnote">Request failed.</div>'; return; }
  if(!r.ok){ out.innerHTML='<div class="fnote">'+esc(r.error||'failed')+'</div>'; return; }
  const run=r.run,c=r.comparison||{};
  let delta='';
  if(!c.baseline){
    const d=c.pass_rate_delta||0;
    delta=card('vs previous',(d>0?'+':'')+Math.round(d*100)+'%');
  }
  out.innerHTML=
    '<div class="mcgrid">'+card('Passed',run.passed+'/'+run.total)+
      card('Avg latency',run.avg_latency+'s')+
      (run.avg_score!=null?card('Judge score',run.avg_score+'/10'):'')+delta+'</div>'+
    ((c.regressions||[]).length?'<div class="tlrow" style="color:#ff8f6b;margin-top:8px">'+
      '⚠ Regressions: '+c.regressions.map(x=>esc(x.id)).join(', ')+'</div>':'')+
    ((c.improvements||[]).length?'<div class="tlrow" style="color:#3fe0b0">'+
      '↑ Fixed: '+c.improvements.map(x=>esc(x.id)).join(', ')+'</div>':'')+
    '<div class="flist" style="margin-top:8px">'+run.results.map(x=>
      '<div class="tlrow"><span class="rl" style="color:'+(x.passed?'#3fe0b0':'#ff8f6b')+'">'+
      (x.passed?'✓':'✗')+' '+esc(x.id)+'</span>'+
      '<span class="pr">'+esc((x.failures||[]).join('; ')||x.agent||'')+'</span>'+
      '<span class="ago">'+x.latency_s+'s</span></div>').join('')+'</div>';
  toast(run.failed?('Eval: '+run.failed+' failed'):'Eval: all passed',run.failed?'err':'');
};
missionOv.onclick=e=>{if(e.target===missionOv)missionOv.classList.remove('on');};
loadTele();setInterval(loadTele,15000);

// ===== AI Team + agent manager =====
const teamOv=document.getElementById('teamOverlay');
let manageMode=false;              // toggled by the ⚙ Manage button
let availModels={};                // {provider:[modelId,...]} for dropdowns
let TOOLS=[];                      // [{name,safe,description}]
const TASKS=['reasoning','coding','fast','creative','default'];
const taskLabel={reasoning:'Reasoning',coding:'Coding',fast:'Fast',creative:'Creative',default:'Default'};

async function loadAvailModels(){
  try{availModels=await (await fetch('/api/available_models')).json();}
  catch(e){availModels={};}
  if(!TOOLS.length){try{TOOLS=await (await fetch('/api/tools')).json();}catch(e){TOOLS=[];}}
}
// build <option>s for a provider/model select; sel = "provider/model" or ""
function modelOptions(sel){
  let h='<option value="">Auto (best for the task)</option>';
  let found=false;
  for(const prov in availModels){
    const list=availModels[prov]||[];if(!list.length)continue;
    h+='<optgroup label="'+esc(prov)+'">';
    for(const m of list){const v=prov+'/'+m;
      if(v===sel)found=true;
      h+='<option value="'+esc(v)+'"'+(v===sel?' selected':'')+'>'+esc(m)+'</option>';}
    h+='</optgroup>';
  }
  // مدلی که الان تنظیم است ولی در فهرست کشف‌شده نیست (یا فهرست نیامده):
  // باید باز هم نشان داده شود، وگرنه UI وضعیت را غلط نشان می‌دهد و
  // اولین Save زنجیره‌ی واقعی را پاک می‌کند.
  if(sel&&!found){
    h+='<optgroup label="configured"><option value="'+esc(sel)+'" selected>'+
       esc(sel.split('/').slice(-1)[0])+' (configured)</option></optgroup>';
  }
  return h;
}
const pm=v=>v&&v.length>=2?(v[0]+'/'+v[1]):'';       // [prov,model] -> "prov/model"
const shortM=s=>s?String(s).split('/').slice(-1)[0]:'';
function agentCard(a){
  const chain=a.models||[], activity=a.count?a.count+' task'+(a.count>1?'s':'')+' · '+ago(a.last):'idle';
  const primary=chain[0]?pm(chain[0]):'', fb=chain.slice(1).map(pm), cheap=pm(a.cheap_model);
  if(!manageMode){
    // read-only summary of the configured chain
    let sum='<div class="chainv"><b>Primary</b> · '+esc(primary?shortM(primary):'Auto ('+(taskLabel[a.task]||a.task)+')');
    if(fb.length)sum+='<br><b>Fallback</b> · '+fb.map(f=>esc(shortM(f))).join(' → ');
    if(cheap)sum+='<br><b>Cheap</b> · '+esc(shortM(cheap));
    sum+='</div>';
    return '<div class="tmember'+(a.protected?'':' custom')+'"><div class="th">'+
      '<span class="nm">'+esc(a.name)+'</span>'+
      (a.private?'<span class="lockdot" style="color:#ff8f6b;border-color:#6b4a2a">🔒 private</span>':'')+
      (chain.length?'<span class="lockdot">pinned</span>':'')+
      '<span class="st"></span></div>'+
      '<div class="rs">'+esc((a.persona||'').slice(0,100)||taskLabel[a.task]||a.task)+
        ((a.persona||'').length>100?'…':'')+'</div>'+sum+
      '<div class="cnt">'+activity+'</div></div>';
  }
  // ---- manage mode: the original card, with the bugs fixed ----
  const taskOpts=TASKS.map(t=>'<option value="'+t+'"'+(t===a.task?' selected':'')+'>'+taskLabel[t]+'</option>').join('');
  const slot=(cls,lab,sel)=>'<div class="slot"><span class="mlab">'+lab+'</span>'+
    '<select class="'+cls+'">'+modelOptions(sel)+'</select></div>';
  return '<div class="tmember'+(a.protected?'':' custom')+'" data-key="'+esc(a.key)+'">'+
    '<div class="th"><span class="nm">'+esc(a.name)+'</span>'+
      (a.protected?'<span class="lockdot">core</span>':'')+'</div>'+
    '<div class="slot"><span class="mlab">Name</span>'+
      '<input class="agName" type="text" value="'+esc(a.name)+'" style="flex:1;min-width:0;padding:5px 8px;font-size:12px"></div>'+
    '<div class="slot"><span class="mlab">Task</span><select class="agTask">'+taskOpts+'</select></div>'+
    '<div class="sect">Models</div>'+
    slot('agPrimary','Primary',primary)+
    slot('agFb1','Fallback',fb[0]||'')+
    slot('agFb2','Fallback 2',fb[1]||'')+
    slot('agCheap','Cheap',cheap)+
    '<div class="slot"><label class="tchk'+(a.private?' risky':'')+'" '+
      'title="A private agent cannot read your chat history or long-term memory, '+
      'and nothing it discusses is written there. It also never joins the team pipeline.">'+
      '<input type="checkbox" class="agPriv"'+(a.private?' checked':'')+'>'+
      '<span>🔒 Private — no access to your chats or memory</span></label></div>'+
    '<div class="sect">Tools · lets this agent act, not just answer</div>'+
    '<div class="toolrow">'+(TOOLS.length?'':
      '<span class="fnote" style="color:#ff8f6b">⚠ tool list failed to load — '+
      'reload the page. Saving now will not change this agent tools.</span>')+
    TOOLS.map(t=>
      '<label class="tchk'+(t.safe?'':' risky')+(t.ready===false?' off':'')+'" title="'+
      esc(t.description)+(t.ready===false?' — NOT CONNECTED yet':'')+'">'+
      '<input type="checkbox" class="agTool" value="'+t.name+'"'+
      ((a.tools||[]).indexOf(t.name)>=0?' checked':'')+'><span>'+esc(t.label||t.name)+
      (t.ready===false?' ⚠':'')+'</span></label>').join('')+
    '</div>'+
    '<div class="sect">Role prompt</div>'+
    '<textarea class="agPersona" placeholder="How should this agent behave?">'+esc(a.persona||'')+'</textarea>'+
    '<div class="amt" style="margin-top:8px">'+
      '<button class="minibtn agSave">Save</button>'+
      (a.protected?'':'<button class="minibtn dang agDel">Delete</button>')+
      '<span class="cnt" style="margin-left:auto">'+activity+'</span></div></div>';
}
// ---- AI providers & keys ----
const provOv=document.getElementById('provOverlay');
async function loadProviders(){
  let d;
  try{d=await (await fetch('/api/llm_providers')).json();}catch(e){return;}
  const badge=p=>'<span class="lockdot" style="'+(p.available
    ?'color:#3fe0b0':'color:#8a99b0')+'">'+(p.available?'✓ '+(p.models||0)+' models':'no key')+'</span>';
  document.getElementById('provBuiltin').innerHTML=(d.builtin||[]).map(p=>
    '<div class="tmember" style="padding:9px 12px" data-b="'+esc(p.id)+'">'+
    '<div class="th"><span class="nm">'+esc(p.id)+'</span>'+badge(p)+'</div>'+
    '<div class="slot" style="margin-top:6px"><span class="mlab">key</span>'+
    '<input type="text" class="pbKey" placeholder="'+(p.has_key?'••• set — type to replace':'set API key')+
      '" style="flex:1;min-width:0;padding:5px 8px;font-size:12px">'+
    '<button class="minibtn pbSave">Save</button></div></div>').join('');
  document.getElementById('provCustom').innerHTML=(d.custom||[]).length?
    (d.custom||[]).map(p=>
    '<div class="tmember custom" style="padding:9px 12px" data-c="'+esc(p.id)+'">'+
    '<div class="th"><span class="nm">'+esc(p.label)+'</span>'+badge(p)+
      '<button class="minibtn dang pcDel" style="margin-left:auto">Remove</button></div>'+
    '<div class="fnote" style="margin-top:4px">'+esc(p.base_url)+'</div></div>').join('')
    :'<div class="fnote">None yet — add one below.</div>';
  document.querySelectorAll('#provBuiltin .pbSave').forEach(b=>b.onclick=async()=>{
    const card=b.closest('[data-b]'),id=card.getAttribute('data-b');
    const key=card.querySelector('.pbKey').value.trim();
    if(!key){toast('Enter a key','err');return;}
    const r=await (await fetch('/api/llm_providers/key',{method:'POST',
      headers:{'Content-Type':'application/json'},body:JSON.stringify({id:id,key:key})})).json();
    toast(r.ok?'Saved — rediscovering models':'Failed',r.ok?'':'err');
    await refreshAllModels();loadProviders();});
  document.querySelectorAll('#provCustom .pcDel').forEach(b=>b.onclick=async()=>{
    const id=b.closest('[data-c]').getAttribute('data-c');
    if(!confirm('Remove provider '+id+'?'))return;
    await fetch('/api/llm_providers/custom/'+encodeURIComponent(id),{method:'DELETE'});
    toast('Removed');loadProviders();});
}
async function refreshAllModels(){
  try{await fetch('/api/refresh_all_models',{method:'POST'});}catch(e){}
  availModels={};   // تا دفعه‌ی بعد که پنل Team باز شد، تازه بارگذاری شود
}
document.getElementById('provBtn').onclick=()=>{provOv.classList.add('on');loadProviders();};
document.getElementById('provClose').onclick=()=>provOv.classList.remove('on');
provOv.onclick=e=>{if(e.target===provOv)provOv.classList.remove('on');};
document.getElementById('provRefresh').onclick=async()=>{
  document.getElementById('provRefresh').textContent='⏳';
  await refreshAllModels();await loadProviders();
  document.getElementById('provRefresh').textContent='🔄';toast('Models rediscovered');};
document.getElementById('pvTest').onclick=async()=>{
  const out=document.getElementById('pvTestOut');out.textContent='Testing…';
  const r=await (await fetch('/api/llm_providers/test',{method:'POST',
    headers:{'Content-Type':'application/json'},body:JSON.stringify({
      base_url:document.getElementById('pvBase').value.trim(),
      api_key:document.getElementById('pvKey').value.trim()})})).json();
  out.style.color=r.ok?'#3fe0b0':'#ff8f6b';
  out.textContent=r.ok?('✓ works — '+r.count+' models, e.g. '+(r.sample||[]).slice(0,4).join(', '))
    :('✗ '+(r.error||'failed'));};
document.getElementById('pvAdd').onclick=async()=>{
  const g=id=>document.getElementById(id).value.trim();
  if(!g('pvLabel')||!g('pvBase')||!g('pvKey')){toast('Fill name, base URL and key','err');return;}
  const r=await (await fetch('/api/llm_providers/custom',{method:'POST',
    headers:{'Content-Type':'application/json'},body:JSON.stringify({
      label:g('pvLabel'),base_url:g('pvBase'),api_key:g('pvKey')})})).json();
  if(r.ok){toast('Added '+r.id+' — rediscovering models');
    ['pvLabel','pvBase','pvKey'].forEach(i=>document.getElementById(i).value='');
    document.getElementById('pvTestOut').textContent='';
    await refreshAllModels();loadProviders();}
  else toast(r.error||'Failed','err');};

// ---- asset connectors: Scenario + Ludo ----
const connOv=document.getElementById('connOverlay');
let connState={};
async function refreshConnectors(){
  try{connState=await (await fetch('/api/connectors')).json();}catch(e){connState={};}
  const set=(id,on)=>{const d=document.getElementById(id);if(d)d.style.background=
    on?'var(--accent)':'var(--line)';};
  set('cnScenario',(connState.scenario||{}).connected);
  set('cnMeshy',(connState.meshy||{}).connected);
  set('cnLudo',(connState.ludo||{}).connected);
  set('cnIbm',(connState.ibm_quantum||{}).connected);
  set('cnEleven',(connState.elevenlabs||{}).connected);
  const lbl=(id,on)=>{const b=document.getElementById(id);if(b)b.textContent=on?'Manage':'Connect';};
  lbl('cnScenarioBtn',(connState.scenario||{}).connected);
  lbl('cnMeshyBtn',(connState.meshy||{}).connected);
  lbl('cnLudoBtn',(connState.ludo||{}).connected);
  lbl('cnIbmBtn',(connState.ibm_quantum||{}).connected);
  lbl('cnElevenBtn',(connState.elevenlabs||{}).connected);
}
function openConn(which){
  connOv.classList.add('on');
  const B=document.getElementById('connBody');
  if(which==='scenario'){
    const s=connState.scenario||{};
    document.getElementById('connTitle').textContent='Scenario · game art';
    B.innerHTML=
      '<div class="fnote">Generates style-consistent 2D game art. Get your API key '+
      '&amp; secret from Scenario → Account → API. Keys are stored on your server only.<br>'+
      'The smart <b>GENERATE_ASSET</b> tool picks the best model automatically — the '+
      'fields below are optional (fallback model, custom-model project, webhook, '+
      'Intelligence endpoint).</div>'+
      '<div class="frow" style="margin-top:10px"><input type="text" id="scKey" placeholder="API key"></div>'+
      '<div class="frow"><input type="text" id="scSecret" placeholder="API secret"></div>'+
      '<div class="frow"><input type="text" id="scModel" placeholder="fallback model id (optional)" value="'+esc(s.model_id||'')+'"></div>'+
      '<div class="frow"><input type="text" id="scProject" placeholder="default project id — for custom models (optional)" value="'+esc(s.default_project_id||'')+'"></div>'+
      '<div class="frow"><input type="text" id="scWebhook" placeholder="webhook URL (optional)" value="'+esc(s.webhook_url||'')+'"></div>'+
      '<div class="frow"><input type="text" id="scIntel" placeholder="Intelligence path (optional, default /models/rank)" value="'+esc(s.intelligence_path||'')+'"></div>'+
      '<div class="frow" style="margin-top:8px">'+
        '<button class="send" id="scSave" style="height:34px;padding:0 16px;font-size:13px">Save</button>'+
        (s.connected?'<button class="minibtn dang" id="scDel" style="margin-left:auto">Disconnect</button>':'')+'</div>'+
      (s.connected?'<div class="fnote" style="margin-top:8px;color:#3fe0b0">✓ Connected</div>':'');
    document.getElementById('scSave').onclick=async()=>{
      const body={model_id:document.getElementById('scModel').value,
                  default_project_id:document.getElementById('scProject').value.trim(),
                  webhook_url:document.getElementById('scWebhook').value.trim(),
                  intelligence_path:document.getElementById('scIntel').value.trim()};
      const k=document.getElementById('scKey').value.trim();
      const sec=document.getElementById('scSecret').value.trim();
      if(k)body.key=k; if(sec)body.secret=sec;
      const r=await (await fetch('/api/connectors/scenario',{method:'POST',
        headers:{'Content-Type':'application/json'},body:JSON.stringify(body)})).json();
      toast(r.ok?'Saved':'Failed',r.ok?'':'err');refreshConnectors();connOv.classList.remove('on');
    };
    const d=document.getElementById('scDel');
    if(d)d.onclick=async()=>{await fetch('/api/connectors/scenario',{method:'DELETE'});
      toast('Disconnected');refreshConnectors();connOv.classList.remove('on');};
  } else if(which==='meshy'){
    const s=connState.meshy||{};
    document.getElementById('connTitle').textContent='Meshy · 3D models';
    B.innerHTML=
      '<div class="fnote">Generates game-ready 3D models from text. Get your API '+
      'key from Meshy → Settings → API (needs the Pro plan). Generated .glb files '+
      'are auto-saved into the project <b>assets</b> folder so you keep them '+
      'even after cancelling your Meshy plan.</div>'+
      '<div class="frow" style="margin-top:10px"><input type="text" id="myKey" placeholder="Meshy API key"></div>'+
      '<div class="frow" style="margin-top:8px">'+
        '<button class="send" id="mySave" style="height:34px;padding:0 16px;font-size:13px">Save</button>'+
        (s.connected?'<button class="minibtn dang" id="myDel" style="margin-left:auto">Disconnect</button>':'')+'</div>'+
      (s.connected?'<div class="fnote" style="margin-top:8px;color:#3fe0b0">✓ Connected</div>':'');
    document.getElementById('mySave').onclick=async()=>{
      const k=document.getElementById('myKey').value.trim();
      if(!k){toast('Enter a key','err');return;}
      const r=await (await fetch('/api/connectors/meshy',{method:'POST',
        headers:{'Content-Type':'application/json'},body:JSON.stringify({key:k})})).json();
      toast(r.ok?'Saved':'Failed',r.ok?'':'err');refreshConnectors();connOv.classList.remove('on');
    };
    const d=document.getElementById('myDel');
    if(d)d.onclick=async()=>{await fetch('/api/connectors/meshy',{method:'DELETE'});
      toast('Disconnected');refreshConnectors();connOv.classList.remove('on');};
  } else if(which==='ibm_quantum'){
    const s=connState.ibm_quantum||{};
    document.getElementById('connTitle').textContent='IBM Quantum';
    B.innerHTML=
      '<div class="fnote">Runs quantum circuits on real IBM hardware. The '+
      'QUANTUM_RUN tool works on a free local simulator without this — add a key '+
      'only if you need real quantum hardware. Get it from IBM Quantum → Account → '+
      'API token. Real hardware queues, sometimes for a while.</div>'+
      '<div class="frow" style="margin-top:10px"><input type="text" id="ibmKey" placeholder="IBM Quantum API token"></div>'+
      '<div class="frow" style="margin-top:8px">'+
        '<button class="send" id="ibmSave" style="height:34px;padding:0 16px;font-size:13px">Save</button>'+
        (s.connected?'<button class="minibtn dang" id="ibmDel" style="margin-left:auto">Disconnect</button>':'')+'</div>'+
      (s.connected?'<div class="fnote" style="margin-top:8px;color:#3fe0b0">✓ Key saved</div>':'');
    document.getElementById('ibmSave').onclick=async()=>{
      const k=document.getElementById('ibmKey').value.trim();
      if(!k){toast('Enter a token','err');return;}
      const r=await (await fetch('/api/connectors/ibm_quantum',{method:'POST',
        headers:{'Content-Type':'application/json'},body:JSON.stringify({key:k})})).json();
      toast(r.ok?'Saved':'Failed',r.ok?'':'err');refreshConnectors();connOv.classList.remove('on');
    };
    const d=document.getElementById('ibmDel');
    if(d)d.onclick=async()=>{await fetch('/api/connectors/ibm_quantum',{method:'DELETE'});
      toast('Disconnected');refreshConnectors();connOv.classList.remove('on');};
  } else if(which==='elevenlabs'){
    const s=connState.elevenlabs||{};
    document.getElementById('connTitle').textContent='ElevenLabs · voice';
    B.innerHTML=
      '<div class="fnote">Real spoken voice for Live mode and the Voice agent. Get '+
      'your API key from ElevenLabs → Profile → API Keys. Optional: paste a Voice ID '+
      '(ElevenLabs → Voices → any voice → ⋮ → Copy voice ID). For Persian/Farsi, pick '+
      'a multilingual voice and set Model to <b>eleven_v3</b>; leave Model blank for '+
      'English (eleven_multilingual_v2).</div>'+
      '<div class="frow" style="margin-top:10px"><input type="text" id="elKey" placeholder="ElevenLabs API key"></div>'+
      '<div class="frow"><input type="text" id="elVoice" placeholder="Voice ID (optional)" value="'+esc(s.voice_id||'')+'"></div>'+
      '<div class="frow"><input type="text" id="elModel" placeholder="Model (optional, e.g. eleven_v3)" value="'+esc(s.model_id||'')+'"></div>'+
      '<div class="frow" style="margin-top:8px">'+
        '<button class="send" id="elSave" style="height:34px;padding:0 16px;font-size:13px">Save</button>'+
        (s.connected?'<button class="minibtn dang" id="elDel" style="margin-left:auto">Disconnect</button>':'')+'</div>'+
      (s.connected?'<div class="fnote" style="margin-top:8px;color:#3fe0b0">✓ Connected</div>':'');
    document.getElementById('elSave').onclick=async()=>{
      const body={voice_id:document.getElementById('elVoice').value.trim(),
                  model_id:document.getElementById('elModel').value.trim()};
      const k=document.getElementById('elKey').value.trim();
      if(k)body.key=k;
      const r=await (await fetch('/api/connectors/elevenlabs',{method:'POST',
        headers:{'Content-Type':'application/json'},body:JSON.stringify(body)})).json();
      toast(r.ok?'Saved':'Failed',r.ok?'':'err');refreshConnectors();connOv.classList.remove('on');
    };
    const d=document.getElementById('elDel');
    if(d)d.onclick=async()=>{await fetch('/api/connectors/elevenlabs',{method:'DELETE'});
      toast('Disconnected');refreshConnectors();connOv.classList.remove('on');};
  } else {
    const s=connState.ludo||{};
    document.getElementById('connTitle').textContent='Ludo · game design';
    B.innerHTML=
      '<div class="fnote">Game ideation, quests, balance and sprites. Its API is in '+
      'beta — save your key now; the in-chat tool will be wired once the beta '+
      'endpoints are stable.</div>'+
      '<div class="frow" style="margin-top:10px"><input type="text" id="luKey" placeholder="Ludo API key"></div>'+
      '<div class="frow" style="margin-top:8px">'+
        '<button class="send" id="luSave" style="height:34px;padding:0 16px;font-size:13px">Save</button>'+
        (s.connected?'<button class="minibtn dang" id="luDel" style="margin-left:auto">Disconnect</button>':'')+'</div>'+
      (s.connected?'<div class="fnote" style="margin-top:8px;color:#3fe0b0">✓ Key saved</div>':'');
    document.getElementById('luSave').onclick=async()=>{
      const k=document.getElementById('luKey').value.trim();
      if(!k){toast('Enter a key','err');return;}
      const r=await (await fetch('/api/connectors/ludo',{method:'POST',
        headers:{'Content-Type':'application/json'},body:JSON.stringify({key:k})})).json();
      toast(r.ok?'Saved':'Failed',r.ok?'':'err');refreshConnectors();connOv.classList.remove('on');
    };
    const d=document.getElementById('luDel');
    if(d)d.onclick=async()=>{await fetch('/api/connectors/ludo',{method:'DELETE'});
      toast('Disconnected');refreshConnectors();connOv.classList.remove('on');};
  }
}
document.getElementById('connClose').onclick=()=>connOv.classList.remove('on');
connOv.onclick=e=>{if(e.target===connOv)connOv.classList.remove('on');};
document.getElementById('cnScenarioBtn').onclick=()=>openConn('scenario');
document.getElementById('cnMeshyBtn').onclick=()=>openConn('meshy');
document.getElementById('cnLudoBtn').onclick=()=>openConn('ludo');
document.getElementById('cnIbmBtn').onclick=()=>openConn('ibm_quantum');
{const b=document.getElementById('cnElevenBtn');if(b)b.onclick=()=>openConn('elevenlabs');}
refreshConnectors();

// ---- people & permissions (owner only) ----
let ME={role:'owner',can_manage:true};
async function loadMe(){
  try{ME=await (await fetch('/api/me')).json();}catch(e){}
  const owner=ME.role==='owner';
  document.querySelectorAll('.ownerOnly').forEach(el=>el.style.display=owner?'':'none');
  // کسی که اجازه‌ی مدیریت ندارد، اصلاً این دکمه‌ها را نبیند
  if(!ME.can_manage){
    ['teamBtn','missionBtn'].forEach(id=>{
      const b=document.getElementById(id); if(b)b.style.display='none';});
  }
}
const usersOv=document.getElementById('usersOverlay');
function chkRow(id,items,sel){
  return items.map(x=>'<label class="tchk"><input type="checkbox" class="'+id+
    '" value="'+esc(x.v)+'"'+((sel||[]).indexOf(x.v)>=0?' checked':'')+
    '><span>'+esc(x.t)+'</span></label>').join('')||'<span class="fnote">none</span>';
}
async function loadUsers(){
  const box=document.getElementById('usersList');
  box.innerHTML='<div class="fnote">loading…</div>';
  let list,agents;
  try{
    const r1=await fetch('/api/users');
    if(!r1.ok){
      box.innerHTML='<div class="fnote" style="color:#ff8f6b">Could not load the '+
        'list ('+r1.status+'). '+(r1.status===401||r1.status===403
        ? 'Sign out and sign in again, then reopen this panel.'
        : 'Reload the page.')+'</div>';
      return;
    }
    list=await r1.json();
    agents=await (await fetch('/api/agents')).json();
  }catch(e){
    box.innerHTML='<div class="fnote" style="color:#ff8f6b">Request failed: '+
      esc(e.message)+'</div>';
    return;
  }
  if(!Array.isArray(list)){
    box.innerHTML='<div class="fnote" style="color:#ff8f6b">Unexpected response: '+
      esc(JSON.stringify(list).slice(0,120))+'</div>';
    return;
  }
  const ag=(agents||[]).map(a=>({v:a.key,t:a.name}));
  const ext=TOOLS.filter(t=>['SEARCH_GITHUB','READ_GITHUB','LIST_REPOS',
    'SEARCH_DRIVE','READ_DRIVE','SEARCH_GMAIL'].indexOf(t.name)>=0)
    .map(t=>({v:t.name,t:t.name}));
  document.getElementById('unAgents').innerHTML=chkRow('unAg',ag,[]);
  document.getElementById('unTools').innerHTML=chkRow('unTl',ext,[]);
  box.innerHTML=list.map(u=>{
    if(u.role==='owner')
      return '<div class="tmember" style="padding:9px 13px"><span class="nm">'+
        esc(u.name)+' 👑</span> <span class="fnote">owner — full access, '+
        'cannot be removed</span></div>';
    return '<div class="tmember custom" data-u="'+esc(u.name)+'">'+
      '<div class="th"><span class="nm">'+esc(u.name)+'</span>'+
      '<span class="lockdot">$'+(u.spend||0).toFixed(3)+' / '+(u.budget||0)+'</span></div>'+
      '<div class="fnote">Agents</div><div class="toolrow">'+chkRow('uAg',ag,u.agents)+'</div>'+
      '<div class="fnote" style="margin-top:5px">External tools</div>'+
      '<div class="toolrow">'+chkRow('uTl',ext,u.tools)+'</div>'+
      '<div class="slot" style="margin-top:7px"><span class="mlab">$ cap</span>'+
        '<input type="text" class="uBud" value="'+(u.budget||0)+'" style="max-width:90px">'+
        '<label class="tchk"><input type="checkbox" class="uMan"'+
        (u.can_manage?' checked':'')+'><span>can manage</span></label></div>'+
      '<div class="amt" style="margin-top:7px">'+
        '<button class="minibtn uSave">Save</button>'+
        '<input type="text" class="uPw" placeholder="new password (optional)" '+
          'style="flex:1;min-width:90px;padding:5px 8px;font-size:12px">'+
        '<button class="minibtn dang uDel">Remove</button></div></div>';
  }).join('');
  if(list.filter(u=>u.role!=='owner').length===0)
    box.innerHTML+='<div class="fnote" style="margin-top:8px">'+
      'No one else has access yet — add someone above.</div>';
  wireUsers();
}
function wireUsers(){
  document.querySelectorAll('#usersList .tmember[data-u]').forEach(card=>{
    const name=card.getAttribute('data-u');
    const pick=c=>[...card.querySelectorAll('.'+c+':checked')].map(x=>x.value);
    card.querySelector('.uSave').onclick=async()=>{
      const body={name:name,agents:pick('uAg'),tools:pick('uTl'),
        budget:parseFloat(card.querySelector('.uBud').value)||0,
        can_manage:card.querySelector('.uMan').checked};
      const pw=card.querySelector('.uPw').value.trim(); if(pw)body.password=pw;
      const r=await (await fetch('/api/users',{method:'POST',
        headers:{'Content-Type':'application/json'},body:JSON.stringify(body)})).json();
      toast(r.ok?'Saved':(r.error||'failed'),r.ok?'':'err');loadUsers();
    };
    card.querySelector('.uDel').onclick=async()=>{
      if(!confirm('Remove '+name+'? Their chats are deleted too.'))return;
      const r=await (await fetch('/api/users/'+encodeURIComponent(name),
        {method:'DELETE'})).json();
      toast(r.ok?'Removed':(r.error||'failed'),r.ok?'':'err');loadUsers();
    };
  });
}
document.getElementById('usersBtn').onclick=async()=>{
  usersOv.classList.add('on');
  if(!TOOLS.length){try{TOOLS=await (await fetch('/api/tools')).json();}catch(e){}}
  loadUsers();
};
document.getElementById('usersClose').onclick=()=>usersOv.classList.remove('on');
usersOv.onclick=e=>{if(e.target===usersOv)usersOv.classList.remove('on');};
document.getElementById('unCreate').onclick=async()=>{
  const g=id=>document.getElementById(id).value.trim();
  if(!g('unName')||!g('unPass')){toast('Username and password required','err');return;}
  const pick=c=>[...document.querySelectorAll('.'+c+':checked')].map(x=>x.value);
  const r=await (await fetch('/api/users',{method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({name:g('unName'),password:g('unPass'),
      agents:pick('unAg'),tools:pick('unTl'),
      budget:parseFloat(g('unBudget'))||0,
      can_manage:document.getElementById('unManage').checked})})).json();
  if(r.ok){toast('Added '+r.name);['unName','unPass','unBudget'].forEach(i=>
    document.getElementById(i).value='');loadUsers();}
  else toast(r.error||'failed','err');
};

// ---- autonomous manager ----
let lastSnapshot='';
async function runManager(){
  const goal=document.getElementById('mgrGoal').value.trim();
  if(!goal){toast('Tell the manager what to improve','err');return;}
  const out=document.getElementById('mgrOut');
  const btn=document.getElementById('mgrRun');
  let mgrRun='m'+Math.random().toString(36).slice(2,10), live=[];
  out.innerHTML='<div class="fnote">Starting…</div>';
  btn.textContent='⏹ Stop'; btn.dataset.stop='1';
  btn.onclick=async()=>{
    await fetch('/api/cancel',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({run_id:mgrRun})});
    toast('Stopping — any changes will be reverted');
  };
  let r=null;
  try{
    const res=await fetch('/api/manager_stream',{method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({goal:goal,run_id:mgrRun})});
    const rd=res.body.getReader(),dec=new TextDecoder();let buf='';
    while(true){const {value,done}=await rd.read();if(done)break;
      buf+=dec.decode(value,{stream:true});let ix;
      while((ix=buf.indexOf('\n\n'))>=0){
        const line=buf.slice(0,ix);buf=buf.slice(ix+2);
        if(!line.startsWith('data:'))continue;
        let j;try{j=JSON.parse(line.slice(5).trim());}catch(e){continue;}
        if(j.run_id){mgrRun=j.run_id;}
        else if(j.progress){live.push(j.progress);
          out.innerHTML='<div class="livesteps">'+
            live.slice(-8).map(x=>'<div>'+esc(x)+'</div>').join('')+'</div>';}
        else if(j.cancelled){out.innerHTML='<div class="fnote">Stopped'+
          (j.reverted?' — changes reverted':'')+'.</div>';
          loadTeam();refreshAgentPick();}
        else if(j.error){out.innerHTML='<div class="fnote">'+esc(j.error)+'</div>';}
        else if(j.done){r=j;}
      }
    }
  }catch(e){ out.innerHTML='<div class="fnote">Request failed.</div>'; }
  btn.textContent='Run'; delete btn.dataset.stop; btn.onclick=runManager;
  if(!r)return;
  lastSnapshot=r.snapshot_id;
  const steps=(r.trace||[]).map(s=>
    '<div class="steprow"><span class="tn">'+s.step+'. '+esc(s.tool)+'</span>'+
    (s.ok?'':' <span class="bad">refused</span>')+
    '<pre>'+esc((s.observation||'').slice(0,300))+'</pre></div>').join('');
  const chg=(r.changes||[]).length;
  out.innerHTML=
    '<div class="mgrreport">'+esc(r.report||'')+'</div>'+
    '<div class="frow" style="margin-top:8px;align-items:center">'+
      '<span class="fnote" style="margin:0">'+chg+' change'+(chg===1?'':'s')+' applied</span>'+
      '<button class="minibtn dang" id="mgrUndo" style="margin-left:auto">↶ Undo this run</button>'+
    '</div>'+
    (steps?'<details class="steps" style="margin-top:8px"><summary>🔧 '+
      (r.trace||[]).length+' manager steps</summary><div class="sbody">'+steps+
      '</div></details>':'');
  document.getElementById('mgrUndo').onclick=async()=>{
    const u=await (await fetch('/api/manager/undo',{method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({snapshot_id:lastSnapshot})})).json();
    if(u.ok){toast('Reverted — team restored');out.innerHTML='';loadTeam();refreshAgentPick();loadFlow();}
    else toast(u.error||'Undo failed','err');
  };
  toast(chg?('Manager applied '+chg+' change'+(chg===1?'':'s')):'Manager changed nothing');
  loadTeam();refreshAgentPick();loadFlow();
}
document.getElementById('mgrRun').onclick=runManager;

// ---- team flow (Expert mode): lead-decides vs fixed order ----
let flow={mode:'auto',lead:'',order:[],max_team_size:4};
async function loadFlow(){
  try{flow=await (await fetch('/api/pipeline')).json();}catch(e){return;}
  document.getElementById('flowAuto').checked=flow.mode!=='manual';
  document.getElementById('flowManual').checked=flow.mode==='manual';
  document.getElementById('flowMax').value=flow.max_team_size||4;
  const opts=(flow.agents||[]).map(a=>'<option value="'+esc(a.key)+'"'+
    (a.key===flow.lead?' selected':'')+'>'+esc(a.name)+'</option>').join('');
  document.getElementById('flowLead').innerHTML=opts;
  document.getElementById('flowAdd').innerHTML='<option value="">+ add agent to the chain…</option>'+
    (flow.agents||[]).map(a=>'<option value="'+esc(a.key)+'">'+esc(a.name)+'</option>').join('');
  renderFlowMode();renderFlowChips();
}
function renderFlowMode(){
  const manual=flow.mode==='manual';
  document.getElementById('flowManualBox').style.display=manual?'block':'none';
  document.getElementById('flowAutoBox').style.display=manual?'none':'block';
}
function nameOf(k){const a=(flow.agents||[]).find(x=>x.key===k);return a?a.name:k;}
function renderFlowChips(){
  const box=document.getElementById('flowChips');
  box.innerHTML=(flow.order||[]).length?flow.order.map((k,i)=>
    '<span class="fchip"><span class="ix">'+(i+1)+'</span>'+esc(nameOf(k))+
    '<button data-up="'+i+'" title="Move earlier">↑</button>'+
    '<button data-dn="'+i+'" title="Move later">↓</button>'+
    '<button data-rm="'+i+'" title="Remove">✕</button></span>').join('')
    :'<span class="fnote">No agents yet — add some below.</span>';
  box.querySelectorAll('button').forEach(b=>b.onclick=()=>{
    const u=b.getAttribute('data-up'),d=b.getAttribute('data-dn'),r=b.getAttribute('data-rm');
    const o=flow.order;
    if(u!==null&&+u>0){const i=+u;[o[i-1],o[i]]=[o[i],o[i-1]];}
    else if(d!==null&&+d<o.length-1){const i=+d;[o[i+1],o[i]]=[o[i],o[i+1]];}
    else if(r!==null){o.splice(+r,1);}
    renderFlowChips();saveFlow();
  });
}
async function saveFlow(){
  const r=await (await fetch('/api/pipeline',{method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({mode:flow.mode,lead:document.getElementById('flowLead').value,
      order:flow.order,max_team_size:+document.getElementById('flowMax').value||4})})).json();
  flow.lead=r.lead;
}
document.getElementById('flowAuto').onchange=()=>{flow.mode='auto';renderFlowMode();saveFlow();
  toast('Lead agent will choose the team');};
document.getElementById('flowManual').onchange=()=>{flow.mode='manual';renderFlowMode();saveFlow();
  toast('Expert mode uses your fixed order');};
document.getElementById('flowLead').onchange=()=>{saveFlow();toast('Lead updated');};
document.getElementById('flowMax').onchange=saveFlow;
document.getElementById('flowAdd').onchange=e=>{
  if(!e.target.value)return;
  flow.order=(flow.order||[]).concat([e.target.value]);
  e.target.value='';renderFlowChips();saveFlow();
};

// ---- composer agent picker: every agent, built-in or custom ----
let agentIndex=[];
function renderAgentPick(list){
  agentIndex=list||agentIndex;
  const sel=document.getElementById('agentPick');if(!sel)return;
  if(agentIndex.length&&!agentIndex.some(a=>a.key===S.agent))S.agent='';
  sel.innerHTML='<option value="">Auto · orchestra decides</option>'+
    agentIndex.map(a=>'<option value="'+esc(a.key)+'"'+(a.key===S.agent?' selected':'')+'>'+
      esc(a.name)+'</option>').join('');
  updateAgentHint();
}
function updateAgentHint(){
  const h=document.getElementById('agentHint');if(!h)return;
  const a=agentIndex.find(x=>x.key===S.agent);
  h.textContent=a?('→ '+(a.model||'auto')+((a.models&&a.models.length>1)?' (+'+(a.models.length-1)+' fallback)':'')):'';
}
async function refreshAgentPick(){
  try{renderAgentPick(await (await fetch('/api/agents')).json());}catch(e){}
  if(window.__galaxyReload)window.__galaxyReload();   // خورشیدِ صفحه‌ی اصلی هم به‌روز شود
}
async function loadTeam(){
  const list=await (await fetch('/api/agents')).json();
  document.getElementById('teamGrid').innerHTML=list.map(agentCard).join('');
  renderAgentPick(list);
  if(manageMode)wireAgentCards();
}
async function saveAgentModels(key,card,quiet){
  const val=c=>{const el=card.querySelector(c);return el?el.value:'';};
  // اگر کارت اصلاً منوی مدل ندارد (مثلاً بارگذاری ناقص بوده) دست نزن
  if(!card.querySelector('.agPrimary')){return {ok:false,skipped:true};}
  const body={primary:val('.agPrimary'),
              fallbacks:[val('.agFb1'),val('.agFb2')].filter(Boolean),
              cheap:val('.agCheap')};
  // محافظ: اگر چیزی تنظیم بود و حالا همه خالی‌اند، این پاک‌کردنِ ناخواسته است
  const had=(agentIndex.find(a=>a.key===key)||{}).models||[];
  if(had.length&&!body.primary&&!body.fallbacks.length&&!body.cheap){
    toast('Model list did not load — not overwriting this agent','err');
    return {ok:false,skipped:true};
  }
  const r=await (await fetch('/api/agents/'+encodeURIComponent(key)+'/model',
    {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)})).json();
  if(!quiet)toast(body.primary?'Model chain saved':'Back to auto-routing');
  return r;
}
function wireAgentCards(){
  document.querySelectorAll('#teamGrid .tmember[data-key]').forEach(card=>{
    const key=card.getAttribute('data-key');
    // any model select changes -> persist the whole chain immediately
    ['.agPrimary','.agFb1','.agFb2','.agCheap'].forEach(sel=>{
      const el=card.querySelector(sel);
      if(el)el.onchange=()=>saveAgentModels(key,card,false);
    });
    const save=card.querySelector('.agSave');
    if(save)save.onclick=async()=>{
      const body={name:card.querySelector('.agName').value,
                  task:card.querySelector('.agTask').value,
                  persona:card.querySelector('.agPersona').value,
                  private:card.querySelector('.agPriv').checked};
      await fetch('/api/agents/'+encodeURIComponent(key),
        {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
      await saveAgentModels(key,card,true);
      // اگر فهرست ابزارها اصلاً نیامده، ابزارهای فعلی را پاک نکن
      if(TOOLS.length){
        const tools=[...card.querySelectorAll('.agTool:checked')].map(x=>x.value);
        await fetch('/api/agents/'+encodeURIComponent(key)+'/tools',
          {method:'POST',headers:{'Content-Type':'application/json'},
           body:JSON.stringify({tools:tools})});
      }
      toast('Agent saved');loadTeam();refreshAgentPick();
    };
    const del=card.querySelector('.agDel');
    if(del)del.onclick=async()=>{
      if(!confirm('Delete this agent?'))return;
      const r=await (await fetch('/api/agents/'+encodeURIComponent(key),{method:'DELETE'})).json();
      if(r.ok){toast('Agent deleted');loadTeam();}else{toast(r.error||'Could not delete','err');}
    };
  });
}
async function openTeam(){
  teamOv.classList.add('on');
  loadTeam();   // فوری نشان بده — بدون انتظار مدل‌ها
  // بارگذاری مدل‌ها و cheap mode به صورت موازی در پس‌زمینه
  loadAvailModels().then(()=>{
    ['anPrimary','anFallback','anCheap'].forEach(id=>{
      document.getElementById(id).innerHTML=modelOptions('');});
  });
  fetch('/api/cheap_mode').then(r=>r.json()).then(cm=>{
    document.getElementById('cheapToggle').checked=!!cm.on;
  }).catch(()=>{});
}
document.getElementById('agentPick').onchange=e=>{
  S.agent=e.target.value;saveS();updateAgentHint();
  const a=agentIndex.find(x=>x.key===S.agent);
  toast(a?('Messages now go to '+a.name):'Back to automatic routing');
};
refreshAgentPick();
document.getElementById('teamBtn').onclick=openTeam;
document.getElementById('teamClose').onclick=()=>teamOv.classList.remove('on');
document.getElementById('teamManage').onclick=()=>{
  manageMode=!manageMode;
  document.getElementById('teamManage').textContent=manageMode?'✓ Done':'⚙ Manage';
  document.getElementById('agentNew').style.display=manageMode?'block':'none';
  document.getElementById('cheapBar').style.display=manageMode?'flex':'none';
  document.getElementById('flowBox').style.display=manageMode?'block':'none';
  document.getElementById('mgrBox').style.display=manageMode?'block':'none';
  if(manageMode)loadFlow();
  loadTeam();
};
document.getElementById('cheapToggle').onchange=async e=>{
  const on=e.target.checked;
  await fetch('/api/cheap_mode',{method:'POST',
    headers:{'Content-Type':'application/json'},body:JSON.stringify({on:on})});
  toast(on?'Cheap Mode on — agents use their cheap model':'Cheap Mode off');
  loadTeam();
};
document.getElementById('anCreate').onclick=async()=>{
  const name=document.getElementById('anName').value.trim();
  if(!name){toast('Give the agent a name','err');return;}
  const g=id=>document.getElementById(id).value;
  const body={name:name,task:g('anTask'),persona:g('anPersona'),
              models:[g('anPrimary'),g('anFallback')].filter(Boolean),
              cheap:g('anCheap')};
  const r=await (await fetch('/api/agents',
    {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)})).json();
  if(r.ok){toast('Agent "'+name+'" created');
    document.getElementById('anName').value='';document.getElementById('anPersona').value='';
    loadTeam();}
  else{toast(r.error||'Could not create agent','err');}
};
teamOv.onclick=e=>{if(e.target===teamOv)teamOv.classList.remove('on');};

// ===== Memory manager =====
const memOv=document.getElementById('memOverlay');
let memKind='personal';
// آنچه خود AI در طول کار یاد گرفته — قابل مرور، حذف و هرس
async function loadLTM(){
  const box=document.getElementById('memList');
  box.innerHTML='<div class="typing">loading…</div>';
  let d;
  try{d=await (await fetch('/api/ltm')).json();}catch(e){box.innerHTML='';return;}
  const c=d.counts||{};
  box.innerHTML=
    '<div class="fnote">These are facts and procedures the AI recorded by itself '+
    'while working. Total <b>'+(d.total||0)+'</b> — '+
    Object.keys(c).map(k=>k+': '+c[k]).join(' · ')+'</div>'+
    '<div class="frow" style="margin:8px 0">'+
      '<button class="minibtn" id="ltmDry">Preview cleanup</button>'+
      '<button class="minibtn" id="ltmRun">Clean up now</button></div>'+
    '<div id="ltmStats"></div>'+
    (d.items||[]).map(m=>'<div class="memitem"><span class="mt">'+
      '<b style="color:var(--accent2)">['+esc(m.kind)+']</b> '+esc(m.content)+'</span>'+
      '<span class="del" data-l="'+esc(m.id)+'">✕ delete</span></div>').join('');
  box.querySelectorAll('.del[data-l]').forEach(el=>el.onclick=async()=>{
    await fetch('/api/ltm/'+encodeURIComponent(el.getAttribute('data-l')),
                {method:'DELETE'});loadLTM();});
  const runIt=async dry=>{
    const r=await (await fetch('/api/ltm/consolidate',{method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({dry_run:dry})})).json();
    const s=r.stats||{};
    document.getElementById('ltmStats').innerHTML=
      '<div class="mgrreport">'+(dry?'Would remove ':'Removed ')+(s.removed||0)+
      ' of '+(s.before||0)+' — merged '+(s.merged||0)+' duplicates, '+
      (s.aged_out||0)+' stale, '+(s.trimmed||0)+' over the cap. '+
      'Facts and procedures are never aged out.</div>';
    if(!dry){toast('Memory cleaned');setTimeout(loadLTM,600);}
  };
  document.getElementById('ltmDry').onclick=()=>runIt(true);
  document.getElementById('ltmRun').onclick=()=>{
    if(confirm('Clean up the learned memory? This cannot be undone.'))runIt(false);};
}
async function loadMem(){
  if(memKind==='__ltm')return loadLTM();
  const pid=curProj||'';
  const list=await (await fetch('/api/memories?project_id='+encodeURIComponent(pid))).json();
  const items=list.filter(m=>m.kind===memKind);
  document.getElementById('memList').innerHTML=items.length?items.map(m=>
    '<div class="memitem"><span class="mt" data-id="'+m.id+'">'+esc(m.text)+'</span>'+
    '<span class="del" data-id="'+m.id+'">✕ delete</span></div>').join('')
    :'<div class="desc" style="padding:10px 4px;color:var(--muted)">No '+memKind+' memories yet.</div>';
  document.querySelectorAll('#memList .del').forEach(el=>el.onclick=async()=>{
    await fetch('/api/memory/'+el.getAttribute('data-id'),{method:'DELETE'});loadMem();});
  document.querySelectorAll('#memList .mt').forEach(el=>el.onclick=async()=>{
    const nt=prompt('Edit memory:',el.textContent);if(nt===null)return;
    await fetch('/api/memory/'+el.getAttribute('data-id'),{method:'POST',
      headers:{'Content-Type':'application/json'},body:JSON.stringify({text:nt})});loadMem();});
}
document.getElementById('memBtn').onclick=()=>{memOv.classList.add('on');loadMem();closeSide();};
document.getElementById('memClose').onclick=()=>memOv.classList.remove('on');
memOv.onclick=e=>{if(e.target===memOv)memOv.classList.remove('on');};
document.querySelectorAll('.memtab').forEach(b=>b.onclick=()=>{
  memKind=b.getAttribute('data-k');
  document.querySelectorAll('.memtab').forEach(x=>x.classList.toggle('on',x===b));loadMem();});
async function addMem(){
  const inp=document.getElementById('memInput'),txt=inp.value.trim();if(!txt)return;
  await fetch('/api/memory',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({text:txt,kind:memKind,project_id:memKind==='project'?(curProj||''):''})});
  inp.value='';loadMem();}
document.getElementById('memAdd').onclick=addMem;
document.getElementById('memInput').addEventListener('keydown',e=>{if(e.key==='Enter')addMem();});

// ===== Workspace: Files / Tasks / GitHub =====
const wsOv=document.getElementById('wsOverlay');
let wsTab='files', ghState={connected:false}, ghRepo='', ghPath='';
async function refreshConnections(){
  const p=project();
  document.getElementById('cnFolder').className='dot'+((p&&p.folder)?' ok':'');
  try{const g=await (await fetch('/api/github/status')).json();
    document.getElementById('cnGh').className='dot'+(g.connected?' ok':'');
    document.getElementById('cnGhLabel').textContent=g.connected?('GitHub · '+g.user):'GitHub';
    document.getElementById('cnGhBtn').textContent=g.connected?'Open':'Connect';
  }catch(e){}
  try{const go=await (await fetch('/api/google/status')).json();
    document.getElementById('cnGoog').className='dot'+(go.connected?' ok':'');
    document.getElementById('cnGoogLabel').textContent=go.connected?('Google · '+(go.email||'')):'Google (Drive + Gmail)';
    document.getElementById('cnGoogBtn').textContent=go.connected?'Open':'Connect';
  }catch(e){}
}
document.getElementById('cnLocalBtn').onclick=()=>{openLocalPicker();closeSide();};
document.getElementById('cnGhBtn').onclick=()=>{wsOv.classList.add('on');
  document.getElementById('wsTitle').textContent=(project()?project().name:'')+' · Workspace';
  wsTab='github';document.querySelectorAll('.wstab').forEach(x=>x.classList.toggle('on',x.getAttribute('data-t')==='github'));
  wsRender();closeSide();};
document.getElementById('wsBtn').onclick=()=>{wsOv.classList.add('on');
  document.getElementById('wsTitle').textContent=(project()?project().name:'')+' · Workspace';
  wsRender();closeSide();};
document.getElementById('wsClose').onclick=()=>wsOv.classList.remove('on');
wsOv.onclick=e=>{if(e.target===wsOv)wsOv.classList.remove('on');};
document.querySelectorAll('.wstab').forEach(b=>b.onclick=()=>{
  const tt=b.getAttribute('data-t');
  if(tt==='graph'){openGraph();return;}
  wsTab=tt;document.querySelectorAll('.wstab').forEach(x=>x.classList.toggle('on',x.getAttribute('data-t')===tt));wsRender();});
async function wsRender(){
  const B=document.getElementById('wsBody');
  if(wsTab==='files'){
    const p=project();
    if(!p||!p.folder){B.innerHTML='<div class="ghpath">No server folder set for this project (sidebar → Project folder → Set). GitHub tab works without it.</div>';return;}
    B.innerHTML='<div class="ghpath">'+esc(p.folder)+'</div><div class="flist" id="wsFiles">loading…</div>';
    const files=await (await fetch('/api/files?project_id='+p.id)).json();
    document.getElementById('wsFiles').innerHTML=files.length?files.map(f=>
      '<div class="fitem2" data-p="'+esc(f.path)+'"><span class="ic">📄</span>'+esc(f.path)+
      '<span style="margin-left:auto;font-size:11px;color:var(--muted)">'+(f.size/1024).toFixed(1)+'KB</span></div>').join('')
      :'<div class="ghpath">No readable files.</div>';
    document.querySelectorAll('#wsFiles .fitem2').forEach(el=>el.onclick=()=>{
      const f=el.getAttribute('data-p');if(!attached.includes(f)&&attached.length<4)attached.push(f);
      renderAttach();wsOv.classList.remove('on');});
  } else if(wsTab==='tasks'){
    B.innerHTML='<div style="display:flex;gap:8px;margin-bottom:12px">'+
      '<input type="text" id="taskIn" placeholder="Add a task..." style="flex:1">'+
      '<button class="send" id="taskAdd" style="height:38px;padding:0 16px;font-size:14px">Add</button></div>'+
      '<div class="flist" id="taskList">loading…</div>';
    await loadTasks();
    document.getElementById('taskAdd').onclick=addTask;
    document.getElementById('taskIn').addEventListener('keydown',e=>{if(e.key==='Enter')addTask();});
  } else if(wsTab==='github'){
    ghState=await (await fetch('/api/github/status')).json();
    if(!ghState.connected){
      B.innerHTML='<div class="ghpath">Connect a GitHub token (Settings → Developer settings → Fine-grained token, Contents: Read).</div>'+
        '<div style="display:flex;gap:8px"><input type="password" id="ghTok" placeholder="ghp_... or github_pat_..." style="flex:1">'+
        '<button class="send" id="ghConn" style="height:38px;padding:0 16px;font-size:14px">Connect</button></div>';
      document.getElementById('ghConn').onclick=async()=>{
        const tk=document.getElementById('ghTok').value.trim();if(!tk)return;
        const r=await (await fetch('/api/github/connect',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({token:tk})})).json();
        if(r.ok){toast('GitHub connected','ok');wsRender();refreshConnections();}else toast('GitHub failed: '+(r.error||''),'err');};
      return;
    }
    B.innerHTML='<div class="ghpath">Connected as <b style="color:var(--accent)">'+esc(ghState.user)+'</b>'+
      ' <button class="iconbtn" id="ghOut" style="padding:3px 8px;font-size:11px;margin-left:8px">Disconnect</button></div>'+
      '<div style="display:flex;gap:8px;margin-bottom:10px"><select id="ghRepoSel" style="flex:1"></select></div>'+
      '<div class="ghpath" id="ghCrumb"></div><div class="flist" id="ghList">select a repo…</div>';
    document.getElementById('ghOut').onclick=async()=>{await fetch('/api/github/disconnect',{method:'POST'});wsRender();refreshConnections();};
    const repos=await (await fetch('/api/github/repos')).json();
    const sel=document.getElementById('ghRepoSel');
    sel.innerHTML='<option value="">— choose repository —</option>'+
      (repos.map?repos.map(r=>'<option value="'+esc(r.full_name)+'">'+esc(r.full_name)+(r.private?' 🔒':'')+'</option>').join(''):'');
    sel.onchange=()=>{ghRepo=sel.value;ghPath='';ghBrowse();};
  }
}
async function ghBrowse(){
  const L=document.getElementById('ghList');if(!ghRepo){L.innerHTML='select a repo…';return;}
  document.getElementById('ghCrumb').innerHTML=esc(ghRepo)+' / '+esc(ghPath||'');
  L.innerHTML='loading…';
  const r=await (await fetch('/api/github/contents?repo='+encodeURIComponent(ghRepo)+'&path='+encodeURIComponent(ghPath))).json();
  if(r.error){L.innerHTML='error: '+esc(r.error);return;}
  if(r.dir){
    let h='';
    if(ghPath){const up=ghPath.split('/').slice(0,-1).join('/');
      h+='<div class="fitem2" data-up="'+esc(up)+'"><span class="ic">⬆</span>..</div>';}
    h+=r.items.map(it=>'<div class="fitem2" data-t="'+it.type+'" data-p="'+esc(it.path)+'">'+
      '<span class="ic">'+(it.type==='dir'?'📁':'📄')+'</span>'+esc(it.name)+'</div>').join('');
    L.innerHTML=h;
    L.querySelectorAll('[data-up]').forEach(el=>el.onclick=()=>{ghPath=el.getAttribute('data-up');ghBrowse();});
    L.querySelectorAll('[data-p]').forEach(el=>el.onclick=()=>{
      if(el.getAttribute('data-t')==='dir'){ghPath=el.getAttribute('data-p');ghBrowse();}
      else ghOpenFile(el.getAttribute('data-p'));});
  }
}
async function ghOpenFile(path){
  const L=document.getElementById('ghList');L.innerHTML='loading file…';
  const r=await (await fetch('/api/github/contents?repo='+encodeURIComponent(ghRepo)+'&path='+encodeURIComponent(path))).json();
  L.innerHTML='<div style="display:flex;gap:8px;margin-bottom:8px;flex-wrap:wrap">'+
    '<button class="iconbtn" id="ghBack">← back</button>'+
    '<button class="iconbtn" id="ghPropose">✎ Propose change</button>'+
    '<button class="send" id="ghAtt" style="height:34px;padding:0 14px;font-size:13px;margin-left:auto">Attach to chat ↗</button></div>'+
    '<div class="codebox">'+esc(r.content||'(empty/binary)')+'</div>';
  document.getElementById('ghBack').onclick=ghBrowse;
  document.getElementById('ghAtt').onclick=()=>{
    if(!ghAttached.find(x=>x.repo===ghRepo&&x.path===path)&&ghAttached.length<4)
      ghAttached.push({repo:ghRepo,path:path});
    renderAttach();wsOv.classList.remove('on');toast('File attached','ok');};
  document.getElementById('ghPropose').onclick=async()=>{
    const instr=prompt('What change should the AI make to '+path+'?');
    if(!instr)return;
    toast('Programmer is drafting the change…');
    const rr=await (await fetch('/api/github/propose',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({repo:ghRepo,path,instruction:instr})})).json();
    if(!rr.ok){toast('Failed: '+(rr.error||''),'err');return;}
    openPr(path,rr.old,rr.new);
  };
}
function openPr(path,oldC,newC){
  document.getElementById('prTitle').textContent=ghRepo+' / '+path;
  document.getElementById('prContent').value=newC;
  document.getElementById('prOld').textContent=oldC;
  document.getElementById('prMsg').value='Update '+path.split('/').pop();
  document.getElementById('prOldWrap').style.display='none';
  document.getElementById('prOverlay').classList.add('on');
  document.getElementById('prCreate').dataset.path=path;
}
document.getElementById('prClose').onclick=()=>document.getElementById('prOverlay').classList.remove('on');
document.getElementById('prToggleOld').onclick=()=>{const w=document.getElementById('prOldWrap');
  w.style.display=w.style.display==='none'?'block':'none';};
document.getElementById('prCreate').onclick=async(e)=>{
  const path=e.target.dataset.path,nc=document.getElementById('prContent').value,
    msg=document.getElementById('prMsg').value||('Update '+path);
  e.target.disabled=true;e.target.textContent='Creating PR…';
  const r=await (await fetch('/api/github/commit',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({repo:ghRepo,path,new_content:nc,message:msg})})).json();
  e.target.disabled=false;e.target.textContent='Create Pull Request';
  if(r.ok){toast('Pull request created 🎉','ok');
    document.getElementById('prOverlay').classList.remove('on');
    if(r.url)window.open(r.url,'_blank');
  } else toast('Failed: '+(r.error||''),'err');
};
async function loadTasks(){
  const pid=curProj||'';
  const list=await (await fetch('/api/tasks?project_id='+encodeURIComponent(pid))).json();
  document.getElementById('taskList').innerHTML=list.length?list.map(t=>
    '<div class="taskrow'+(t.done?' done':'')+'"><input type="checkbox" class="cb" data-id="'+t.id+'"'+(t.done?' checked':'')+'>'+
    '<span class="tx" data-id="'+t.id+'">'+esc(t.text)+'</span>'+
    '<span class="del" data-id="'+t.id+'" style="color:#f07b7b;cursor:pointer;font-size:12px">✕</span></div>').join('')
    :'<div class="ghpath">No tasks yet.</div>';
  document.querySelectorAll('#taskList .cb').forEach(el=>el.onchange=async()=>{
    await fetch('/api/task/'+el.getAttribute('data-id'),{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({done:el.checked})});loadTasks();});
  document.querySelectorAll('#taskList .del').forEach(el=>el.onclick=async()=>{
    await fetch('/api/task/'+el.getAttribute('data-id'),{method:'DELETE'});loadTasks();});
  document.querySelectorAll('#taskList .tx').forEach(el=>el.onclick=async()=>{
    const nt=prompt('Edit task:',el.textContent);if(nt===null)return;
    await fetch('/api/task/'+el.getAttribute('data-id'),{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text:nt})});loadTasks();});
}
async function addTask(){const inp=document.getElementById('taskIn'),txt=inp.value.trim();if(!txt)return;
  await fetch('/api/task',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text:txt,project_id:curProj||''})});
  inp.value='';loadTasks();}

function openGraph(){document.getElementById('graphOverlay').classList.add('on');drawGraph();}
document.getElementById('graphClose').onclick=()=>document.getElementById('graphOverlay').classList.remove('on');
document.getElementById('graphOverlay').onclick=e=>{if(e.target===document.getElementById('graphOverlay'))document.getElementById('graphOverlay').classList.remove('on');};
addEventListener('resize',()=>{if(document.getElementById('graphOverlay').classList.contains('on'))drawGraph();});

let graphToken=0;
async function drawGraph(){
  const myToken=++graphToken;   // فقط جدیدترین حلقه زنده می‌ماند (جلوی روی‌هم‌افتادنِ حلقه‌ها)
  const data=await (await fetch('/api/graph?project_id='+encodeURIComponent(curProj||''))).json();
  const gOv=document.getElementById('graphOverlay'),cv=document.getElementById('kgCanvas');if(!cv)return;
  const ctx=cv.getContext('2d'),DPR=Math.min(devicePixelRatio||1,2);
  cv.width=cv.clientWidth*DPR;cv.height=cv.clientHeight*DPR;ctx.setTransform(DPR,0,0,DPR,0,0);
  const ICON={Chats:'💬',Memories:'🧠',Tasks:'✅',Files:'📄',GitHub:'🐙'};
  const COL={Chats:'#5cc8ff',Memories:'#ffcf5e',Tasks:'#3fe0b0',Files:'#a89bff',GitHub:'#ff8f6b'};
  let open=-1,nodes=[],hover=-1,rot=0,t=0;
  let stars=Array.from({length:110},()=>({x:Math.random(),y:Math.random(),r:Math.random()*1.2+0.2,p:Math.random()*6.28,v:0.006+Math.random()*0.012}));
  document.getElementById('kgHint').textContent=data.project+' · click a branch, then a node';
  function layout(){
    const W=cv.clientWidth,H=cv.clientHeight,cx=W/2,cy=H/2;nodes=[];
    nodes.push({x:cx,y:cy,r:32,label:data.project,type:'project',c:'#ffcf5e'});
    const cats=data.categories,n=cats.length,R=Math.min(W,H)*0.30;
    cats.forEach((cat,i)=>{const a=-Math.PI/2+i/n*2*Math.PI+rot,x=cx+Math.cos(a)*R,y=cy+Math.sin(a)*R,idx=nodes.length;
      nodes.push({x,y,r:19,label:cat.name,count:cat.items.length,type:'cat',ci:i,c:COL[cat.name]||'#8fa',icon:ICON[cat.name]||'●'});
      if(open===i){const items=cat.items,m=items.length;
        items.forEach((it,j)=>{const spread=Math.min(2.0,0.4+m*0.19),aa=a+(m>1?(-spread/2+j/(m-1)*spread):0),rr=R*0.5;
          nodes.push({x:x+Math.cos(aa)*rr,y:y+Math.sin(aa)*rr,r:7,label:it.label,type:'item',it:it,c:COL[cat.name],parent:idx});});}
    });
  }
  cv.onmousemove=e=>{const b=cv.getBoundingClientRect(),mx=e.clientX-b.left,my=e.clientY-b.top;hover=-1;
    for(let i=nodes.length-1;i>=0;i--){const nn=nodes[i];if(Math.hypot(mx-nn.x,my-nn.y)<nn.r+9){hover=i;break;}}
    cv.style.cursor=hover>0?'pointer':'default';};
  cv.onclick=()=>{if(hover<0)return;const nn=nodes[hover];
    if(nn.type==='cat'){open=(open===nn.ci?-1:nn.ci);}
    else if(nn.type==='item'){const it=nn.it;gOv.classList.remove('on');
      if(it.type==='chat'){loadSession(it.id);wsOv.classList.remove('on');}
      else if(it.type==='memory'){wsOv.classList.remove('on');memOv.classList.add('on');memKind='knowledge';
        document.querySelectorAll('.memtab').forEach(x=>x.classList.toggle('on',x.getAttribute('data-k')==='knowledge'));loadMem();}
      else if(it.type==='task'){wsOv.classList.add('on');wsTab='tasks';document.querySelectorAll('.wstab').forEach(x=>x.classList.toggle('on',x.getAttribute('data-t')==='tasks'));wsRender();}
      else if(it.type==='file'){if(!attached.includes(it.path)&&attached.length<4)attached.push(it.path);renderAttach();wsOv.classList.remove('on');toast('File attached','ok');}
      else if(it.type==='github'){wsOv.classList.add('on');wsTab='github';document.querySelectorAll('.wstab').forEach(x=>x.classList.toggle('on',x.getAttribute('data-t')==='github'));wsRender();}}
  };
  function rr2(x,y,w,h,r){ctx.beginPath();ctx.moveTo(x+r,y);ctx.arcTo(x+w,y,x+w,y+h,r);ctx.arcTo(x+w,y+h,x,y+h,r);ctx.arcTo(x,y+h,x,y,r);ctx.arcTo(x,y,x+w,y,r);ctx.closePath();}
  function pill(text,x,y,c,hot){ctx.font=(hot?'600 ':'')+'11.5px "Segoe UI",sans-serif';ctx.textBaseline='middle';
    const w=ctx.measureText(text).width,pad=7,ph=18;
    ctx.fillStyle='rgba(6,11,22,'+(hot?'.95':'.7')+')';rr2(x-w/2-pad,y-ph/2,w+pad*2,ph,5);ctx.fill();
    if(hot){ctx.strokeStyle=c;ctx.lineWidth=1;rr2(x-w/2-pad,y-ph/2,w+pad*2,ph,5);ctx.stroke();}
    ctx.fillStyle=hot?'#fff':(c||'#d7e6f7');ctx.textAlign='center';ctx.fillText(text,x,y);}
  function draw(){
    if(myToken!==graphToken||!gOv.classList.contains('on')||!document.body.contains(cv))return;
    t+=0.02;rot+=0.0016;layout();
    const W=cv.clientWidth,H=cv.clientHeight,C=nodes[0];ctx.clearRect(0,0,W,H);
    for(const s of stars){s.p+=s.v;ctx.globalAlpha=0.18+0.5*Math.abs(Math.sin(s.p));
      ctx.fillStyle='#8fb6e0';ctx.beginPath();ctx.arc(s.x*W,s.y*H,s.r,0,7);ctx.fill();}ctx.globalAlpha=1;
    // edges + flowing light
    nodes.forEach((nn,i)=>{let A,B,lit;
      if(nn.type==='cat'){A=C;B=nn;lit=(open===nn.ci)?0.7:0.3;}
      else if(nn.type==='item'){A=nodes[nn.parent];B=nn;lit=0.5;}else return;
      const mx=(A.x+B.x)/2-(B.y-A.y)*0.08,my=(A.y+B.y)/2+(B.x-A.x)*0.08;
      ctx.strokeStyle=nn.c+Math.round(lit*180).toString(16).padStart(2,'0');
      ctx.lineWidth=hover===i?2:(nn.type==='cat'?1.4:0.9);
      ctx.beginPath();ctx.moveTo(A.x,A.y);ctx.quadraticCurveTo(mx,my,B.x,B.y);ctx.stroke();
      const np=(nn.type==='cat'&&open!==nn.ci)?1:2;
      for(let k=0;k<np;k++){const f=((t*0.5+i*0.4+k*0.5)%1),
        qx=(1-f)*(1-f)*A.x+2*(1-f)*f*mx+f*f*B.x, qy=(1-f)*(1-f)*A.y+2*(1-f)*f*my+f*f*B.y;
        ctx.fillStyle=nn.c;ctx.globalAlpha=.8;ctx.beginPath();ctx.arc(qx,qy,1.8,0,7);ctx.fill();ctx.globalAlpha=1;}
    });
    // center project (glowing)
    const pr=1+Math.sin(t*2)*0.05,cg=ctx.createRadialGradient(C.x,C.y,2,C.x,C.y,C.r*2.2*pr);
    cg.addColorStop(0,'#fff3d0');cg.addColorStop(.4,'#ffcf5e');cg.addColorStop(1,'rgba(255,180,60,0)');
    ctx.fillStyle=cg;ctx.beginPath();ctx.arc(C.x,C.y,C.r*2.2*pr,0,7);ctx.fill();
    ctx.fillStyle='#1a1300';ctx.font='600 13px "Segoe UI",sans-serif';ctx.textAlign='center';ctx.textBaseline='middle';
    ctx.beginPath();ctx.arc(C.x,C.y,C.r,0,7);ctx.fillStyle='#ffcf5e';ctx.fill();
    ctx.fillStyle='#1a1300';ctx.fillText('◆',C.x,C.y);
    pill(C.label,C.x,C.y+C.r+13,'#fff',true);
    // category + item nodes
    nodes.forEach((nn,i)=>{if(nn.type==='project')return;const hot=hover===i;
      const g=ctx.createRadialGradient(nn.x,nn.y,1,nn.x,nn.y,nn.r*2);
      g.addColorStop(0,nn.c);g.addColorStop(1,'rgba(0,0,0,0)');
      ctx.fillStyle=g;ctx.beginPath();ctx.arc(nn.x,nn.y,nn.r*2,0,7);ctx.fill();
      ctx.fillStyle=nn.type==='cat'?'#0a1120':nn.c;ctx.beginPath();ctx.arc(nn.x,nn.y,nn.r*(hot?1.14:1),0,7);ctx.fill();
      ctx.strokeStyle=nn.c;ctx.lineWidth=1.6;ctx.beginPath();ctx.arc(nn.x,nn.y,nn.r*(hot?1.14:1),0,7);ctx.stroke();
      if(nn.type==='cat'){ctx.font='16px serif';ctx.textAlign='center';ctx.textBaseline='middle';ctx.fillText(nn.icon,nn.x,nn.y+1);}
    });
    nodes.forEach((nn,i)=>{if(nn.type==='cat')pill(nn.label+' · '+nn.count,nn.x,nn.y+nn.r+13,nn.c,hover===i);
      else if(nn.type==='item')pill(nn.label,nn.x,nn.y-nn.r-11,nn.c,hover===i);});
    setTimeout(()=>requestAnimationFrame(draw),1000/30);   // ۳۰fps روان — دیگر با گیتِ خورشید کند نمی‌شود
  }
  draw();
}

// ===== starfield background =====
(function(){
  const cv=document.getElementById('stars'),ctx=cv.getContext('2d');
  let stars=[];
  function size(){cv.width=innerWidth;cv.height=innerHeight;
    stars=Array.from({length:Math.floor(innerWidth*innerHeight/3600)},()=>({
      x:Math.random()*cv.width,y:Math.random()*cv.height,
      r:Math.random()*1.4+0.2,p:Math.random()*Math.PI*2,
      v:0.008+Math.random()*0.012,
      vx:(Math.random()-0.5)*0.14, vy:(Math.random()-0.5)*0.14}));}
  size();addEventListener('resize',size);
  function css(n){return getComputedStyle(document.documentElement).getPropertyValue(n).trim();}
  function draw(){
    ctx.clearRect(0,0,cv.width,cv.height);
    const col=css('--star')||'#fff';
    for(const s of stars){s.p+=s.v;
      // آرام حرکت می‌کنند و از لبه‌ها می‌پیچند
      s.x+=s.vx; s.y+=s.vy;
      if(s.x<0)s.x+=cv.width; else if(s.x>cv.width)s.x-=cv.width;
      if(s.y<0)s.y+=cv.height; else if(s.y>cv.height)s.y-=cv.height;
      const a=0.25+0.55*Math.abs(Math.sin(s.p));
      ctx.globalAlpha=a;ctx.fillStyle=col;
      ctx.beginPath();ctx.arc(s.x,s.y,s.r,0,7);ctx.fill();}
    ctx.globalAlpha=1;
    // ستاره‌ها آرام سوسو می‌زنند؛ وقتی دیده نمی‌شوند نرخ را خیلی پایین بیاور
    if(typeof renderActive==='function' && !renderActive()){
      setTimeout(()=>requestAnimationFrame(draw),600);return;}
    setTimeout(()=>requestAnimationFrame(draw),1000/30);   // ۳۰fps کافی است
  }
  draw();
})();

// ===== realistic WebGL sun (fractal plasma + corona + flares) =====
var SUN={R:60,I:0,bh:0,bhTarget:0};
(function(){
  const cv=document.getElementById('sun');if(!cv)return;
  const gl=cv.getContext('webgl',{alpha:true,premultipliedAlpha:false,antialias:true})
        ||cv.getContext('experimental-webgl',{alpha:true,premultipliedAlpha:false});
  if(!gl){cv.style.display='none';return;}
  // وضوح را محدود کن — این شِیدر روی هر پیکسل گران است (۱.۰ برای مصرفِ کمتر)
  const DPR=1.0;
  const vs='attribute vec2 p;void main(){gl_Position=vec4(p,0.0,1.0);}';
  const fs=[
  'precision highp float;',
  'uniform vec2 u_res;uniform float u_time;uniform vec2 u_c;uniform float u_R;uniform float u_I;uniform float u_bh;',
  'float hash(vec2 p){p=fract(p*vec2(123.34,456.21));p+=dot(p,p+45.32);return fract(p.x*p.y);}',
  'float noise(vec2 p){vec2 i=floor(p),f=fract(p);vec2 u=f*f*(3.0-2.0*f);',
  ' return mix(mix(hash(i),hash(i+vec2(1,0)),u.x),mix(hash(i+vec2(0,1)),hash(i+vec2(1,1)),u.x),u.y);}',
  'float fbm(vec2 p){float s=0.0,a=0.5;for(int i=0;i<4;i++){s+=a*noise(p);p=p*2.02+vec2(1.7,9.2);a*=0.5;}return s;}',
  'vec3 sunCol(float x,float I){x=clamp(x,0.0,1.7);',
  ' vec3 c=mix(vec3(0.45,0.05,0.0),vec3(1.0,0.32,0.03),smoothstep(0.0,0.5,x));',
  ' c=mix(c,vec3(1.0,0.66,0.16),smoothstep(0.42,0.8,x));',
  ' c=mix(c,vec3(1.0,0.93,0.66),smoothstep(0.72,1.05,x));',
  ' c=mix(c,vec3(1.0,1.0,1.0),smoothstep(1.0,1.45,x+I*0.45));return c;}',
  'void main(){',
  ' vec2 d=(gl_FragCoord.xy-u_c)/u_R;',
  ' float r=length(d);float ang=atan(d.y,d.x);float tm=u_time;',
  ' vec2 q=d*2.6;',
  ' float w=fbm(q+vec2(tm*0.15,tm*0.11));',
  ' float g=fbm(q*1.9+vec2(w*1.6)+vec2(-tm*0.22,tm*0.18));',
  ' float g2=fbm(q*4.3+vec2(g*2.0)-tm*0.3);',
  ' float gran=mix(g,g2,0.5);',
  ' float disk=smoothstep(1.01,0.985,r);',
  ' float limb=pow(clamp(1.0-r*r,0.0,1.0),0.42);',
  ' float body=disk*limb*mix(0.5,1.5,gran);',
  ' float spot=smoothstep(0.28,0.16,fbm(q*1.3-tm*0.05));body*=(1.0-0.55*spot*disk);',
  ' float rim=smoothstep(0.985,1.02,r);',
  ' float cn=fbm(vec2(ang*3.2+tm*0.25, r*3.0));',
  ' float cor=exp(-(r-1.0)*(4.2-2.2*u_I))*(0.35+0.9*cn);',
  ' cor*=rim;',
  ' float fdir=fbm(vec2(ang*2.0+tm*0.35, 3.1));',
  ' float flare=exp(-(r-1.0)*(2.0-1.0*u_I))*smoothstep(0.55,0.9,fdir)*rim*(0.4+u_I);',
  ' vec3 col=sunCol(body,u_I);',
  ' vec3 corcol=mix(vec3(1.0,0.42,0.12),vec3(1.0,0.72,0.4),u_I)*(cor+flare);',
  ' vec3 outc=col+corcol*(0.9+0.7*u_I);',
  ' float alpha=clamp(max(body*1.25,(cor+flare)*0.95),0.0,1.0);',
  ' vec3 fc=outc; float fa=alpha;',
  // سیاهچاله فقط وقتی u_bh>0 حساب می‌شود — در حالت خورشید هیچ هزینه‌ی اضافه ندارد
  ' if(u_bh>0.001){',
  '   float hor=0.60;',
  '   float outside=smoothstep(hor-0.015,hor+0.015,r);',
  '   float inside=1.0-outside;',
  '   float swirl=ang+tm*0.5+1.7/max(r,0.22);',
  '   float turb=fbm(vec2(swirl*1.4, r*3.2-tm*0.25));',
  '   float band=exp(-pow((r-0.93)*3.0,2.0));',
  '   float pring=exp(-pow((r-hor)*11.0,2.0));',
  '   float dopp=0.5+0.5*cos(ang+1.1);',
  '   float acc=(band*(0.55+0.85*turb)*(0.55+0.9*dopp)+pring*1.5)*outside;',
  '   vec3 accCol=mix(vec3(1.0,0.5,0.12),vec3(0.75,0.86,1.0),smoothstep(hor,1.05,r));',
  '   accCol=mix(accCol,vec3(1.0,1.0,1.0),clamp(pring,0.0,1.0));',
  '   vec3 bcol=accCol*acc;',
  '   float halo=exp(-(r-1.0)*2.6)*smoothstep(1.5,0.92,r);',
  '   bcol+=mix(vec3(0.55,0.16,0.3),vec3(0.25,0.35,0.7),0.5)*halo*0.3;',
  '   float balpha=clamp(acc*1.3+halo*0.25,0.0,1.0);',
  '   bcol=mix(bcol,vec3(0.0),inside);',
  '   balpha=mix(balpha,1.0,inside);',
  '   fc=mix(outc,bcol,u_bh); fa=mix(alpha,balpha,u_bh);',
  ' }',
  ' gl_FragColor=vec4(fc,fa);',
  '}'].join('\n');
  function sh(t,s){const o=gl.createShader(t);gl.shaderSource(o,s);gl.compileShader(o);return o;}
  const prog=gl.createProgram();
  gl.attachShader(prog,sh(gl.VERTEX_SHADER,vs));gl.attachShader(prog,sh(gl.FRAGMENT_SHADER,fs));
  gl.linkProgram(prog);
  if(!gl.getProgramParameter(prog,gl.LINK_STATUS)){cv.style.display='none';return;}
  gl.useProgram(prog);
  const buf=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,buf);
  gl.bufferData(gl.ARRAY_BUFFER,new Float32Array([-1,-1,3,-1,-1,3]),gl.STATIC_DRAW);
  const pl=gl.getAttribLocation(prog,'p');gl.enableVertexAttribArray(pl);
  gl.vertexAttribPointer(pl,2,gl.FLOAT,false,0,0);
  const uRes=gl.getUniformLocation(prog,'u_res'),uT=gl.getUniformLocation(prog,'u_time'),
    uC=gl.getUniformLocation(prog,'u_c'),uR=gl.getUniformLocation(prog,'u_R'),
    uI=gl.getUniformLocation(prog,'u_I'),uBH=gl.getUniformLocation(prog,'u_bh');
  gl.enable(gl.BLEND);gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);
  let iv=0,t0=performance.now(),acc=t0;
  function frame(now){
    // وقتی دیده نمی‌شود، رندر نکن و با سرعت پایین سر بزن
    if(!renderActive()){setTimeout(()=>requestAnimationFrame(frame),400);return;}
    const w=cv.clientWidth,h=cv.clientHeight;
    if(w>0&&h>0){
      const dw=Math.round(w*DPR),dh=Math.round(h*DPR);
      if(cv.width!==dw||cv.height!==dh){cv.width=dw;cv.height=dh;gl.viewport(0,0,dw,dh);}
      iv+=((SUN.I||0)-iv)*0.08;
      SUN.bh+=(((SUN.bhTarget||0)-(SUN.bh||0)))*0.006;   // مورفِ خیلی آرام و سوسکیِ خورشید → سیاهچاله
      gl.clearColor(0,0,0,0);gl.clear(gl.COLOR_BUFFER_BIT);
      gl.uniform2f(uRes,dw,dh);
      gl.uniform1f(uT,(now-t0)/1000);
      gl.uniform2f(uC,dw/2,dh/2);
      gl.uniform1f(uR,(SUN.R||60)*DPR*(1.0+0.35*(SUN.bh||0)));   // سیاهچاله کمی بزرگ‌تر
      gl.uniform1f(uI,iv);
      gl.uniform1f(uBH,SUN.bh||0);
      gl.drawArrays(gl.TRIANGLES,0,3);
    }
    // وقتی هیچ اجرایی در جریان نیست، خورشید تقریباً ثابت است → خیلی کند سر بزن.
    // ولی اگر سیاهچاله فعال یا در حالِ مورف است، روان بچرخد.
    if((SUN.I||0)<0.02 && iv<0.02 && (SUN.bh||0)<0.02 && (SUN.bhTarget||0)<0.02){
      setTimeout(()=>requestAnimationFrame(frame),250);}
    else setTimeout(()=>requestAnimationFrame(frame),1000/30);   // سقفِ ۳۰fps → مصرفِ کمتر
  }
  requestAnimationFrame(frame);
})();

// ===== living galaxy of agents =====
var galaxyActive=function(){};
(function(){
  const cv=document.getElementById('orb');if(!cv)return;const ctx=cv.getContext('2d');
  const card=document.getElementById('agentCard');
  const DPR=Math.min(window.devicePixelRatio||1,2);let W=0,H=0;
  function size(){W=cv.clientWidth;H=cv.clientHeight||560;cv.width=W*DPR;cv.height=H*DPR;
    ctx.setTransform(DPR,0,0,DPR,0,0);}
  size();addEventListener('resize',size);
  // رنگ بر اساس رده‌ی کارِ ایجنت — نه اسمِ هاردکد
  const CAT={reasoning:'#5cc8ff',coding:'#a89bff',fast:'#ffcf5e',
             creative:'#ff8fd0',default:'#3fe0b0'};
  let nodes=[];
  function layout(list){
    // رهبر در مرکز نیست؛ حلقه‌ی داخلی = هسته + رهبر، بیرونی = بقیه
    const core=['architect','coder','reviewer','researcher','security_expert'];
    const inner=list.filter(a=>core.indexOf(a.key)>=0||a.lead);
    const outer=list.filter(a=>inner.indexOf(a)<0);
    const mk=(a,i,n,ring,spd,off)=>({
      l:a.name, key:a.key, ring:ring, a:(n?i/n*6.283:0)+off, s:spd,
      rj:0.82+Math.random()*0.42,
      c:CAT[a.task]||CAT.default,
      d:(a.persona||'').replace(/\s+/g,' ').slice(0,150)||a.task,
      m:a.model||'auto', tools:(a.tools||[]).length});
    nodes=inner.map((a,i)=>mk(a,i,inner.length,0.58,0.9,0))
      .concat(outer.map((a,i)=>mk(a,i,outer.length,0.98,-0.62,0.45)));
  }
  layout([]);   // تا وقتی لیست نیامده، خالی
  window.__galaxyReload=async function(){
    try{
      const list=await (await fetch('/api/agents')).json();
      const lead=(await (await fetch('/api/pipeline')).json()).lead;
      list.forEach(a=>{a.lead=(a.key===lead);});
      layout(list);
    }catch(e){}
  };
  window.__galaxyReload();
  let t=0,hover=-1,active=false,glow=0,galaxyPull=0;
  galaxyActive=function(on){active=!!on;};
  function hx(c,a){return c+Math.round(Math.max(0,Math.min(1,a))*255).toString(16).padStart(2,'0');}
  function rr(x,y,w,h,r){ctx.beginPath();ctx.moveTo(x+r,y);
    ctx.arcTo(x+w,y,x+w,y+h,r);ctx.arcTo(x+w,y+h,x,y+h,r);
    ctx.arcTo(x,y+h,x,y,r);ctx.arcTo(x,y,x+w,y,r);ctx.closePath();}
  cv.addEventListener('mousemove',e=>{const b=cv.getBoundingClientRect(),
    mx=e.clientX-b.left,my=e.clientY-b.top;hover=-1;
    for(let i=0;i<nodes.length;i++){const n=nodes[i];
      if(n._x&&Math.hypot(mx-n._x,my-n._y)<22){hover=i;break;}}
    cv.style.cursor=hover>=0?'pointer':'default';});
  cv.addEventListener('click',()=>{
    if(hover<0){card.style.display='none';return;}
    const n=nodes[hover];
    card.innerHTML='<b>'+esc(n.l)+'</b><span>'+esc(n.d)+'</span>'+
      '<span style="display:block;margin-top:6px;opacity:.75">◆ '+esc(n.m)+
      (n.tools?' · '+n.tools+' tools':'')+'</span>'+
      '<span style="display:block;margin-top:6px;color:var(--accent)">'+
      'click again to talk to this agent</span>';
    const px=Math.min(Math.max(n._x,140),W-140);
    card.style.left=(px-120)+'px';card.style.top=(n._y+26)+'px';card.style.display='block';
    clearTimeout(card._t);card._t=setTimeout(()=>card.style.display='none',5000);
    // دومین کلیک روی همان ایجنت → انتخابش کن برای چت
    if(card._k===n.key){
      S.agent=n.key;saveS();
      const sel=document.getElementById('agentPick');if(sel)sel.value=n.key;
      updateAgentHint();toast('Messages now go to '+n.l);
      card.style.display='none';card._k=null;
    } else card._k=n.key;
  });
  function label(n,i){
    const x=n._x,y=n._y,hot=hover===i,cx=W/2;
    ctx.font=(hot?'600 ':'500 ')+'12.5px "Segoe UI",sans-serif';ctx.textBaseline='middle';
    const w=ctx.measureText(n.l).width,pad=8,ph=20,gap=13,right=x>=cx;
    const tx=right?x+gap:x-gap-w, bx=tx-pad;
    ctx.fillStyle=hx('#0a0f1c',hot?0.96:0.5);
    rr(bx,y-ph/2,w+pad*2,ph,6);ctx.fill();
    if(hot){ctx.strokeStyle=hx('#c9a24b',0.85);ctx.lineWidth=1;
      rr(bx,y-ph/2,w+pad*2,ph,6);ctx.stroke();}
    ctx.fillStyle=hot?'#fff':hx('#d7e6f7',0.82);ctx.textAlign='left';
    ctx.fillText(n.l,tx,y+0.5);
  }
  function draw(){
    const bh=(typeof SUN!=='undefined'?(SUN.bh||0):0);
    // اول سیاهچاله کامل شکل بگیرد (bh>0.6)، بعد سیاره‌ها خیلی آرام به سمتش کشیده شوند
    const pullTarget=Math.max(0,(bh-0.6)/0.4);
    galaxyPull+=(pullTarget-galaxyPull)*0.0015;   // اومدنِ خیلی آرام و تدریجی
    const pv=galaxyPull;
    t+=(active?0.0055:0.0016)+0.012*pv;           // دورِ سیاهچاله بیشتر می‌چرخند
    glow+=((active?1:0)-glow)*0.06;
    ctx.clearRect(0,0,W,H);
    const cx=W/2,cy=H/2,base=Math.min(W*0.5,H*0.72)*0.9,sq=0.44;
    // drive the WebGL sun (rendered on the layer beneath)
    SUN.R=(46+16*glow); SUN.I=glow;
    // orbit rings
    ctx.lineWidth=1;
    [0.58,0.98].forEach(rg=>{ctx.strokeStyle=hx('#6fb6ff',0.07+0.10*glow);
      ctx.beginPath();ctx.ellipse(cx,cy,base*rg,base*rg*sq,0,0,7);ctx.stroke();});
    // positions + depth — با سیاهچاله به مرکز کشیده می‌شوند، در حالت خورشید پراکنده
    const pull=1-0.9*pv;
    nodes.forEach(n=>{const ang=n.a+t*n.s;
      const rad=base*n.ring*(n.rj||1)*pull;
      n._x=cx+Math.cos(ang)*rad;
      n._y=cy+Math.sin(ang)*rad*sq;
      n._dep=0.5+0.5*Math.sin(ang);});
    // connections + flow
    nodes.forEach((n,i)=>{const lit=hover===i?0.5:0.10+0.5*glow*(0.5+0.5*Math.sin(t*4+i));
      ctx.strokeStyle=hx(n.c,lit);ctx.lineWidth=hover===i?1.6:0.8;
      ctx.beginPath();ctx.moveTo(cx,cy);
      ctx.quadraticCurveTo((cx+n._x)/2-(n._y-cy)*0.05,(cy+n._y)/2+(n._x-cx)*0.05,n._x,n._y);
      ctx.stroke();
      if(glow>0.2)for(let k=0;k<2;k++){const fp=(t*0.7+i*0.5+k*0.5)%1;
        ctx.fillStyle=hx(n.c,0.85*glow);ctx.beginPath();
        ctx.arc(cx+(n._x-cx)*fp,cy+(n._y-cy)*fp,2,0,7);ctx.fill();}});
    // وبِ اتصالِ ایجنت‌ها — خط‌های بیشتری دورِ خورشید (هر ایجنت به همسایه‌هایش)
    for(let i=0;i<nodes.length;i++){const a=nodes[i];
      const b=nodes[(i+1)%nodes.length], c2=nodes[(i+2)%nodes.length];
      ctx.strokeStyle=hx(a.c,0.05+0.13*glow);ctx.lineWidth=0.6;
      ctx.beginPath();ctx.moveTo(a._x,a._y);ctx.lineTo(b._x,b._y);
      ctx.moveTo(a._x,a._y);ctx.lineTo(c2._x,c2._y);ctx.stroke();}
    // planets (painter's order: far first)
    const act=window.__act||[];
    nodes.map((n,i)=>i).sort((a,b)=>nodes[a]._dep-nodes[b]._dep).forEach(i=>{
      const n=nodes[i],x=n._x,y=n._y,dep=0.72+0.5*n._dep;
      // «فعال» = یا در این اجرا کار می‌کند، یا ایجنتِ انتخاب‌شده‌ی چت است
      const on=act.indexOf(n.l)>=0||S.agent===n.key, beat=on?1+0.35*Math.sin(t*9+i):1;
      const pr=(hover===i?9:6)*dep*beat;
      const gr=(on?26:17)*dep;
      const ng=ctx.createRadialGradient(x,y,1,x,y,gr);
      ng.addColorStop(0,hx(n.c,on?1:0.95));ng.addColorStop(1,'rgba(0,0,0,0)');
      ctx.fillStyle=ng;ctx.beginPath();ctx.arc(x,y,gr,0,7);ctx.fill();
      if(on){ctx.strokeStyle=hx(n.c,0.8);ctx.lineWidth=1.4;
        ctx.beginPath();ctx.arc(x,y,pr+5+2*Math.sin(t*9+i),0,7);ctx.stroke();}
      ctx.fillStyle=n.c;ctx.beginPath();ctx.arc(x,y,pr,0,7);ctx.fill();
      ctx.fillStyle='rgba(255,255,255,.85)';ctx.beginPath();
      ctx.arc(x-pr*0.3,y-pr*0.32,pr*0.34,0,7);ctx.fill();
      label(n,i);
    });
    // وقتی خورشید دیده نمی‌شود یا اجرایی نیست، رندر را کند/متوقف کن
    if(typeof renderActive==='function' && !renderActive()){
      setTimeout(()=>requestAnimationFrame(draw),400);return;}
    if(!active && glow<0.02){setTimeout(()=>requestAnimationFrame(draw),1000/8);}
    else setTimeout(()=>requestAnimationFrame(draw),1000/30);   // سقفِ ۳۰fps → لگِ کمتر
  }
  draw();
})();

loadMe();
applyS();refresh().then(()=>{if(curSess)loadSession(curSess);});
refreshConnections();
box.focus();
</script>
</body>
</html>"""


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    # جلوگیری از کشِ HTML — علتِ همان «تغییرم را نمی‌بینم». چون کل JS/CSS
    # داخل همین صفحه است، no-cache یعنی هر بار آخرین نسخه می‌آید.
    resp = Response(INDEX_HTML, mimetype="text/html; charset=utf-8")
    resp.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    resp.headers["Pragma"] = "no-cache"
    resp.headers["Expires"] = "0"
    return resp


def allowed_agents(rec):
    """کلید ایجنت‌هایی که این کاربر می‌تواند استفاده کند. None = همه."""
    if not rec or rec.get("role") == "owner":
        return None
    return set(rec.get("agents") or [])


def allowed_tools_for(rec):
    """ابزارهای بیرونی مجاز برای این کاربر. None = همه."""
    if not rec or rec.get("role") == "owner":
        return None
    return set(rec.get("tools") or [])


def user_can_see_project(rec, pid):
    if not rec or rec.get("role") == "owner":
        return True
    return pid in (rec.get("projects") or [])


def _visible_state():
    """نسخه‌ی db که این کاربر حق دیدنش را دارد."""
    rec, uname = current_user()
    if not rec or rec.get("role") == "owner":
        out = dict(db)
        out.pop("users", None)          # هش رمزها هرگز به کلاینت نرود
        out.pop("connectors", None)     # کلید/سکرتِ سرویس‌ها هم نه
        out.pop("login_audit", None)
        out.pop("provider_keys", None)  # کلیدِ LLMها هرگز به کلاینت
        out.pop("_secret_key", None)
        if out.get("providers"):        # base_url بماند، کلید نه
            out["providers"] = [{k: v for k, v in p.items() if k != "api_key"}
                                for p in out["providers"]]
        return out
    projs = [p for p in db.get("projects", [])
             if p["id"] in (rec.get("projects") or [])]
    sess = [s for s in db.get("sessions", []) if s.get("user") == uname]
    mems = [m for m in db.get("memories", []) if m.get("user") == uname]
    return {"projects": projs, "sessions": sess, "memories": mems,
            "tasks": [t for t in db.get("tasks", [])
                      if t.get("project_id") in (rec.get("projects") or [])],
            "spend": rec.get("spend", 0.0),
            "cost_limit": rec.get("budget", 0.0),
            "activity": [], "me": {"name": uname, "role": "member",
                                   "can_manage": bool(rec.get("can_manage"))}}


@app.route("/api/state")
def api_state():
    return jsonify(_visible_state())


@app.route("/api/me")
def api_me():
    rec, uname = current_user()
    if not rec:
        return jsonify({"name": uname or "local", "role": "owner",
                        "can_manage": True, "agents": None})
    return jsonify({"name": uname, "role": rec.get("role", "member"),
                    "can_manage": can_manage(),
                    "agents": (None if rec.get("role") == "owner"
                               else list(rec.get("agents") or [])),
                    "budget": rec.get("budget", 0.0),
                    "spend": round(rec.get("spend", 0.0), 4)})


# ---- مدیریت کاربران (فقط مالک) ----
@app.route("/api/users")
def api_users_list():
    out = []
    for name, u in (db.get("users") or {}).items():
        out.append({"name": name, "role": u.get("role", "member"),
                    "agents": u.get("agents") or [],
                    "projects": u.get("projects") or [],
                    "tools": u.get("tools") or [],
                    "budget": u.get("budget", 0.0),
                    "spend": round(u.get("spend", 0.0), 4),
                    "can_manage": bool(u.get("can_manage")),
                    "created": u.get("created", 0)})
    return jsonify(sorted(out, key=lambda x: (x["role"] != "owner", x["name"])))


@app.route("/api/users", methods=["POST"])
def api_users_upsert():
    data = request.get_json(force=True, silent=True) or {}
    name = (data.get("name") or "").strip().lower()
    if not name or not re.fullmatch(r"[a-z0-9_.-]{2,32}", name):
        return jsonify({"ok": False, "error": "invalid username"}), 400
    users = db.setdefault("users", {})
    u = users.get(name) or {"role": "member", "created": time.time(), "spend": 0.0}
    if data.get("password"):
        u["pw"] = _hash_pw(str(data["password"]))
    if "pw" not in u:
        return jsonify({"ok": False, "error": "password required"}), 400
    if u.get("role") != "owner":            # نقشِ مالک را نمی‌شود از این راه داد
        for f, key in (("agents", "agents"), ("projects", "projects"),
                       ("tools", "tools")):
            if f in data:
                u[key] = [str(x) for x in (data.get(f) or [])]
        if "budget" in data:
            try:
                u["budget"] = max(0.0, float(data["budget"]))
            except Exception:  # noqa: BLE001
                pass
        if "can_manage" in data:
            u["can_manage"] = bool(data["can_manage"])
    users[name] = u
    _save(db)
    return jsonify({"ok": True, "name": name})


@app.route("/api/users/<name>", methods=["DELETE"])
def api_users_delete(name):
    users = db.setdefault("users", {})
    u = users.get(name)
    if not u:
        return jsonify({"ok": False, "error": "no such user"}), 404
    if u.get("role") == "owner":
        return jsonify({"ok": False, "error": "cannot delete the owner"}), 400
    users.pop(name, None)
    db["sessions"] = [s for s in db.get("sessions", []) if s.get("user") != name]
    db["memories"] = [m for m in db.get("memories", []) if m.get("user") != name]
    _save(db)
    return jsonify({"ok": True})


@app.route("/api/project", methods=["POST"])
def api_project_new():
    data = request.get_json(force=True, silent=True) or {}
    pid = "p" + uuid.uuid4().hex[:8]
    rec, uname = current_user()
    db["projects"].append({"id": pid, "name": data.get("name", "Untitled"),
                           "folder": data.get("folder", ""), "owner": uname})
    if rec and rec.get("role") != "owner":
        rec.setdefault("projects", []).append(pid)
    _save(db)
    return jsonify({"ok": True, "id": pid})


@app.route("/api/project/<pid>", methods=["POST"])
def api_project_edit(pid):
    _rec, _u = current_user()
    if not user_can_see_project(_rec, pid):
        return jsonify({"ok": False, "error": "no access"}), 403
    data = request.get_json(force=True, silent=True) or {}
    for p in db["projects"]:
        if p["id"] == pid:
            if "folder" in data:
                p["folder"] = data["folder"]
            if "name" in data:
                p["name"] = data["name"]
    _save(db)
    return jsonify({"ok": True})


@app.route("/api/session/<sid>", methods=["DELETE"])
def api_session_del(sid):
    _rec, _u = current_user()
    _mem = bool(_rec and _rec.get("role") != "owner")
    db["sessions"] = [s for s in db["sessions"]
                      if not (s["id"] == sid and
                              (not _mem or s.get("user") == _u))]
    _save(db)
    return jsonify({"ok": True})


@app.route("/api/session/<sid>", methods=["POST"])
def api_session_edit(sid):
    data = request.get_json(force=True, silent=True) or {}
    _rec, _u = current_user()
    _mem = bool(_rec and _rec.get("role") != "owner")
    for s in db["sessions"]:
        if _mem and s.get("user") != _u:
            continue
        if s["id"] == sid and data.get("title"):
            s["title"] = data["title"].strip()[:60]
    _save(db)
    return jsonify({"ok": True})


@app.route("/api/session/truncate", methods=["POST"])
def api_session_truncate():
    """
    برای «ویرایشِ» یک پیام: history جلسه را تا قبل از آن پیام کوتاه می‌کند،
    تا وقتی کاربر متنِ اصلاح‌شده را دوباره می‌فرستد، مدل زمینه‌ی درست را ببیند
    (نه پیامِ قدیمی به‌علاوه‌ی جدید).
    """
    data = request.get_json(force=True, silent=True) or {}
    sid = data.get("session_id") or data.get("id")
    keep = max(0, int(data.get("keep") or 0))
    _rec, _u = current_user()
    _mem = bool(_rec and _rec.get("role") != "owner")
    for s in db["sessions"]:
        if _mem and s.get("user") != _u:
            continue
        if s["id"] == sid:
            msgs = s.get("messages") or []
            s["messages"] = msgs[:min(keep, len(msgs))]
            _save(db)
            return jsonify({"ok": True, "count": len(s["messages"])})
    return jsonify({"ok": False, "error": "session not found"}), 404


@app.route("/api/session_reorder", methods=["POST"])
def api_session_reorder():
    data = request.get_json(force=True, silent=True) or {}
    ids = data.get("ids") or []
    n = len(ids)
    for i, sid in enumerate(ids):
        for s in db["sessions"]:
            if s["id"] == sid:
                s["pos"] = n - i  # first item highest -> shown on top
    _save(db)
    return jsonify({"ok": True})


# ---- Budget / cost cap ----
PRICE_MTOK = {"openai": 2.5, "anthropic": 6.0, "together": 0.9, "gemini": 0.5}


def _est_cost(provider_name, chars):
    return (chars / 4.0) / 1_000_000 * PRICE_MTOK.get(provider_name, 1.0)


def _record_spend(provider_name, chars,
                  real_cost_usd: float = 0.0,
                  real_tokens_in: int = 0, real_tokens_out: int = 0):
    """ثبت هزینه. اگر real_cost_usd داده شود از آن استفاده می‌شود،
    وگرنه تخمین char-based جایگزین می‌شود."""
    if real_cost_usd > 0:
        cost   = real_cost_usd
        tokens = real_tokens_in + real_tokens_out
    else:
        cost   = _est_cost(provider_name, chars)
        tokens = max(0, chars) // 4
    db["spend"] = round(db.get("spend", 0.0) + cost, 6)
    u = db.setdefault("usage", {})
    p = u.setdefault(provider_name or "unknown",
                     {"tokens": 0, "cost": 0.0, "calls": 0})
    p["tokens"] = int(p.get("tokens", 0)) + tokens
    p["cost"]   = round(float(p.get("cost", 0.0)) + cost, 6)
    p["calls"]  = int(p.get("calls", 0)) + 1


@app.route("/api/usage")
def api_usage():
    """مصرفِ توکن و هزینه به تفکیکِ هر AI (پرووایدر)."""
    u = db.get("usage") or {}
    rows = sorted(
        [{"provider": k, "tokens": int(v.get("tokens", 0)),
          "cost": round(float(v.get("cost", 0.0)), 4),
          "calls": int(v.get("calls", 0))} for k, v in u.items()],
        key=lambda r: -r["cost"])
    return jsonify({"providers": rows,
                    "total_cost": round(db.get("spend", 0.0), 4),
                    "limit": db.get("cost_limit", 0.0)})


@app.route("/api/usage/reset", methods=["POST"])
def api_usage_reset():
    if not can_manage():
        return jsonify({"ok": False}), 403
    db["usage"] = {}
    db["spend"] = 0.0
    _save(db)
    # metrics.jsonl را هم پاک کن
    try:
        mp = Path(METRICS_PATH)
        if mp.exists():
            mp.write_text("", encoding="utf-8")
    except Exception:
        pass
    return jsonify({"ok": True})


# --- Phase 4: Event Aggregator — خلاصه‌ی metrics.jsonl ---
@app.route("/api/metrics/summary")
def api_metrics_summary():
    """خواندن metrics.jsonl و برگرداندن آمار تجمعی."""
    if not can_manage():
        return jsonify({"ok": False}), 403
    mp = Path(METRICS_PATH)
    if not mp.exists():
        return jsonify({"ok": True, "rows": 0, "note": "no metrics yet"})
    rows = 0
    total_cost = 0.0
    total_in = 0
    total_out = 0
    cache_read = 0
    cache_create = 0
    tokens_saved_budget = 0
    by_provider: dict = {}
    by_event: dict = {}
    calls_per_hour: dict = {}
    try:
        with open(mp, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                rows += 1
                evt = r.get("event", "")
                by_event[evt] = by_event.get(evt, 0) + 1
                if evt == "llm_call":
                    c = float(r.get("cost_usd", 0))
                    i = int(r.get("input_tokens", 0))
                    o = int(r.get("output_tokens", 0))
                    cr = int(r.get("cache_read_input_tokens", 0))
                    cc = int(r.get("cache_creation_input_tokens", 0))
                    total_cost += c
                    total_in += i
                    total_out += o
                    cache_read += cr
                    cache_create += cc
                    pv = r.get("provider", "unknown")
                    bp = by_provider.setdefault(pv, {"calls": 0, "cost": 0.0,
                                                     "tokens": 0, "cache_hits": 0})
                    bp["calls"] += 1
                    bp["cost"] = round(bp["cost"] + c, 6)
                    bp["tokens"] += i + o
                    bp["cache_hits"] += 1 if cr > 0 else 0
                    # گروه‌بندی ساعتی
                    ts = r.get("ts", "")[:13]  # "2026-07-27T14"
                    calls_per_hour[ts] = calls_per_hour.get(ts, 0) + 1
                elif evt == "budget_trim":
                    tokens_saved_budget += int(r.get("tokens_saved", 0))
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)}), 500

    cache_saving_pct = (round(cache_read / max(1, total_in + cache_read) * 100, 1)
                        if cache_read else 0.0)
    return jsonify({
        "ok": True,
        "rows": rows,
        "total_cost_usd": round(total_cost, 4),
        "total_tokens_in": total_in,
        "total_tokens_out": total_out,
        "cache_read_tokens": cache_read,
        "cache_create_tokens": cache_create,
        "cache_saving_pct": cache_saving_pct,
        "budget_trim_tokens_saved": tokens_saved_budget,
        "by_provider": by_provider,
        "by_event": by_event,
        "calls_per_hour": dict(sorted(calls_per_hour.items())[-24:]),
    })
# ---------------------------------------------------------


# ---- Asset generation: history + learning stats + user rating (#12,#13,#14) ----
@app.route("/api/assets/history")
def api_assets_history():
    return jsonify(list(reversed(db.get("asset_history") or []))[:100])


@app.route("/api/assets/stats")
def api_assets_stats():
    return jsonify(_asset_stats())


@app.route("/api/assets/rate", methods=["POST"])
def api_assets_rate():
    data = request.get_json(force=True, silent=True) or {}
    ts = str(data.get("ts"))
    for r in (db.get("asset_history") or []):
        if str(r.get("ts")) == ts:
            try:
                r["rating"] = max(1, min(5, int(data.get("rating"))))
                _save(db)
                return jsonify({"ok": True})
            except Exception:  # noqa: BLE001
                return jsonify({"ok": False, "error": "bad rating"}), 400
    return jsonify({"ok": False, "error": "not found"}), 404


def _budget_exceeded():
    lim = db.get("cost_limit", 0.0)
    return lim > 0 and db.get("spend", 0.0) >= lim


@app.route("/api/budget")
def budget_get():
    return jsonify({"spend": round(db.get("spend", 0.0), 4),
                    "limit": db.get("cost_limit", 0.0)})


@app.route("/api/budget", methods=["POST"])
def budget_set():
    data = request.get_json(force=True, silent=True) or {}
    if "limit" in data:
        try:
            db["cost_limit"] = max(0.0, float(data["limit"]))
        except Exception:  # noqa: BLE001
            pass
    if data.get("reset"):
        db["spend"] = 0.0
    _save(db)
    return jsonify({"ok": True, "spend": round(db.get("spend", 0.0), 4),
                    "limit": db.get("cost_limit", 0.0)})


@app.route("/api/files")
def api_files():
    pid = request.args.get("project_id", "")
    _rec, _u = current_user()
    if not user_can_see_project(_rec, pid):
        return jsonify([])
    proj = next((p for p in db["projects"] if p["id"] == pid), None)
    if not proj:
        return jsonify([])
    return jsonify(list_project_files(proj.get("folder", "")))


@app.route("/api/connectors")
def api_connectors_status():
    """وضعیتِ اتصالِ سرویس‌های تولیدِ دارایی — بدون افشای کلیدها."""
    if not can_manage():
        return jsonify({}), 403
    c = db.get("connectors") or {}
    sc = c.get("scenario") or {}
    return jsonify({
        "scenario": {"connected": bool(sc.get("key") and sc.get("secret")),
                     "model_id": sc.get("model_id", ""),
                     "intelligence_path": sc.get("intelligence_path", ""),
                     "webhook_url": sc.get("webhook_url", ""),
                     "default_project_id": sc.get("default_project_id", "")},
        "ludo": {"connected": bool((c.get("ludo") or {}).get("key"))},
        "meshy": {"connected": bool((c.get("meshy") or {}).get("key"))},
        "ibm_quantum": {"connected": bool((c.get("ibm_quantum") or {}).get("key"))},
        "elevenlabs": {"connected": bool((c.get("elevenlabs") or {}).get("key")),
                       "voice_id": (c.get("elevenlabs") or {}).get("voice_id", ""),
                       "model_id": (c.get("elevenlabs") or {}).get("model_id", "")},
    })


@app.route("/api/connectors/<name>", methods=["POST"])
def api_connectors_set(name):
    if not can_manage():
        return jsonify({"ok": False, "error": "not allowed"}), 403
    if name not in ("scenario", "ludo", "ibm_quantum", "meshy", "elevenlabs",
                    "tavily", "higgsfield"):
        return jsonify({"ok": False, "error": "unknown connector"}), 404
    data = request.get_json(force=True, silent=True) or {}
    c = db.setdefault("connectors", {})
    cur = c.get(name) or {}
    if name == "scenario":
        if data.get("key"):
            cur["key"] = str(data["key"]).strip()
        if data.get("secret"):
            cur["secret"] = str(data["secret"]).strip()
        if "model_id" in data:
            cur["model_id"] = str(data.get("model_id") or "").strip()
        # فیلدهای اختیاریِ GENERATE_ASSET — بدونِ این‌ها هم عقب‌سازگار کار می‌کند
        for _f in ("intelligence_path", "webhook_url", "default_project_id"):
            if _f in data:
                cur[_f] = str(data.get(_f) or "").strip()
    elif name == "elevenlabs":
        if data.get("key"):
            cur["key"] = str(data["key"]).strip()
        if "voice_id" in data:
            cur["voice_id"] = str(data.get("voice_id") or "").strip()
        if "model_id" in data:
            cur["model_id"] = str(data.get("model_id") or "").strip()
    elif name == "higgsfield":
        if data.get("key"):
            cur["key"] = str(data["key"]).strip()
        for _f in ("base_url", "create_path", "poll_path"):
            if _f in data:
                cur[_f] = str(data.get(_f) or "").strip()
    else:  # ludo / ibm_quantum / meshy — فقط یک کلید
        if data.get("key"):
            cur["key"] = str(data["key"]).strip()
    c[name] = cur
    _save(db)
    return jsonify({"ok": True})


@app.route("/api/connectors/<name>", methods=["DELETE"])
def api_connectors_del(name):
    if not can_manage():
        return jsonify({"ok": False, "error": "not allowed"}), 403
    (db.get("connectors") or {}).pop(name, None)
    _save(db)
    return jsonify({"ok": True})


@app.route("/api/tts", methods=["POST"])
def api_tts():
    """
    متن → گفتار با ElevenLabs. صدای قابل‌اعتماد برای حالتِ Live، به‌جای
    speechSynthesisِ مرورگر که روی خیلی سیستم‌ها کار نمی‌کند. بایتِ mp3 می‌دهد.
    """
    from flask import Response
    data = request.get_json(force=True, silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"ok": False, "error": "no text"}), 400
    cfg = (db.get("connectors") or {}).get("elevenlabs") or {}
    key = cfg.get("key")
    if not key:
        return jsonify({"ok": False, "error": "elevenlabs not connected"}), 503
    voice = (data.get("voice_id") or cfg.get("voice_id")
             or "21m00Tcm4TlvDq8ikWAM")   # Rachel — صدای پیش‌فرضِ عمومی
    model = (cfg.get("model_id") or "eleven_multilingual_v2").strip()
    import urllib.request as u
    body = json.dumps({"text": text[:2500], "model_id": model}).encode()
    req = u.Request(
        "https://api.elevenlabs.io/v1/text-to-speech/" + voice,
        data=body, method="POST",
        headers={"xi-api-key": key, "Content-Type": "application/json",
                 "Accept": "audio/mpeg"})
    try:
        with u.urlopen(req, timeout=30) as r:
            audio = r.read()
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": f"{type(e).__name__}: {e}"}), 502
    return Response(audio, mimetype="audio/mpeg")


@app.route("/api/providers")
def providers():
    return jsonify(orch.router.available_providers())


# ===========================================================================
#  مدیریتِ پرووایدرها و کلیدها از کنترل‌پنل (بدون .env)
# ===========================================================================
@app.route("/api/llm_providers")
def api_llm_providers():
    """وضعیتِ همه‌ی پرووایدرها + سفارشی‌ها — بدون افشای کلید."""
    if not can_manage():
        return jsonify({}), 403
    health = orch.provider_health()
    keys = db.get("provider_keys") or {}
    builtin = []
    for name in orch.BUILTIN_PROVIDERS:
        h = health.get(name, {})
        builtin.append({"id": name, "available": h.get("available", False),
                        "models": h.get("models", 0),
                        "has_key": bool(keys.get(name))})
    custom = []
    for p in (db.get("providers") or []):
        h = health.get(p["id"], {})
        custom.append({"id": p["id"], "label": p.get("label", p["id"]),
                       "base_url": p.get("base_url", ""),
                       "enabled": p.get("enabled", True),
                       "available": h.get("available", False),
                       "models": h.get("models", 0),
                       "has_key": bool(p.get("api_key"))})
    return jsonify({"builtin": builtin, "custom": custom})


@app.route("/api/llm_providers/key", methods=["POST"])
def api_llm_provider_key():
    """کلیدِ یک پرووایدرِ درون‌ساخت (openai/anthropic/gemini/together)."""
    if not can_manage():
        return jsonify({"ok": False, "error": "not allowed"}), 403
    data = request.get_json(force=True, silent=True) or {}
    name = (data.get("id") or "").strip()
    if name not in orch.BUILTIN_PROVIDERS:
        return jsonify({"ok": False, "error": "unknown provider"}), 400
    keys = db.setdefault("provider_keys", {})
    if data.get("key"):
        keys[name] = str(data["key"]).strip()
    elif data.get("clear"):
        keys.pop(name, None)
    _save(db)
    _apply_providers()
    return jsonify({"ok": True})


@app.route("/api/llm_providers/custom", methods=["POST"])
def api_llm_provider_custom():
    """افزودن/ویرایشِ یک پرووایدرِ سازگار با OpenAI."""
    if not can_manage():
        return jsonify({"ok": False, "error": "not allowed"}), 403
    data = request.get_json(force=True, silent=True) or {}
    label = (data.get("label") or "").strip()
    base = (data.get("base_url") or "").strip()
    if not label or not base:
        return jsonify({"ok": False, "error": "label and base_url required"}), 400
    if not base.startswith("http"):
        return jsonify({"ok": False, "error": "base_url must start with http"}), 400
    pid = (data.get("id") or re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_"))
    if pid in orch.BUILTIN_PROVIDERS:
        return jsonify({"ok": False, "error": "name clashes with a built-in"}), 400
    provs = db.setdefault("providers", [])
    cur = next((p for p in provs if p["id"] == pid), None)
    if cur is None:
        cur = {"id": pid}
        provs.append(cur)
    cur["label"] = label
    cur["base_url"] = base
    cur["enabled"] = bool(data.get("enabled", True))
    if "price" in data:
        try:
            cur["price"] = float(data["price"])
        except Exception:  # noqa: BLE001
            pass
    if data.get("api_key"):
        cur["api_key"] = str(data["api_key"]).strip()
    if "api_key" not in cur:
        return jsonify({"ok": False, "error": "api_key required"}), 400
    _save(db)
    _apply_providers()
    return jsonify({"ok": True, "id": pid})


@app.route("/api/llm_providers/custom/<pid>", methods=["DELETE"])
def api_llm_provider_del(pid):
    if not can_manage():
        return jsonify({"ok": False, "error": "not allowed"}), 403
    db["providers"] = [p for p in (db.get("providers") or []) if p["id"] != pid]
    _save(db)
    _apply_providers()
    return jsonify({"ok": True})


@app.route("/api/llm_providers/test", methods=["POST"])
def api_llm_provider_test():
    """اتصال را بیازما: چند مدل برمی‌گرداند؟ (کلید را ذخیره نمی‌کند)"""
    if not can_manage():
        return jsonify({"ok": False, "error": "not allowed"}), 403
    data = request.get_json(force=True, silent=True) or {}
    from ai_orchestra import CustomOpenAIProvider
    try:
        pid = (data.get("id") or "").strip()
        if pid and pid in orch.BUILTIN_PROVIDERS:
            prov = orch.router.providers.get(pid)
        elif pid:                      # سفارشیِ ذخیره‌شده
            saved = next((p for p in (db.get("providers") or [])
                          if p["id"] == pid), None)
            if not saved:
                return jsonify({"ok": False, "error": "unknown"}), 404
            prov = CustomOpenAIProvider(pid, saved["api_key"], saved["base_url"])
        else:                          # قبل از ذخیره، با مقادیرِ فرم
            prov = CustomOpenAIProvider(
                "test", (data.get("api_key") or "").strip(),
                (data.get("base_url") or "").strip())
        models = prov.list_models()
        ids = [m["id"] for m in models][:60]
        return jsonify({"ok": True, "count": len(models), "sample": ids})
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": f"{type(e).__name__}: {e}"})


@app.route("/api/refresh_all_models", methods=["POST"])
def api_refresh_all_models():
    if not can_manage():
        return jsonify({"ok": False, "error": "not allowed"}), 403
    try:
        orch.refresh_models(apply_routes=False)
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)})
    return jsonify({"ok": True, "models": orch.get_all_available_models()})


@app.route("/api/models")
def models():
    if not orch.discovered:
        try:
            orch.refresh_models()
        except Exception as e:  # noqa: BLE001
            return jsonify({"ok": False, "error": str(e)})
    return jsonify({"ok": True, "discovered": orch.discovered,
                    "routes": {k: [list(x) for x in v]
                               for k, v in orch.router.routes.items()}})


@app.route("/api/refresh_models", methods=["POST"])
def refresh_models():
    try:
        orch.refresh_models()
        return jsonify({"ok": True, "discovered": orch.discovered,
                        "routes": {k: [list(x) for x in v]
                                   for k, v in orch.router.routes.items()}})
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)})


@app.route("/api/ask", methods=["POST"])
def ask():
    data = request.get_json(force=True, silent=True) or {}
    prompt = (data.get("prompt") or "").strip()
    mode = data.get("mode", "auto")
    use_memory = bool(data.get("use_memory", True))
    ui_mode = data.get("mode", "auto")
    developer = bool(data.get("developer", False))
    agent_key = (data.get("agent") or "").strip()
    if agent_key and agent_key not in orch.team:
        agent_key = ""          # ایجنت ناشناخته → برگرد به حالت عادی
    sid = data.get("session_id")
    pid = _default_pid(data)
    files = data.get("files") or []
    media = data.get("media") or []
    if not prompt and not media:
        return jsonify({"ok": False, "error": "Empty message."})
    if _budget_exceeded():
        return jsonify({"ok": False, "error":
                        "Monthly budget reached. Raise or reset it in Settings → Budget."})

    # روترِ حالت‌ها: حالتِ نمایشی -> (حالت داخلی، رده‌ی مدل)
    # فقط Expert/Architecture چندمدلی‌اند (پرهزینه)؛ بقیه تک‌مدلیِ ارزان.
    UI_MODE = {
        "auto":       (Mode.AUTO, None),
        "fast":       (Mode.ROUTE, "fast"),
        "balanced":   (Mode.ROUTE, "default"),
        "coding":     (Mode.ROUTE, "coding"),
        "research":   (Mode.ROUTE, "fast"),
        "creative":   (Mode.ROUTE, "creative"),
        "expert":     (Mode.ROLES, None),
        "architecture": (Mode.ENSEMBLE, None),
        # سازگاری با نسخه‌های قبل
        "route": (Mode.ROUTE, None), "roles": (Mode.ROLES, None),
        "ensemble": (Mode.ENSEMBLE, None),
    }
    imode, itask = UI_MODE.get(ui_mode, (Mode.AUTO, None))

    _err, agent_key = _guard_request(pid, agent_key)
    if _err:
        return _err
    _rec, _uname = current_user()
    _member = bool(_rec and _rec.get("role") != "owner")
    orch.mem_shared = not _member    # عضو به حافظه‌ی بلندمدتِ مالک دست نزند

    proj = next((p for p in db["projects"] if p["id"] == pid), None)
    sess = next((s for s in db["sessions"]
                 if s["id"] == sid and
                 (not _member or s.get("user") == _uname)), None)
    if sess is None:
        sess = {"id": "s" + uuid.uuid4().hex[:10], "project_id": pid,
                "title": prompt[:48], "messages": [], "created": time.time(),
                "user": (_uname or "")}
        db["sessions"].append(sess)
        _save(db)  # persist immediately so a failed answer can't spawn a duplicate

    ctx = _gather_context(data, pid, proj)

    # per-session short-term memory
    orch.project = proj["name"] if proj else "default"
    try:
        orch.runtime_context = _capability_brief(proj, agent_key)
    except Exception as e:  # noqa: BLE001
        app.logger.warning("capability brief failed: %s", e)
        orch.runtime_context = ""
    orch.history = [{"role": m["role"], "content": m["content"]}
                    for m in sess["messages"]]
    _t0 = time.time()
    if _member:
        use_memory = False          # عضو به حافظه‌ی بلندمدتِ مشترک دست نمی‌زند
    _restore_tools = _tools_for_user(agent_key)
    try:
        if media:
            images, videos = [], []
            for m in media:
                dataurl = m.get("dataurl", "")
                if "," not in dataurl:
                    continue
                head, b64 = dataurl.split(",", 1)
                mime = m.get("mime") or head.split(":", 1)[-1].split(";")[0]
                item = {"mime": mime, "b64": b64}
                (videos if m.get("kind") == "video" else images).append(item)
            res = orch.ask_media(ctx + prompt, images=images, videos=videos)
        elif agent_key:
            # یک ایجنتِ مشخص: persona + زنجیره‌ی مدلِ خودش.
            # اگر ابزار دارد، حلقه‌ی مشاهده→فکر→عمل روی پوشه‌ی پروژه اجرا می‌شود.
            role = orch.team.get(agent_key)
            folder = (proj or {}).get("folder") or ""
            if role and role.tools:
                # اگر پروژه پوشه ندارد، یک فضای کارِ امن می‌دهیم تا ابزارهای
                # حافظه‌ای (SEARCH_MEMORY/REMEMBER/NOTES) باز هم کار کنند.
                root = folder if (folder and os.path.isdir(folder)) else str(AGENT_WORKDIR)
                res = orch.run_agent_loop(agent_key, ctx + prompt,
                                          root_dir=root, use_memory=use_memory)
            else:
                res = orch.run_agent(agent_key, ctx + prompt, use_memory=use_memory)
        else:
            res = orch.ask(ctx + prompt, mode=imode, use_memory=use_memory,
                           task=itask)
    except Exception as e:  # noqa: BLE001
        traces.add(kind="chat", agent=agent_key, mode=ui_mode, ok=False,
                   error=f"{type(e).__name__}: {e}",
                   latency_s=round(time.time() - _t0, 2),
                   project=(proj or {}).get("name", ""), prompt=prompt[:120])
        return jsonify({"ok": False, "error": f"{type(e).__name__}: {e}",
                        "session_id": sess["id"]})

    label = res.role or "Assistant"
    # short model name shown next to the role (e.g. "gpt-4o-mini")
    primary = res.contributors[0].split("/")[-1] if res.contributors else ""
    _pv = res.contributors[0].split("/")[0] if res.contributors else "openai"
    if _restore_tools is not None and agent_key in orch.team:
        orch.team[agent_key].tools = _restore_tools
    _cost = _est_cost(_pv, len(ctx) + len(prompt) + len(res.answer))
    _record_spend(_pv, len(ctx) + len(prompt) + len(res.answer))
    _record_user_spend(_cost)
    meta = label + (" · " + primary if primary else "")
    if developer and len(res.contributors) > 1:
        meta = label + " · " + " , ".join(res.contributors)
    sess["messages"].append({"role": "user", "content": prompt})
    sess["messages"].append({"role": "assistant", "content": res.answer,
                             "meta": meta})
    # activity log for Mission Control
    ev = {"ts": time.time(), "role": label, "mode": res.mode,
          "project": proj["name"] if proj else "",
          "prompt": prompt[:70], "models": res.contributors}
    db.setdefault("activity", []).append(ev)
    db["activity"] = db["activity"][-80:]
    _save(db)
    traces.add(kind=("loop" if (res.detail or {}).get("trace") else
                     ("team" if res.mode == "roles" else "chat")),
               agent=agent_key or label, mode=res.mode, ok=True,
               latency_s=round(time.time() - _t0, 2),
               models=res.contributors, steps=len((res.detail or {}).get("trace") or []),
               cost=_est_cost(_pv, len(ctx) + len(prompt) + len(res.answer)),
               chars=len(res.answer), project=(proj or {}).get("name", ""),
               prompt=prompt[:120])
    out = {"ok": True, "answer": res.answer, "role": label, "model": primary,
           "mode": res.mode, "session_id": sess["id"]}
    if developer:
        out["contributors"] = res.contributors
    # گام‌های حلقه‌ی ابزار تا در UI قابل دیدن باشند
    if (res.detail or {}).get("trace"):
        out["trace"] = res.detail["trace"]
    return jsonify(out)


@app.route("/api/memories")
def memories_list():
    _rec, _u = current_user()
    pid = request.args.get("project_id", "")
    _mem = bool(_rec and _rec.get("role") != "owner")
    mems = [m for m in db.get("memories", [])
            if not _mem or m.get("user") == _u]
    out = [m for m in mems if m["kind"] != "project" or m.get("project_id") == pid]
    return jsonify(sorted(out, key=lambda m: -m.get("ts", 0)))


@app.route("/api/memory", methods=["POST"])
def memory_add():
    d = request.get_json(force=True, silent=True) or {}
    txt = (d.get("text") or "").strip()
    if not txt:
        return jsonify({"ok": False, "error": "empty"})
    m = {"id": "m" + uuid.uuid4().hex[:8], "kind": d.get("kind", "knowledge"),
         "project_id": d.get("project_id", ""), "text": txt, "ts": time.time(),
         "user": (current_user()[1] or "")}
    db.setdefault("memories", []).append(m)
    _save(db)
    return jsonify({"ok": True, "id": m["id"]})


@app.route("/api/memory/<mid>", methods=["POST"])
def memory_edit(mid):
    d = request.get_json(force=True, silent=True) or {}
    _rec, _u = current_user()
    _mem = bool(_rec and _rec.get("role") != "owner")
    for m in db.get("memories", []):
        if _mem and m.get("user") != _u:
            continue
        if m["id"] == mid and d.get("text"):
            m["text"] = d["text"].strip()
    _save(db)
    return jsonify({"ok": True})


@app.route("/api/memory/<mid>", methods=["DELETE"])
def memory_del(mid):
    _rec, _u = current_user()
    _mem = bool(_rec and _rec.get("role") != "owner")
    db["memories"] = [m for m in db.get("memories", [])
                      if not (m["id"] == mid and
                              (not _mem or m.get("user") == _u))]
    _save(db)
    return jsonify({"ok": True})


# ---- حافظه‌ی بلندمدت: مشاهده، حذف دستی، هرس ----
@app.route("/api/ltm")
def api_ltm_list():
    if not can_manage():
        return jsonify([])
    kind = request.args.get("kind", "")
    q = (request.args.get("q") or "").strip().lower()
    recs = orch.memory.records
    out = []
    for r in reversed(recs[-400:]):
        if kind and r.kind != kind:
            continue
        if q and q not in (r.content or "").lower():
            continue
        out.append({"id": r.id, "kind": r.kind, "content": r.content[:600],
                    "created": r.created_at,
                    "agent": (r.metadata or {}).get("agent", "")})
    counts = {}
    for r in recs:
        counts[r.kind] = counts.get(r.kind, 0) + 1
    return jsonify({"total": len(recs), "counts": counts, "items": out[:200]})


@app.route("/api/ltm/<rid>", methods=["DELETE"])
def api_ltm_delete(rid):
    if not can_manage():
        return jsonify({"ok": False, "error": "not allowed"}), 403
    return jsonify({"ok": orch.memory.delete(rid)})


@app.route("/api/ltm/consolidate", methods=["POST"])
def api_ltm_consolidate():
    if not can_manage():
        return jsonify({"ok": False, "error": "not allowed"}), 403
    d = request.get_json(force=True, silent=True) or {}
    try:
        stats = orch.memory.consolidate(
            max_records=int(d.get("max_records") or 400),
            sim_threshold=float(d.get("threshold") or 0.82),
            keep_days=int(d.get("keep_days") or 120),
            dry_run=bool(d.get("dry_run")))
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": f"{type(e).__name__}: {e}"}), 500
    return jsonify({"ok": True, "stats": stats, "dry_run": bool(d.get("dry_run"))})


@app.route("/api/suggest_memory", methods=["POST"])
def suggest_memory():
    d = request.get_json(force=True, silent=True) or {}
    sid = d.get("session_id")
    sess = next((s for s in db["sessions"] if s["id"] == sid), None)
    if not sess or len(sess["messages"]) < 4:
        return jsonify([])
    convo = "\n".join(m["role"] + ": " + m["content"][:400]
                      for m in sess["messages"][-8:])
    existing = [m["text"] for m in db.get("memories", [])]
    prompt = (
        "From the conversation below, extract up to 3 DURABLE facts worth "
        "remembering long-term about the USER or the PROJECT (preferences, "
        "decisions, tech stack, goals, names). Skip small talk and anything "
        "already in this list: " + json.dumps(existing[:40], ensure_ascii=False) +
        '. Output ONLY a JSON array like '
        '[{"kind":"personal","text":"..."}] where kind is personal, project or '
        "knowledge. If nothing is worth saving, output [].\n\nConversation:\n" + convo)
    try:
        r = orch.router.complete([{"role": "user", "content": prompt}], task="fast")
        mt = re.search(r"\[.*\]", r.text, re.S)
        arr = json.loads(mt.group(0)) if mt else []
    except Exception:  # noqa: BLE001
        arr = []
    exl = {e.lower() for e in existing}
    out = []
    for it in arr[:3]:
        if not isinstance(it, dict):
            continue
        txt = (it.get("text") or "").strip()
        kind = it.get("kind", "knowledge")
        if kind not in ("personal", "project", "knowledge"):
            kind = "knowledge"
        if txt and txt.lower() not in exl:
            out.append({"kind": kind, "text": txt})
    return jsonify(out)


def _capability_brief(proj, agent_key=""):
    """
    شرحِ صادقانه‌ی آنچه واقعاً در این لحظه در دسترس است.
    بدون این، مدل درباره‌ی توانایی‌های خودش حدس می‌زند.
    """
    role = orch.team.get(agent_key) if agent_key else None
    L = ["WHAT YOU ACTUALLY HAVE ACCESS TO RIGHT NOW "
         "(this is ground truth — never claim more than this):"]

    # پروژه و فایل‌ها
    folder = (proj or {}).get("folder") or ""
    if folder and os.path.isdir(folder):
        L.append(f"- Project '{(proj or {}).get('name','?')}' is connected at "
                 f"'{folder}'. Its files are readable only through your tools.")
    elif folder:
        L.append(f"- Project folder '{folder}' is set but NOT reachable from the "
                 f"server — treat it as unavailable.")
    else:
        L.append("- No project folder is connected. You cannot read any of Ali's "
                 "code unless he attaches files to the message.")

    # ابزارها
    if role and role.tools:
        usable = list(role.tools)
        if role.private:
            usable = [t for t in usable if t not in ("SEARCH_MEMORY", "REMEMBER")]
        L.append("- Your tools: " + ", ".join(usable) +
                 ". These are the ONLY actions you can perform.")
    else:
        L.append("- You have NO tools in this conversation. You cannot read files, "
                 "run code, browse, or search anything. You can only reason and "
                 "answer from what is in this conversation.")

    # حافظه
    if role and role.private:
        L.append("- You are a PRIVATE agent: you cannot see Ali's other chats, "
                 "projects or long-term memory, and nothing said here is stored "
                 "there. Do not claim knowledge of anything outside this chat.")
    else:
        n = len(getattr(orch.memory, "records", []) or [])
        saved = len(db.get("memories", []) or [])
        L.append(f"- Long-term memory: {n} recorded items and {saved} saved facts. "
                 "Relevant ones are injected automatically; you only see those.")

    # اتصال‌های بیرونی
    conns = []
    gh = (db.get("github") or {})
    mytools = set((role.tools or []) if role else [])
    if gh.get("token"):
        can = mytools & {"SEARCH_GITHUB", "READ_GITHUB", "LIST_REPOS"}
        conns.append(f"GitHub (account {gh.get('user') or 'connected'})" +
                     (f" — you can query it yourself via {', '.join(sorted(can))}"
                      if can else " — but you have no GitHub tool, so only files "
                                  "Ali attaches reach you"))
    if google_token():
        can = mytools & {"SEARCH_DRIVE", "READ_DRIVE", "SEARCH_GMAIL"}
        conns.append("Google Drive/Gmail" +
                     (f" — you can query it yourself via {', '.join(sorted(can))} "
                      "(read-only; you can never send mail or edit files)"
                      if can else " — but you have no Google tool, so only files "
                                  "Ali attaches reach you"))
    L.append("- External connections: " + ("; ".join(conns) if conns else
             "none active. You have no internet access and cannot browse the web."))

    # تیم
    mates = [r.name for k, r in orch.team.items()
             if k != agent_key and not r.private]
    if mates and not (role and role.private):
        L.append("- Teammates that exist (you cannot call them yourself; Ali or the "
                 "lead routes work): " + ", ".join(mates[:14]))

    L.append("If Ali asks what you can access, answer from this list. If something "
             "he wants is not here, say plainly that it is not connected.")
    return "\n".join(L)


def _default_pid(data):
    """پروژه‌ی پیش‌فرض — هرگز پروژه‌ای که این کاربر حق دیدنش را ندارد."""
    pid = (data.get("project_id") or "").strip()
    if pid:
        return pid
    rec, _ = current_user()
    if not rec or rec.get("role") == "owner":
        return db["projects"][0]["id"] if db.get("projects") else ""
    mine = [p["id"] for p in db.get("projects", [])
            if p["id"] in (rec.get("projects") or [])]
    return mine[0] if mine else ""


def _guard_request(pid, agent_key):
    """
    بررسی‌های امنیتیِ هر پیام. تنها جایی که اجازه‌ی واقعی سنجیده می‌شود.
    خروجی: (پاسخ خطا یا None، ایجنتِ نهایی)
    """
    rec, uname = current_user()
    if not rec or rec.get("role") == "owner":
        return None, agent_key
    # ایجنت مجاز؟
    allowed = allowed_agents(rec)
    if agent_key and allowed is not None and agent_key not in allowed:
        return jsonify({"ok": False,
                        "error": "You do not have access to that agent."}), agent_key
    if not agent_key and allowed:
        agent_key = sorted(allowed)[0]      # عضو همیشه روی یک ایجنتِ مجاز
    if not agent_key and allowed is not None and not allowed:
        return jsonify({"ok": False,
                        "error": "No agent has been assigned to you yet."}), agent_key
    # پروژه مجاز؟
    if pid and not user_can_see_project(rec, pid):
        return jsonify({"ok": False, "error": "No access to that project."}), agent_key
    # سقف هزینه‌ی شخصی
    lim = float(rec.get("budget") or 0)
    if lim > 0 and float(rec.get("spend") or 0) >= lim:
        return jsonify({"ok": False,
                        "error": "You have reached your spending limit."}), agent_key
    return None, agent_key


def _tools_for_user(agent_key):
    """
    ابزارهای بیرونیِ ایجنت را به آنچه این کاربر مجاز است محدود می‌کند.
    خروجی: فهرست ابزارهایی که موقتاً برداشته شدند (برای برگرداندن).
    """
    rec, _ = current_user()
    allow = allowed_tools_for(rec)
    if allow is None:
        return None
    role = orch.team.get(agent_key)
    if not role or not role.tools:
        return None
    from ai_orchestra import EXTRA_TOOLS
    keep = [t for t in role.tools if t not in EXTRA_TOOLS or t in allow]
    if keep == list(role.tools):
        return None
    original = list(role.tools)
    role.tools = keep
    return original


def _record_user_spend(amount):
    rec, uname = current_user()
    if rec and rec.get("role") != "owner":
        rec["spend"] = round(float(rec.get("spend") or 0) + float(amount or 0), 6)


def _gather_context(data, pid, proj):
    """زمینه‌ی مشترک: حافظه‌ها + فایل‌های پروژه + فایل‌های گیت‌هاب."""
    _, uname = current_user()
    rec, _ = current_user()
    mems = [m for m in db.get("memories", [])
            if (not rec or rec.get("role") == "owner"
                or m.get("user") == uname)]     # عضو فقط حافظه‌ی خودش
    relm = [m for m in mems if m["kind"] in ("personal", "knowledge")
            or (m["kind"] == "project" and m.get("project_id") == pid)]
    ctx = ""
    if relm:
        ctx += ("Known facts to remember:\n" +
                "\n".join(f"- [{m['kind']}] {m['text']}" for m in relm[:40]) + "\n\n---\n")
    files = data.get("files") or []
    if proj and proj.get("folder") and files:
        parts = []
        for fp in files[:4]:
            try:
                parts.append(f"--- FILE: {fp} ---\n{read_project_file(proj['folder'], fp)}")
            except Exception as e:  # noqa: BLE001
                parts.append(f"--- FILE: {fp} (unreadable: {e}) ---")
        ctx += "Project files attached:\n" + "\n\n".join(parts) + "\n\n---\n"
    ghfiles = data.get("github_files") or []
    if ghfiles and (db.get("github") or {}).get("token"):
        import base64 as _b
        gp = []
        for gf in ghfiles[:4]:
            try:
                c = gh_get(f"/repos/{gf['repo']}/contents/{gf['path']}")
                gp.append(f"--- GITHUB {gf['repo']}/{gf['path']} ---\n" +
                          _b.b64decode(c["content"]).decode("utf-8", "replace")[:16000])
            except Exception as e:  # noqa: BLE001
                gp.append(f"--- GITHUB {gf.get('path')} (unreadable: {e}) ---")
        ctx += "GitHub files attached:\n" + "\n\n".join(gp) + "\n\n---\n"
    locals_ = data.get("local_files") or []
    if locals_:
        lp = []
        for lf in locals_[:6]:
            lp.append(f"--- LOCAL {lf.get('name', 'file')} ---\n" +
                      str(lf.get("content", ""))[:16000])
        ctx += "Files from the user's computer:\n" + "\n\n".join(lp) + "\n\n---\n"
    gfiles = data.get("google_files") or []
    if gfiles and _g().get("refresh_token"):
        gp = []
        for gf in gfiles[:4]:
            try:
                gp.append(f"--- DRIVE {gf.get('name')} ---\n" +
                          drive_text(gf["id"], gf.get("mime"))[:16000])
            except Exception as e:  # noqa: BLE001
                gp.append(f"--- DRIVE {gf.get('name')} (unreadable: {e}) ---")
        ctx += "Google Drive files attached:\n" + "\n\n".join(gp) + "\n\n---\n"
    return ctx


# ---- لغو سمت سرور: بدون این، قطع کردن مرورگر فقط ظاهری است ----
CANCELLED: set = set()


@app.route("/api/cancel", methods=["POST"])
def api_cancel():
    data = request.get_json(force=True, silent=True) or {}
    rid = (data.get("run_id") or "").strip()
    if not rid:
        return jsonify({"ok": False, "error": "run_id required"}), 400
    CANCELLED.add(rid)
    if len(CANCELLED) > 200:
        CANCELLED.clear()
        CANCELLED.add(rid)
    return jsonify({"ok": True, "run_id": rid})


@app.route("/api/ask_stream", methods=["POST"])
def ask_stream():
    data = request.get_json(force=True, silent=True) or {}
    prompt = (data.get("prompt") or "").strip()
    ui_mode = data.get("mode", "auto")
    use_memory = bool(data.get("use_memory", True))
    agent_key = (data.get("agent") or "").strip()
    if agent_key and agent_key not in orch.team:
        agent_key = ""
    sid = data.get("session_id")
    pid = _default_pid(data)
    if not prompt:
        return jsonify({"ok": False, "error": "Empty message."})
    if _budget_exceeded():
        return jsonify({"ok": False, "error":
                        "Monthly budget reached. Raise or reset it in Settings → Budget."})

    _err, agent_key = _guard_request(pid, agent_key)
    if _err:
        return _err
    _rec, _uname = current_user()
    _member = bool(_rec and _rec.get("role") != "owner")
    orch.mem_shared = not _member    # عضو به حافظه‌ی بلندمدتِ مالک دست نزند
    if _member:
        use_memory = False

    proj = next((p for p in db["projects"] if p["id"] == pid), None)
    sess = next((s for s in db["sessions"]
                 if s["id"] == sid and
                 (not _member or s.get("user") == _uname)), None)
    if sess is None:
        sess = {"id": "s" + uuid.uuid4().hex[:10], "project_id": pid,
                "title": prompt[:48], "messages": [], "created": time.time(),
                "user": (_uname or "")}
        db["sessions"].append(sess)
        _save(db)

    ctx = _gather_context(data, pid, proj)
    orch.project = proj["name"] if proj else "default"
    try:
        orch.runtime_context = _capability_brief(proj, agent_key)
    except Exception as e:  # noqa: BLE001
        app.logger.warning("capability brief failed: %s", e)
        orch.runtime_context = ""
    orch.history = [{"role": m["role"], "content": m["content"]}
                    for m in sess["messages"]]

    # نوعِ کار برای استریمِ تک‌مدلی
    if ui_mode == "auto":
        orch._classify(prompt)
        task = orch._last_task
    else:
        task = {"fast": "fast", "balanced": "default", "coding": "coding",
                "research": "fast", "creative": "creative"}.get(ui_mode, "default")

    def sse(obj):
        return "data: " + json.dumps(obj, ensure_ascii=False) + "\n\n"

    _t0 = time.time()
    run_id = (data.get("run_id") or "").strip() or ("r" + uuid.uuid4().hex[:10])
    role = orch.team.get(agent_key) if agent_key else None
    folder = (proj or {}).get("folder") or ""
    use_loop = bool(role and role.tools)

    goal_text = ctx + prompt

    # ── تشخیص پاسخ به escalation ──
    # اگر کاربر "build an agent for this" یا "never mind" بنویسد،
    # آخرین پیام assistant را بررسی می‌کنیم که آیا escalation بوده.
    _prev_msgs = sess.get("messages", [])
    _last_ai = next((m for m in reversed(_prev_msgs)
                     if m["role"] == "assistant"), None)
    _is_esc_reply = (_last_ai and "couldn't complete this on its own" in
                     (_last_ai.get("content") or ""))
    _p_lower = prompt.strip().lower()

    # ── "route to <agent>" — هر جایی از مکالمه ───────────────────────────
    _route_match = re.match(r"route\s+to\s+(.+)", _p_lower.strip())
    if _route_match:
        _route_name = _route_match.group(1).strip().rstrip(".,!؟?")
        # fuzzy match روی name و key
        _rkey = next(
            (k for k, r in orch.team.items()
             if _route_name in r.name.lower() or _route_name in k.lower()
             or any(_route_name in part for part in r.name.lower().split())),
            None
        )
        if _rkey:
            agent_key = _rkey
            role = orch.team[_rkey]
            use_loop = bool(role and role.tools)
            # اگر escalation بود، context اصلی را از reason استخراج کن
            if _is_esc_reply:
                _ai_body = _last_ai.get("content") or ""
                _reason = ""
                if "Reason:" in _ai_body:
                    _reason = _ai_body.split("Reason:", 1)[1].split("\n")[0].strip()
                elif "reason:" in _ai_body.lower():
                    _reason = _ai_body.lower().split("reason:", 1)[1].split("\n")[0].strip()
                if _reason:
                    goal_text = _reason
            ui_mode = ""   # bypass smart-route، مستقیم به agent

    if _is_esc_reply and "build an agent for this" in _p_lower:
        # manager را مستقیم trigger کن تا agent جدید بسازد
        _esc_context = (_last_ai.get("content") or "")[:600]
        goal_text = (f"Based on this escalation, create the missing specialist agent "
                     f"with the required tools:\n{_esc_context}")
        ui_mode = "smart"   # manager flow
        agent_key = ""
    elif _is_esc_reply and "never mind" in _p_lower:
        def gen():
            yield sse({"run_id": run_id})
            answer = "باشه، بی‌خیال شدیم."
            sess["messages"].append({"role": "user", "content": prompt})
            sess["messages"].append({"role": "assistant", "content": answer, "meta": "System"})
            _save(db)
            yield sse({"done": True, "role": "System", "model": "",
                       "answer": answer, "trace": [], "session_id": sess["id"]})
        return Response(gen(), mimetype="text/event-stream",
                        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    def _cancelled():
        return run_id in CANCELLED

    def gen():
        final = None
        yield sse({"run_id": run_id})       # تا مرورگر بداند چه چیزی را لغو کند

        # ---- حالت Expert: کلِ تیم، با پیشرفتِ زنده ----
        if ui_mode in ("expert", "roles") and not agent_key:
            trace = []
            team_root = folder if (folder and os.path.isdir(folder)) else str(AGENT_WORKDIR)
            try:
                for ev in orch.stream_team(goal_text, use_memory=use_memory,
                                           should_cancel=_cancelled,
                                           root_dir=team_root):
                    t = ev["type"]
                    if t == "phase":
                        yield sse({"progress": "◆ " + ev["text"]})
                    elif t == "plan":
                        yield sse({"progress": "👥 " + (", ".join(ev["names"]) or "—") +
                                   "  (" + ev["decided_by"] + ")"})
                    elif t == "agent_start":
                        yield sse({"progress": f"▶ {ev['name']} "
                                               f"({ev['index']}/{ev['total']})…"})
                    elif t == "agent_step":
                        yield sse({"progress": "   " + ev["text"]})
                    elif t == "agent_done":
                        yield sse({"progress": "✓ " + ev["name"]})
                    elif t == "cancelled":
                        yield sse({"cancelled": True, "steps": ev.get("steps", 0)})
                        return
                    elif t == "final":
                        final = {"answer": ev["answer"], "role": "AI Team",
                                 "model": (ev["contributors"] or [""])[0],
                                 "trace": [], "contributors": ev["contributors"],
                                 "cost_usd": ev.get("cost_usd", 0.0),
                                 "tokens_in": ev.get("tokens_in", 0),
                                 "tokens_out": ev.get("tokens_out", 0)}
            except Exception as e:  # noqa: BLE001
                yield sse({"error": f"{type(e).__name__}: {e}"})
                return
            finally:
                CANCELLED.discard(run_id)
            if final:
                _pv = "openai"
                _record_spend(_pv, len(ctx) + len(prompt) + len(final["answer"]),
                              real_cost_usd=final.get("cost_usd", 0.0),
                              real_tokens_in=final.get("tokens_in", 0),
                              real_tokens_out=final.get("tokens_out", 0))
                sess["messages"].append({"role": "user", "content": prompt})
                sess["messages"].append(
                    {"role": "assistant", "content": final["answer"],
                     "meta": "AI Team · " + ", ".join(final["contributors"][:4])})
                db.setdefault("activity", []).append(
                    {"ts": time.time(), "role": "AI Team", "mode": "roles",
                     "project": proj["name"] if proj else "",
                     "prompt": prompt[:70], "models": final["contributors"]})
                db["activity"] = db["activity"][-80:]
                _save(db)
                traces.add(kind="team", agent="AI Team", mode="roles", ok=True,
                           latency_s=round(time.time() - _t0, 2),
                           models=final["contributors"],
                           steps=len(final["contributors"]),
                           chars=len(final["answer"]),
                           project=(proj or {}).get("name", ""), prompt=prompt[:120])
                yield sse({"done": True, "role": "AI Team",
                           "model": (final["contributors"] or [""])[0].split("/")[-1],
                           "answer": final["answer"], "trace": [],
                           "session_id": sess["id"]})
            return

        # ---- حالت Smart Route: مدیر یک ایجنت انتخاب می‌کند ----
        if ui_mode == "smart" and not agent_key:
            sroot = folder if (folder and os.path.isdir(folder)) else str(AGENT_WORKDIR)
            try:
                for ev in orch.stream_smart_route(
                        goal_text, root_dir=sroot, use_memory=use_memory,
                        should_cancel=_cancelled):
                    t = ev["type"]
                    if t == "phase":
                        yield sse({"progress": "◆ " + ev["text"]})
                    elif t == "routed":
                        yield sse({"progress": "➡ " + ev["name"] + " — " +
                                   (ev.get("reason") or "")})
                    elif t == "thought":
                        yield sse({"progress": "◆ " + ev["text"]})
                    elif t == "action":
                        yield sse({"progress": "🔧 " + ev["tool"]})
                    elif t == "proposed":
                        yield sse({"progress": "⏸ " + ev["tool"] +
                                   " — needs your approval, not run"})
                    elif t == "observation":
                        yield sse({"progress": ("✓ " if ev["ok"] else "✗ ") + ev["tool"]})
                    elif t == "cancelled":
                        yield sse({"cancelled": True, "steps": ev.get("steps", 0)})
                        return
                    elif t == "error":
                        yield sse({"error": ev["error"]})
                        return
                    elif t == "final":
                        final = {"answer": ev["answer"], "role": ev.get("role", "Agent"),
                                 "model": (ev.get("models") or [""])[0],
                                 "trace": ev.get("trace", [])}
            except Exception as e:  # noqa: BLE001
                yield sse({"error": f"{type(e).__name__}: {e}"})
                return
            finally:
                CANCELLED.discard(run_id)
            if final:
                _pv = (final["model"] or "openai/").split("/")[0]
                _real_cost = final.get("cost_usd", 0.0)
                _record_spend(_pv, len(ctx) + len(prompt) + len(final["answer"]),
                              real_cost_usd=_real_cost,
                              real_tokens_in=final.get("tokens_in", 0),
                              real_tokens_out=final.get("tokens_out", 0))
                # داخل استریم session در دسترس نیست — از rec که قبلاً گرفتیم استفاده کن
                if _rec and _rec.get("role") != "owner":
                    _member_cost = _real_cost or _est_cost(
                        _pv, len(ctx) + len(prompt) + len(final["answer"]))
                    _rec["spend"] = round(float(_rec.get("spend") or 0) + _member_cost, 6)
                sess["messages"].append({"role": "user", "content": prompt})
                sess["messages"].append(
                    {"role": "assistant", "content": final["answer"],
                     "meta": final["role"] + " · " + final["model"].split("/")[-1]})
                db.setdefault("activity", []).append(
                    {"ts": time.time(), "role": final["role"], "mode": "smart",
                     "project": proj["name"] if proj else "",
                     "prompt": prompt[:70], "models": [final["model"]]})
                db["activity"] = db["activity"][-80:]
                _save(db)
                traces.add(kind="smart", agent=final["role"], mode="smart", ok=True,
                           latency_s=round(time.time() - _t0, 2),
                           models=[final["model"]], steps=len(final["trace"]),
                           chars=len(final["answer"]),
                           project=(proj or {}).get("name", ""), prompt=prompt[:120])
                yield sse({"done": True, "role": final["role"],
                           "model": final["model"].split("/")[-1],
                           "answer": final["answer"], "trace": final["trace"],
                           "session_id": sess["id"]})
            return

        if use_loop:
            root = folder if (folder and os.path.isdir(folder)) else str(AGENT_WORKDIR)
            trace = []
            try:
                for ev in orch.stream_agent_loop(
                        agent_key, ctx + prompt, root_dir=root,
                        use_memory=use_memory, should_cancel=_cancelled):
                    t = ev["type"]
                    if t == "thought":
                        yield sse({"progress": "◆ " + ev["text"]})
                    elif t == "action":
                        yield sse({"progress": "🔧 " + ev["tool"] + " " +
                                   json.dumps(ev.get("args") or {}, ensure_ascii=False)[:90]})
                    elif t == "proposed":
                        yield sse({"progress": "⏸ " + ev["tool"] +
                                   " — needs your approval, not run"})
                    elif t == "observation":
                        trace.append(ev)
                        yield sse({"progress": ("✓ " if ev["ok"] else "✗ ") +
                                   ev["tool"] + " → " + (ev["text"] or "")[:70]})
                    elif t == "cancelled":
                        yield sse({"cancelled": True, "steps": ev.get("steps", 0)})
                        return
                    elif t == "error":
                        yield sse({"error": ev["error"]})
                        return
                    elif t == "final":
                        final = {"answer": ev["answer"], "role": ev["role"],
                                 "model": (ev.get("models") or [""])[0],
                                 "trace": ev.get("trace", []),
                                 "cost_usd": ev.get("cost_usd", 0.0),
                                 "tokens_in": ev.get("tokens_in", 0),
                                 "tokens_out": ev.get("tokens_out", 0)}
            except Exception as e:  # noqa: BLE001
                yield sse({"error": f"{type(e).__name__}: {e}"})
                return
            finally:
                CANCELLED.discard(run_id)
            if final:
                _pv = (final["model"] or "openai/").split("/")[0]
                _record_spend(_pv, len(ctx) + len(prompt) + len(final["answer"]),
                              real_cost_usd=final.get("cost_usd", 0.0),
                              real_tokens_in=final.get("tokens_in", 0),
                              real_tokens_out=final.get("tokens_out", 0))
                sess["messages"].append({"role": "user", "content": prompt})
                sess["messages"].append(
                    {"role": "assistant", "content": final["answer"],
                     "meta": final["role"] + " · " + final["model"].split("/")[-1]})
                db.setdefault("activity", []).append(
                    {"ts": time.time(), "role": final["role"], "mode": "agent-loop",
                     "project": proj["name"] if proj else "",
                     "prompt": prompt[:70], "models": [final["model"]]})
                db["activity"] = db["activity"][-80:]
                _save(db)
                traces.add(kind="loop", agent=agent_key, mode="agent-loop", ok=True,
                           latency_s=round(time.time() - _t0, 2),
                           models=[final["model"]], steps=len(final["trace"]),
                           chars=len(final["answer"]),
                           project=(proj or {}).get("name", ""), prompt=prompt[:120])
                yield sse({"done": True, "role": final["role"],
                           "model": final["model"].split("/")[-1],
                           "answer": final["answer"], "trace": final["trace"],
                           "session_id": sess["id"]})
            return

        src = (orch.stream_agent(agent_key, ctx + prompt, use_memory=use_memory)
               if agent_key else
               orch.stream(ctx + prompt, task=task, use_memory=use_memory))
        try:
            for ev in src:
                if _cancelled():
                    yield sse({"cancelled": True})
                    return
                if ev["type"] == "delta":
                    yield sse({"delta": ev["text"]})
                elif ev["type"] == "final":
                    final = ev
                elif ev["type"] == "error":
                    yield sse({"error": ev["error"]})
        except Exception as e:  # noqa: BLE001
            yield sse({"error": f"{type(e).__name__}: {e}"})
        if final:
            label = final["role"]
            primary = final["model"].split("/")[-1]
            _record_spend(final["model"].split("/")[0],
                          len(ctx) + len(prompt) + len(final["answer"]))
            sess["messages"].append({"role": "user", "content": prompt})
            sess["messages"].append({"role": "assistant", "content": final["answer"],
                                     "meta": label + " · " + primary})
            db.setdefault("activity", []).append(
                {"ts": time.time(), "role": label,
                 "mode": ("agent" if agent_key else "route"),
                 "project": proj["name"] if proj else "", "prompt": prompt[:70],
                 "models": [final["model"]]})
            db["activity"] = db["activity"][-80:]
            _save(db)
            yield sse({"done": True, "role": label, "model": primary,
                       "session_id": sess["id"]})

    return Response(gen(), mimetype="text/event-stream",
                    headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"})


# ---- Tasks ----
@app.route("/api/tasks")
def tasks_list():
    pid = request.args.get("project_id", "")
    ts = [t for t in db.get("tasks", []) if t.get("project_id") == pid]
    return jsonify(sorted(ts, key=lambda t: (t.get("done", False), -t.get("ts", 0))))


@app.route("/api/task", methods=["POST"])
def task_add():
    d = request.get_json(force=True, silent=True) or {}
    txt = (d.get("text") or "").strip()
    if not txt:
        return jsonify({"ok": False})
    t = {"id": "t" + uuid.uuid4().hex[:8], "project_id": d.get("project_id", ""),
         "text": txt, "done": False, "ts": time.time()}
    db.setdefault("tasks", []).append(t)
    _save(db)
    return jsonify({"ok": True, "id": t["id"]})


@app.route("/api/task/<tid>", methods=["POST"])
def task_edit(tid):
    d = request.get_json(force=True, silent=True) or {}
    for t in db.get("tasks", []):
        if t["id"] == tid:
            if "done" in d:
                t["done"] = bool(d["done"])
            if d.get("text"):
                t["text"] = d["text"].strip()
    _save(db)
    return jsonify({"ok": True})


@app.route("/api/task/<tid>", methods=["DELETE"])
def task_del(tid):
    db["tasks"] = [t for t in db.get("tasks", []) if t["id"] != tid]
    _save(db)
    return jsonify({"ok": True})


@app.route("/api/graph")
def graph():
    pid = request.args.get("project_id", "")
    proj = next((p for p in db["projects"] if p["id"] == pid), None)
    cats = []
    sess = [s for s in db.get("sessions", []) if s.get("project_id") == pid]
    cats.append({"name": "Chats", "items": [
        {"id": s["id"], "label": (s.get("title") or "chat")[:26], "type": "chat"}
        for s in sess[-8:]]})
    mems = [m for m in db.get("memories", [])
            if m["kind"] in ("personal", "knowledge")
            or (m["kind"] == "project" and m.get("project_id") == pid)]
    cats.append({"name": "Memories", "items": [
        {"id": m["id"], "label": m["text"][:26], "type": "memory"} for m in mems[:8]]})
    tasks = [t for t in db.get("tasks", []) if t.get("project_id") == pid]
    cats.append({"name": "Tasks", "items": [
        {"id": t["id"], "label": t["text"][:26], "type": "task", "done": t.get("done")}
        for t in tasks[:8]]})
    files = list_project_files(proj.get("folder", "")) if proj else []
    cats.append({"name": "Files", "items": [
        {"label": f["path"].split("/")[-1][:24], "path": f["path"], "type": "file"}
        for f in files[:8]]})
    gh = db.get("github") or {}
    cats.append({"name": "GitHub", "items": (
        [{"label": gh.get("user", "connected"), "type": "github"}] if gh.get("token") else [])})
    return jsonify({"project": proj["name"] if proj else "Project", "categories": cats})


# ---- GitHub ----
def gh_req(method, path, body=None):
    import urllib.request
    tok = (db.get("github") or {}).get("token") or os.getenv("GITHUB_TOKEN", "")
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        "https://api.github.com" + path, data=data, method=method,
        headers={"Authorization": f"Bearer {tok}",
                 "Accept": "application/vnd.github+json",
                 "Content-Type": "application/json",
                 "User-Agent": "AI-Orchestra/1.0"})
    with urllib.request.urlopen(req, timeout=25) as r:
        return json.load(r)


def gh_get(path):
    return gh_req("GET", path)


@app.route("/api/github/status")
def gh_status():
    g = db.get("github") or {}
    return jsonify({"connected": bool(g.get("token")), "user": g.get("user", "")})


@app.route("/api/github/connect", methods=["POST"])
def gh_connect():
    d = request.get_json(force=True, silent=True) or {}
    tok = (d.get("token") or "").strip()
    if not tok:
        return jsonify({"ok": False, "error": "empty token"})
    db["github"] = {"token": tok, "user": ""}
    try:
        u = gh_get("/user")
        db["github"]["user"] = u.get("login", "")
    except Exception as e:  # noqa: BLE001
        db["github"] = {}
        return jsonify({"ok": False, "error": f"invalid token: {e}"})
    _save(db)
    return jsonify({"ok": True, "user": db["github"]["user"]})


@app.route("/api/github/disconnect", methods=["POST"])
def gh_disconnect():
    db["github"] = {}
    _save(db)
    return jsonify({"ok": True})


@app.route("/api/github/repos")
def gh_repos():
    try:
        repos = gh_get("/user/repos?per_page=100&sort=updated")
        return jsonify([{"full_name": r["full_name"], "name": r["name"],
                         "private": r["private"]} for r in repos])
    except Exception as e:  # noqa: BLE001
        return jsonify({"error": str(e)}), 400


@app.route("/api/github/contents")
def gh_contents():
    repo = request.args.get("repo", "")
    path = request.args.get("path", "")
    try:
        data = gh_get(f"/repos/{repo}/contents/{path}")
    except Exception as e:  # noqa: BLE001
        return jsonify({"error": str(e)}), 400
    if isinstance(data, list):
        items = [{"name": x["name"], "path": x["path"], "type": x["type"],
                  "size": x.get("size", 0)} for x in data]
        items.sort(key=lambda x: (x["type"] != "dir", x["name"].lower()))
        return jsonify({"dir": True, "items": items})
    import base64 as _b64
    text = ""
    if data.get("encoding") == "base64" and data.get("size", 0) < 200000:
        try:
            text = _b64.b64decode(data["content"]).decode("utf-8", "replace")
        except Exception:  # noqa: BLE001
            text = "(binary file)"
    return jsonify({"dir": False, "path": data.get("path"),
                    "content": text[:20000]})


@app.route("/api/github/propose", methods=["POST"])
def gh_propose():
    d = request.get_json(force=True, silent=True) or {}
    repo, path, instr = d.get("repo", ""), d.get("path", ""), d.get("instruction", "")
    try:
        c = gh_get(f"/repos/{repo}/contents/{path}")
        import base64 as _b
        old = _b.b64decode(c["content"]).decode("utf-8", "replace")
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)})
    prompt = (f"You are editing the file `{path}`. Apply this change: {instr}\n"
              "Return ONLY the complete new file content — no explanation, no code "
              f"fences, no commentary.\n\nCurrent file:\n{old[:24000]}")
    try:
        r = orch.router.complete([{"role": "user", "content": prompt}], task="coding")
        new = r.text.strip()
        new = re.sub(r"^```[a-zA-Z0-9]*\n", "", new)
        new = re.sub(r"\n```$", "", new)
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)})
    return jsonify({"ok": True, "old": old[:24000], "new": new, "path": path})


@app.route("/api/github/commit", methods=["POST"])
def gh_commit():
    d = request.get_json(force=True, silent=True) or {}
    repo, path = d.get("repo", ""), d.get("path", "")
    content, msg = d.get("new_content", ""), d.get("message", "AI change")
    import base64 as _b
    try:
        base = gh_get(f"/repos/{repo}")["default_branch"]
        sha = gh_get(f"/repos/{repo}/git/ref/heads/{base}")["object"]["sha"]
        branch = "ai/" + time.strftime("%Y%m%d-%H%M%S")
        gh_req("POST", f"/repos/{repo}/git/refs",
               {"ref": "refs/heads/" + branch, "sha": sha})
        fsha = None
        try:
            fsha = gh_get(f"/repos/{repo}/contents/{path}?ref={base}").get("sha")
        except Exception:  # noqa: BLE001
            pass
        body = {"message": msg, "branch": branch,
                "content": _b.b64encode(content.encode()).decode()}
        if fsha:
            body["sha"] = fsha
        gh_req("PUT", f"/repos/{repo}/contents/{path}", body)
        pr = gh_req("POST", f"/repos/{repo}/pulls",
                    {"title": msg, "head": branch, "base": base,
                     "body": "Proposed by AI Orchestra 🎼 (review before merging)."})
        return jsonify({"ok": True, "url": pr.get("html_url"), "branch": branch})
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": f"{e} — token needs Contents:write + Pull requests:write"})


# ---- Google (Drive + Gmail) via OAuth ----
def _g():
    return db.get("google") or {}


def google_token():
    """
    توکنِ معتبر Google یا None. هرگز استثنا بالا نمی‌دهد — این تابع از مسیر
    چت و فهرست ابزارها هم صدا زده می‌شود و یک تمدیدِ ناموفق نباید کلِ
    درخواست را بشکند.
    """
    try:
        g = _g()
        if not g.get("access_token"):
            return None
        if g.get("expiry", 0) > time.time() + 30:
            return g["access_token"]
        if not g.get("refresh_token"):
            return None                  # اجازه‌ی تمدید نداریم → وصل نیست
        import urllib.request as u, urllib.parse as up
        data = up.urlencode({"client_id": g.get("client_id", ""),
                             "client_secret": g.get("client_secret", ""),
                             "refresh_token": g.get("refresh_token", ""),
                             "grant_type": "refresh_token"}).encode()
        with u.urlopen(u.Request("https://oauth2.googleapis.com/token", data=data),
                       timeout=20) as r:
            tk = json.load(r)
        g["access_token"] = tk.get("access_token")
        g["expiry"] = time.time() + tk.get("expires_in", 3600)
        db["google"] = g
        _save(db)
        return g["access_token"]
    except Exception as e:  # noqa: BLE001
        app.logger.warning("google_token failed: %s", e)
        return None


def google_get(url):
    import urllib.request as u
    req = u.Request(url, headers={"Authorization": "Bearer " + (google_token() or "")})
    with u.urlopen(req, timeout=25) as r:
        return json.load(r)


def drive_text(fid, mime=None):
    import urllib.request as u
    if mime and mime.startswith("application/vnd.google-apps"):
        url = f"https://www.googleapis.com/drive/v3/files/{fid}/export?mimeType=text/plain"
    else:
        url = f"https://www.googleapis.com/drive/v3/files/{fid}?alt=media"
    req = u.Request(url, headers={"Authorization": "Bearer " + (google_token() or "")})
    with u.urlopen(req, timeout=25) as r:
        return r.read().decode("utf-8", "replace")


def _google_redirect():
    return "https://" + request.host + "/api/google/callback"


@app.route("/api/google/config", methods=["POST"])
def google_config():
    d = request.get_json(force=True, silent=True) or {}
    g = _g()
    if d.get("client_id"):
        g["client_id"] = str(d["client_id"]).strip()
    # secret فقط وقتی مقدار داشت جایگزین شود — تا خالی‌فرستادن پاکش نکند
    if d.get("client_secret"):
        g["client_secret"] = str(d["client_secret"]).strip()
    db["google"] = g
    _save(db)
    ok = bool(g.get("client_id") and g.get("client_secret"))
    return jsonify({"ok": True, "has_secret": bool(g.get("client_secret")),
                    "redirect_uri": _google_redirect()})


@app.route("/api/google/status")
def google_status():
    g = _g()
    # «تنظیم‌شده» یعنی هم client_id هم secret — وگرنه توکن‌گیری شکست می‌خورد
    return jsonify({"configured": bool(g.get("client_id") and g.get("client_secret")),
                    "connected": bool(g.get("refresh_token")),
                    "email": g.get("email", ""),
                    "redirect_uri": _google_redirect()})


@app.route("/api/google/disconnect", methods=["POST"])
def google_disconnect():
    g = _g()
    db["google"] = {"client_id": g.get("client_id", ""),
                    "client_secret": g.get("client_secret", "")}
    _save(db)
    return jsonify({"ok": True})


@app.route("/api/google/auth")
def google_auth():
    g = _g()
    if not g.get("client_id"):
        return "Configure the Google client first.", 400
    import urllib.parse as up
    params = {"client_id": g["client_id"], "redirect_uri": _google_redirect(),
              "response_type": "code", "access_type": "offline", "prompt": "consent",
              "scope": ("https://www.googleapis.com/auth/drive.readonly "
                        "https://www.googleapis.com/auth/gmail.readonly openid email")}
    return redirect("https://accounts.google.com/o/oauth2/v2/auth?" + up.urlencode(params))


@app.route("/api/google/callback")
def google_callback():
    code = request.args.get("code", "")
    g = _g()
    import urllib.request as u, urllib.parse as up
    data = up.urlencode({"code": code, "client_id": g.get("client_id", ""),
                         "client_secret": g.get("client_secret", ""),
                         "redirect_uri": _google_redirect(),
                         "grant_type": "authorization_code"}).encode()
    try:
        with u.urlopen(u.Request("https://oauth2.googleapis.com/token", data=data),
                       timeout=20) as r:
            tk = json.load(r)
    except u.HTTPError as e:   # noqa: BLE001 — پیامِ واقعیِ گوگل را نشان بده
        try:
            body = e.read().decode("utf-8", "replace")
        except Exception:  # noqa: BLE001
            body = ""
        app.logger.warning("google token exchange failed: %s | %s", e, body)
        return Response(
            "<h3>Google auth failed</h3>"
            f"<p>Google says: <code>{body or e}</code></p>"
            f"<p>The redirect URI this app used: <code>{_google_redirect()}</code></p>"
            "<p>This exact URI must be listed under your OAuth client's "
            "<b>Authorized redirect URIs</b> in Google Cloud Console, and the "
            "client ID/secret must match. Fix it there, then try again.</p>"
            "<p><a href='/'>Back</a></p>",
            status=400, mimetype="text/html")
    except Exception as e:  # noqa: BLE001
        return "Google auth failed: " + str(e), 400
    g["access_token"] = tk.get("access_token")
    if tk.get("refresh_token"):
        g["refresh_token"] = tk["refresh_token"]
    g["expiry"] = time.time() + tk.get("expires_in", 3600)
    try:
        ui = google_get("https://www.googleapis.com/oauth2/v2/userinfo")
        g["email"] = ui.get("email", "")
    except Exception:  # noqa: BLE001
        pass
    db["google"] = g
    _save(db)
    return redirect("/")


@app.route("/api/drive/list")
def drive_list():
    try:
        d = google_get("https://www.googleapis.com/drive/v3/files?pageSize=25"
                       "&orderBy=modifiedTime desc&fields=files(id,name,mimeType)")
        return jsonify(d.get("files", []))
    except Exception as e:  # noqa: BLE001
        return jsonify({"error": str(e)}), 400


@app.route("/api/gmail/list")
def gmail_list():
    try:
        lst = google_get("https://gmail.googleapis.com/gmail/v1/users/me/messages?maxResults=8")
        out = []
        for mm in (lst.get("messages") or [])[:8]:
            m = google_get("https://gmail.googleapis.com/gmail/v1/users/me/messages/" +
                           mm["id"] + "?format=metadata&metadataHeaders=Subject&metadataHeaders=From")
            hd = {h["name"]: h["value"] for h in m.get("payload", {}).get("headers", [])}
            out.append({"id": mm["id"], "subject": hd.get("Subject", "(no subject)"),
                        "from": hd.get("From", ""), "snippet": m.get("snippet", "")})
        return jsonify(out)
    except Exception as e:  # noqa: BLE001
        return jsonify({"error": str(e)}), 400


# ===========================================================================
#  ابزارهای اتصال بیرونی — تا ایجنت خودش بگردد، نه اینکه منتظر پیوستِ دستی بماند
#  همه فقط‌خواندنی‌اند. هیچ‌کدام چیزی نمی‌نویسند، نمی‌فرستند و حذف نمی‌کنند.
# ===========================================================================
from ai_orchestra import Tool as _Tool, ToolResult as _TR, register_external_tool


class _GitHubTool(_Tool):
    def _need_token(self):
        return not (db.get("github") or {}).get("token")


class GithubSearchCodeTool(_GitHubTool):
    name = "SEARCH_GITHUB"
    description = ('SEARCH_GITHUB {"query": "def login", "repo": "owner/name"} — '
                   'جست‌وجوی کد در مخازن GitHub. repo اختیاری است؛ بدون آن در '
                   'همه‌ی مخازن کاربر می‌گردد.')

    def run(self, query: str = "", repo: str = "", k: int = 5, **_) -> _TR:
        if self._need_token():
            return _TR(False, "", "GitHub وصل نیست")
        q = str(query or "").strip()
        if not q:
            return _TR(False, "", "query خالی است")
        user = (db.get("github") or {}).get("user", "")
        scope = f"repo:{repo}" if repo else (f"user:{user}" if user else "")
        try:
            import urllib.parse as up
            path = "/search/code?q=" + up.quote(f"{q} {scope}".strip()) + \
                   f"&per_page={max(1, min(int(k or 5), 10))}"
            data = gh_get(path)
        except Exception as e:  # noqa: BLE001
            return _TR(False, "", f"{type(e).__name__}: {e}")
        items = (data or {}).get("items") or []
        if not items:
            return _TR(True, "نتیجه‌ای پیدا نشد.")
        return _TR(True, "\n".join(
            f"- {i.get('repository',{}).get('full_name','?')}/{i.get('path','?')}"
            for i in items))


class GithubReadFileTool(_GitHubTool):
    name = "READ_GITHUB"
    description = ('READ_GITHUB {"repo": "owner/name", "path": "src/main.py"} — '
                   'خواندن یک فایل از یک مخزن GitHub.')

    def run(self, repo: str = "", path: str = "", **_) -> _TR:
        if self._need_token():
            return _TR(False, "", "GitHub وصل نیست")
        if not repo or not path:
            return _TR(False, "", "repo و path لازم‌اند")
        try:
            c = gh_get(f"/repos/{repo}/contents/{path}")
            import base64 as _b
            txt = _b.b64decode(c.get("content", "")).decode("utf-8", "replace")
            return _TR(True, txt[:12000])
        except Exception as e:  # noqa: BLE001
            return _TR(False, "", f"{type(e).__name__}: {e}")


class GithubListReposTool(_GitHubTool):
    name = "LIST_REPOS"
    description = 'LIST_REPOS {} — فهرست مخازن GitHub کاربر.'

    def run(self, **_) -> _TR:
        if self._need_token():
            return _TR(False, "", "GitHub وصل نیست")
        try:
            rs = gh_get("/user/repos?per_page=60&sort=updated")
        except Exception as e:  # noqa: BLE001
            return _TR(False, "", f"{type(e).__name__}: {e}")
        return _TR(True, "\n".join(
            f"- {r.get('full_name')} ({r.get('language') or '?'}"
            f"{', private' if r.get('private') else ''})" for r in (rs or [])))


class _GoogleTool(_Tool):
    def _need_token(self):
        return not google_token()


class DriveSearchTool(_GoogleTool):
    name = "SEARCH_DRIVE"
    description = ('SEARCH_DRIVE {"query": "pitch deck"} — جست‌وجوی نام فایل‌ها '
                   'در Google Drive.')

    def run(self, query: str = "", k: int = 10, **_) -> _TR:
        if self._need_token():
            return _TR(False, "", "Google وصل نیست")
        try:
            import urllib.parse as up
            q = up.quote(f"name contains '{str(query)[:60]}' and trashed=false")
            d = google_get("https://www.googleapis.com/drive/v3/files?q=" + q +
                           f"&pageSize={max(1, min(int(k or 10), 20))}"
                           "&fields=files(id,name,mimeType,modifiedTime)")
        except Exception as e:  # noqa: BLE001
            return _TR(False, "", f"{type(e).__name__}: {e}")
        fs = (d or {}).get("files") or []
        if not fs:
            return _TR(True, "فایلی پیدا نشد.")
        return _TR(True, "\n".join(
            f"- {f['name']}  [id={f['id']}]  {f.get('mimeType','')}" for f in fs))


class DriveReadTool(_GoogleTool):
    name = "READ_DRIVE"
    description = ('READ_DRIVE {"file_id": "abc123"} — خواندن متنِ یک فایل Drive '
                   '(شناسه را از SEARCH_DRIVE بگیر).')

    def run(self, file_id: str = "", **_) -> _TR:
        if self._need_token():
            return _TR(False, "", "Google وصل نیست")
        if not file_id:
            return _TR(False, "", "file_id لازم است")
        try:
            meta = google_get("https://www.googleapis.com/drive/v3/files/"
                              + file_id + "?fields=name,mimeType")
            txt = drive_text(file_id, meta.get("mimeType"))
            return _TR(True, f"--- {meta.get('name','?')} ---\n{(txt or '')[:12000]}")
        except Exception as e:  # noqa: BLE001
            return _TR(False, "", f"{type(e).__name__}: {e}")


class GmailSearchTool(_GoogleTool):
    name = "SEARCH_GMAIL"
    description = ('SEARCH_GMAIL {"query": "from:investor subject:term sheet"} — '
                   'جست‌وجو در Gmail و گرفتن موضوع/فرستنده/خلاصه. فقط خواندن؛ '
                   'هرگز ایمیلی ارسال نمی‌شود.')

    def run(self, query: str = "", k: int = 8, **_) -> _TR:
        if self._need_token():
            return _TR(False, "", "Google وصل نیست")
        try:
            import urllib.parse as up
            lst = google_get(
                "https://gmail.googleapis.com/gmail/v1/users/me/messages?q="
                + up.quote(str(query or "")) +
                f"&maxResults={max(1, min(int(k or 8), 15))}")
            out = []
            for mm in (lst.get("messages") or []):
                m = google_get(
                    "https://gmail.googleapis.com/gmail/v1/users/me/messages/"
                    + mm["id"] + "?format=metadata&metadataHeaders=Subject"
                    "&metadataHeaders=From&metadataHeaders=Date")
                hd = {h["name"]: h["value"]
                      for h in m.get("payload", {}).get("headers", [])}
                out.append(f"- {hd.get('Date','')} | {hd.get('From','')} | "
                           f"{hd.get('Subject','(no subject)')}\n    "
                           f"{m.get('snippet','')[:160]}")
        except Exception as e:  # noqa: BLE001
            return _TR(False, "", f"{type(e).__name__}: {e}")
        return _TR(True, "\n".join(out) or "ایمیلی پیدا نشد.")


for _cls in (GithubSearchCodeTool, GithubReadFileTool, GithubListReposTool,
             DriveSearchTool, DriveReadTool, GmailSearchTool):
    register_external_tool(_cls.name,
                           (lambda c: (lambda a="", root=".": c()))(_cls),
                           safe=True)


# ===========================================================================
#  ابزارهای تولیدِ دارایی بازی — Scenario (تصویر) و Ludo (طراحی/دارایی)
#  این‌ها اعتبار (پول) مصرف می‌کنند، پس safe=False تا با ⚠ نشان داده شوند.
# ===========================================================================
def _connectors():
    return db.setdefault("connectors", {})


class ScenarioGenerateTool(_Tool):
    """
    تولید تصویرِ سبک‌ثابت با Scenario (text-to-image).
    جریان مستندِ رسمی: POST /generate/txt2img → poll /jobs/{id} → /assets/{id}.
    """
    name = "GENERATE_IMAGE"
    description = ('GENERATE_IMAGE {"prompt": "isometric medieval castle icon, '
                   'game UI", "model_id": "optional", "width": 1024, "height": 1024} '
                   '— ساخت تصویر با Scenario. خروجی لینکِ تصویر است. اعتبار مصرف می‌کند.')
    BASE = "https://api.cloud.scenario.com/v1"

    def _cfg(self):
        return _connectors().get("scenario") or {}

    def _auth(self, cfg):
        import base64 as _b
        raw = f"{cfg.get('key','')}:{cfg.get('secret','')}".encode()
        return "Basic " + _b.b64encode(raw).decode()

    def _req(self, method, path, cfg, body=None, timeout=30):
        import urllib.request as u
        data = json.dumps(body).encode() if body is not None else None
        req = u.Request(self.BASE + path, data=data, method=method,
                        headers={"Authorization": self._auth(cfg),
                                 "Content-Type": "application/json",
                                 "Accept": "application/json"})
        with u.urlopen(req, timeout=timeout) as r:
            return json.load(r)

    def run(self, prompt: str = "", model_id: str = "", width: int = 1024,
            height: int = 1024, num: int = 1, **_) -> _TR:
        cfg = self._cfg()
        if not (cfg.get("key") and cfg.get("secret")):
            return _TR(False, "", "Scenario وصل نیست (کلید/سکرت تنظیم نشده).")
        prompt = str(prompt).strip()
        if not prompt:
            return _TR(False, "", "prompt خالی است")
        mid = (model_id or cfg.get("model_id") or "").strip()
        if not mid:
            return _TR(False, "", "model_id لازم است (یک بار در تنظیمات Scenario "
                                  "پیش‌فرض بگذار یا اینجا بده).")
        body = {"modelId": mid, "prompt": prompt,
                "numSamples": max(1, min(int(num or 1), 4)),
                "width": int(width or 1024), "height": int(height or 1024)}
        import urllib.error as _ue
        try:
            job = self._req("POST", "/generate/txt2img", cfg, body)
        except _ue.HTTPError as e:  # noqa: BLE001
            try:
                emsg = e.read().decode()[:300]
            except Exception:  # noqa: BLE001
                emsg = str(e)
            # مدل‌های standalone/foundation (مثل Seedream/Flux-Pro) باید از
            # /generate/custom/{modelId} بروند، نه txt2img. خودکار سوییچ می‌کنیم.
            if e.code == 400 and "custom" in emsg.lower():
                cb = {k: v for k, v in body.items() if k != "modelId"}
                try:
                    job = self._req("POST", f"/generate/custom/{mid}", cfg, cb)
                except Exception as e2:  # noqa: BLE001
                    return _TR(False, "", f"Scenario (custom) خطا: {e2}")
            else:
                return _TR(False, "", f"Scenario خطا در ثبت کار: HTTP {e.code} — {emsg}")
        except Exception as e:  # noqa: BLE001
            return _TR(False, "", f"Scenario خطا در ثبت کار: {e}")
        jid = (job.get("job") or job).get("jobId") or job.get("jobId")
        if not jid:
            return _TR(False, "", f"پاسخ نامعتبر از Scenario: {str(job)[:160]}")
        # poll تا آماده شدن (سقف ~۹۰ ثانیه)
        import time as _t
        asset_ids = []
        for _ in range(60):   # تا ~۳ دقیقه — مدل‌های نسلِ جدید (Seedream/Flux-Pro) کندترند
            _t.sleep(3)
            try:
                j = self._req("GET", f"/jobs/{jid}", cfg)
            except Exception as e:  # noqa: BLE001
                return _TR(False, "", f"Scenario خطا در poll: {e}")
            st = (j.get("job") or j).get("status") or j.get("status")
            if st == "success":
                meta = (j.get("job") or j).get("metadata") or {}
                asset_ids = meta.get("assetIds") or j.get("assetIds") or []
                break
            if st in ("failure", "canceled", "error"):
                return _TR(False, "", f"کار Scenario ناموفق شد: {st}")
        if not asset_ids:
            return _TR(False, "", "زمانِ تولید تمام شد بدون خروجی.")
        urls = []
        for aid in asset_ids[:4]:
            try:
                a = self._req("GET", f"/assets/{aid}", cfg)
                url = (a.get("asset") or a).get("url") or a.get("url")
                if url:
                    urls.append(url)
            except Exception:  # noqa: BLE001
                pass
        if not urls:
            return _TR(False, "", "تصویر ساخته شد ولی لینکش گرفته نشد.")
        # به‌صورت markdownِ تصویر تا در چت نمایش داده شود
        out = "\n".join(f"![{prompt[:40]}]({u})" for u in urls)
        return _TR(True, f"{len(urls)} تصویر ساخته شد:\n{out}")


# ---------------------------------------------------------------------------
#  Asset history — حافظه‌ی پایدارِ همه‌ی تولیدها (برای Observability + یادگیری)
# ---------------------------------------------------------------------------
def _asset_history():
    return db.setdefault("asset_history", [])


def _record_asset(rec):
    h = _asset_history()
    h.append(rec)
    if len(h) > 500:              # سقف — تاریخچه بی‌نهایت رشد نکند
        del h[:len(h) - 500]
    _save(db)


def _asset_best_model(asset_type, candidates):
    """
    یادگیری (#13): از تاریخچه، بهترین مدلِ همین نوعِ دارایی که *جزو* لیستِ
    پیشنهادیِ Intelligence هم هست. تصمیم هاردکد نیست — داده‌محور است.
    امتیاز = موفقیت + امتیازِ کاربر − جریمه‌ی latency.
    """
    if not candidates:
        return ""
    scores = {}
    for r in _asset_history():
        if asset_type and r.get("asset_type") != asset_type:
            continue
        m = r.get("chosen_model")
        if not m or m not in candidates:
            continue
        s = (1.0 if r.get("ok") else -1.0)
        if r.get("rating"):
            s += float(r["rating"]) / 5.0
        s -= min(float(r.get("latency") or 0), 30) / 60.0
        d = scores.setdefault(m, [0.0, 0])
        d[0] += s
        d[1] += 1
    best, bestv = "", -1e9
    for m, (tot, n) in scores.items():
        avg = tot / max(1, n)
        if avg > bestv:
            bestv, best = avg, m
    return best


def _asset_stats():
    agg = {}
    for r in _asset_history():
        key = (r.get("asset_type") or "?", r.get("chosen_model") or "?")
        d = agg.setdefault(key, {"count": 0, "ok": 0, "lat": 0.0,
                                 "credits": 0.0, "rate": 0.0, "rated": 0})
        d["count"] += 1
        d["ok"] += 1 if r.get("ok") else 0
        d["lat"] += float(r.get("latency") or 0)
        d["credits"] += float(r.get("credits") or 0)
        if r.get("rating"):
            d["rate"] += float(r["rating"])
            d["rated"] += 1
    rows = []
    for (atype, model), d in agg.items():
        rows.append({
            "asset_type": atype, "model": model, "count": d["count"],
            "success": round(d["ok"] / max(1, d["count"]), 2),
            "avg_latency": round(d["lat"] / max(1, d["count"]), 1),
            "avg_credits": round(d["credits"] / max(1, d["count"]), 2),
            "avg_rating": round(d["rate"] / d["rated"], 1) if d["rated"] else None})
    rows.sort(key=lambda r: -r["count"])
    return rows


class ScenarioAssetTool(ScenarioGenerateTool):
    """
    GENERATE_ASSET — لایه‌ی هوشمندِ روی Scenario. برخلافِ GENERATE_IMAGE که
    مدل را دستی می‌گیرد، این ابزار همیشه اول Scenario Intelligence را صدا می‌زند
    تا بهترین مدل (عمومی + اختصاصی) را بر اساسِ کیفیت/سرعت/هزینه/دسترسی انتخاب کند.
    هیچ model idای هاردکد نمی‌شود؛ مدل‌های جدیدِ Scenario خودکار پشتیبانی می‌شوند.
    ورودیِ ساختاریافته می‌گیرد و ایجنت‌ها هیچ مدلی را نمی‌شناسند (#6،#7،#15،#16).
    """
    name = "GENERATE_ASSET"
    description = ('GENERATE_ASSET {"asset_type":"character","style":"stylized '
                   'fantasy","quality":"AAA","consistency":"high","allow_private_'
                   'models":true,"prompt":"optional extra detail","project_id":"'
                   'optional","dry_run":false} — ساختِ داراییِ بازی. خودِ ابزار '
                   'بهترین مدلِ Scenario را با Intelligence انتخاب می‌کند (تو مدل '
                   'نده). dry_run فقط هزینه را تخمین می‌زند. اعتبار مصرف می‌کند.')

    def __init__(self, root_dir: str = "."):
        self.root_dir = root_dir
        self._retries = 0

    # ---- HTTP با retryِ هوشمند: فقط 429 و 5xx دوباره، هرگز 4xxِ دیگر (#11) ----
    def _req_retry(self, method, path, cfg, body=None, timeout=30, tries=3):
        import urllib.error as ue
        import time as _t
        last = "unknown error"
        for attempt in range(tries + 1):
            try:
                return self._req(method, path, cfg, body, timeout), None
            except ue.HTTPError as e:
                code = getattr(e, "code", 0)
                last = f"HTTP {code}"
                if code == 429 or 500 <= code < 600:
                    self._retries += 1
                    _t.sleep(min(2 ** attempt, 8))
                    continue
                return None, f"HTTP {code}: {getattr(e,'reason','')}"  # 4xx → بی‌درنگ خطا
            except Exception as e:  # noqa: BLE001 — شبکه/timeout → retry
                last = str(e)
                self._retries += 1
                _t.sleep(min(2 ** attempt, 8))
        return None, last

    # ---- Scenario Intelligence: رتبه‌بندی و انتخابِ بهترین مدل (#2،#3،#4) ----
    def _recommend(self, cfg, criteria, include_private, project_id):
        path = (cfg.get("intelligence_path") or "/models/rank").strip()
        body = {"criteria": criteria, "includePrivate": bool(include_private)}
        if project_id:
            body["projectId"] = project_id
        res, err = self._req_retry("POST", path, cfg, body, timeout=20)
        if err or not res:
            return [], err
        raw = (res.get("models") or res.get("ranked") or
               res.get("recommendations") or res.get("data") or [])
        out = []
        for m in raw:
            if isinstance(m, str):
                out.append(m)
            elif isinstance(m, dict):
                mid = m.get("modelId") or m.get("id") or m.get("model")
                if mid:
                    out.append(mid)
        return out, None

    def run(self, asset_type: str = "", style: str = "", quality: str = "",
            consistency: str = "", prompt: str = "",
            allow_private_models: bool = False, project_id: str = "",
            dry_run: bool = False, num: int = 1, width: int = 1024,
            height: int = 1024, priority: str = "quality",
            model_id: str = "", **_) -> _TR:
        import time as _t
        self._retries = 0
        cfg = self._cfg()
        if not (cfg.get("key") and cfg.get("secret")):
            return _TR(False, "", "Scenario وصل نیست (کلید/سکرت تنظیم نشده).")
        # پرامپت را از فیلدهای ساختاریافته بساز — نه فقط prompt خام (#6)
        eff_prompt = str(prompt).strip()
        if not eff_prompt:
            eff_prompt = ", ".join(x for x in [
                asset_type, style,
                (f"{quality} quality" if quality else ""),
                (f"{consistency} consistency" if consistency else "")] if x)
        if not eff_prompt:
            return _TR(False, "", "حداقل prompt یا asset_type/style لازم است.")
        project_id = (project_id or cfg.get("default_project_id") or "").strip()

        # ۱) انتخابِ مدل با Intelligence — هرگز هاردکد نمی‌کنیم
        criteria = {"quality": quality or "high",
                    "consistency": consistency or "medium",
                    "assetType": asset_type or "", "style": style or "",
                    "priority": priority or "quality"}
        recommended, rec_err = self._recommend(
            cfg, criteria, bool(allow_private_models), project_id)
        recommended_top = recommended[0] if recommended else ""
        chosen = ""
        if recommended:
            chosen = _asset_best_model(asset_type, recommended) or recommended[0]
        if not chosen:                       # fallback امن: پیش‌فرضِ تنظیم‌شده
            chosen = (model_id or cfg.get("model_id") or "").strip()
            recommended_top = recommended_top or chosen
        if not chosen:
            return _TR(False, "", "Scenario Intelligence مدلی نداد و مدلِ پیش‌فرض "
                       "هم تنظیم نشده. در تنظیماتِ Scenario یک model_id پیش‌فرض بگذار."
                       + (f" (Intelligence: {rec_err})" if rec_err else ""))

        gen_body = {"modelId": chosen, "prompt": eff_prompt,
                    "numSamples": max(1, min(int(num or 1), 4)),
                    "width": int(width or 1024), "height": int(height or 1024)}
        if project_id:
            gen_body["projectId"] = project_id
        if cfg.get("webhook_url"):            # وبهوک اگر تنظیم شده (#10)
            gen_body["webhookUrl"] = cfg["webhook_url"]

        # ۲) dryRun — فقط تخمینِ اعتبار، بدون مصرف (#9)
        if dry_run:
            b = dict(gen_body, dryRun=True)
            res, err = self._req_retry("POST", "/generate/txt2img", cfg, b)
            if err:
                return _TR(False, "", f"تخمینِ هزینه ناموفق: {err}")
            credits = (res.get("creditsCost") or res.get("dryRunCost") or
                       (res.get("job") or {}).get("cost") or "?")
            return _TR(True, f"تخمینِ هزینه (بدون مصرف): ~{credits} credit\n"
                             f"مدلِ منتخب: {chosen}"
                             + (f"  ·  پیشنهادِ برتر: {recommended_top}"
                                if recommended_top else ""))

        # ۳) تولیدِ ناهمگام: create job → poll (همان الگوی موجود) (#8)
        t0 = _t.time()
        res, err = self._req_retry("POST", "/generate/txt2img", cfg, gen_body)
        if err and "400" in err:
            # مدل‌های standalone/foundation باید از /generate/custom/{id} بروند
            cb = {k: v for k, v in gen_body.items() if k != "modelId"}
            res, err = self._req_retry("POST", f"/generate/custom/{chosen}", cfg, cb)
        if err:
            _record_asset({"ts": time.time(), "asset_type": asset_type,
                           "recommended_model": recommended_top,
                           "chosen_model": chosen, "project_id": project_id,
                           "prompt": eff_prompt[:200], "latency": 0,
                           "credits": 0, "retries": self._retries, "ok": False,
                           "error": err, "result_url": "", "rating": None})
            return _TR(False, "", f"Scenario خطا در ثبت کار: {err}")
        jid = (res.get("job") or res).get("jobId") or res.get("jobId")
        if not jid:
            return _TR(False, "", f"پاسخ نامعتبر از Scenario: {str(res)[:160]}")
        asset_ids, credits = [], 0
        for _ in range(60):   # تا ~۳ دقیقه — مدل‌های نسلِ جدید (Seedream/Flux-Pro) کندترند
            _t.sleep(3)
            j, perr = self._req_retry("GET", f"/jobs/{jid}", cfg)
            if perr:
                return _TR(False, "", f"Scenario خطا در poll: {perr}")
            job = j.get("job") or j
            st = job.get("status") or j.get("status")
            credits = job.get("creditsCost") or credits
            if st == "success":
                meta = job.get("metadata") or {}
                asset_ids = meta.get("assetIds") or j.get("assetIds") or []
                break
            if st in ("failure", "canceled", "error"):
                _record_asset({"ts": time.time(), "asset_type": asset_type,
                               "recommended_model": recommended_top,
                               "chosen_model": chosen, "project_id": project_id,
                               "prompt": eff_prompt[:200],
                               "latency": round(_t.time() - t0, 1),
                               "credits": credits, "retries": self._retries,
                               "ok": False, "error": st, "result_url": "",
                               "rating": None})
                return _TR(False, "", f"کار Scenario ناموفق شد: {st}")
        latency = round(_t.time() - t0, 1)
        urls = []
        for aid in (asset_ids or [])[:4]:
            a, _ae = self._req_retry("GET", f"/assets/{aid}", cfg)
            if a:
                url = (a.get("asset") or a).get("url") or a.get("url")
                if url:
                    urls.append(url)
        # ذخیره‌ی محلی در پوشه‌ی assets پروژه (مثل Meshy)
        saved = ""
        if urls:
            try:
                import urllib.request as u2, re as _re
                slug = _re.sub(r"[^a-z0-9]+", "-",
                               (asset_type or "asset").lower())[:32].strip("-")
                assets = Path(self.root_dir) / "assets"
                assets.mkdir(parents=True, exist_ok=True)
                dest = assets / f"{slug or 'asset'}-{int(time.time())}.png"
                with u2.urlopen(urls[0], timeout=90) as r, open(dest, "wb") as f:
                    f.write(r.read())
                saved = str(dest)
            except Exception:  # noqa: BLE001
                saved = ""
        ok = bool(urls)
        _record_asset({"ts": time.time(), "asset_type": asset_type,
                       "recommended_model": recommended_top,
                       "chosen_model": chosen, "project_id": project_id,
                       "prompt": eff_prompt[:200], "latency": latency,
                       "credits": credits, "retries": self._retries, "ok": ok,
                       "error": "" if ok else "no-output",
                       "result_url": urls[0] if urls else "", "rating": None})
        if not urls:
            return _TR(False, "", "دارایی ساخته شد ولی لینکش گرفته نشد.")
        body = "\n".join(f"![{asset_type or 'asset'}]({u})" for u in urls)
        foot = (f"\n\n— مدلِ منتخب: `{chosen}`"
                + (f" (پیشنهادِ برتر: `{recommended_top}`)"
                   if recommended_top and recommended_top != chosen else "")
                + f" · {latency}s · ~{credits} credit"
                + (f" · retries: {self._retries}" if self._retries else "")
                + (f"\nذخیره شد: `{saved}`" if saved else ""))
        return _TR(True, f"{len(urls)} دارایی ساخته شد:\n{body}{foot}")


class MeshyGenerateTool(_Tool):
    """
    ساختِ مدلِ ۳بعدی با Meshy (Text→3D). دو مرحله‌ای طبق مستند رسمی:
      POST /openapi/v2/text-to-3d (mode=preview) → poll → refine → poll.
    فایلِ glb در پوشه‌ی پروژه ذخیره می‌شود تا بعد از کنسلِ اشتراک هم بماند.
    """
    name = "GENERATE_3D"
    description = ('GENERATE_3D {"prompt": "a sword-wielding fantasy knight, '
                   'game-ready", "texture": true} — ساخت مدل ۳بعدی با Meshy. '
                   'خروجی: تصویرِ پیش‌نمایش + مسیرِ فایلِ glb ذخیره‌شده. اعتبار مصرف می‌کند.')
    BASE = "https://api.meshy.ai/openapi/v2"

    def __init__(self, root_dir: str = "."):
        self.root_dir = root_dir

    def _key(self):
        return (_connectors().get("meshy") or {}).get("key")

    def _req(self, method, path, key, body=None, timeout=30):
        import urllib.request as u
        data = json.dumps(body).encode() if body is not None else None
        req = u.Request(self.BASE + path, data=data, method=method,
                        headers={"Authorization": "Bearer " + key,
                                 "Content-Type": "application/json",
                                 "Accept": "application/json"})
        with u.urlopen(req, timeout=timeout) as r:
            return json.load(r)

    def _wait(self, key, tid, tries=40, delay=6):
        import time as _t
        for _ in range(tries):
            _t.sleep(delay)
            try:
                t = self._req("GET", f"/text-to-3d/{tid}", key)
            except Exception as e:  # noqa: BLE001
                return None, f"poll error: {e}"
            st = t.get("status")
            if st == "SUCCEEDED":
                return t, ""
            if st in ("FAILED", "CANCELED"):
                return None, (t.get("task_error") or {}).get("message") or st
        return None, "timeout"

    def run(self, prompt: str = "", texture: bool = True,
            polycount: int = 30000, **_) -> _TR:
        key = self._key()
        if not key:
            return _TR(False, "", "Meshy وصل نیست (کلید تنظیم نشده).")
        prompt = str(prompt).strip()
        if not prompt:
            return _TR(False, "", "prompt خالی است")
        # ۱) preview (شکل بدون texture)
        try:
            j = self._req("POST", "/text-to-3d", key, {
                "mode": "preview", "prompt": prompt[:600],
                "target_polycount": int(polycount or 30000),
                "target_formats": ["glb"]})
        except Exception as e:  # noqa: BLE001
            return _TR(False, "", f"Meshy خطا در ثبت preview: {e}")
        pid = j.get("result")
        if not pid:
            return _TR(False, "", f"پاسخ نامعتبر از Meshy: {str(j)[:160]}")
        task, err = self._wait(key, pid)
        if not task:
            return _TR(False, "", f"preview ناموفق: {err}")
        final = task
        # ۲) refine (texture) — اختیاری
        if texture:
            try:
                jr = self._req("POST", "/text-to-3d", key, {
                    "mode": "refine", "preview_task_id": pid,
                    "enable_pbr": True, "target_formats": ["glb"]})
                rid = jr.get("result")
                if rid:
                    rtask, rerr = self._wait(key, rid)
                    if rtask:
                        final = rtask
            except Exception as e:  # noqa: BLE001
                pass  # اگر refine نشد، همان preview را می‌دهیم
        glb = (final.get("model_urls") or {}).get("glb")
        thumb = final.get("thumbnail_url")
        # ۳) دانلود و ذخیره‌ی glb در پوشه‌ی پروژه
        saved = ""
        if glb:
            try:
                import urllib.request as u
                import re as _re
                slug = _re.sub(r"[^a-z0-9]+", "-", prompt.lower())[:40].strip("-")
                assets = Path(self.root_dir) / "assets"
                assets.mkdir(parents=True, exist_ok=True)
                dest = assets / f"{slug or 'model'}-{final.get('id','')[:8]}.glb"
                with u.urlopen(glb, timeout=120) as r, open(dest, "wb") as f:
                    f.write(r.read())
                saved = str(dest)
            except Exception as e:  # noqa: BLE001
                saved = f"(دانلود ناموفق: {e})"
        parts = [f"مدل ۳بعدی ساخته شد ({final.get('consumed_credits','?')} credit)."]
        if thumb:
            parts.append(f"![{prompt[:40]}]({thumb})")
        if saved and not saved.startswith("("):
            parts.append(f"ذخیره شد: `{saved}`")
        elif saved:
            parts.append(saved + f"  لینک glb: {glb}")
        elif glb:
            parts.append(f"لینک glb (منقضی می‌شود، دانلود کن): {glb}")
        return _TR(True, "\n".join(parts))


class LudoIdeateTool(_Tool):
    """
    طراحی بازی با Ludo (ایده، quest، بالانس، sprite).
    توجه: API لودو در حالت بتاست و مسیرهای عمومی‌اش هنوز پایدار مستند نشده؛
    تا وقتی endpoint دقیق تأیید نشود، این ابزار پیام روشن می‌دهد نه حدس.
    """
    name = "LUDO_DESIGN"
    description = ('LUDO_DESIGN {"prompt": "quest ideas for a grand-strategy '
                   'history game"} — کمکِ طراحیِ بازی از Ludo (ایده/quest/بالانس).')

    def run(self, prompt: str = "", **_) -> _TR:
        cfg = _connectors().get("ludo") or {}
        if not cfg.get("key"):
            return _TR(False, "", "Ludo وصل نیست (کلید تنظیم نشده).")
        # endpointِ بتا هنوز پایدار نیست؛ به‌جای حدسِ مسیر و شکستِ خاموش، صریح می‌گوییم
        return _TR(False, "", "کلید Ludo ذخیره شده، ولی مسیرِ API بتای Ludo هنوز "
                              "وصل نشده. وقتی به مستند API لودو دسترسی داشتی بده تا "
                              "دقیق وصلش کنم (بدون حدسِ مسیر).")


class ElevenVoiceTool(_Tool):
    """متن → گفتار با ElevenLabs. mp3 در پوشه‌ی assets پروژه ذخیره می‌شود."""
    name = "GENERATE_VOICE"
    description = ('GENERATE_VOICE {"text": "Welcome, traveler.", "voice_id": '
                   '"optional"} — تبدیلِ متن به گفتارِ واقعی با ElevenLabs. فایلِ mp3 '
                   'در assets پروژه ذخیره می‌شود. اعتبار مصرف می‌کند.')

    def __init__(self, root_dir: str = "."):
        self.root_dir = root_dir

    def run(self, text: str = "", voice_id: str = "", **_) -> _TR:
        cfg = _connectors().get("elevenlabs") or {}
        key = cfg.get("key")
        if not key:
            return _TR(False, "", "ElevenLabs وصل نیست (کلید تنظیم نشده).")
        text = str(text).strip()
        if not text:
            return _TR(False, "", "text خالی است")
        voice = (voice_id or cfg.get("voice_id") or "21m00Tcm4TlvDq8ikWAM").strip()
        model = (cfg.get("model_id") or "eleven_multilingual_v2").strip()
        import urllib.request as u, re as _re
        body = json.dumps({"text": text[:2500], "model_id": model}).encode()
        req = u.Request("https://api.elevenlabs.io/v1/text-to-speech/" + voice,
                        data=body, method="POST",
                        headers={"xi-api-key": key,
                                 "Content-Type": "application/json",
                                 "Accept": "audio/mpeg"})
        try:
            with u.urlopen(req, timeout=60) as r:
                audio = r.read()
        except Exception as e:  # noqa: BLE001
            return _TR(False, "", f"ElevenLabs خطا: {e}")
        try:
            slug = _re.sub(r"[^a-z0-9]+", "-", text.lower())[:32].strip("-")
            assets = Path(self.root_dir) / "assets"
            assets.mkdir(parents=True, exist_ok=True)
            dest = assets / f"voice-{slug or 'clip'}-{int(time.time())}.mp3"
            with open(dest, "wb") as f:
                f.write(audio)
        except Exception as e:  # noqa: BLE001
            return _TR(False, "", f"ذخیره ناموفق: {e}")
        return _TR(True, f"صدا ساخته شد ({len(audio)//1024} KB). ذخیره شد: `{dest}`")


class ElevenSoundTool(_Tool):
    """متن → افکتِ صوتی/موسیقیِ کوتاه با ElevenLabs (sound-generation)."""
    name = "GENERATE_SOUND"
    description = ('GENERATE_SOUND {"prompt": "epic orchestral battle loop", '
                   '"duration": 10} — ساختِ افکتِ صوتی یا موسیقیِ کوتاه با ElevenLabs. '
                   'mp3 در assets ذخیره می‌شود. اعتبار مصرف می‌کند.')

    def __init__(self, root_dir: str = "."):
        self.root_dir = root_dir

    def run(self, prompt: str = "", duration: float = 0, **_) -> _TR:
        cfg = _connectors().get("elevenlabs") or {}
        key = cfg.get("key")
        if not key:
            return _TR(False, "", "ElevenLabs وصل نیست (کلید تنظیم نشده).")
        prompt = str(prompt).strip()
        if not prompt:
            return _TR(False, "", "prompt خالی است")
        import urllib.request as u, re as _re
        payload = {"text": prompt[:450]}
        try:
            if duration and float(duration) > 0:
                payload["duration_seconds"] = max(0.5, min(float(duration), 22))
        except Exception:  # noqa: BLE001
            pass
        req = u.Request("https://api.elevenlabs.io/v1/sound-generation",
                        data=json.dumps(payload).encode(), method="POST",
                        headers={"xi-api-key": key,
                                 "Content-Type": "application/json",
                                 "Accept": "audio/mpeg"})
        try:
            with u.urlopen(req, timeout=120) as r:
                audio = r.read()
        except Exception as e:  # noqa: BLE001
            return _TR(False, "", f"ElevenLabs خطا: {e}")
        try:
            slug = _re.sub(r"[^a-z0-9]+", "-", prompt.lower())[:32].strip("-")
            assets = Path(self.root_dir) / "assets"
            assets.mkdir(parents=True, exist_ok=True)
            dest = assets / f"sound-{slug or 'sfx'}-{int(time.time())}.mp3"
            with open(dest, "wb") as f:
                f.write(audio)
        except Exception as e:  # noqa: BLE001
            return _TR(False, "", f"ذخیره ناموفق: {e}")
        return _TR(True, f"صدا/موسیقی ساخته شد ({len(audio)//1024} KB). "
                         f"ذخیره شد: `{dest}`")


class GodotRunTool(_Tool):
    """
    اجرا/تست/اعتبارسنجیِ پروژه‌ی Godot به‌صورت headless. ایجنت‌ها فایل‌های
    .gd (GDScript) و .tscn (صحنه) را با WRITE_FILE می‌سازند، بعد با این ابزار
    خطاها را می‌گیرند و بازی را واقعاً اجرا/تست می‌کنند — بدونِ دخالتِ دستی.
    """
    name = "GODOT"
    description = ('GODOT {"action":"check|run|script|export|version","project":'
                   '".","script":"res://test.gd","seconds":5,"preset":"Web",'
                   '"output":"build/web/index.html"} — Godot headless. '
                   'check = importِ پروژه و گرفتنِ خطاهای اسکریپت؛ run = اجرای '
                   'صحنه‌ی اصلی برای چند ثانیه (کشفِ خطای زمانِ‌اجرا)؛ script = '
                   'اجرای یک GDScript؛ export = ساختِ بیلدِ قابل‌اجرا (نیازمندِ '
                   'export_presets.cfg در پروژه؛ preset مثل "Web"/"Windows Desktop"/'
                   '"Android")؛ version = نسخه. اول با WRITE_FILE فایل‌ها را بساز.')

    def __init__(self, root_dir: str = "."):
        self.root_dir = Path(root_dir).resolve()

    def _safe(self, rel):
        p = (self.root_dir / (rel or ".")).resolve()
        if self.root_dir != p and self.root_dir not in p.parents:
            raise PermissionError("خارج از ریشه‌ی پروژه")
        return p

    def run(self, action: str = "check", project: str = ".", script: str = "",
            seconds: int = 5, preset: str = "", output: str = "", **_) -> _TR:
        import shutil as _sh
        import subprocess as _sp
        godot = _sh.which("godot")
        if not godot:
            return _TR(False, "", "Godot روی سرور نصب نیست — Dockerfile را "
                                  "دوباره build کن (Godot را نصب می‌کند).")
        try:
            proj = self._safe(project)
        except Exception as e:  # noqa: BLE001
            return _TR(False, "", str(e))
        act = (action or "check").lower()
        try:
            if act == "version":
                cmd, cwd, to = [godot, "--headless", "--version"], None, 20
            elif act == "script":
                if not str(script).strip():
                    return _TR(False, "", "برای action=script باید script بدهی.")
                to = max(5, min(int(seconds or 20), 60))
                cmd = [godot, "--headless", "--path", str(proj), "-s", script]
                cwd = str(proj)
            elif act == "run":
                secs = max(1, min(int(seconds or 5), 20))
                to = secs + 25
                cmd = [godot, "--headless", "--path", str(proj),
                       "--quit-after", str(secs * 60)]
                cwd = str(proj)
            elif act == "export":
                pr = str(preset).strip() or "Web"
                out = str(output).strip() or (
                    "build/web/index.html" if pr.lower() == "web"
                    else "build/" + pr.lower().replace(" ", "_") + "/game")
                try:
                    outp = self._safe(out)
                except Exception as e:  # noqa: BLE001
                    return _TR(False, "", str(e))
                outp.parent.mkdir(parents=True, exist_ok=True)
                # نیازمندِ export_presets.cfg در پروژه + export templates در image.
                cmd = [godot, "--headless", "--path", str(proj),
                       "--export-release", pr, str(outp)]
                cwd, to = str(proj), 300
            else:  # check → import پروژه و گزارشِ خطاها
                cmd = [godot, "--headless", "--path", str(proj), "--import"]
                cwd, to = str(proj), 120
            r = _sp.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=to)
            out = ((r.stdout or "") +
                   (("\n[stderr]\n" + r.stderr) if r.stderr else "")).strip()
            out = out[:4000] or "(بدون خروجی)"
            ok = r.returncode == 0 and "SCRIPT ERROR" not in out and \
                "ERROR:" not in out.split("\n")[0]
            return _TR(True, out) if ok else _TR(False, "", out)
        except _sp.TimeoutExpired:
            return _TR(False, "", "Godot در زمانِ مجاز تمام نشد (شاید صحنه‌ی "
                                  "اصلی تنظیم نشده یا حلقه‌ی بی‌پایان دارد).")
        except Exception as e:  # noqa: BLE001
            return _TR(False, "", f"{type(e).__name__}: {e}")


register_external_tool(ScenarioGenerateTool.name,
                       lambda a="", root=".": ScenarioGenerateTool(), safe=False)
register_external_tool(ScenarioAssetTool.name,
                       lambda a="", root=".": ScenarioAssetTool(root), safe=False)
register_external_tool(GodotRunTool.name,
                       lambda a="", root=".": GodotRunTool(root), safe=False)
register_external_tool(LudoIdeateTool.name,
                       lambda a="", root=".": LudoIdeateTool(), safe=False)
register_external_tool(MeshyGenerateTool.name,
                       lambda a="", root=".": MeshyGenerateTool(root), safe=False)
register_external_tool(ElevenVoiceTool.name,
                       lambda a="", root=".": ElevenVoiceTool(root), safe=False)
register_external_tool(ElevenSoundTool.name,
                       lambda a="", root=".": ElevenSoundTool(root), safe=False)


class ElevenMusicTool(_Tool):
    """ترکِ موزیک با ElevenLabs Music. mp3 در assets ذخیره می‌شود."""
    name = "GENERATE_MUSIC"
    description = ('GENERATE_MUSIC {"prompt":"tense sci-fi ambient loop","seconds":30}'
                   ' — ساختِ ترکِ موزیک با ElevenLabs Music. mp3 در assets ذخیره '
                   'می‌شود. اعتبار مصرف می‌کند (Starter مجوزِ تجاری دارد).')

    def __init__(self, root_dir: str = "."):
        self.root_dir = root_dir

    def run(self, prompt: str = "", seconds: float = 30, **_) -> _TR:
        cfg = _connectors().get("elevenlabs") or {}
        key = cfg.get("key")
        if not key:
            return _TR(False, "", "ElevenLabs وصل نیست (کلید تنظیم نشده).")
        prompt = str(prompt).strip()
        if not prompt:
            return _TR(False, "", "prompt خالی است")
        path = (cfg.get("music_path") or "/v1/music").strip()
        ms = max(3000, min(int(float(seconds or 30) * 1000), 300000))
        import urllib.request as u, re as _re
        body = json.dumps({"prompt": prompt[:800], "music_length_ms": ms}).encode()
        req = u.Request("https://api.elevenlabs.io" + path, data=body, method="POST",
                        headers={"xi-api-key": key,
                                 "Content-Type": "application/json",
                                 "Accept": "audio/mpeg"})
        try:
            with u.urlopen(req, timeout=180) as r:
                audio = r.read()
        except Exception as e:  # noqa: BLE001
            return _TR(False, "", f"ElevenLabs Music خطا: {e}")
        try:
            slug = _re.sub(r"[^a-z0-9]+", "-", prompt.lower())[:32].strip("-")
            assets = Path(self.root_dir) / "assets"
            assets.mkdir(parents=True, exist_ok=True)
            dest = assets / f"music-{slug or 'track'}-{int(time.time())}.mp3"
            with open(dest, "wb") as f:
                f.write(audio)
        except Exception as e:  # noqa: BLE001
            return _TR(False, "", f"ذخیره ناموفق: {e}")
        return _TR(True, f"موزیک ساخته شد ({len(audio)//1024} KB). ذخیره شد: `{dest}`")


class WebFetchTool(_Tool):
    """گرفتنِ متنِ یک صفحه‌ی وب (تگ‌های HTML حذف می‌شوند)."""
    name = "WEB_FETCH"
    description = ('WEB_FETCH {"url":"https://..."} — متنِ یک صفحه‌ی وب را می‌گیرد '
                   '(بدونِ HTML). برای خواندنِ منبع بعد از WEB_SEARCH.')

    def run(self, url: str = "", **_) -> _TR:
        url = str(url).strip()
        if not url.startswith(("http://", "https://")):
            return _TR(False, "", "url معتبر بده (با http یا https).")
        import urllib.request as u, re as _re, html as _h
        try:
            req = u.Request(url, headers={"User-Agent": "Mozilla/5.0 (AI-Orchestra)"})
            with u.urlopen(req, timeout=25) as r:
                raw = r.read(2_000_000).decode("utf-8", "ignore")
        except Exception as e:  # noqa: BLE001
            return _TR(False, "", f"fetch خطا: {e}")
        raw = _re.sub(r"(?is)<(script|style|noscript).*?</\1>", " ", raw)
        txt = _h.unescape(_re.sub(r"(?s)<[^>]+>", " ", raw))
        txt = _re.sub(r"\s+", " ", txt).strip()
        return _TR(True, txt[:8000] or "(متنی استخراج نشد)")


class WebSearchTool(_Tool):
    """جست‌وجوی وب — با کلیدِ Tavily بهتر، بدونِ کلید از DuckDuckGo."""
    name = "WEB_SEARCH"
    description = ('WEB_SEARCH {"query":"phagocytosis mechanism","k":5} — جست‌وجوی '
                   'وب و گرفتنِ عنوان/لینک/خلاصه. با WEB_FETCH منبع را کامل بخوان.')

    def run(self, query: str = "", k: int = 5, **_) -> _TR:
        query = str(query).strip()
        if not query:
            return _TR(False, "", "query خالی است")
        k = max(1, min(int(k or 5), 8))
        import urllib.request as u, urllib.parse as up, re as _re, html as _h
        key = (_connectors().get("tavily") or {}).get("key")
        if key:
            try:
                body = json.dumps({"api_key": key, "query": query,
                                   "max_results": k}).encode()
                req = u.Request("https://api.tavily.com/search", data=body,
                                method="POST",
                                headers={"Content-Type": "application/json"})
                with u.urlopen(req, timeout=25) as r:
                    d = json.load(r)
                out = []
                if d.get("answer"):
                    out.append(f"خلاصه: {str(d['answer'])[:300]}\n")
                for x in (d.get("results") or [])[:k]:
                    out.append(f"- {x.get('title','')}\n  {x.get('url','')}\n  "
                               f"{(x.get('content','') or '')[:200]}")
                return _TR(True, "\n".join(out) or "نتیجه‌ای نبود.")
            except Exception as e:  # noqa: BLE001
                return _TR(False, "", f"Tavily خطا: {e}")
        # fallback رایگان: DuckDuckGo
        try:
            req = u.Request("https://html.duckduckgo.com/html/?q=" + up.quote(query),
                            headers={"User-Agent": "Mozilla/5.0 (AI-Orchestra)"})
            with u.urlopen(req, timeout=25) as r:
                page = r.read().decode("utf-8", "ignore")
        except Exception as e:  # noqa: BLE001
            return _TR(False, "", f"جست‌وجو خطا: {e}")
        items = _re.findall(r'result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', page, _re.S)
        out = []
        for href, title in items[:k]:
            m = _re.search(r"uddg=([^&]+)", href)
            link = up.unquote(m.group(1)) if m else href
            t = _h.unescape(_re.sub(r"<[^>]+>", "", title)).strip()
            out.append(f"- {t}\n  {link}")
        return _TR(True, "\n".join(out) or
                   "نتیجه‌ای نبود (شاید DuckDuckGo محدود کرد؛ یک کلیدِ Tavily بگذار).")


class BrowserTestTool(_Tool):
    """صفحه/بیلدِ web را در مرورگرِ واقعی (headless Chromium) باز می‌کند،
    اسکرین‌شات می‌گیرد و خطاهای کنسول را برمی‌گرداند — تا ایجنت‌ها بازی/سایت را
    واقعاً «ببینند» و تست کنند."""
    name = "BROWSER_TEST"
    description = ('BROWSER_TEST {"url":"https://...","seconds":3} — باز کردنِ صفحه '
                   'در مرورگرِ واقعی، گرفتنِ اسکرین‌شات (در assets) و خطاهای کنسول/'
                   'صفحه. برای تستِ بیلدِ webِ بازی یا سایت.')

    def __init__(self, root_dir: str = "."):
        self.root_dir = root_dir

    def run(self, url: str = "", seconds: int = 3, **_) -> _TR:
        url = str(url).strip()
        if not url.startswith(("http://", "https://")):
            return _TR(False, "", "url معتبر بده (با http یا https).")
        try:
            from playwright.sync_api import sync_playwright
        except Exception:  # noqa: BLE001
            return _TR(False, "", "Playwright نصب نیست — Dockerfile را دوباره "
                                  "build کن (Chromium را نصب می‌کند).")
        errs = []
        shot = ""
        try:
            with sync_playwright() as pw:
                br = pw.chromium.launch(args=["--no-sandbox",
                                              "--disable-dev-shm-usage"])
                pg = br.new_page()
                pg.on("console", lambda m: errs.append(f"console.{m.type}: {m.text}")
                      if m.type in ("error", "warning") else None)
                pg.on("pageerror", lambda e: errs.append(f"pageerror: {e}"))
                pg.goto(url, timeout=30000, wait_until="load")
                pg.wait_for_timeout(max(500, min(int(seconds or 3), 15) * 1000))
                title = pg.title()
                assets = Path(self.root_dir) / "assets"
                assets.mkdir(parents=True, exist_ok=True)
                shot = str(assets / f"screenshot-{int(time.time())}.png")
                pg.screenshot(path=shot, full_page=False)
                br.close()
        except Exception as e:  # noqa: BLE001
            return _TR(False, "", f"BROWSER_TEST خطا: {e}")
        out = f"باز شد: {title or url}\nاسکرین‌شات: `{shot}`\n"
        out += ("بدونِ خطای کنسول." if not errs
                else "خطاها/هشدارها:\n" + "\n".join(errs[:20]))
        return _TR(True, out)


class HiggsfieldVideoTool(_Tool):
    """ساختِ ویدیوی کوتاه با Higgsfield (text/image → video). endpointها
    از طریقِ کانکتور قابل‌تنظیم‌اند تا با APIِ واقعیِ حسابت مطابق شوند."""
    name = "GENERATE_VIDEO"
    description = ('GENERATE_VIDEO {"prompt":"cinematic cell dividing","image_url":'
                   '"optional","seconds":5} — ساختِ ویدیوی کوتاه با Higgsfield. '
                   'mp4 در assets ذخیره می‌شود. اعتبار مصرف می‌کند.')

    def __init__(self, root_dir: str = "."):
        self.root_dir = root_dir

    def run(self, prompt: str = "", image_url: str = "", seconds: int = 5,
            **_) -> _TR:
        cfg = _connectors().get("higgsfield") or {}
        key = cfg.get("key")
        if not key:
            return _TR(False, "", "Higgsfield وصل نیست (کلید تنظیم نشده).")
        prompt = str(prompt).strip()
        if not prompt and not image_url:
            return _TR(False, "", "prompt یا image_url لازم است")
        base = (cfg.get("base_url") or "https://platform.higgsfield.ai").rstrip("/")
        create_path = cfg.get("create_path") or "/v1/generate/video"
        import urllib.request as u, re as _re, time as _t
        body = {"prompt": prompt[:1000],
                "duration": max(1, min(int(seconds or 5), 15))}
        if image_url:
            body["image_url"] = image_url
        req = u.Request(base + create_path, data=json.dumps(body).encode(),
                        method="POST",
                        headers={"Authorization": "Bearer " + key,
                                 "Content-Type": "application/json",
                                 "Accept": "application/json"})
        try:
            with u.urlopen(req, timeout=60) as r:
                j = json.load(r)
        except Exception as e:  # noqa: BLE001
            return _TR(False, "", f"Higgsfield خطا (شاید مسیرِ API فرق دارد — در "
                                  f"کانکتور create_path را تنظیم کن): {e}")
        # لینکِ مستقیم یا poll — به شکلِ پاسخ بستگی دارد
        vid = (j.get("video_url") or j.get("url") or
               (j.get("result") or {}).get("url") or "")
        job = j.get("id") or j.get("job_id")
        poll_path = cfg.get("poll_path") or "/v1/generate/video/"
        if not vid and job:
            for _ in range(40):
                _t.sleep(5)
                try:
                    pr = u.Request(base + poll_path + str(job),
                                   headers={"Authorization": "Bearer " + key})
                    with u.urlopen(pr, timeout=30) as r2:
                        pj = json.load(r2)
                    vid = (pj.get("video_url") or pj.get("url") or
                           (pj.get("result") or {}).get("url") or "")
                    if vid:
                        break
                    if (pj.get("status") or "").lower() in ("failed", "error"):
                        return _TR(False, "", f"Higgsfield ناموفق: {pj.get('status')}")
                except Exception:  # noqa: BLE001
                    pass
        if not vid:
            return _TR(False, "", f"ویدیو آماده نشد یا شکلِ پاسخ متفاوت است: "
                                  f"{str(j)[:200]}")
        try:
            slug = _re.sub(r"[^a-z0-9]+", "-", prompt.lower())[:32].strip("-")
            assets = Path(self.root_dir) / "assets"
            assets.mkdir(parents=True, exist_ok=True)
            dest = assets / f"video-{slug or 'clip'}-{int(time.time())}.mp4"
            with u.urlopen(vid, timeout=180) as r, open(dest, "wb") as f:
                f.write(r.read())
        except Exception as e:  # noqa: BLE001
            return _TR(True, f"ویدیو ساخته شد ولی دانلود نشد: {vid} ({e})")
        return _TR(True, f"ویدیو ساخته شد. ذخیره شد: `{dest}`")


register_external_tool(ElevenMusicTool.name,
                       lambda a="", root=".": ElevenMusicTool(root), safe=False)
register_external_tool(WebSearchTool.name,
                       lambda a="", root=".": WebSearchTool(), safe=True)
register_external_tool(WebFetchTool.name,
                       lambda a="", root=".": WebFetchTool(), safe=True)
register_external_tool(BrowserTestTool.name,
                       lambda a="", root=".": BrowserTestTool(root), safe=True)
register_external_tool(HiggsfieldVideoTool.name,
                       lambda a="", root=".": HiggsfieldVideoTool(root), safe=False)


# ===========================================================================
#  اجرای مدار کوانتومی — شبیه‌سازِ محلی (رایگان) یا سخت‌افزار واقعی IBM
#  نیاز به qiskit + qiskit-aer در image؛ سخت‌افزار واقعی به qiskit-ibm-runtime.
# ===========================================================================
class QuantumRunTool(_Tool):
    name = "QUANTUM_RUN"
    description = (
        'QUANTUM_RUN {"code": "<qiskit code building a QuantumCircuit named `qc` '
        'WITH measurements>", "shots": 1024, "backend": "simulator"} — run a '
        'quantum circuit and get the measurement counts. backend "simulator" '
        '(local, free, instant) or "ibm" (real IBM hardware, needs a key, may '
        'queue). Your code must import from qiskit and define `qc`.')

    def run(self, code: str = "", shots: int = 1024,
            backend: str = "simulator", **_) -> _TR:
        code = str(code or "").strip()
        if not code:
            return _TR(False, "", "code خالی است — کد Qiskit که یک `qc` بسازد لازم است.")
        try:
            shots = max(1, min(int(shots or 1024), 8192))
        except Exception:  # noqa: BLE001
            shots = 1024
        if backend == "ibm":
            return self._run_ibm(code, shots)
        return self._run_sim(code, shots)

    def _run_sim(self, code: str, shots: int) -> _TR:
        import subprocess
        import tempfile
        wrapper = (
            "import json, sys\n"
            + code + "\n"
            "try:\n"
            "    from qiskit_aer import AerSimulator\n"
            "    from qiskit import transpile\n"
            "    _sim = AerSimulator()\n"
            "    _t = transpile(qc, _sim)\n"
            f"    _r = _sim.run(_t, shots={shots}).result()\n"
            "    print('COUNTS:' + json.dumps(_r.get_counts()))\n"
            "except ModuleNotFoundError as e:\n"
            "    print('NOQISKIT:' + str(e))\n"
        )
        # env بدونِ سکرت‌ها + پوشه‌ی کاریِ جدا — مثل RUN_PYTHON، تا کدِ اجراشده
        # کلیدهای API را نبیند.
        _safe_env = {k: v for k, v in os.environ.items()
                     if not any(s in k.upper() for s in
                                ("KEY", "SECRET", "TOKEN", "PASSWORD", "PASS",
                                 "CREDENTIAL"))}
        wd = tempfile.mkdtemp(prefix="orch_q_")
        try:
            with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False,
                                             encoding="utf-8", dir=wd) as f:
                f.write(wrapper)
                fn = f.name
            proc = subprocess.run(["python", fn], capture_output=True,
                                  text=True, timeout=40, cwd=wd, env=_safe_env)
            import os as _os
            _os.unlink(fn)
        except subprocess.TimeoutExpired:
            return _TR(False, "", "اجرای مدار بیش از ۴۰ ثانیه طول کشید.")
        except Exception as e:  # noqa: BLE001
            return _TR(False, "", f"{type(e).__name__}: {e}")
        finally:
            shutil.rmtree(wd, ignore_errors=True)
        out = (proc.stdout or "")
        if "NOQISKIT:" in out or "ModuleNotFoundError" in (proc.stderr or ""):
            return _TR(False, "", "qiskit روی سرور نصب نیست. `qiskit` و "
                                  "`qiskit-aer` را به requirements.txt اضافه کن و "
                                  "کانتینر را rebuild کن.")
        if "COUNTS:" in out:
            counts = out.split("COUNTS:", 1)[1].strip()
            return _TR(True, f"نتیجه‌ی شبیه‌ساز ({shots} shot):\n{counts}")
        err = (proc.stderr or out or "").strip()[:600]
        return _TR(False, "", f"خطای اجرای مدار:\n{err}")

    def _run_ibm(self, code: str, shots: int) -> _TR:
        cfg = _connectors().get("ibm_quantum") or {}
        token = cfg.get("key")
        if not token:
            return _TR(False, "", "IBM Quantum وصل نیست (کلید تنظیم نشده).")
        try:
            from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
            from qiskit import transpile
        except ModuleNotFoundError:
            return _TR(False, "", "`qiskit-ibm-runtime` روی سرور نصب نیست. "
                                  "به requirements.txt اضافه کن و rebuild کن.")
        try:
            ns: Dict = {}
            exec(compile(code, "<circuit>", "exec"), ns)  # noqa: S102
            qc = ns.get("qc")
            if qc is None:
                return _TR(False, "", "کد یک متغیر `qc` نساخت.")
            svc = QiskitRuntimeService(channel="ibm_quantum", token=token)
            be = svc.least_busy(operational=True, simulator=False)
            tqc = transpile(qc, be)
            sampler = SamplerV2(mode=be)
            job = sampler.run([tqc], shots=shots)
            jid = job.job_id()
            # صف سخت‌افزار واقعی می‌تواند طولانی باشد؛ کوتاه صبر می‌کنیم
            import time as _t
            for _ in range(20):
                st = str(job.status())
                if st in ("DONE", "JobStatus.DONE"):
                    r = job.result()
                    counts = r[0].data.meas.get_counts()
                    return _TR(True, f"نتیجه‌ی سخت‌افزار IBM ({be.name}, {shots} shot):"
                                     f"\n{json.dumps(counts)}")
                if st in ("ERROR", "CANCELLED", "JobStatus.ERROR"):
                    return _TR(False, "", f"کار IBM ناموفق: {st}")
                _t.sleep(6)
            return _TR(True, f"کار روی سخت‌افزار IBM ({be.name}) در صف است. "
                             f"job id: {jid} — نتیجه بعداً در داشبورد IBM Quantum.")
        except Exception as e:  # noqa: BLE001
            return _TR(False, "", f"IBM Quantum خطا: {type(e).__name__}: {e}")


register_external_tool(QuantumRunTool.name,
                       lambda a="", root=".": QuantumRunTool(), safe=False)


# ===========================================================================
#  RUN_SHELL — ترمینال، امن‌ازطراحی.
#  فقط دستورهای فقط‌خواندنیِ بی‌خطر خودش اجرا می‌شوند؛ هر چیزِ تغییردهنده
#  (build, deploy, push, rm, نصب…) اجرا نمی‌شود، فقط پیشنهاد می‌دهد تا تو
#  خودت بزنی = تأییدِ نهایی. حتی بدون تست هم نمی‌تواند آسیب بزند.
# ===========================================================================
class ShellTool(_Tool):
    name = "RUN_SHELL"
    description = ('RUN_SHELL {"cmd": "git status"} — run a shell command in the '
                   'project folder on the server. Read-only inspection commands '
                   '(ls, cat, grep, find, git status/diff/log, wc…) run directly. '
                   'Anything that changes the system (build, deploy, push, rm, '
                   'install…) is NOT run — it is proposed for you to approve and '
                   'run yourself.')

    # فقط این دستورها (کلمه‌ی اول) خودشان اجرا می‌شوند — همه فقط‌خواندنی
    SAFE_CMDS = {"ls", "cat", "head", "tail", "pwd", "grep", "rg", "find", "wc",
                 "echo", "tree", "du", "df", "stat", "which", "file", "sort",
                 "uniq", "cut", "date", "whoami", "basename", "dirname",
                 "realpath", "readlink", "nl", "column"}
    SAFE_GIT = {"status", "diff", "log", "show", "branch", "remote", "ls-files",
                "config", "rev-parse", "tag"}
    # کاراکترهایی که چند دستور را زنجیر می‌کنند → اجرای خودکار ممنوع
    DANGER_CHARS = (";", "&&", "||", "|", ">", "<", "`", "$(", "\n")

    def __init__(self, root_dir: str = "."):
        self.root = root_dir if os.path.isdir(root_dir) else str(AGENT_WORKDIR)

    def _is_safe(self, cmd: str) -> bool:
        if any(c in cmd for c in self.DANGER_CHARS):
            return False
        import shlex
        try:
            parts = shlex.split(cmd)
        except Exception:  # noqa: BLE001
            return False
        if not parts:
            return False
        head = parts[0]
        if head == "git":
            return len(parts) > 1 and parts[1] in self.SAFE_GIT
        return head in self.SAFE_CMDS

    def run(self, cmd: str = "", **_) -> _TR:
        cmd = str(cmd or "").strip()
        if not cmd:
            return _TR(False, "", "cmd خالی است")
        if not self._is_safe(cmd):
            return _TR(False, "", "NOT EXECUTED — this command changes the system "
                                  "and needs your approval. Proposed:\n  " + cmd +
                                  "\nRun it yourself if you approve. In FINAL, tell "
                                  "the user exactly what to run and why.")
        import subprocess
        env = {k: v for k, v in os.environ.items()
               if not any(s in k.upper() for s in
                          ("KEY", "SECRET", "TOKEN", "PASSWORD", "PASS", "CREDENTIAL"))}
        try:
            proc = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                                  timeout=30, cwd=self.root, env=env)
        except subprocess.TimeoutExpired:
            return _TR(False, "", "دستور بیش از ۳۰ ثانیه طول کشید.")
        except Exception as e:  # noqa: BLE001
            return _TR(False, "", f"{type(e).__name__}: {e}")
        out = (proc.stdout or "")[:4000]
        err = (proc.stderr or "")[:1000]
        if proc.returncode != 0:
            return _TR(False, out, f"exit {proc.returncode}: {err}")
        return _TR(True, out or "(بدون خروجی)")


register_external_tool(ShellTool.name,
                       lambda a="", root=".": ShellTool(root), safe=False)


TEAM_ROSTER = [
    ("Architect", "reasoning", "Designs clean structure and technical decisions."),
    ("Programmer", "coding", "Writes, runs and self-debugs code."),
    ("Researcher", "fast", "Gathers information and compares options."),
    ("Creative", "creative", "Shapes UI, UX and creative content."),
    ("Assistant", "default", "Handles everyday questions quickly."),
    ("Reviewer", "reasoning", "Finds bugs, risks and weak spots."),
    ("Planner", "reasoning", "Breaks goals into a strategy and steps."),
    ("Optimizer", "default", "Improves speed, cost and clarity."),
    ("Security", "reasoning", "Watches for vulnerabilities and abuse."),
    ("Knowledge", "fast", "Connects facts across your projects."),
    ("Memory", None, "Recalls past chats, project facts and preferences."),
]


@app.route("/api/team")
def team():
    routes = orch.router.routes
    acts = db.get("activity", [])
    agg = {}
    for e in acts:
        a = agg.setdefault(e["role"], {"count": 0, "last": 0})
        a["count"] += 1
        a["last"] = max(a["last"], e["ts"])
    out = []
    for name, tier, resp in TEAM_ROSTER:
        model = ""
        if tier and routes.get(tier):
            model = routes[tier][0][1].split("/")[-1]
        st = agg.get(name, {"count": 0, "last": 0})
        out.append({"role": name, "tier": tier or "memory", "responsibility": resp,
                    "model": model or "—", "count": st["count"], "last": st["last"]})
    return jsonify(out)


# ===========================================================================
#  Agent management — create / edit / assign model / delete
#  (exposes the dynamic-agent API that already lives in ai_orchestra.py)
# ===========================================================================
PROTECTED_AGENTS = {"architect", "coder", "reviewer"}  # core pipeline roles


def _slug_key(name: str) -> str:
    base = re.sub(r"[^a-z0-9]+", "_", (name or "").strip().lower()).strip("_")
    return base or ("agent_" + uuid.uuid4().hex[:6])


def _parse_pm(val):
    """'provider/model' یا [provider, model] → [provider, model] (یا None)."""
    if not val:
        return None
    if isinstance(val, (list, tuple)):
        return [val[0], val[1]] if len(val) >= 2 and val[0] and val[1] else None
    if isinstance(val, str) and "/" in val:
        prov, model = val.split("/", 1)          # model می‌تواند خودش «/» داشته باشد
        return [prov, model] if prov and model else None
    return None


def _parse_chain(vals):
    """لیستی از 'provider/model' → [[provider, model], ...] با حذف خالی‌ها."""
    out = []
    for v in (vals or []):
        pm = _parse_pm(v)
        if pm:
            out.append(pm)
    return out


def _agents_payload():
    """orch.list_agents() enriched with activity + protected flags for the UI."""
    acts = db.get("activity", [])
    agg = {}
    for e in acts:
        a = agg.setdefault(e["role"], {"count": 0, "last": 0})
        a["count"] += 1
        a["last"] = max(a["last"], e["ts"])
    out = []
    for a in orch.list_agents():
        st = agg.get(a["name"], {"count": 0, "last": 0})
        out.append({**a,
                    "protected": a["key"] in PROTECTED_AGENTS,
                    "count": st["count"], "last": st["last"]})
    return out


@app.route("/api/agents")
def api_agents_list():
    return jsonify(_agents_payload())


@app.route("/api/available_models")
def api_available_models():
    if not orch.discovered:
        try:
            orch.refresh_models()
        except Exception as e:  # noqa: BLE001
            app.logger.warning("refresh_models failed in available_models: %s", e)
    return jsonify(orch.get_all_available_models())


@app.route("/api/agents", methods=["POST"])
def api_agents_create():
    data = request.get_json(force=True, silent=True) or {}
    name = (data.get("name") or "").strip()
    task = (data.get("task") or "default").strip()
    persona = (data.get("persona") or "").strip()
    if not name:
        return jsonify({"ok": False, "error": "name is required"}), 400
    key = (data.get("key") or "").strip() or _slug_key(name)
    if key in orch.team:
        key = key + "_" + uuid.uuid4().hex[:4]
    # زنجیره: models=["prov/model", ...]  یا provider/model تکی (سازگاری قبلی)
    chain = _parse_chain(data.get("models"))
    if not chain:
        single = _parse_pm(data.get("primary"))
        if not single and data.get("provider") and data.get("model"):
            single = [data["provider"], data["model"]]
        if single:
            chain = [single]
    cheap = _parse_pm(data.get("cheap") or data.get("cheap_model"))
    ok = orch.register_new_agent(key, name, task, persona,
                                 models=chain, cheap_model=cheap,
                                 tools=data.get("tools"),
                                 private=bool(data.get("private")))
    if not ok:
        return jsonify({"ok": False, "error": "could not create agent"}), 400
    return jsonify({"ok": True, "key": key, "agents": _agents_payload()})


@app.route("/api/agents/<key>", methods=["POST"])
def api_agents_update(key):
    if key not in orch.team:
        return jsonify({"ok": False, "error": "unknown agent"}), 404
    data = request.get_json(force=True, silent=True) or {}
    if "name" in data and str(data["name"]).strip():
        orch.team[key].name = str(data["name"]).strip()
        orch._save_agents_config()
    if "task" in data and str(data["task"]).strip():
        orch.update_agent_task(key, str(data["task"]).strip())
    if "persona" in data:
        orch.update_agent_persona(key, str(data["persona"]))
    if "private" in data:
        orch.team[key].private = bool(data["private"])
        orch._save_agents_config()
    return jsonify({"ok": True, "agents": _agents_payload()})


@app.route("/api/agents/<key>/model", methods=["POST"])
def api_agents_set_model(key):
    """
    تنظیم زنجیره‌ی مدل یک ایجنت.
    body: {"primary": "anthropic/claude-opus-4-8",
           "fallbacks": ["openai/gpt-5.5", ...],
           "cheap": "together/deepseek-ai/DeepSeek-V3"}
    یا مستقیماً {"models": [...], "cheap": ...}. خالی = برگشت به route خودکار.
    """
    if key not in orch.team:
        return jsonify({"ok": False, "error": "unknown agent"}), 404
    data = request.get_json(force=True, silent=True) or {}

    chain = _parse_chain(data.get("models"))
    if not chain:
        primary = _parse_pm(data.get("primary"))
        if not primary and data.get("provider") and data.get("model"):
            primary = [data["provider"], data["model"]]
        chain = ([primary] if primary else []) + _parse_chain(data.get("fallbacks"))
    cheap = _parse_pm(data.get("cheap") or data.get("cheap_model"))

    ok = orch.set_agent_models(key, models=chain, cheap_model=cheap)
    return jsonify({"ok": bool(ok), "agents": _agents_payload()})


@app.route("/api/agents/<key>/tools", methods=["POST"])
def api_agents_set_tools(key):
    """ابزارهای مجازِ یک ایجنت. خالی = بدون حلقه (تک‌شات)."""
    if key not in orch.team:
        return jsonify({"ok": False, "error": "unknown agent"}), 404
    data = request.get_json(force=True, silent=True) or {}
    ok = orch.set_agent_tools(key, data.get("tools") or [])
    return jsonify({"ok": bool(ok), "agents": _agents_payload()})


# ===========================================================================
#  LLMOps — trace / health / eval
# ===========================================================================
@app.route("/api/traces")
def api_traces():
    return jsonify(traces.recent(n=int(request.args.get("n", 40) or 40),
                                 kind=request.args.get("kind", ""),
                                 agent=request.args.get("agent", "")))


@app.route("/api/traces/stats")
def api_trace_stats():
    hours = float(request.args.get("hours", 24) or 24)
    return jsonify(traces.stats(window_s=int(hours * 3600)))


@app.route("/api/health/config")
def api_health_config():
    findings = OBS.lint_config(orch)
    counts = {"fail": 0, "warn": 0, "ok": 0}
    for f in findings:
        counts[f["level"]] = counts.get(f["level"], 0) + 1
    return jsonify({"ok": counts.get("fail", 0) == 0,
                    "counts": counts, "findings": findings})


@app.route("/api/eval", methods=["POST"])
def api_eval():
    """اجرای مجموعه آزمون روی پیکربندی فعلی و مقایسه با اجرای قبلی."""
    data = request.get_json(force=True, silent=True) or {}
    suite = data.get("suite") or db.get("eval_suite") or None
    judge = bool(data.get("judge"))
    try:
        cur = OBS.run_eval(orch, suite=suite, judge=judge)
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": f"{type(e).__name__}: {e}"}), 500
    prev = (db.get("eval_runs") or [None])[-1]
    cmp = OBS.compare_runs(prev, cur)
    slim = {k: v for k, v in cur.items() if k != "results"}
    slim["results"] = [{kk: vv for kk, vv in r.items()
                        if kk != "answer_preview"} for r in cur["results"]]
    db.setdefault("eval_runs", []).append(slim)
    db["eval_runs"] = db["eval_runs"][-20:]
    _save(db)
    traces.add(kind="eval", agent="", mode="eval", ok=cur["failed"] == 0,
               latency_s=cur["duration_s"], steps=cur["total"],
               prompt=f"eval {cur['passed']}/{cur['total']}")
    return jsonify({"ok": True, "run": cur, "comparison": cmp})


@app.route("/api/eval/history")
def api_eval_history():
    return jsonify(list(reversed(db.get("eval_runs", [])))[:20])


@app.route("/api/eval/suite", methods=["GET", "POST"])
def api_eval_suite():
    if request.method == "GET":
        return jsonify(db.get("eval_suite") or OBS.DEFAULT_SUITE)
    data = request.get_json(force=True, silent=True) or {}
    suite = data.get("suite")
    if not isinstance(suite, list):
        return jsonify({"ok": False, "error": "suite must be a list"}), 400
    db["eval_suite"] = suite
    _save(db)
    return jsonify({"ok": True, "count": len(suite)})


@app.route("/api/manager", methods=["POST"])
def api_manager():
    """
    مدیر خودمختار: تیم را بررسی و تغییر می‌دهد.
    هر اجرا یک snapshot قبلی ذخیره می‌کند تا کاملاً قابل برگشت باشد.
    """
    data = request.get_json(force=True, silent=True) or {}
    goal = (data.get("goal") or "").strip()
    if not goal:
        return jsonify({"ok": False, "error": "goal is required"}), 400
    try:
        out = orch.run_manager(goal)
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": f"{type(e).__name__}: {e}"}), 500

    snap_id = "snap" + uuid.uuid4().hex[:8]
    db.setdefault("agent_snapshots", []).append({
        "id": snap_id, "ts": time.time(), "goal": goal,
        "before": out["before"], "changes": out["changes"],
    })
    db["agent_snapshots"] = db["agent_snapshots"][-10:]   # فقط ۱۰ تای آخر
    db.setdefault("agent_audit", []).extend(
        {"ts": time.time(), "snapshot": snap_id, **c} for c in out["changes"])
    db["agent_audit"] = db["agent_audit"][-200:]
    _save(db)

    return jsonify({"ok": True, "report": out["report"], "trace": out["trace"],
                    "changes": out["changes"], "snapshot_id": snap_id,
                    "agents": _agents_payload()})


@app.route("/api/manager_stream", methods=["POST"])
def api_manager_stream():
    """همان مدیر، ولی با پیشرفتِ زنده و امکان توقف."""
    data = request.get_json(force=True, silent=True) or {}
    goal = (data.get("goal") or "").strip()
    if not goal:
        return jsonify({"ok": False, "error": "goal is required"}), 400
    run_id = (data.get("run_id") or "").strip() or ("m" + uuid.uuid4().hex[:10])

    def sse(obj):
        return "data: " + json.dumps(obj, ensure_ascii=False) + "\n\n"

    def gen():
        yield sse({"run_id": run_id})
        final = None
        try:
            for ev in orch.stream_manager(
                    goal, should_cancel=lambda: run_id in CANCELLED):
                t = ev["type"]
                if t == "thought":
                    yield sse({"progress": "◆ " + ev["text"]})
                elif t == "action":
                    yield sse({"progress": "🔧 " + ev["tool"] + " " +
                               json.dumps(ev.get("args") or {}, ensure_ascii=False)[:90]})
                elif t == "observation":
                    yield sse({"progress": ("✓ " if ev["ok"] else "✗ ") +
                               ev["tool"] + " → " + (ev["text"] or "")[:70]})
                elif t == "cancelled":
                    # هرچه تا اینجا تغییر کرده را برگردان تا نیمه‌کاره نماند
                    if ev.get("before"):
                        orch.restore_snapshot(ev["before"])
                    yield sse({"cancelled": True,
                               "reverted": bool(ev.get("changes"))})
                    return
                elif t == "final":
                    final = ev
        except Exception as e:  # noqa: BLE001
            yield sse({"error": f"{type(e).__name__}: {e}"})
            return
        finally:
            CANCELLED.discard(run_id)

        if final:
            snap_id = "snap" + uuid.uuid4().hex[:8]
            db.setdefault("agent_snapshots", []).append({
                "id": snap_id, "ts": time.time(), "goal": goal,
                "before": final["before"], "changes": final["changes"]})
            db["agent_snapshots"] = db["agent_snapshots"][-10:]
            db.setdefault("agent_audit", []).extend(
                {"ts": time.time(), "snapshot": snap_id, **c}
                for c in final["changes"])
            db["agent_audit"] = db["agent_audit"][-200:]
            _save(db)
            yield sse({"done": True, "report": final["report"],
                       "trace": final["trace"], "changes": final["changes"],
                       "snapshot_id": snap_id})

    return Response(gen(), mimetype="text/event-stream",
                    headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"})


@app.route("/api/manager/snapshots")
def api_manager_snapshots():
    return jsonify([{"id": s["id"], "ts": s["ts"], "goal": s["goal"],
                     "changes": len(s.get("changes") or [])}
                    for s in reversed(db.get("agent_snapshots", []))])


@app.route("/api/manager/undo", methods=["POST"])
def api_manager_undo():
    data = request.get_json(force=True, silent=True) or {}
    sid = data.get("snapshot_id") or ""
    snaps = db.get("agent_snapshots", [])
    snap = next((s for s in snaps if s["id"] == sid),
                (snaps[-1] if snaps else None))
    if not snap:
        return jsonify({"ok": False, "error": "no snapshot to undo"}), 404
    if not orch.restore_snapshot(snap["before"]):
        return jsonify({"ok": False, "error": "restore failed"}), 500
    db["agent_snapshots"] = [s for s in snaps if s["id"] != snap["id"]]
    _save(db)
    return jsonify({"ok": True, "restored": snap["id"],
                    "agents": _agents_payload()})


@app.route("/api/agents/audit")
def api_agents_audit():
    return jsonify(list(reversed(db.get("agent_audit", [])))[:60])


@app.route("/api/tools")
def api_tools():
    from ai_orchestra import all_tool_names, safe_tool_names, build_tools
    names = list(all_tool_names())
    safe = set(safe_tool_names())
    try:
        descs = {n: t.description
                 for n, t in build_tools(names, ".", memory=orch.memory,
                                         router=orch.router, orch=orch).items()}
    except Exception as e:  # noqa: BLE001
        app.logger.warning("tool descriptions failed: %s", e)
        descs = {}
    # وضعیتِ واقعیِ اتصال — یک اتصالِ خراب نباید کلِ فهرست را از بین ببرد
    try:
        gh_on = bool((db.get("github") or {}).get("token"))
    except Exception:  # noqa: BLE001
        gh_on = False
    goog_on = bool(google_token())
    conns = db.get("connectors") or {}
    sc = conns.get("scenario") or {}
    scenario_on = bool(sc.get("key") and sc.get("secret"))
    ludo_on = bool((conns.get("ludo") or {}).get("key"))
    meshy_on = bool((conns.get("meshy") or {}).get("key"))
    eleven_on = bool((conns.get("elevenlabs") or {}).get("key"))
    higgs_on = bool((conns.get("higgsfield") or {}).get("key"))

    def _ready(n):
        if n in ("SEARCH_GITHUB", "READ_GITHUB", "LIST_REPOS"):
            return gh_on
        if n in ("SEARCH_DRIVE", "READ_DRIVE", "SEARCH_GMAIL"):
            return goog_on
        if n in ("GENERATE_IMAGE", "GENERATE_ASSET"):
            return scenario_on
        if n == "GENERATE_3D":
            return meshy_on
        if n in ("GENERATE_VOICE", "GENERATE_SOUND", "GENERATE_MUSIC"):
            return eleven_on
        if n == "GENERATE_VIDEO":
            return higgs_on
        if n == "LUDO_DESIGN":
            return ludo_on
        return True
    # برچسبِ آدم‌فهم + سرویسِ پشتِ هر ابزار
    LABELS = {
        "SEARCH_PROJECT": "🔎 Search project code",
        "READ_FILE": "📄 Read a project file",
        "LIST_FILES": "📁 Browse project files",
        "EDIT_FILE": "✏️ Edit a file (precise)",
        "WRITE_FILE": "📝 Write a whole file",
        "RUN_PYTHON": "🐍 Run Python code",
        "RUN_SHELL": "⌨️ Terminal (read-only auto; changes need approval)",
        "SEARCH_MEMORY": "🧠 Search memory",
        "REMEMBER": "🧠 Save to memory",
        "NOTES": "📓 Agent notebook",
        "ASK_AGENT": "👥 Ask a teammate",
        "SEARCH_GITHUB": "🐙 GitHub · search code",
        "READ_GITHUB": "🐙 GitHub · read file",
        "LIST_REPOS": "🐙 GitHub · list repos",
        "SEARCH_DRIVE": "📂 Google Drive · search",
        "READ_DRIVE": "📂 Google Drive · read",
        "SEARCH_GMAIL": "✉️ Gmail · search",
        "GENERATE_IMAGE": "🎨 Scenario · make image / 2D art",
        "GENERATE_ASSET": "🖼️ Scenario · smart asset (auto-picks best model)",
        "GENERATE_3D": "🧊 Meshy · make 3D model",
        "GODOT": "🕹️ Godot · run / test / validate a game",
        "GENERATE_VOICE": "🗣️ ElevenLabs · text to voice",
        "GENERATE_SOUND": "🎵 ElevenLabs · sound / short music",
        "GENERATE_MUSIC": "🎼 ElevenLabs · full music track",
        "GENERATE_VIDEO": "🎬 Higgsfield · make a short video",
        "WEB_SEARCH": "🌐 Web search",
        "WEB_FETCH": "🌐 Read a web page",
        "BROWSER_TEST": "🖥️ Open a page in a real browser + screenshot",
        "LUDO_DESIGN": "🎮 Ludo · game design ideas",
        "QUANTUM_RUN": "⚛️ Quantum · run a circuit",
    }
    return jsonify([{"name": n, "label": LABELS.get(n, n),
                     "safe": n in safe, "ready": _ready(n),
                     "description": descs.get(n, "")} for n in names])


@app.route("/api/pipeline")
def api_pipeline_get():
    return jsonify({
        "mode": getattr(orch, "pipeline_mode", "auto"),
        "lead": orch.detect_lead(),
        "lead_explicit": getattr(orch, "lead_key", None),
        "order": list(getattr(orch, "pipeline", []) or []),
        "max_team_size": getattr(orch, "max_team_size", 4),
        "agents": [{"key": k, "name": r.name} for k, r in orch.team.items()],
    })


@app.route("/api/pipeline", methods=["POST"])
def api_pipeline_set():
    data = request.get_json(force=True, silent=True) or {}
    if data.get("mode") in ("auto", "manual"):
        orch.pipeline_mode = data["mode"]
    if "lead" in data:
        lead = (data.get("lead") or "").strip()
        orch.lead_key = lead if lead in orch.team else None
    if "order" in data:
        orch.pipeline = [k for k in (data.get("order") or []) if k in orch.team]
    if "max_team_size" in data:
        try:
            orch.max_team_size = max(1, min(8, int(data["max_team_size"])))
        except Exception:  # noqa: BLE001
            pass
    orch._save_agents_config()
    return jsonify({"ok": True, "mode": orch.pipeline_mode,
                    "lead": orch.detect_lead(), "order": orch.pipeline,
                    "max_team_size": orch.max_team_size})


@app.route("/api/safe_mode")
def api_safe_mode_get():
    return jsonify({"mode": getattr(orch, "approval_mode", "propose")})


@app.route("/api/safe_mode", methods=["POST"])
def api_safe_mode_set():
    if not can_manage():
        return jsonify({"ok": False, "error": "not allowed"}), 403
    data = request.get_json(force=True, silent=True) or {}
    mode = "propose" if data.get("on", True) else "off"
    orch.approval_mode = mode
    db["approval_mode"] = mode
    _save(db)
    return jsonify({"ok": True, "mode": mode})


@app.route("/api/cheap_mode")
def api_cheap_mode_get():
    return jsonify({"on": bool(getattr(orch, "cheap_mode", False))})


@app.route("/api/cheap_mode", methods=["POST"])
def api_cheap_mode_set():
    data = request.get_json(force=True, silent=True) or {}
    on = orch.set_cheap_mode(bool(data.get("on")))
    db["cheap_mode"] = bool(on)          # روی دیسک بماند تا بعد از ری‌استارت یادش باشد
    _save(db)
    return jsonify({"ok": True, "on": bool(on), "agents": _agents_payload()})


@app.route("/api/agents/<key>", methods=["DELETE"])
def api_agents_delete(key):
    if key in PROTECTED_AGENTS:
        return jsonify({"ok": False,
                        "error": "core pipeline agents cannot be deleted"}), 400
    ok = orch.delete_agent(key)
    if not ok:
        return jsonify({"ok": False, "error": "could not delete agent"}), 400
    return jsonify({"ok": True, "agents": _agents_payload()})


@app.route("/api/telemetry")
def telemetry():
    provs = []
    for name, p in orch.router.providers.items():
        if not p.is_available():
            continue
        s = p.stats
        provs.append({"name": name, "calls": s.calls, "errors": s.errors,
                      "avg": round(s.avg_latency_s, 2),
                      "cost": round(p.est_cost_usd(), 4)})
    acts = db.get("activity", [])
    agents = {}
    for e in acts:
        a = agents.setdefault(e["role"], {"role": e["role"], "count": 0, "last": 0})
        a["count"] += 1
        a["last"] = max(a["last"], e["ts"])
    return jsonify({
        "answers": len(acts),
        "model_calls": sum(x["calls"] for x in provs),
        "cost": round(sum(x["cost"] for x in provs), 4),
        "spend": round(db.get("spend", 0.0), 4),
        "limit": db.get("cost_limit", 0.0),
        "avg_latency": round(
            sum(x["avg"] * x["calls"] for x in provs) /
            max(1, sum(x["calls"] for x in provs)), 2),
        "providers": provs,
        "agents": sorted(agents.values(), key=lambda x: -x["last"]),
        "projects": len(db.get("projects", [])),
        "sessions": len(db.get("sessions", [])),
        "recent": acts[-14:][::-1],
    })


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    host = os.getenv("HOST", "127.0.0.1")
    if host == "127.0.0.1":  # اجرای محلی: مرورگر را باز کن
        import threading, webbrowser
        url = f"http://127.0.0.1:{port}"
        print("AI Orchestra opening in browser:", url)
        print("Stop with: Ctrl+C")
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    app.run(host=host, port=port, debug=False)
