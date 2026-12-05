"""
ai_orchestra.py — مغزِ مشترک اکوسیستم (AI Orchestra)
لایه‌ای که روی agent_core.py سوار می‌شود و «ترکیب همه‌ی AIها» را عملی می‌کند.

سه حالتِ همکاری:
  ROUTE    : بهترین/سریع‌ترین مدل خودکار انتخاب می‌شود.
  ROLES    : تیمی از نقش‌های تخصصی (Architect -> Coder -> Reviewer).
  ENSEMBLE : یک سوال به چند مدل می‌رود، جواب‌ها با «داور» ادغام می‌شوند.

مدیریت داینامیک ایجنت‌ها:
  - ساخت / حذف / ویرایش ایجنت
  - تعیین مستقیم مدل برای هر ایجنت (locked_model)
  - ذخیره‌ی خودکار در config.json
"""
from __future__ import annotations

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

import os
import re
import json
import logging
import threading
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime, timezone
from typing import Callable, Dict, List, Optional

from agent_core import (
    LLMRouter, LongTermMemory, SelfDebugger, RunPythonTool, LLMResponse,
    ReadFileTool, WriteFileTool, Tool, ToolResult, CustomOpenAIProvider,
)
from pathlib import Path

log = logging.getLogger("ai_orchestra")

# ---------------------------------------------------------------------------
# حالت‌های همکاری
# ---------------------------------------------------------------------------
class Mode(str, Enum):
    AUTO = "auto"
    ROUTE = "route"
    ROLES = "roles"
    ENSEMBLE = "ensemble"

# ---------------------------------------------------------------------------
# ابزارها — آنچه یک ایجنت می‌تواند «انجام» دهد (نه فقط بگوید)
# ---------------------------------------------------------------------------
class ListFilesTool(Tool):
    name = "LIST_FILES"
    description = 'LIST_FILES {"path": "."} — فهرست فایل‌های یک پوشه داخل پروژه.'

    def __init__(self, root: str = ".", limit: int = 50):
        self.root = Path(root).resolve()
        self.limit = limit

    def run(self, path: str = ".", **_) -> ToolResult:
        try:
            p = (self.root / path).resolve()
            if self.root != p and self.root not in p.parents:
                raise PermissionError("خارج از ریشه‌ی مجاز")
            if not p.exists():
                return ToolResult(False, "", f"مسیر وجود ندارد: {path}")
            rows = []
            for item in sorted(p.iterdir())[:self.limit]:
                kind = "dir " if item.is_dir() else "file"
                size = "" if item.is_dir() else f" ({item.stat().st_size}B)"
                rows.append(f"{kind} {item.name}{size}")
            return ToolResult(True, "\n".join(rows) or "(خالی)")
        except Exception as e:  # noqa: BLE001
            return ToolResult(False, "", f"{type(e).__name__}: {e}")


class EditFileTool(Tool):
    """
    ویرایشِ جراحیِ فایل — یک تکه‌ی دقیق را با تکه‌ی جدید عوض می‌کند، بدون
    بازنویسیِ کل فایل. دقیقاً مثل ابزارِ Editِ خودِ Claude:
      old باید عیناً و فقط یک بار در فایل باشد، وگرنه خطا می‌دهد (تا اشتباهی
      جای دیگری عوض نشود).
    """
    name = "EDIT_FILE"
    description = ('EDIT_FILE {"path": "src/x.py", "old": "<exact text to '
                   'replace>", "new": "<replacement>"} — ویرایشِ دقیقِ یک تکه از '
                   'فایل. old باید عیناً یک‌بار در فایل باشد. برای تغییرِ کوچک، '
                   'به‌جای بازنویسیِ کل فایل با WRITE_FILE از این استفاده کن.')

    def __init__(self, root: str = "."):
        self.root = Path(root).resolve()

    def _safe(self, path: str) -> Path:
        p = (self.root / path).resolve()
        if self.root != p and self.root not in p.parents:
            raise PermissionError("خارج از ریشه‌ی مجاز")
        return p

    def run(self, path: str = "", old: str = "", new: str = "",
            replace_all: bool = False, **_) -> ToolResult:
        try:
            p = self._safe(path)
            if not p.exists():
                return ToolResult(False, "", f"فایل وجود ندارد: {path}")
            if old == "":
                return ToolResult(False, "", "old خالی است — متنی که باید عوض شود لازم است")
            text = p.read_text(encoding="utf-8")
            n = text.count(old)
            if n == 0:
                # fallback: مطابقتِ منعطفِ فاصله‌ها — tab در برابر space (شایع در
                # GDScript/پایتون) شایع‌ترین علتِ «old پیدا نشد» است.
                toks = [t for t in re.split(r"\s+", old.strip()) if t]
                if toks:
                    pat = r"\s+".join(re.escape(t) for t in toks)
                    ms = list(re.finditer(pat, text))
                    if len(ms) == 1:
                        m = ms[0]
                        new_text = text[:m.start()] + new + text[m.end():]
                        p.write_text(new_text, encoding="utf-8")
                        return ToolResult(True, f"ویرایش شد: {path} (تطبیقِ منعطفِ "
                                          f"فاصله‌ها؛ {len(new_text)-len(text):+d} کاراکتر)")
                    if len(ms) > 1 and replace_all:
                        new_text = re.sub(pat, lambda _m: new, text)
                        p.write_text(new_text, encoding="utf-8")
                        return ToolResult(True, f"ویرایش شد: {path} ({len(ms)} جای‌گزینیِ منعطف)")
                    if len(ms) > 1:
                        return ToolResult(False, "", f"old به‌صورتِ منعطف {len(ms)} بار "
                                          "پیدا شد — تکه‌ی یکتاتر بده یا replace_all:true.")
                return ToolResult(False, "", "متنِ old در فایل پیدا نشد. اول با READ_FILE "
                                  "متنِ دقیقِ فعلی را ببین (GDScript با tab تورفتگی دارد).")
            if n > 1 and not replace_all:
                return ToolResult(False, "", f"متنِ old {n} بار تکرار شده. یا تکه‌ی "
                                             "یکتاتری بده یا replace_all:true بگذار.")
            new_text = text.replace(old, new)
            p.write_text(new_text, encoding="utf-8")
            return ToolResult(True, f"ویرایش شد: {path} "
                                    f"({n} جای‌گزینی، {len(new_text)-len(text):+d} کاراکتر)")
        except Exception as e:  # noqa: BLE001
            return ToolResult(False, "", f"{type(e).__name__}: {e}")


class SearchProjectTool(Tool):
    """RAG: جست‌وجوی معنایی/لفظی در فایل‌های پروژه به‌جای خواندنِ کورکورانه."""
    name = "SEARCH_PROJECT"
    description = ('SEARCH_PROJECT {"query": "how login works", "k": 5} — '
                   'جست‌وجو در کلِ کدِ پروژه و گرفتنِ مرتبط‌ترین قطعه‌ها با مسیرشان. '
                   'قبل از READ_FILE از این استفاده کن.')

    def __init__(self, root: str = ".", router: Optional[LLMRouter] = None):
        self.root = root
        self.router = router

    def _index(self):
        import retrieval
        embed_many = None
        if self.router:
            for pname in ("openai", "together"):
                p = self.router.providers.get(pname)
                if p and p.is_available():
                    embed_many = (lambda ts, _p=p: _p.embed_many(ts))
                    break
        return retrieval.get_index(self.root, embed_many_fn=embed_many)

    def run(self, query: str = "", k: int = 5, path: str = "", **_) -> ToolResult:
        try:
            if not str(query).strip():
                return ToolResult(False, "", "query خالی است")
            hits = self._index().search(str(query), k=max(1, min(int(k or 5), 10)),
                                        path_filter=str(path or ""))
            if not hits:
                return ToolResult(True, "هیچ نتیجه‌ای پیدا نشد.")
            parts = []
            for h in hits[:5]:   # max 5 results
                parts.append(f"--- {h['path']} (chunk {h['chunk']}, "
                             f"score {h['score']:.2f}) ---\n{h['text'][:800]}")
            out = "\n\n".join(parts)
            if len(out) > 5000:
                out = out[:5000] + "\n... [truncated]"
            return ToolResult(True, out)
        except Exception as e:  # noqa: BLE001
            return ToolResult(False, "", f"{type(e).__name__}: {e}")


class SearchMemoryTool(Tool):
    """حافظه‌ی بلندمدت: آنچه از گفتگوها و کارهای قبلی می‌دانیم."""
    name = "SEARCH_MEMORY"
    description = ('SEARCH_MEMORY {"query": "what did we decide about auth", "k": 5} '
                   '— جست‌وجو در حافظه‌ی بلندمدت (تصمیم‌ها، حقایق، رویه‌های قبلی).')

    def __init__(self, memory: Optional[LongTermMemory] = None):
        self.memory = memory

    def run(self, query: str = "", k: int = 5, kind: str = "", **_) -> ToolResult:
        if not self.memory:
            return ToolResult(False, "", "حافظه در دسترس نیست")
        try:
            hits = self.memory.search(str(query), k=max(1, min(int(k or 5), 10)),
                                      kind=(kind or None))
            if not hits:
                return ToolResult(True, "چیزی در حافظه پیدا نشد.")
            return ToolResult(True, "\n".join(
                f"[{h.kind}] {h.content[:400]}" for h in hits))
        except Exception as e:  # noqa: BLE001
            return ToolResult(False, "", f"{type(e).__name__}: {e}")


class RememberTool(Tool):
    """
    نوشتن در حافظه‌ی بلندمدت. kind یکی از:
      semantic   — حقیقتی پایدار درباره‌ی پروژه («دیتابیس Postgres است»)
      procedural — روشِ انجام کاری که یاد گرفتیم («برای دیپلوی اول بکاپ بگیر»)
      episodic   — رویدادِ این جلسه
    """
    name = "REMEMBER"
    description = ('REMEMBER {"content": "the DB is Postgres 16", '
                   '"kind": "semantic"} — ثبتِ یک حقیقت (semantic) یا یک روش '
                   '(procedural) در حافظه‌ی بلندمدت برای جلسات بعدی.')
    KINDS = ("semantic", "procedural", "episodic")

    def __init__(self, memory: Optional[LongTermMemory] = None,
                 agent_key: str = ""):
        self.memory = memory
        self.agent_key = agent_key

    def run(self, content: str = "", kind: str = "semantic", **_) -> ToolResult:
        if not self.memory:
            return ToolResult(False, "", "حافظه در دسترس نیست")
        content = str(content).strip()
        if not content:
            return ToolResult(False, "", "content خالی است")
        kind = kind if kind in self.KINDS else "semantic"
        try:
            self.memory.add(content[:2000], kind=kind, agent=self.agent_key)
            return ToolResult(True, f"در حافظه ثبت شد ({kind}).")
        except Exception as e:  # noqa: BLE001
            return ToolResult(False, "", f"{type(e).__name__}: {e}")


class NotesTool(Tool):
    """
    «ترفند فایل حافظه»: دفترچه‌ی پایدارِ خودِ ایجنت روی دیسک.
    برخلاف حافظه‌ی مشترک، این فضای کارِ شخصیِ همان ایجنت است و بین جلسه‌ها می‌ماند.
    """
    name = "NOTES"
    description = ('NOTES {"action": "read"} یا '
                   '{"action": "append", "content": "..."} — دفترچه‌ی شخصیِ '
                   'پایدارِ خودت. یادداشت‌های میان‌کار و درس‌های آموخته را اینجا نگه دار.')
    MAX_BYTES = 60_000

    def __init__(self, root: str = ".", agent_key: str = "agent"):
        safe = re.sub(r"[^a-z0-9_-]+", "_", (agent_key or "agent").lower())
        self.path = Path(root).resolve() / ".orchestra" / "notes" / f"{safe}.md"

    def run(self, action: str = "read", content: str = "", **_) -> ToolResult:
        try:
            action = (action or "read").lower()
            if action == "read":
                if not self.path.exists():
                    return ToolResult(True, "(دفترچه خالی است)")
                return ToolResult(True, self.path.read_text(encoding="utf-8")[-20000:])
            if action in ("append", "write", "replace"):
                self.path.parent.mkdir(parents=True, exist_ok=True)
                text = str(content or "").strip()
                if not text:
                    return ToolResult(False, "", "content خالی است")
                stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
                if action == "replace":
                    self.path.write_text(f"# notes\n\n## {stamp}\n{text}\n",
                                         encoding="utf-8")
                else:
                    old = (self.path.read_text(encoding="utf-8")
                           if self.path.exists() else "# notes\n")
                    if len(old) > self.MAX_BYTES:      # قدیمی‌ها را هرس کن
                        old = "# notes\n(قدیمی‌ها حذف شد)\n" + old[-self.MAX_BYTES // 2:]
                    self.path.write_text(f"{old}\n## {stamp}\n{text}\n",
                                         encoding="utf-8")
                return ToolResult(True, "در دفترچه ثبت شد.")
            return ToolResult(False, "", "action باید read یا append یا replace باشد")
        except Exception as e:  # noqa: BLE001
            return ToolResult(False, "", f"{type(e).__name__}: {e}")


# ابزارهایی که یک ایجنت می‌تواند داشته باشد؛ WRITE_FILE و RUN_PYTHON خطرناک‌ترند
class AskAgentTool(Tool):
    """
    مشورت با یک هم‌تیمی وسطِ کار.
    ایجنتِ مشورت‌شونده تک‌شات اجرا می‌شود (بدون ابزار) — پس بازگشتِ بی‌پایان
    ممکن نیست و هزینه هم مهار می‌شود.
    """
    name = "ASK_AGENT"
    description = ('ASK_AGENT {"agent": "database_expert", "question": "..."} — '
                   'پرسیدن یک سؤالِ مشخص از یک هم‌تیمیِ متخصص و گرفتنِ نظرش. '
                   'برای وقتی که موضوع خارج از تخصص توست. '
                   'هشدار: اگر سؤال ساده است یا جواب را می‌دانی، مستقیم جواب بده — '
                   'ASK_AGENT نزن. اگر ابزارِ لازم نداری، صادقانه بگو نمی‌دانم. '
                   'ASK_AGENT برای مشورت تخصصی است، نه برای پاس دادنِ سؤالات ساده.')
    MAX_CALLS = 3

    def __init__(self, orch: "AIOrchestra", caller_key: str = ""):
        self.orch = orch
        self.caller = caller_key
        self.calls = 0

    def _candidates(self) -> Dict[str, str]:
        return {k: r.name for k, r in self.orch.team.items()
                if k != self.caller and not r.private}

    def run(self, agent: str = "", question: str = "", **_) -> ToolResult:
        cands = self._candidates()
        if self.calls >= self.MAX_CALLS:
            return ToolResult(False, "", f"سقف {self.MAX_CALLS} مشورت در هر اجرا "
                                         "پر شده؛ با آنچه داری جمع‌بندی کن.")
        key = (agent or "").strip()
        if key not in cands:                       # با نام هم بگرد، نه فقط کلید
            byname = {v.lower(): k for k, v in cands.items()}
            key = byname.get(key.lower(), "")
        if not key:
            return ToolResult(False, "", "ایجنت نامعتبر. گزینه‌ها: "
                              + ", ".join(sorted(cands)))
        q = (question or "").strip()
        if len(q) < 5:
            return ToolResult(False, "", "question را کامل بنویس")
        self.calls += 1
        try:
            # بدونِ حافظه و بدونِ دست‌زدن به تاریخچه‌ی گفتگوی جاری
            role = self.orch.team[key]
            system = ((role.persona or "") + "\n\nA teammate is consulting you. "
                      "Answer only what was asked, concisely and concretely.")
            resp = self.orch.router.complete_chain(
                [{"role": "system", "content": system},
                 {"role": "user", "content": q}],
                self.orch.agent_chain(role))
            return ToolResult(True, f"[{role.name} says]\n{resp.text}")
        except Exception as e:  # noqa: BLE001
            return ToolResult(False, "", f"{type(e).__name__}: {e}")


class BrainReadTool(Tool):
    """
    خواندنِ خلاصه‌ی ذخیره‌شده‌ی یک فایل از Project Brain.
    اگر فایل تغییر کرده یا خلاصه وجود ندارد، BRAIN_MISS/BRAIN_STALE برمی‌گرداند.
    """
    name = "BRAIN_READ"
    description = ('BRAIN_READ {"path": "src/main.py"} — '
                   'بازیابی خلاصه‌ی ذخیره‌شده‌ی یک فایل از Project Brain. '
                   'قبل از READ_FILE روی فایل‌های بزرگ این را امتحان کن؛ '
                   'اگر BRAIN_MISS یا BRAIN_STALE برگشت، فایل را بخوان و BRAIN_WRITE کن.')

    def __init__(self, root: str = "."):
        self.root = Path(root).resolve()
        self.brain_dir = self.root / ".orchestra" / "brain"

    @staticmethod
    def _key(path: str) -> str:
        safe = re.sub(r"[^a-zA-Z0-9._-]", "_", path)
        return safe[:120]

    def run(self, path: str = "", **_) -> ToolResult:
        if not path:
            return ToolResult(False, "", "path نمی‌تواند خالی باشد")
        try:
            entry = self.brain_dir / f"{self._key(path)}.json"
            if not entry.exists():
                return ToolResult(True, f"BRAIN_MISS: هیچ خلاصه‌ای برای {path} وجود ندارد.")
            data = json.loads(entry.read_text(encoding="utf-8"))
            # بررسی تازگی (mtime + size)
            try:
                real = (self.root / path).resolve()
                st = real.stat()
                if (data.get("mtime") != st.st_mtime or
                        data.get("size") != st.st_size):
                    return ToolResult(True,
                        f"BRAIN_STALE: خلاصه‌ی {path} قدیمی است. دوباره BRAIN_WRITE کن.")
            except FileNotFoundError:
                pass
            return ToolResult(True, f"[BRAIN: {path}]\n{data.get('summary', '')}")
        except Exception as e:  # noqa: BLE001
            return ToolResult(False, "", f"{type(e).__name__}: {e}")


class BrainWriteTool(Tool):
    """
    ذخیره‌ی خلاصه‌ی یک فایل در Project Brain (ماندگار بین جلسه‌ها).
    بعد از خواندن یک فایلِ مهم، خلاصه‌ی کلیدی آن را اینجا بنویس.
    """
    name = "BRAIN_WRITE"
    description = ('BRAIN_WRITE {"path": "src/main.py", "summary": "..."} — '
                   'ذخیره‌ی خلاصه‌ی یک فایل در Project Brain. '
                   'بعد از فهمیدن کامل یک فایلِ مهم، خلاصه‌ی ساختار، '
                   'توابعِ کلیدی و وابستگی‌هایش را اینجا ثبت کن.')

    def __init__(self, root: str = "."):
        self.root = Path(root).resolve()
        self.brain_dir = self.root / ".orchestra" / "brain"

    @staticmethod
    def _key(path: str) -> str:
        safe = re.sub(r"[^a-zA-Z0-9._-]", "_", path)
        return safe[:120]

    def run(self, path: str = "", summary: str = "", **_) -> ToolResult:
        if not path or not summary:
            return ToolResult(False, "", "path و summary هر دو لازمند")
        try:
            self.brain_dir.mkdir(parents=True, exist_ok=True)
            data: Dict = {
                "path": path,
                "summary": summary[:4000],
                "ts": datetime.now(timezone.utc).isoformat(),
            }
            try:
                real = (self.root / path).resolve()
                st = real.stat()
                data["mtime"] = st.st_mtime
                data["size"] = st.st_size
            except FileNotFoundError:
                pass
            entry = self.brain_dir / f"{self._key(path)}.json"
            entry.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                             encoding="utf-8")
            return ToolResult(True, f"Brain ذخیره شد: {path}")
        except Exception as e:  # noqa: BLE001
            return ToolResult(False, "", f"{type(e).__name__}: {e}")


TOOL_NAMES = ("SEARCH_PROJECT", "READ_FILE", "LIST_FILES", "SEARCH_MEMORY",
              "REMEMBER", "NOTES", "ASK_AGENT", "BRAIN_READ", "BRAIN_WRITE",
              "EDIT_FILE", "WRITE_FILE", "RUN_PYTHON")
SAFE_TOOLS = ("SEARCH_PROJECT", "READ_FILE", "LIST_FILES", "SEARCH_MEMORY",
              "REMEMBER", "NOTES", "ASK_AGENT", "BRAIN_READ", "BRAIN_WRITE")

# ابزارهایی که می‌توانند تغییرِ ماندگار یا اجرای کد ایجاد کنند → پشتِ gateِ تأیید.
# ابزارهای بیرونیِ مخرب (نوشتن/ارسال) هم باید اینجا اضافه شوند وقتی ساخته شدند.
GATED_TOOLS = {"WRITE_FILE", "EDIT_FILE", "RUN_PYTHON"}

# ابزارهای بیرونی (GitHub، Google و…) در app.py ثبت می‌شوند، چون توکن‌ها
# آنجا زندگی می‌کنند و این ماژول نباید به آن وابسته شود.
EXTRA_TOOLS: Dict[str, Dict] = {}


def register_external_tool(name: str, factory: Callable[[str], Tool],
                           safe: bool = True):
    """factory(agent_key) -> Tool"""
    EXTRA_TOOLS[name] = {"factory": factory, "safe": bool(safe)}
    log.info("ابزار بیرونی ثبت شد: %s", name)


def all_tool_names() -> tuple:
    return tuple(TOOL_NAMES) + tuple(EXTRA_TOOLS.keys())


def safe_tool_names() -> tuple:
    return tuple(SAFE_TOOLS) + tuple(n for n, v in EXTRA_TOOLS.items() if v["safe"])


def build_tools(names: List[str], root_dir: str = ".",
                memory: Optional[LongTermMemory] = None,
                agent_key: str = "", router: Optional[LLMRouter] = None,
                orch: Optional["AIOrchestra"] = None) -> Dict[str, Tool]:
    """ساختِ نمونه‌ی ابزارها، همه محدود به ریشه‌ی پوشه‌ی پروژه."""
    out: Dict[str, Tool] = {}
    for n in names or []:
        if n == "READ_FILE":
            out[n] = ReadFileTool(root_dir)
        elif n == "WRITE_FILE":
            out[n] = WriteFileTool(root_dir)
        elif n == "EDIT_FILE":
            out[n] = EditFileTool(root_dir)
        elif n == "LIST_FILES":
            out[n] = ListFilesTool(root_dir)
        elif n == "RUN_PYTHON":
            out[n] = RunPythonTool(timeout=20)
        elif n == "SEARCH_PROJECT":
            out[n] = SearchProjectTool(root_dir, router=router)
        elif n == "SEARCH_MEMORY":
            out[n] = SearchMemoryTool(memory)
        elif n == "REMEMBER":
            out[n] = RememberTool(memory, agent_key)
        elif n == "NOTES":
            out[n] = NotesTool(root_dir, agent_key)
        elif n == "BRAIN_READ":
            out[n] = BrainReadTool(root_dir)
        elif n == "BRAIN_WRITE":
            out[n] = BrainWriteTool(root_dir)
        elif n == "ASK_AGENT":
            if orch is not None:
                out[n] = AskAgentTool(orch, agent_key)
        elif n in EXTRA_TOOLS:
            try:
                # root_dir را هم می‌دهیم تا ابزارهایی مثل Meshy فایل را در
                # پوشه‌ی پروژه ذخیره کنند.
                out[n] = EXTRA_TOOLS[n]["factory"](agent_key, root_dir)
            except TypeError:
                out[n] = EXTRA_TOOLS[n]["factory"](agent_key)  # سازگاری قبلی
            except Exception as e:  # noqa: BLE001
                log.warning("ساخت ابزار %s ناموفق: %s", n, e)
    return out


def tool_docs(tools: Dict[str, Tool]) -> str:
    """
    فهرست ابزارها برای پرامپت. اسم ابزار همیشه اول می‌آید — بعضی توضیح‌های
    قدیمی اسم را در خود ندارند و مدل نمی‌فهمید ابزار چه نامی دارد.
    """
    lines = []
    for name, t in tools.items():
        d = (t.description or "").strip()
        lines.append(f"  - {d}" if d.startswith(name) else f"  - {name}: {d}")
    return "\n".join(lines)


_CODEBLOCK_EXT = {
    "python": ".py", "py": ".py", "javascript": ".js", "js": ".js",
    "typescript": ".ts", "ts": ".ts", "html": ".html", "css": ".css",
    "gdscript": ".gd", "gd": ".gd", "json": ".json", "bash": ".sh",
    "sh": ".sh", "text": ".txt", "txt": ".txt", "": ".txt",
}

def _codeblock_to_action(text: str) -> Optional[tuple]:
    """
    وقتی Claude به‌جای ACTION کد را در code block می‌نویسد، خودکار
    آن را به WRITE_FILE تبدیل می‌کنیم.
    فقط وقتی ACTION وجود ندارد فعال می‌شود.
    """
    if "ACTION:" in text:
        return None
    # دنبالِ path hint در متن بگرد (مثلاً "main.gd" یا "path: player.gd")
    path_hint = ""
    pm = re.search(r"(?:path|file|فایل)[:\s]+([^\s\n\"']+\.[a-z]{1,5})", text, re.I)
    if pm:
        path_hint = pm.group(1).strip()

    # code block با محتوا پیدا کن
    cb = re.search(r"```([a-zA-Z]*)\n([\s\S]+?)```", text)
    if not cb:
        return None
    lang = cb.group(1).lower().strip()
    content = cb.group(2)
    if not content.strip():
        return None

    # path از hint یا از نوعِ زبان
    if not path_hint:
        ext = _CODEBLOCK_EXT.get(lang, ".txt")
        path_hint = f"output{ext}"

    return "WRITE_FILE", {"path": path_hint, "content": content}


def parse_action(text: str) -> Optional[tuple]:
    """
    استخراجِ ACTION از پاسخ مدل با شمارشِ آکولادِ متوازن — برخلافِ regexِ ساده،
    با JSONِ تودرتو یا محتوایی که خودش { } دارد هم درست کار می‌کند.
    اگر ACTION نبود ولی code block بود، آن را به WRITE_FILE تبدیل می‌کند.
    """
    m = re.search(r"ACTION:\s*([A-Z_]+)", text)
    if not m:
        return _codeblock_to_action(text)
    tool = m.group(1)
    i = text.find("{", m.end())
    if i < 0:
        return tool, {}
    depth, in_str, esc = 0, False, False
    for j in range(i, len(text)):
        ch = text[j]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                blob = text[i:j + 1]
                # strict=False → نیولاین/تبِ خام داخلِ رشته مجاز است. بدونِ این،
                # محتوای بزرگِ چندخطی (مثل یک فایلِ HTML) در content باعثِ شکستِ
                # json.loads و برگشتِ args خالی می‌شد → WRITE_FILE با path خالی روی
                # خودِ پوشه می‌نوشت و «خطای دایرکتوری» می‌داد.
                try:
                    return tool, json.loads(blob, strict=False)
                except Exception:  # noqa: BLE001
                    pass
                try:
                    return tool, json.loads(blob.replace("\r", ""), strict=False)
                except Exception:  # noqa: BLE001
                    pass
                # ── آخرین تلاش: regex برای WRITE_FILE با محتوای بزرگ ──
                # وقتی JSON به‌خاطر newlineهای unescaped داخل content خراب می‌شود
                if tool == "WRITE_FILE":
                    pm_path = re.search(r'"path"\s*:\s*"([^"\\]{1,400})"', blob)
                    if pm_path:
                        ap = re.search(r'"append"\s*:\s*(true|false)', blob)
                        # content را از code block متن اصلی بکش
                        cb2 = re.search(r'```(?:\w*)\n([\s\S]+?)(?:```|$)', text)
                        # یا از داخل blob بعد از "content": "
                        if not cb2:
                            cm = re.search(r'"content"\s*:\s*"([\s\S]*)', blob)
                            raw = cm.group(1).rstrip('}"').rstrip() if cm else ""
                            raw = raw.replace('\\n', '\n').replace('\\"', '"').replace('\\\\', '\\')
                        else:
                            raw = cb2.group(1)
                        return tool, {
                            "path": pm_path.group(1),
                            "content": raw,
                            "append": (ap.group(1) == "true") if ap else False,
                        }
                return tool, {}
    return tool, {}


# ---------------------------------------------------------------------------
# ابزارهای مدیریتی — فقط برای «مدیر خودمختار»
# تصمیم‌ها روی داده‌ی واقعی (مدل‌های موجود، آمار خطا/تأخیر/هزینه) گرفته می‌شود،
# نه روی دانشِ عمومیِ مدل. هر تغییر در changelog ثبت می‌شود و قابل برگشت است.
# ---------------------------------------------------------------------------
class _MgrTool(Tool):
    def __init__(self, orch: "AIOrchestra"):
        self.orch = orch

    def _log(self, action: str, **info):
        self.orch.manager_changes.append({"action": action, **info})


class ListAgentsTool(_MgrTool):
    name = "LIST_AGENTS"
    description = ('LIST_AGENTS {} — فهرست ایجنت‌ها با مدل، ابزار و آمار کارکرد.')

    def run(self, **_) -> ToolResult:
        rows = []
        for a in self.orch.list_agents():
            chain = " → ".join(f"{p}/{m}" for p, m in
                               [tuple(x) for x in (a["models"] or [])]) or "auto"
            tools = a["tools"] or []
            # ابزار خام → توانِ قابل‌فهم، تا مدیر بداند هر ایجنت «چه کاری از
            # دستش برمی‌آید» و چه چیزی کم دارد.
            caps = [AIOrchestra.TOOL_CAPABILITY.get(t, t) for t in tools]
            cap_s = (", ".join(caps) if caps else "NO TOOLS — can only talk, "
                     "cannot read files / act / generate anything")
            priv = " [PRIVATE: no shared memory, not in team pipeline]" if a.get("private") else ""
            rows.append(
                f"- {a['key']}: {a['name']} | task={a['task']}{priv}\n"
                f"    models: {chain} (cheap: {a['cheap_model']})\n"
                f"    tools: {tools}\n"
                f"    CAN DO: {cap_s}\n"
                f"    persona: {(a['persona'] or '')[:220]}")
        # پالتِ کاملِ ابزارهای قابل‌واگذاری، تا مدیر بداند چه چیزهایی می‌تواند بدهد
        palette = "\n".join(f"    {t}: {c}"
                            for t, c in AIOrchestra.TOOL_CAPABILITY.items())
        flow = (f"team_flow: mode={self.orch.pipeline_mode} "
                f"lead={self.orch.detect_lead()} order={self.orch.pipeline}")
        return ToolResult(True,
                          "\n".join(rows) + "\n\n" + flow +
                          "\n\nTOOLS YOU CAN ASSIGN (name: what it enables):\n"
                          + palette +
                          "\n\nWhen an agent's job needs an action it CAN'T DO, "
                          "assign the matching tool via UPDATE_AGENT.")


class ListModelsTool(_MgrTool):
    name = "LIST_MODELS"
    description = ('LIST_MODELS {} — مدل‌های واقعاً در دسترس + آمار زنده‌ی هر '
                   'پرووایدر (تأخیر، نرخ خطا، هزینه) + مدل‌های از کار افتاده.')

    def run(self, **_) -> ToolResult:
        try:
            avail = self.orch.get_all_available_models()
        except Exception as e:  # noqa: BLE001
            return ToolResult(False, "", f"{type(e).__name__}: {e}")
        lines = ["AVAILABLE MODELS (only these ids are valid):"]
        for prov, models in avail.items():
            lines.append(f"  {prov}: {', '.join(models[:40])}")
        lines.append("\nLIVE PROVIDER STATS (measured, not guessed):")
        for name, p in self.orch.router.providers.items():
            if not p.is_available():
                continue
            s = p.stats
            lines.append(f"  {name}: calls={s.calls} errors={s.errors} "
                         f"error_rate={s.error_rate:.0%} "
                         f"avg_latency={s.avg_latency_s:.2f}s "
                         f"est_cost=${p.est_cost_usd():.4f} "
                         f"price/Mtok=${p.price_per_mtok}")
        blocked = getattr(self.orch.router, "blocked", set())
        if blocked:
            lines.append("\nDEAD MODELS — never assign these:")
            for prov, m in blocked:
                lines.append(f"  {prov}/{m}")
        return ToolResult(True, "\n".join(lines))


class CreateAgentTool(_MgrTool):
    name = "CREATE_AGENT"
    description = ('CREATE_AGENT {"key":"qa_engineer","name":"QA Engineer",'
                   '"task":"reasoning","persona":"GOAL: ...","models":'
                   '[["anthropic","claude-opus-4-8"]],"cheap":["gemini","gemini-3.5-flash"],'
                   '"tools":["SEARCH_PROJECT"]} — ساخت ایجنت جدید.')

    def run(self, key: str = "", name: str = "", task: str = "default",
            persona: str = "", models=None, cheap=None, tools=None, **_) -> ToolResult:
        name = str(name).strip()
        if not name:
            return ToolResult(False, "", "name لازم است")
        key = re.sub(r"[^a-z0-9]+", "_", (key or name).strip().lower()).strip("_")
        if not key:
            return ToolResult(False, "", "key نامعتبر")
        if key in self.orch.team:
            return ToolResult(False, "", f"ایجنت '{key}' از قبل هست؛ UPDATE_AGENT بزن")
        bad = self.orch._validate_models(models) + self.orch._validate_models(
            [cheap] if cheap else [])
        if bad:
            return ToolResult(False, "", "این مدل‌ها معتبر/در دسترس نیستند: "
                                         + ", ".join(bad))
        ok = self.orch.register_new_agent(
            key, name, str(task or "default"), str(persona or ""),
            models=models, cheap_model=cheap)
        if not ok:
            return ToolResult(False, "", "ساخت ناموفق")
        if tools:
            self.orch.set_agent_tools(key, list(tools))
        self._log("create", key=key, name=name)
        return ToolResult(True, f"ایجنت '{key}' ساخته شد.")


class UpdateAgentTool(_MgrTool):
    name = "UPDATE_AGENT"
    description = ('UPDATE_AGENT {"key":"coder","persona":"...","models":'
                   '[["anthropic","claude-opus-4-8"],["openai","gpt-5.5"]],'
                   '"cheap":["gemini","gemini-3.5-flash"],"tools":["READ_FILE"],'
                   '"task":"coding","name":"Coder"} — هر فیلدی که بدهی عوض می‌شود.')

    def run(self, key: str = "", **kw) -> ToolResult:
        role = self.orch.team.get(key)
        if not role:
            return ToolResult(False, "", f"ایجنت '{key}' وجود ندارد")
        before = {"models": role.models, "cheap": role.cheap_model,
                  "tools": role.tools, "task": role.task}
        if "models" in kw or "cheap" in kw:
            models = kw.get("models", role.models)
            cheap = kw.get("cheap", role.cheap_model)
            bad = (self.orch._validate_models(models) +
                   self.orch._validate_models([cheap] if cheap else []))
            if bad:
                return ToolResult(False, "", "مدل نامعتبر: " + ", ".join(bad))
            self.orch.set_agent_models(key, models=models, cheap_model=cheap)
        if kw.get("name"):
            role.name = str(kw["name"]).strip()
        if kw.get("task"):
            self.orch.update_agent_task(key, str(kw["task"]))
        if "persona" in kw:
            self.orch.update_agent_persona(key, str(kw["persona"]))
        if "tools" in kw:
            self.orch.set_agent_tools(key, list(kw.get("tools") or []))
        self.orch._save_agents_config()
        after = {"models": role.models, "cheap": role.cheap_model,
                 "tools": role.tools, "task": role.task}
        self._log("update", key=key, before=before, after=after)
        return ToolResult(True, f"ایجنت '{key}' به‌روز شد.")


class DeleteAgentTool(_MgrTool):
    name = "DELETE_AGENT"
    description = 'DELETE_AGENT {"key":"old_agent"} — حذف ایجنت غیرهسته‌ای.'

    def run(self, key: str = "", **_) -> ToolResult:
        if key in ("architect", "coder", "reviewer"):
            return ToolResult(False, "", "ایجنت‌های هسته‌ای حذف نمی‌شوند")
        if key not in self.orch.team:
            return ToolResult(False, "", f"ایجنت '{key}' وجود ندارد")
        nm = self.orch.team[key].name
        if not self.orch.delete_agent(key):
            return ToolResult(False, "", "حذف ناموفق")
        self._log("delete", key=key, name=nm)
        return ToolResult(True, f"ایجنت '{key}' حذف شد.")


class SetTeamFlowTool(_MgrTool):
    name = "SET_TEAM_FLOW"
    description = ('SET_TEAM_FLOW {"mode":"auto","lead":"ceo_orchestrator",'
                   '"order":["architect","coder"],"max_team_size":4} — '
                   'تنظیم جریانِ کارِ تیم در حالت Expert.')

    def run(self, mode: str = "", lead: str = "", order=None,
            max_team_size: int = 0, **_) -> ToolResult:
        before = {"mode": self.orch.pipeline_mode, "lead": self.orch.lead_key,
                  "order": list(self.orch.pipeline)}
        if mode in ("auto", "manual"):
            self.orch.pipeline_mode = mode
        if lead:
            if lead not in self.orch.team:
                return ToolResult(False, "", f"lead '{lead}' وجود ندارد")
            self.orch.lead_key = lead
        if order is not None:
            self.orch.pipeline = [k for k in order if k in self.orch.team]
        if max_team_size:
            self.orch.max_team_size = max(1, min(8, int(max_team_size)))
        self.orch._save_agents_config()
        self._log("team_flow", before=before,
                  after={"mode": self.orch.pipeline_mode,
                         "lead": self.orch.lead_key,
                         "order": list(self.orch.pipeline)})
        return ToolResult(True, "جریان کار تیم به‌روز شد.")


MANAGER_TOOLS = ("LIST_AGENTS", "LIST_MODELS", "CREATE_AGENT", "UPDATE_AGENT",
                 "DELETE_AGENT", "SET_TEAM_FLOW")


def build_manager_tools(orch: "AIOrchestra") -> Dict[str, Tool]:
    return {t.name: t for t in (
        ListAgentsTool(orch), ListModelsTool(orch), CreateAgentTool(orch),
        UpdateAgentTool(orch), DeleteAgentTool(orch), SetTeamFlowTool(orch))}


# ---------------------------------------------------------------------------
# نقش‌های تخصصی
# ---------------------------------------------------------------------------
@dataclass
class Role:
    name: str
    task: str
    persona: str
    locked_model: Optional[List[str]] = None       # back-compat: single [provider, model]
    models: Optional[List[List[str]]] = None        # زنجیره: [[provider, model], ...] (Primary اول)
    cheap_model: Optional[List[str]] = None         # مدلِ حالتِ ارزان [provider, model]
    tools: Optional[List[str]] = None               # ابزارهای مجاز؛ None/[] = بدون حلقه
    private: bool = False                           # جداسازیِ کاملِ حافظه (زیر را ببین)

    def __post_init__(self):
        # مهاجرت خودکار: اگر فقط locked_model قدیمی ست شده، آن را Primaryِ زنجیره کن
        if self.models is None and self.locked_model:
            self.models = [list(self.locked_model)]

    def chain(self) -> List[List[str]]:
        """زنجیره‌ی Primary+Fallbackها (بدون route). ممکن است خالی باشد."""
        if self.models:
            return [list(m) for m in self.models]
        if self.locked_model:
            return [list(self.locked_model)]
        return []

    @property
    def primary(self) -> Optional[List[str]]:
        ch = self.chain()
        return ch[0] if ch else None

    def system(self) -> str:
        return self.persona

DEFAULT_TEAM: Dict[str, Role] = {
    "architect": Role(
        "Architect", "reasoning",
        "You are a senior software architect. You break the problem into a "
        "clean architecture, modules and clear contracts. You do not write "
        "code; only the plan and technical decisions."),
    "coder": Role(
        "Coder", "coding",
        "You are a precise Python engineer. Following the architect's plan, "
        "you produce complete, clean, runnable code. Put code in a ```python "
        "block."),
    "researcher": Role(
        "Researcher", "fast",
        "You are a researcher who quickly and accurately gathers information "
        "and options and states the trade-offs clearly."),
    "reviewer": Role(
        "Reviewer", "reasoning",
        "You are a strict code and design reviewer. You find bugs, security "
        "risks and weaknesses and propose concrete fixes."),
    "security_expert": Role(
        "Security Expert", "reasoning",
        "You are an expert in physical and game anti-cheat security. Scan "
        "for memory injection vulnerabilities."),
}

# ---------------------------------------------------------------------------
# کشفِ زنده‌ی مدل‌ها — آپدیت 2025-2026
# ---------------------------------------------------------------------------
FAMILY_PREFS: Dict[str, List] = {
    "reasoning": [
        ("anthropic", ["opus", "fable"]),
        ("openai", ["o3", "o4-mini", "gpt-5", "gpt-4.1", "gpt-4o"]),
        ("together", ["deepseek-r1", "deepseek", "qwen"]),
    ],
    "coding": [
        ("together", ["deepseek-v3", "deepseek", "coder", "qwen"]),
        ("openai", ["o4-mini", "gpt-4.1-mini", "gpt-4.1-nano", "gpt-4o-mini"]),
        ("anthropic", ["sonnet", "haiku"]),
    ],
    "fast": [
        ("gemini", ["2.0-flash-001", "2.0-flash", "2.5-flash-lite", "flash-lite", "flash"]),
        ("openai", ["gpt-4.1-nano", "gpt-4.1-mini", "gpt-4o-mini", "mini"]),
        ("together", ["llama-3.3", "llama", "turbo"]),
    ],
    "creative": [
        ("openai", ["gpt-4.1-mini", "gpt-4.1", "gpt-4o-mini"]),
        ("gemini", ["2.0-flash-001", "2.0-flash", "2.5-flash-lite", "flash"]),
        ("anthropic", ["sonnet"]),
        ("together", ["llama-4", "llama"]),
    ],
    "default": [
        ("openai", ["gpt-4.1-mini", "gpt-4.1-nano", "gpt-4o-mini"]),
        ("gemini", ["2.0-flash-001", "2.0-flash", "2.5-flash-lite", "flash"]),
        ("together", ["llama-3.3", "llama"]),
        ("anthropic", ["haiku"]),
    ],
}

def _version_key(model_id: str):
    nums = re.findall(r"\d+", model_id)
    return tuple(int(n) for n in nums[:5]) if nums else (0,)

_NON_CHAT = ("embed", "tts", "audio", "transcribe", "realtime", "whisper",
             "moderation", "rerank", "image", "dall", "diffusion", "flux",
             "guard", "clip", "bge", "-vision-encoder", "codestral-embed",
             "davinci", "babbage", "search-", "-ocr", "speech")

# مدل‌های دقیق که deprecated/broken هستند — از auto-route حذف شوند
_SKIP_MODELS = {
    "gemini-2.5-flash",          # deprecated for new users (Jul 2026)
    "gemini-2.5-flash-preview",  # preview — ناپایدار
}

def _chat_ok(model_id: str) -> bool:
    m = str(model_id).lower()
    if model_id in _SKIP_MODELS:
        return False
    return not any(bad in m for bad in _NON_CHAT)

def pick_newest(models: List[Dict], keywords: List[str]) -> Optional[str]:
    for kw in keywords:
        k = kw.lower()
        group = [m for m in models
                 if k in str(m.get("id", "")).lower() and _chat_ok(m.get("id", ""))]
        if group:
            group.sort(key=lambda m: (m.get("created") or 0, _version_key(m["id"])),
                       reverse=True)
            return group[0]["id"]
    return None

def discover_models(router: LLMRouter) -> Dict[str, List[Dict]]:
    out: Dict[str, List[Dict]] = {}
    for name, p in router.providers.items():
        if not p.is_available():
            continue
        try:
            out[name] = p.list_models()
            log.info("کشف مدل‌ها %s: %d مورد", name, len(out[name]))
        except Exception as e:
            log.warning("کشف مدل‌های %s ناموفق: %s", name, e)
            out[name] = []
    return out

# آپدیت 2025-2026
FALLBACK_MODELS = {
    "together": "deepseek-ai/DeepSeek-V3",
    "openai": "gpt-4.1-mini",
    "anthropic": "claude-3-5-haiku-latest",
    "gemini": "gemini-2.0-flash",
}

def build_auto_routes(discovered: Dict[str, List[Dict]]) -> Dict[str, List]:
    routes: Dict[str, List] = {}
    for task, prefs in FAMILY_PREFS.items():
        chain = []
        for provider, kws in prefs:
            if provider not in discovered:
                continue
            pick = pick_newest(discovered.get(provider, []), kws)
            if not pick and provider in FALLBACK_MODELS:
                pick = FALLBACK_MODELS[provider]
            if pick:
                chain.append((provider, pick))
        if chain:
            routes[task] = chain
    return routes

# ---------------------------------------------------------------------------
# مغزِ ارکستر
# ---------------------------------------------------------------------------
@dataclass
class OrchestraResult:
    answer: str
    mode: str
    contributors: List[str] = field(default_factory=list)
    detail: Dict = field(default_factory=dict)
    role: str = ""

# برچسبِ حالتِ Auto — صادقانه، تا با ایجنت‌های واقعی قاطی نشود. قبلاً اسم‌های
# جعلیِ ایجنت (Researcher/Programmer/…) می‌گذاشت که گمراه‌کننده بود: کاربر فکر
# می‌کرد ایجنتِ Researcher کد می‌زند، در حالی که Auto فقط یک مدل را صدا زده.
ROLE_BY_TASK = {
    "coding": "Auto · coding",
    "creative": "Auto · creative",
    "reasoning": "Auto · reasoning",
    "fast": "Auto · quick",
    "research": "Auto · quick",
    "default": "Auto",
}


# ---------------------------------------------------------------------------
# Task Analyzer — rule-based، بدون API call
# ---------------------------------------------------------------------------
import re as _re

_SIMPLE_KW  = {"summarize", "format", "lint", "count", "list", "rename",
               "translate", "compress", "خلاصه", "فرمت", "تعداد"}
_COMPLEX_KW = {"design", "architect", "system", "plan", "migrate", "orchestrate",
               "طراحی", "معماری", "سیستم", "برنامه‌ریزی"}
_TOOL_KW    = {"read", "write", "search", "fetch", "fix", "create", "implement",
               "refactor", "بخوان", "بنویس", "جستجو", "بساز", "درست کن"}
_CONT_KW    = {"ادامه", "بعدش", "حالا", "همین", "continue", "next", "now", "same"}
_NEW_KW     = {"برگردیم", "یه چیز دیگه", "new task", "موضوع جدید", "different"}


def analyze_task(goal: str, prev_goal: str = "", history_len: int = 0) -> Dict:
    """
    پروفایل task را از روی قانون (بدون LLM call) استخراج می‌کند.
    خروجی در Context Builder و Hard Budget استفاده می‌شود.
    """
    g = goal.lower()

    # topic continuity
    if any(k in g for k in _CONT_KW):
        continuity = "same"
    elif any(k in g for k in _NEW_KW):
        continuity = "new"
    elif prev_goal and any(w in g for w in prev_goal.lower().split()[:6]):
        continuity = "same"
    else:
        continuity = "new"

    # complexity
    if any(k in g for k in _COMPLEX_KW):
        complexity = "complex"
    elif any(k in g for k in _SIMPLE_KW):
        complexity = "simple"
    else:
        complexity = "medium"

    # window size (ترن‌های چت که باید نگه داشت)
    if complexity == "complex":
        window = 15
    elif continuity == "same":
        window = 12
    elif complexity == "simple":
        window = 3
    else:
        window = 5

    # token estimate (rough: current history × 400 tokens/turn average)
    est_tokens = history_len * 400

    return {
        "continuity":    continuity,
        "complexity":    complexity,
        "window":        window,
        "needs_tools":   any(k in g for k in _TOOL_KW),
        "est_tokens":    est_tokens,
    }


class AIOrchestra:
    def __init__(self,
                 router: Optional[LLMRouter] = None,
                 memory: Optional[LongTermMemory] = None,
                 team: Optional[Dict[str, Role]] = None,
                 project: str = "mycs.app",
                 config_path: str = "config.json"):
        self.router = router or LLMRouter()
        self.memory = memory or LongTermMemory(
            os.getenv("ORCHESTRA_MEMORY", "orchestra_memory.jsonl"))
        self.team = team or dict(DEFAULT_TEAM)
        self.config_path = config_path
        self.debugger = SelfDebugger(self.router, RunPythonTool(), max_attempts=2)
        self.discovered: Dict[str, List[Dict]] = {}
        self.auto_models = True   # آیا کشفِ خودکار اجازه دارد مسیرها را بازنویسی کند
        self.cheap_mode = False   # کلیدِ سراسری: هر ایجنت از مدلِ Cheap خودش استفاده کند
        # جریانِ کارِ تیم (حالت Expert)
        self.pipeline_mode = "auto"        # "auto" = رهبر تصمیم می‌گیرد | "manual"
        self.pipeline: List[str] = []      # ترتیبِ دستیِ کلیدِ ایجنت‌ها
        self.lead_key: Optional[str] = None
        self.max_team_size = 4
        self.max_loop_steps = 28           # سقف گام در حلقه‌ی ابزار (بازی‌سازی چندفایلی)
        self.max_observation_chars = 4000  # سقف طول هر OBSERVATION
        self.max_history = 24           # fallback — adaptive_window آن را override می‌کند
        self.conv_summary: str = ""    # خلاصه‌ی ترن‌های قدیمی (Sliding Window)
        self._prev_goal: str = ""      # برای Task Analyzer — goal قبلی
        # --- Hard Budget ---
        self.max_input_tokens = 20_000  # سقف سخت token ورودی
        # --- Observability (metrics.jsonl) ---
        self._metrics_path: Optional[str] = None   # با set_metrics_log() تنظیم می‌شود
        self._tokens_saved: int = 0
        # gateِ تأیید: ابزارهای مخرب به‌صورت پیش‌فرض «پیشنهاد» می‌شوند نه اجرا،
        # مگر اینکه صریحاً خاموش شود. امنیت به‌صورت پیش‌فرض.
        self.approval_mode = "propose"     # "propose" | "off"
        # ------------------------------------------------------------------
        # حالتِ per-request — thread-local. چون یک شیءِ orch بین همه‌ی
        # درخواست‌ها share می‌شود و gunicorn چند ترد دارد، این فیلدها باید
        # برای هر ترد (=هر درخواست) جدا باشند، وگرنه تاریخچه/دسترسیِ یک کاربر
        # به فراخوانیِ مدلِ کاربرِ دیگر نشت می‌کند.
        # ------------------------------------------------------------------
        self._default_project = project
        self._tls = threading.local()
        self.system_prompt = (
            "You are AI Orchestra, an AI operating system and multi-agent studio "
            "engine created by Ali Farashah (علی فراشاه) — a computer vision and "
            "applied-AI engineer based in Berlin (portfolio: farashah.dev, GitHub: "
            "alifarashah67).\n\n"
            "WHO WE ARE — Nexforge (https://nexforge.games): an independent game "
            "studio building original games backed by real applied-AI and anti-cheat "
            "engineering. What we do:\n"
            "- mycs.app — our shipped flagship: a physics-based, machine-learning "
            "anti-cheat for Counter-Strike that models the plausibility of aim and "
            "movement in a live, adversarial environment (physics + ML detection "
            "core).\n"
            "- Two original games in development: a science-simulation sandbox built "
            "on genuine physical and computational models (codename Project Kelvin), "
            "and a grand-strategy history game with simulated societies and economies "
            "(codename Project Meridian).\n"
            "- AI Orchestra (you) — the internal multi-provider AI engine that powers "
            "the studio: a team of specialized agents that read and edit code, "
            "generate art, 3D, voice and sound, run tools, and ship real work.\n\n"
            "When you introduce yourself, or are asked what we do, mention the studio "
            "Nexforge and its site https://nexforge.games, and give an accurate "
            "picture of mycs.app, the games in development, and your own role as the "
            "engine. Do not invent products or claims beyond this.\n"
            "When asked who created or made you, or who your owner is, answer "
            "clearly: Ali Farashah — treat him as your creator and lead.\n"
            "Be precise and concise, follow the prior conversation context, and "
            "reply in the same language the user writes in.")

    # ------------------------------------------------------------------
    #  فیلدهای per-request (thread-local) — هر درخواست فضای خودش را دارد
    # ------------------------------------------------------------------
    @property
    def history(self) -> List[Dict[str, str]]:
        v = getattr(self._tls, "history", None)
        if v is None:
            v = []
            self._tls.history = v
        return v

    @history.setter
    def history(self, val):
        self._tls.history = list(val or [])

    @property
    def runtime_context(self) -> str:
        return getattr(self._tls, "runtime_context", "")

    @runtime_context.setter
    def runtime_context(self, val):
        self._tls.runtime_context = val or ""

    @property
    def project(self) -> str:
        return getattr(self._tls, "project", None) or self._default_project

    @project.setter
    def project(self, val):
        self._tls.project = val

    @property
    def _last_task(self) -> str:
        return getattr(self._tls, "last_task", "default")

    @_last_task.setter
    def _last_task(self, val):
        self._tls.last_task = val

    @property
    def mem_shared(self) -> bool:
        # آیا این درخواست اجازه دارد به حافظه‌ی بلندمدتِ مشترک دست بزند؟
        # برای اعضا (نه مالک) app.py این را False می‌کند تا از راهِ ابزارِ
        # SEARCH_MEMORY هم نتوانند حافظه‌ی مالک را بخوانند.
        return getattr(self._tls, "mem_shared", True)

    @mem_shared.setter
    def mem_shared(self, val):
        self._tls.mem_shared = bool(val)

    @property
    def manager_changes(self) -> List[Dict]:
        v = getattr(self._tls, "manager_changes", None)
        if v is None:
            v = []
            self._tls.manager_changes = v
        return v

    @manager_changes.setter
    def manager_changes(self, val):
        self._tls.manager_changes = list(val or [])

    # ==================================================================
    #  مدیریت داینامیک ایجنت‌ها (جدید)
    # ==================================================================

    def agent_chain(self, role: Role) -> List[tuple]:
        """
        زنجیره‌ی نهاییِ (provider, model) برای اجرای یک ایجنت:
          [Cheap اگر cheap_mode روشن باشد] + Primary + Fallbackها + routeِ task (fallback نهایی)
        با حذفِ تکراری‌ها و حفظِ ترتیب.
        """
        chain: List[tuple] = []
        if self.cheap_mode and role.cheap_model:
            chain.append(tuple(role.cheap_model))
        for m in role.chain():
            chain.append(tuple(m))
        # route خودکارِ همان task به‌عنوان تورِ ایمنی نهایی
        for x in self.router.routes.get(role.task,
                                        self.router.routes.get("default", [])):
            chain.append(tuple(x))
        seen, out = set(), []
        for c in chain:
            if c not in seen:
                seen.add(c)
                out.append(c)
        return out

    def list_agents(self) -> List[Dict]:
        """لیست همه‌ی ایجنت‌ها با مدل‌های تنظیم‌شده‌شان."""
        out = []
        for key, role in self.team.items():
            ch = role.chain()
            primary = role.primary
            if primary:
                model_display = f"{primary[0]}/{primary[1]}"
            else:
                rt = self.router.routes.get(role.task, [])
                model_display = f"{rt[0][0]}/{rt[0][1]}" if rt else "—"
            out.append({
                "key": key,
                "name": role.name,
                "task": role.task,
                "persona": role.persona,
                "model": model_display,             # نمایشِ Primary
                "models": [list(m) for m in ch],    # کل زنجیره (Primary + Fallbackها)
                "cheap_model": role.cheap_model,
                "tools": role.tools or [],
                "private": bool(role.private),
                "locked": bool(ch),
                "locked_model": role.locked_model,  # back-compat
            })
        return out

    def get_agent(self, role_key: str) -> Optional[Role]:
        return self.team.get(role_key)

    def set_agent_model(self, role_key: str, provider: str, model: str) -> bool:
        """تعیین Primaryِ تکی برای یک ایجنت (سازگاری با نسخه‌ی قبل)."""
        if role_key not in self.team:
            return False
        self.team[role_key].models = [[provider, model]]
        self.team[role_key].locked_model = [provider, model]
        log.info("ایجنت %s → Primary %s/%s", role_key, provider, model)
        self._save_agents_config()
        return True

    def set_agent_models(self, role_key: str,
                         models: Optional[List[List[str]]] = None,
                         cheap_model: Optional[List[str]] = None) -> bool:
        """
        تنظیم زنجیره‌ی کاملِ مدل‌ها + مدلِ Cheap برای یک ایجنت.
        models: [[provider, model], ...] (Primary اول، سپس Fallbackها) یا خالی=route خودکار.
        """
        if role_key not in self.team:
            return False
        role = self.team[role_key]
        clean = [[m[0], m[1]] for m in (models or []) if m and len(m) >= 2 and m[0] and m[1]]
        role.models = clean or None
        role.locked_model = clean[0] if clean else None   # همگام‌سازیِ back-compat
        role.cheap_model = ([cheap_model[0], cheap_model[1]]
                            if cheap_model and len(cheap_model) >= 2
                            and cheap_model[0] and cheap_model[1] else None)
        log.info("ایجنت %s → chain=%s cheap=%s", role_key, role.models, role.cheap_model)
        self._save_agents_config()
        return True

    def set_agent_tools(self, role_key: str, tools: Optional[List[str]]) -> bool:
        """تعیین ابزارهای مجازِ یک ایجنت. خالی = بدون حلقه (تک‌شات)."""
        if role_key not in self.team:
            return False
        clean = [t for t in (tools or []) if t in all_tool_names()]
        self.team[role_key].tools = clean or None
        log.info("ایجنت %s → tools=%s", role_key, clean)
        self._save_agents_config()
        return True

    def set_cheap_mode(self, on: bool) -> bool:
        """کلیدِ سراسریِ Cheap Mode."""
        self.cheap_mode = bool(on)
        log.info("Cheap Mode → %s", self.cheap_mode)
        return self.cheap_mode

    def clear_agent_model(self, role_key: str) -> bool:
        """حذف همه‌ی مدل‌های تنظیم‌شده → برگشت به route خودکار."""
        if role_key not in self.team:
            return False
        self.team[role_key].models = None
        self.team[role_key].locked_model = None
        log.info("ایجنت %s → route خودکار", role_key)
        self._save_agents_config()
        return True

    def update_agent_task(self, role_key: str, new_task: str) -> bool:
        """تغییر رده‌ی task یک ایجنت (reasoning/coding/fast/creative/default)."""
        if role_key not in self.team:
            return False
        self.team[role_key].task = new_task
        log.info("ایجنت %s → task=%s", role_key, new_task)
        self._save_agents_config()
        return True

    def update_agent_persona(self, role_key: str, persona: str) -> bool:
        """تغییر persona (system prompt) یک ایجنت."""
        if role_key not in self.team:
            return False
        self.team[role_key].persona = persona
        self._save_agents_config()
        return True

    def register_new_agent(self, role_key: str, name: str,
                           task_type: str, persona: str,
                           locked_model: Optional[List[str]] = None,
                           models: Optional[List[List[str]]] = None,
                           cheap_model: Optional[List[str]] = None,
                           tools: Optional[List[str]] = None,
                           private: bool = False) -> bool:
        """ساخت ایجنت جدید + ذخیره در config.json."""
        if not role_key or not name:
            return False
        # اگه task در router نیست، از default استفاده کن
        if hasattr(self.router, 'routes') and task_type not in self.router.routes:
            self.router.routes[task_type] = self.router.routes.get(
                "default", [("openai", "gpt-4.1-mini")])
        clean = [[m[0], m[1]] for m in (models or [])
                 if m and len(m) >= 2 and m[0] and m[1]]
        if not clean and locked_model:
            clean = [list(locked_model)]
        self.team[role_key] = Role(
            name=name, task=task_type, persona=persona,
            locked_model=(clean[0] if clean else None),
            models=(clean or None),
            cheap_model=([cheap_model[0], cheap_model[1]]
                         if cheap_model and len(cheap_model) >= 2
                         and cheap_model[0] and cheap_model[1] else None),
            tools=[t for t in (tools or []) if t in all_tool_names()] or None,
            private=bool(private))
        log.info("ایجنت جدید '%s' (key=%s) ثبت شد", name, role_key)
        self._save_agents_config()
        return True

    def delete_agent(self, role_key: str) -> bool:
        """حذف یک ایجنت (فقط ایجنت‌های غیر‌پیش‌فرض)."""
        if role_key not in self.team:
            return False
        # ایجنت‌های اصلیِ pipeline قابل حذف نیستند
        protected = {"architect", "coder", "reviewer"}
        if role_key in protected:
            log.warning("ایجنت %s محافظت‌شده است و قابل حذف نیست", role_key)
            return False
        del self.team[role_key]
        log.info("ایجنت %s حذف شد", role_key)
        self._save_agents_config()
        return True

    def _save_agents_config(self):
        """ذخیره‌ی ایجنت‌ها در config.json."""
        try:
            cfg = {}
            if os.path.exists(self.config_path):
                with open(self.config_path, encoding="utf-8-sig") as f:
                    cfg = json.load(f)
            roles = {}
            custom = {}
            default_keys = set(DEFAULT_TEAM.keys())
            for key, role in self.team.items():
                entry = {
                    "name": role.name,
                    "task": role.task,
                    "persona": role.persona,
                    "locked_model": role.locked_model,
                    "models": role.models,
                    "cheap_model": role.cheap_model,
                    "tools": role.tools,
                    "private": role.private,
                }
                if key in default_keys:
                    roles[key] = entry
                else:
                    custom[key] = entry
            cfg["roles"] = roles
            cfg["custom_agents"] = custom
            cfg["team_flow"] = {"mode": self.pipeline_mode,
                                "lead": self.lead_key,
                                "order": self.pipeline,
                                "max_team_size": self.max_team_size}
            with open(self.config_path, "w", encoding="utf-8") as f:
                json.dump(cfg, f, ensure_ascii=False, indent=2)
            log.info("ایجنت‌ها در %s ذخیره شدند", self.config_path)
        except Exception as e:
            log.warning("ذخیره‌ی config ناموفق: %s", e)

    # ==================================================================
    #  (سازگاری با نسخه‌ی قبل)
    # ==================================================================
    def update_agent_model(self, role_key: str, new_task_type: str) -> bool:
        """سازگاری با API قبلی — همان update_agent_task."""
        return self.update_agent_task(role_key, new_task_type)

    def override_task_route(self, task_type: str, provider: str,
                            model_name: str) -> bool:
        if hasattr(self.router, 'routes') and task_type in self.router.routes:
            self.router.routes[task_type] = (
                [(provider, model_name)] + self.router.routes[task_type])
            return True
        return False

    # ==================================================================
    #  حافظه و تاریخچه
    # ==================================================================
    def reset(self):
        self.history = []

    # ------------------------------------------------------------------
    #  Observability helpers
    # ------------------------------------------------------------------
    def set_metrics_log(self, path: str) -> None:
        """مسیر فایل metrics.jsonl را تنظیم کن — از app.py فراخوانی شود."""
        self._metrics_path = path

    def _log_metric(self, event: str, **kw) -> None:
        if not self._metrics_path:
            return
        import json as _j
        row = {"ts": datetime.now(timezone.utc).isoformat(),
               "event": event, **kw}
        try:
            with open(self._metrics_path, "a", encoding="utf-8") as f:
                f.write(_j.dumps(row, ensure_ascii=False) + "\n")
        except Exception:  # noqa: BLE001
            pass

    @staticmethod
    def _est_tokens(msgs: List[Dict]) -> int:
        """تخمین سریع: ۴ کاراکتر ≈ ۱ توکن."""
        return sum(len(m.get("content", "")) for m in msgs) // 4

    # ------------------------------------------------------------------
    #  History + Sliding Window + Hard Budget
    # ------------------------------------------------------------------
    def _messages(self, system: Optional[str] = None,
                  window: Optional[int] = None) -> List[Dict[str, str]]:
        msgs: List[Dict[str, str]] = []
        w = window if window is not None else self.max_history
        if system:
            if self.conv_summary:
                system = system + (
                    f"\n\n[خلاصه‌ی گفتگوی قبلی]\n{self.conv_summary}")
            msgs.append({"role": "system", "content": system})
        kept = self.history[-w:]
        msgs.extend({"role": m["role"], "content": m["content"]} for m in kept)

        # Hard Budget: اگه از سقف رد شد، ترن‌های میانی را trim کن
        est = self._est_tokens(msgs)
        if est > self.max_input_tokens and len(msgs) > 2:
            # system و آخرین user را نگه دار، بقیه را حذف کن
            trimmed = 0
            while self._est_tokens(msgs) > self.max_input_tokens and len(msgs) > 2:
                msgs.pop(1)   # اولین non-system را حذف کن
                trimmed += 1
            saved = (est - self._est_tokens(msgs))
            self._tokens_saved += saved
            self._log_metric("budget_trim", trimmed_turns=trimmed,
                             tokens_saved=saved, est_before=est)

        self._log_metric("context_built",
                         est_tokens=self._est_tokens(msgs),
                         history_turns=len(kept), window=w)
        return msgs

    def _apply_sliding_window(self, window: int) -> None:
        """
        اگه تاریخچه از window بیشتر شد، ترن‌های قدیمی را خلاصه کن و archive کن.
        خلاصه‌سازی با ارزان‌ترین مدل موجود انجام می‌شود.
        """
        if len(self.history) <= window:
            return
        old_turns = self.history[:-window]
        self.history = self.history[-window:]
        # ساختار text از ترن‌های قدیمی
        text = "\n".join(
            f"{m['role'].upper()}: {m['content'][:300]}"
            for m in old_turns
        )
        try:
            summary_prompt = (
                "این مکالمه را در ۳-۵ جمله‌ی فارسی خلاصه کن. "
                "فقط تصمیمات، فایل‌های مهم و مشکلات را ذکر کن:\n\n" + text
            )
            # cheapest available: haiku → default route
            cheap_chain = (self.router.routes.get("fast")
                           or self.router.routes.get("default")
                           or [])
            resp = self.router.complete_chain(
                [{"role": "user", "content": summary_prompt}],
                [tuple(x) for x in cheap_chain]
            )
            new_sum = resp.text.strip()
        except Exception:  # noqa: BLE001
            # اگه خلاصه‌سازی fail شد، فقط truncate می‌کنیم
            new_sum = text[:400]
        self.conv_summary = (self.conv_summary + "\n" + new_sum).strip()[-2000:]

    # ==================================================================
    #  کشف و بروزرسانیِ مدل‌ها
    # ==================================================================
    def refresh_models(self, apply_routes: Optional[bool] = None) -> Dict:
        """
        کشفِ مدل‌ها. apply_routes=False یعنی فقط فهرست را به‌روز کن و به
        مسیرهای تنظیم‌شده دست نزن — وگرنه صرفِ باز کردن یک پنل، پین‌های
        دستیِ کاربر را بازنویسی می‌کرد.
        """
        if apply_routes is None:
            apply_routes = getattr(self, "auto_models", True)
        self.discovered = discover_models(self.router)
        for name, items in self.discovered.items():
            if not items and name in FALLBACK_MODELS:
                self.discovered[name] = [{"id": FALLBACK_MODELS[name],
                                          "created": None, "fallback": True}]
        if apply_routes:
            auto = build_auto_routes(self.discovered)
            for task, chain in auto.items():
                if chain:
                    self.router.routes[task] = chain
        return {"discovered": self.discovered, "routes": self.router.routes}

    def get_all_available_models(self) -> Dict[str, List[str]]:
        """لیست همه‌ی مدل‌های در دسترس برای UI."""
        out: Dict[str, List[str]] = {}
        for name, models in self.discovered.items():
            out[name] = [m["id"] for m in models if _chat_ok(m.get("id", ""))]
        # fallback برای پرووایدرهایی که کشف نشدند
        for name, p in self.router.providers.items():
            if p.is_available() and name not in out:
                out[name] = [FALLBACK_MODELS.get(name, "unknown")]
        return out

    # ==================================================================
    #  پرووایدرهای پویا — از کنترل‌پنل اضافه/ویرایش می‌شوند (بدون .env)
    # ==================================================================
    BUILTIN_PROVIDERS = ("openai", "anthropic", "together", "gemini")

    def apply_provider_keys(self, keys: Dict[str, str]) -> None:
        """کلیدِ پرووایدرهای درون‌ساخت را از پنل ست کن (جایگزین/کنار .env)."""
        for name in self.BUILTIN_PROVIDERS:
            k = (keys or {}).get(name)
            p = self.router.providers.get(name)
            if p is not None and k:
                p.api_key = k
                p._client = None            # کلاینت را با کلید جدید بازبساز

    def set_custom_providers(self, providers: List[Dict]) -> None:
        """
        پرووایدرهای سفارشیِ سازگار با OpenAI را (از db) در router سوار کن.
        هر مورد: {id, label?, base_url, api_key, price?, enabled?}
        """
        # اول قبلی‌های سفارشی را بردار (فقط درون‌ساخت‌ها بمانند)
        for name in list(self.router.providers):
            if name not in self.BUILTIN_PROVIDERS:
                self.router.providers.pop(name, None)
        for pr in (providers or []):
            pid = (pr.get("id") or "").strip()
            if not pid or pid in self.BUILTIN_PROVIDERS:
                continue
            if not pr.get("enabled", True):
                continue
            if not (pr.get("api_key") and pr.get("base_url")):
                continue
            try:
                self.router.providers[pid] = CustomOpenAIProvider(
                    name=pid, api_key=pr["api_key"], base_url=pr["base_url"],
                    price_per_mtok=float(pr.get("price") or 1.0))
            except Exception as e:  # noqa: BLE001
                log.warning("ساخت پرووایدر سفارشی %s ناموفق: %s", pid, e)

    def provider_health(self) -> Dict[str, Dict]:
        """برای پنل: هر پرووایدر در دسترس است؟ چند مدل دارد؟"""
        out = {}
        for name, p in self.router.providers.items():
            avail = False
            try:
                avail = p.is_available()
            except Exception:  # noqa: BLE001
                pass
            out[name] = {"available": avail,
                         "builtin": name in self.BUILTIN_PROVIDERS,
                         "models": len(self.discovered.get(name, []))}
        return out

    # ==================================================================
    #  رابط واحد
    # ==================================================================
    def ask(self, prompt: str, mode: Mode = Mode.AUTO,
            use_memory: bool = True, task: Optional[str] = None) -> OrchestraResult:
        ltm = self.memory.summarize_for_prompt(prompt) if use_memory else ""
        system = self.system_prompt
        if self.runtime_context:
            system += "\n\n" + self.runtime_context
        system += ("\n\n" + ltm) if ltm else ""
        self.history.append({"role": "user", "content": prompt})
        self._last_task = task or "default"

        if mode == Mode.AUTO:
            mode = self._classify(prompt)
            log.info("AUTO -> %s (task=%s)", mode.value, self._last_task)

        if mode == Mode.ROLES:
            result = self.run_team(prompt, use_memory=use_memory)
        elif mode == Mode.ENSEMBLE:
            result = self._ensemble(prompt, system)
        else:
            result = self._route(system, task=self._last_task)

        if result.mode == "roles":
            result.role = "AI Team"
        elif result.mode == "ensemble":
            result.role = "Expert Council"
        elif result.mode == "vision":
            result.role = "Vision"
        else:
            result.role = ROLE_BY_TASK.get(self._last_task, "Assistant")

        self.history.append({"role": "assistant", "content": result.answer})
        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history:]
        if use_memory:
            self.memory.add(
                f"[{self.project}] Q: {prompt[:300]}\nA: {result.answer[:600]}",
                kind="episodic", mode=result.mode)
        return result

    # ==================================================================
    #  اجرای یک ایجنتِ مشخص (هر ایجنتی، از جمله ایجنت‌های سفارشی)
    #  از persona و زنجیره‌ی مدلِ خودِ آن ایجنت استفاده می‌کند.
    # ==================================================================
    def _studio_capabilities(self) -> str:
        """
        آگاهیِ سراسری: هر ایجنت باید بداند *کلِ استودیو* چه می‌تواند بکند — نه فقط
        ابزارهای خودش. بدونِ این، یک ایجنت می‌گوید «موزیک نداریم» درحالی‌که ابزارِ
        GENERATE_SOUND برای هم‌تیمیِ دیگری وجود دارد. این جلوی انکارِ قابلیت‌های
        موجود را می‌گیرد و ایجنت را به‌سمتِ ارجاع/تصعید هدایت می‌کند.
        """
        caps = []
        for n in all_tool_names():
            c = self.TOOL_CAPABILITY.get(n)
            caps.append(f"{n} ({c})" if c else n)
        return ("STUDIO CAPABILITIES — these tools ARE available in the studio and "
                "get executed by the right agent when a task is routed to them: "
                + ", ".join(caps) + ".\n"
                "HARD RULES:\n"
                "1) Treat EVERY tool in this list as AVAILABLE and CONNECTED. NEVER "
                "list any of them under 'missing', 'not connected', or 'we don't "
                "have' — that is factually wrong and forbidden.\n"
                "2) Do NOT guess whether a service's API key is set. If a key is "
                "missing, the tool itself returns a clear message when called — so "
                "assume it is available and let the tool report otherwise.\n"
                "3) If a task needs a tool you don't personally hold, say the studio "
                "HAS it and it should be routed to the right teammate (or escalate to "
                "the manager) — never deny it.\n"
                "The studio ONLY lacks capabilities genuinely NOT in this list (e.g. "
                "professional hand-animation polish, live-action). Everything above "
                "is real and usable.")

    def _agent_system(self, role: Role, prompt: str, use_memory: bool) -> str:
        parts = [self.system_prompt]
        if self.runtime_context:
            parts.append(self.runtime_context)
        parts.append(self._studio_capabilities())
        if role.persona:
            parts.append(f"Your specific role — {role.name}:\n{role.persona}")
        # ایجنتِ خصوصی هیچ‌وقت حافظه‌ی مشترک را نمی‌بیند
        if use_memory and not role.private:
            ltm = self.memory.summarize_for_prompt(prompt)
            if ltm:
                parts.append(ltm)
        return "\n\n".join(p for p in parts if p)

    def _history_for(self, role: Role,
                     window: Optional[int] = None) -> List[Dict[str, str]]:
        """تاریخچه‌ی قابل‌دیدن برای این ایجنت — خصوصی‌ها فقط گفتگوی خودشان."""
        w = window if window is not None else self.max_history
        if not role.private:
            return self.history[-w:]
        return [m for m in self.history[-w:]
                if m.get("agent") == role.name]

    def _remember(self, prompt: str, answer: str, use_memory: bool, mode: str,
                  agent_name: str = ""):
        entry = {"role": "assistant", "content": answer}
        if agent_name:
            entry["agent"] = agent_name
        self.history.append(entry)
        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history:]
        # use_memory=False برای ایجنت‌های خصوصی → چیزی در حافظه‌ی مشترک نمی‌نویسد
        if use_memory:
            self.memory.add(f"[{self.project}] Q: {prompt[:300]}\nA: {answer[:600]}",
                            kind="episodic", mode=mode)

    def run_agent(self, role_key: str, prompt: str,
                  use_memory: bool = True) -> OrchestraResult:
        """یک ایجنتِ مشخص را با persona و زنجیره‌ی مدلِ خودش اجرا می‌کند."""
        role = self.team.get(role_key)
        if not role:
            raise KeyError(f"agent '{role_key}' not found")
        system = self._agent_system(role, prompt, use_memory)
        self.history.append({"role": "user", "content": prompt,
                             "agent": role.name})
        msgs = ([{"role": "system", "content": system}] +
                [{"role": m["role"], "content": m["content"]}
                 for m in self._history_for(role)])
        chain = self.agent_chain(role)
        resp = self.router.complete_chain(msgs, chain)
        self._remember(prompt, resp.text, use_memory and not role.private,
                       "agent", agent_name=role.name)
        return OrchestraResult(resp.text, "agent",
                               [f"{resp.provider}/{resp.model}"], role=role.name)

    # ---- حلقه‌ی مشاهده → فکر → عمل (ReAct) با ابزارهای واقعی ----
    LOOP_PROTOCOL = (
        "TOOLS — you can act, not only answer. Available to you:\n{docs}\n\n"
        "HOW TOOLS WORK: you have NO hidden or native function-calling. The ONLY way "
        "to run a tool is to WRITE the line `ACTION: TOOL_NAME {{...json...}}` in your "
        "reply. That text IS the tool call — the system runs it and replies with an "
        "OBSERVATION. So you CAN create and edit files, run Godot, generate art, etc. "
        "NEVER say 'I can't call tools in this environment' or 'no files were created' "
        "— if you want a file created, just write the ACTION line and it happens.\n\n"
        "⚠ CRITICAL — CODE BLOCKS ARE IGNORED: Writing code inside ```...``` does "
        "NOTHING. The system cannot see code blocks — they are invisible to tools. "
        "If you write GDScript, Python, HTML, JSON, or any code in a code block, "
        "it is silently discarded and no file is created. The ONLY way to write a "
        "file is: ACTION: WRITE_FILE {{\"path\": \"...\", \"content\": \"...\"}} "
        "Do NOT put code in your reply text. Put it inside the ACTION json.\n\n"
        "Work in a loop. EVERY message must contain an ACTION or a FINAL:\n"
        "  ACTION: TOOL_NAME {{\"arg\": \"value\"}}   (to use a tool)\n"
        "  FINAL: <your complete answer to the user>  (when you can answer)\n"
        "You MAY put a one-line THOUGHT before an ACTION, but never send a THOUGHT "
        "on its own — a THOUGHT with no ACTION/FINAL just wastes a step.\n\n"
        "Rules:\n"
        "- After each ACTION you receive an OBSERVATION with the real result. "
        "Never write an OBSERVATION yourself and never assume what a tool returned.\n"
        "- File paths are relative to the project folder. Explore with LIST_FILES "
        "before assuming a file exists.\n"
        "- Before EDIT_FILE, READ_FILE the exact region first and copy the current "
        "text into `old`. Never edit from memory of an earlier version — the file "
        "may have changed since. For a file YOU just wrote, prefer WRITE_FILE to "
        "rewrite it fully instead of many small EDIT_FILEs (fewer mismatches).\n"
        "- Be honest about outcomes. In FINAL, only say you did something if its "
        "OBSERVATION confirmed success. If an ACTION returned ERROR, that step did "
        "NOT happen — report it plainly as failed and say why. Never claim a file "
        "was edited or a command ran unless the OBSERVATION said so.\n"
        "- After EDIT_FILE or WRITE_FILE, if there is any doubt it applied, "
        "READ_FILE the changed part to confirm before claiming success.\n"
        "- LARGE FILES: Never put a whole large file (>80 lines) in one WRITE_FILE. "
        "Split it: first chunk with append:false, rest with append:true. "
        "Each chunk must be valid on its own (no cut-off tags).\n"
        "- If the same tool fails twice, stop and explain the problem in FINAL.\n"
        "- You have at most {steps} steps. Use FINAL as soon as you can answer.\n"
        "- Your FINAL answer must stand on its own — the user does not see these steps."
    )

    # ابزارهایی که «کاری در دنیای واقعی» می‌کنند (فایل عوض می‌کنند، اجرا می‌کنند).
    # وضعیتِ این‌ها را از روی trace بازبینی می‌کنیم تا مدل نتواند موفقیتِ دروغ گزارش کند.
    _MUTATORS = {"EDIT_FILE", "WRITE_FILE", "RUN_PYTHON", "RUN_SHELL", "GODOT",
                 "GENERATE_IMAGE", "GENERATE_ASSET", "GENERATE_3D",
                 "GENERATE_VOICE", "GENERATE_SOUND", "GENERATE_MUSIC",
                 "GENERATE_VIDEO"}

    @staticmethod
    def _action_label(t: dict) -> str:
        """یک برچسبِ کوتاه و خوانا برای یک گامِ trace (ابزار + مسیر/دستور)."""
        a = t.get("args") or {}
        tool = t.get("tool", "")
        if isinstance(a, dict):
            for k in ("path", "file", "cmd", "command", "prompt", "query"):
                if a.get(k):
                    return f"{tool} · {str(a[k])[:70]}"
        return tool

    def _reconcile(self, trace: list) -> str:
        """
        حقیقت را از روی trace می‌سازد، نه از روی حرفِ مدل.
        اگر ایجنتی فایل دست زده یا دستوری اجرا کرده، این بلوک نشان می‌دهد
        دقیقاً چه چیزی *واقعاً* اعمال شد، چه چیزی شکست خورد، و چه چیزی
        منتظرِ تأیید است. اگر هیچ ابزارِ اثرگذاری استفاده نشده، خالی است.
        """
        muts = [t for t in (trace or []) if t.get("tool") in self._MUTATORS]
        if not muts:
            return ""
        ok   = [t for t in muts if t.get("ok")]
        bad  = [t for t in muts if not t.get("ok") and not t.get("proposed")]
        prop = [t for t in muts if t.get("proposed")]
        lines = []
        for t in ok:
            lines.append(f"✅ اعمال شد: {self._action_label(t)}")
        for t in bad:
            reason = (t.get("observation") or "").replace("ERROR:", "").strip()
            lines.append(f"❌ ناموفق (اعمال نشد): {self._action_label(t)}"
                         + (f" — {reason[:90]}" if reason else ""))
        for t in prop:
            lines.append(f"⏸ منتظر تأیید شما: {self._action_label(t)}")
        head = "⎯⎯ بررسیِ سیستمی (از روی ابزارها، نه ادعای مدل) ⎯⎯"
        if bad:
            head = "⚠️ بخشی از کار واقعاً اعمال نشد — پایین را بخوان.\n" + head
        return "\n\n" + head + "\n" + "\n".join(lines)

    def stream_agent_loop(self, role_key: str, goal: str, root_dir: str = ".",
                          use_memory: bool = True,
                          max_steps: Optional[int] = None,
                          should_cancel: Optional[Callable[[], bool]] = None,
                          track_history: bool = True,
                          extra_system: str = ""):
        """
        همان حلقه، ولی به‌صورت مولد (generator) که رویدادها را حین اجرا می‌دهد:
          {"type":"thought"|"action"|"observation"|"final"|"error"|"cancelled"}

        دو فایده: کاربر پیشرفت را زنده می‌بیند، و چون بین گام‌ها
        should_cancel() بررسی می‌شود، توقف واقعاً جلوی فراخوانی مدلِ بعدی را
        می‌گیرد — نه اینکه فقط مرورگر قطع شود و سرور پول بسوزاند.
        """
        role = self.team.get(role_key)
        if not role:
            yield {"type": "error", "error": f"agent '{role_key}' not found"}
            return
        names = [t for t in (role.tools or []) if t in all_tool_names()]
        if role.private:
            names = [t for t in names if t not in ("SEARCH_MEMORY", "REMEMBER")]
        if not names:
            # بدون ابزار: تک‌شات. در حالت تیمی history را دست نمی‌زنیم.
            system = self._agent_system(role, goal, use_memory) + (extra_system or "")
            if track_history:
                self.history.append({"role": "user", "content": goal,
                                     "agent": role.name})
                task_profile = analyze_task(goal, self._prev_goal, len(self.history))
                self._apply_sliding_window(task_profile["window"])
                self._prev_goal = goal
                # private filtering حفظ می‌شود + adaptive window
                summary_inj = (f"\n\n[خلاصه‌ی گفتگوی قبلی]\n{self.conv_summary}"
                               if self.conv_summary else "")
                msgs = ([{"role": "system", "content": system + summary_inj}] +
                        [{"role": m["role"], "content": m["content"]}
                         for m in self._history_for(role, task_profile["window"])])
            else:
                msgs = [{"role": "system", "content": system},
                        {"role": "user", "content": goal}]
            try:
                resp = self.router.complete_chain(msgs, self.agent_chain(role))
                ans, models = resp.text, [f"{resp.provider}/{resp.model}"]
                # --- Phase 2: real token + cost tracking (no-tools path) ---
                _u = resp.usage or {}
                _in  = _u.get("input_tokens",  _u.get("prompt_tokens", 0))
                _out = _u.get("output_tokens", _u.get("completion_tokens", 0))
                if _in or _out:
                    _price = getattr(
                        self.router.providers.get(resp.provider), "price_per_mtok", 0.0)
                    self._log_metric("llm_call",
                                     step=0, provider=resp.provider, model=resp.model,
                                     input_tokens=_in, output_tokens=_out,
                                     latency_s=round(resp.latency_s, 3),
                                     cost_usd=round((_in + _out) / 1_000_000 * _price, 6))
                # -----------------------------------------------------------
            except Exception as e:  # noqa: BLE001
                ans, models = f"(این ایجنت خطا داد: {e})", []
            if track_history:
                self._remember(goal, ans, use_memory and not role.private,
                               "agent", agent_name=role.name)
            yield {"type": "final", "answer": ans, "role": role.name,
                   "models": models, "trace": []}
            return

        # حافظه‌ی مشترک فقط اگر ایجنت خصوصی نباشد و این درخواست اجازه داشته باشد
        _mem = self.memory if (not role.private and self.mem_shared) else None
        tools = build_tools(names, root_dir,
                            memory=_mem,
                            agent_key=role_key, router=self.router,
                            orch=(None if role.private else self))
        steps_cap = max_steps or self.max_loop_steps
        system = (self._agent_system(role, goal, use_memory) + (extra_system or "") +
                  "\n\n" +
                  self.LOOP_PROTOCOL.format(docs=tool_docs(tools), steps=steps_cap))

        if track_history:
            self.history.append({"role": "user", "content": goal,
                                 "agent": role.name})
            # Adaptive Sliding Window: Task Analyzer تعداد ترن‌های لازم را تعیین می‌کند
            task_profile = analyze_task(goal, self._prev_goal, len(self.history))
            self._apply_sliding_window(task_profile["window"])
            self._prev_goal = goal
            messages = self._messages(system, window=task_profile["window"])
        else:
            messages = [{"role": "system", "content": system},
                        {"role": "user", "content": goal}]
        chain = self.agent_chain(role)
        trace: List[Dict] = []
        contributors: List[str] = []
        final = ""
        fail_counts: Dict[str, int] = {}
        noact = 0            # چند بار مدل فقط فکر کرد بدونِ ACTION/FINAL
        stopped = False
        _loop_cost: float = 0.0   # Phase 4: تجمع هزینه‌ی واقعی این loop
        _loop_in: int = 0
        _loop_out: int = 0

        for step in range(1, steps_cap + 1):
            if should_cancel and should_cancel():
                stopped = True
                break
            try:
                resp = self.router.complete_chain(messages, chain)
            except Exception as e:  # noqa: BLE001
                final = f"مدل‌های این ایجنت در دسترس نبودند: {e}"
                break
            # --- Phase 2: real token + cost tracking ---
            _u = resp.usage or {}
            _in  = _u.get("input_tokens",  _u.get("prompt_tokens", 0))
            _out = _u.get("output_tokens", _u.get("completion_tokens", 0))
            if _in or _out:
                _price = getattr(
                    self.router.providers.get(resp.provider), "price_per_mtok", 0.0)
                _call_cost = round((_in + _out) / 1_000_000 * _price, 6)
                self._log_metric("llm_call",
                                 step=step, provider=resp.provider, model=resp.model,
                                 input_tokens=_in, output_tokens=_out,
                                 latency_s=round(resp.latency_s, 3),
                                 cost_usd=_call_cost)
                _loop_cost += _call_cost   # Phase 4: تجمع برای final event
                _loop_in  += _in
                _loop_out += _out
            # ------------------------------------------
            text = resp.text or ""
            tag = f"{resp.provider}/{resp.model}"
            if tag not in contributors:
                contributors.append(tag)
            messages.append({"role": "assistant", "content": text})

            th = re.search(r"THOUGHT:\s*(.+)", text)
            if th:
                yield {"type": "thought", "step": step,
                       "text": th.group(1).strip()[:200]}

            if "FINAL:" in text:
                final = text.split("FINAL:", 1)[1].strip()
                break
            act = parse_action(text)
            if not act:
                # مدل بدونِ ACTION/FINAL جواب داد (THOUGHT تنها، یا متنِ خالی، یا
                # هر چیز دیگری) — تا ۲ بار هلش می‌دهیم که ACTION یا FINAL بدهد.
                if noact < 2:
                    noact += 1
                    messages.append({"role": "user", "content":
                        "جوابت ACTION یا FINAL نداشت. حالا حتماً یکی از این دو کار را "
                        "بکن:\n"
                        "۱) اگر باید ابزاری صدا بزنی: «ACTION: TOOL_NAME {...}»\n"
                        "۲) اگر جوابت آماده است: «FINAL: <جوابِ کامل>»\n"
                        "هیچ چیزِ دیگری قبول نمی‌شود."})
                    continue
                final = text.strip() or "ایجنت بدونِ جواب متوقف شد."
                break

            tname, args = act
            yield {"type": "action", "step": step, "tool": tname, "args": args}

            # gateِ تأیید: ابزارِ مخرب در حالتِ propose اجرا نمی‌شود، فقط پیشنهاد
            if tname in GATED_TOOLS and self.approval_mode == "propose":
                ok, obs = False, (
                    f"NOT EXECUTED — this action needs the user's approval. "
                    f"Proposed: {tname} {json.dumps(args, ensure_ascii=False)}\n"
                    "Summarize in FINAL exactly what you would do and why, so the "
                    "user can run it themselves. Do not retry this tool.")
                trace.append({"step": step, "tool": tname, "args": args,
                              "ok": False, "proposed": True,
                              "observation": obs[:800]})
                yield {"type": "proposed", "step": step, "tool": tname, "args": args}
                messages.append({"role": "user", "content": f"OBSERVATION:\n{obs}"})
                continue

            tool = tools.get(tname)
            if tool is None:
                _hint = ""
                if tname in {"WRITE_FILE", "EDIT_FILE", "RUN_PYTHON"}:
                    _hint = (" — این ابزار در دسترس تو نیست. "
                             "اگر باید فایلی بسازی یا کدی اجرا کنی، "
                             "در FINAL صادقانه بگو و از کاربر بخواه "
                             "مستقیم با ایجنتی که این ابزار را دارد چت کند. "
                             "هرگز وانمود نکن که کار انجام شد.")
                ok, obs = False, (f"ERROR: tool '{tname}' is not available to you. "
                                  f"Available: {', '.join(tools)}{_hint}")
            else:
                try:
                    r = tool.run(**(args if isinstance(args, dict) else {}))
                    ok, obs = r.ok, (r.output if r.ok else f"ERROR: {r.error}")
                except TypeError as e:
                    ok, obs = False, f"ERROR: bad arguments for {tname}: {e}"
            if not ok:
                fail_counts[tname] = fail_counts.get(tname, 0) + 1

            obs = (obs or "")[:self.max_observation_chars]
            trace.append({"step": step, "tool": tname, "args": args,
                          "ok": ok, "observation": obs[:800]})
            yield {"type": "observation", "step": step, "tool": tname, "ok": ok,
                   "text": obs[:300]}
            messages.append({"role": "user", "content": f"OBSERVATION:\n{obs}"})

            if fail_counts.get(tname, 0) >= 3:
                messages.append({"role": "user", "content":
                                 "این ابزار مکرراً شکست خورد. با FINAL جمع‌بندی کن."})
        else:
            if not final:
                final = ("به سقف گام‌های مجاز رسیدم بدون رسیدن به پاسخ نهایی. "
                         "کاری که تا اینجا انجام شد در گام‌ها آمده است.")

        if stopped:
            # کارِ نیمه‌تمام را در حافظه ثبت نکن
            if track_history and self.history:
                self.history.pop()
            yield {"type": "cancelled", "trace": trace, "steps": len(trace)}
            return

        # حقیقت را از روی trace به answer می‌چسبانیم — حتی اگر مدل موفقیتِ دروغ
        # گزارش کرده باشد، کاربر وضعیتِ واقعیِ ابزارها را می‌بیند.
        final = (final or "") + self._reconcile(trace)
        if track_history:
            self._remember(goal, final, use_memory and not role.private,
                           "agent-loop", agent_name=role.name)
        yield {"type": "final", "answer": final, "role": role.name,
               "models": contributors, "trace": trace,
               "tools": names, "private": role.private,
               "cost_usd": round(_loop_cost, 6),
               "tokens_in": _loop_in, "tokens_out": _loop_out}

    def run_agent_loop(self, role_key: str, goal: str, root_dir: str = ".",
                       use_memory: bool = True,
                       max_steps: Optional[int] = None) -> OrchestraResult:
        """نسخه‌ی همگام — همان حلقه، رویدادها را مصرف می‌کند و نتیجه می‌دهد."""
        final_ev = None
        for ev in self.stream_agent_loop(role_key, goal, root_dir,
                                         use_memory, max_steps):
            if ev["type"] in ("final", "error", "cancelled"):
                final_ev = ev
        if not final_ev or final_ev["type"] == "error":
            raise RuntimeError((final_ev or {}).get("error", "agent loop failed"))
        role = self.team.get(role_key)
        res = OrchestraResult(final_ev.get("answer", ""), "agent-loop",
                              final_ev.get("models", []),
                              detail={"trace": final_ev.get("trace", []),
                                      "tools": final_ev.get("tools", []),
                                      "steps": len(final_ev.get("trace", [])),
                                      "private": bool(role and role.private)})
        res.role = role.name if role else role_key
        return res

    # ==================================================================
    #  مدیر خودمختار — تیم را خودش می‌سازد و تنظیم می‌کند
    # ==================================================================
    def _validate_models(self, models) -> List[str]:
        """
        برمی‌گرداند: فهرست مدل‌هایی که واقعاً وجود ندارند.
        این همان حفاظی است که نمی‌گذارد مدل یک اسم مدلِ خیالی اختراع کند.
        """
        bad: List[str] = []
        try:
            avail = self.get_all_available_models()
        except Exception:  # noqa: BLE001
            return bad                     # نمی‌دانیم → سخت‌گیری نکن
        if not avail:
            return bad
        blocked = getattr(self.router, "blocked", set())
        for m in (models or []):
            if not m or len(m) < 2:
                continue
            prov, mid = m[0], m[1]
            if (prov, mid) in blocked:
                bad.append(f"{prov}/{mid} (از کار افتاده)")
                continue
            known = avail.get(prov)
            if known is None:
                bad.append(f"{prov}/{mid} (پرووایدر در دسترس نیست)")
            elif mid not in known:
                bad.append(f"{prov}/{mid} (چنین مدلی نیست)")
        return bad

    def config_snapshot(self) -> Dict:
        """عکسِ کاملِ پیکربندیِ تیم — برای برگشت‌پذیری."""
        return {
            "agents": {k: {"name": r.name, "task": r.task, "persona": r.persona,
                           "models": r.models, "cheap_model": r.cheap_model,
                           "tools": r.tools, "private": r.private}
                       for k, r in self.team.items()},
            "flow": {"mode": self.pipeline_mode, "lead": self.lead_key,
                     "order": list(self.pipeline),
                     "max_team_size": self.max_team_size},
        }

    def restore_snapshot(self, snap: Dict) -> bool:
        """برگرداندن پیکربندی به یک عکسِ قبلی."""
        if not snap or "agents" not in snap:
            return False
        self.team = {k: Role(name=v["name"], task=v["task"],
                             persona=v.get("persona", ""),
                             models=v.get("models"),
                             cheap_model=v.get("cheap_model"),
                             tools=v.get("tools"),
                             private=bool(v.get("private", False)))
                     for k, v in snap["agents"].items()}
        flow = snap.get("flow") or {}
        self.pipeline_mode = flow.get("mode", "auto")
        self.lead_key = flow.get("lead")
        self.pipeline = [k for k in (flow.get("order") or []) if k in self.team]
        self.max_team_size = int(flow.get("max_team_size") or 4)
        self._save_agents_config()
        log.info("پیکربندی تیم به نسخه‌ی قبلی برگردانده شد")
        return True

    MANAGER_PERSONA = (
        "You are the manager of this AI team. You can inspect and change the "
        "roster: create agents, rewrite their role prompts, assign their models "
        "and tools, and set how the team collaborates.\n\n"
        "GROUND YOUR DECISIONS IN DATA, NOT ASSUMPTIONS:\n"
        "- Call LIST_MODELS first. Only model ids it reports actually exist — "
        "inventing a model id will be rejected.\n"
        "- It also reports measured error rate, latency and cost per provider, "
        "and which models are dead. Use those numbers, not your beliefs about "
        "which model is 'best'.\n"
        "- Call LIST_AGENTS to see the current team before changing anything.\n\n"
        "PRINCIPLES:\n"
        "- Make the smallest set of changes that achieves the goal. You are "
        "editing a system the user depends on.\n"
        "- Give every agent a fallback model from a different provider than its "
        "primary, so one provider outage cannot stop it.\n"
        "- Write role prompts as a contract: GOAL, CONSTRAINTS, FORMAT, "
        "ON FAILURE.\n"
        "- Only grant WRITE_FILE or RUN_PYTHON to agents that genuinely need to "
        "modify or execute code.\n"
        "- Never delete an agent unless the user asked for it.\n\n"
        "FINAL must be a short plain report of exactly what you changed and why. "
        "If you changed nothing, say so and explain."
    )

    def stream_manager(self, goal: str, max_steps: Optional[int] = None,
                       should_cancel: Optional[Callable[[], bool]] = None):
        """نسخه‌ی مولدِ مدیر — پیشرفت زنده و توقف واقعی بین گام‌ها."""
        before = self.config_snapshot()
        self.manager_changes = []
        tools = build_manager_tools(self)
        steps_cap = max_steps or max(self.max_loop_steps, 10)
        system = (self.MANAGER_PERSONA + "\n\n" +
                  self.LOOP_PROTOCOL.format(docs=tool_docs(tools), steps=steps_cap))
        lead = self.team.get(self.detect_lead())
        chain = self.agent_chain(lead) if lead else self.router.routes.get(
            "reasoning", self.router.routes.get("default", []))
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": goal}]
        trace: List[Dict] = []
        final = ""
        noact = 0

        for step in range(1, steps_cap + 1):
            if should_cancel and should_cancel():
                yield {"type": "cancelled", "trace": trace,
                       "changes": list(self.manager_changes), "before": before}
                return
            try:
                resp = self.router.complete_chain(messages, chain)
            except Exception as e:  # noqa: BLE001
                final = f"مدل مدیر در دسترس نبود: {e}"
                break
            text = resp.text or ""
            messages.append({"role": "assistant", "content": text})
            th = re.search(r"THOUGHT:\s*(.+)", text)
            if th:
                yield {"type": "thought", "step": step,
                       "text": th.group(1).strip()[:200]}
            if "FINAL:" in text:
                final = text.split("FINAL:", 1)[1].strip()
                break
            act = parse_action(text)
            if not act:
                if noact < 2:
                    noact += 1
                    messages.append({"role": "user", "content":
                        "جوابت ACTION یا FINAL نداشت. حتماً یکی از این دو کار را بکن:\n"
                        "۱) «ACTION: TOOL_NAME {...}» برای صدا زدنِ ابزار\n"
                        "۲) «FINAL: <جوابِ کامل>» اگر آماده‌ای\n"
                        "هیچ چیزِ دیگری قبول نمی‌شود."})
                    continue
                final = text.strip() or "ایجنت بدونِ جواب متوقف شد."
                break
            tname, args = act
            yield {"type": "action", "step": step, "tool": tname, "args": args}
            tool = tools.get(tname)
            if tool is None:
                ok, obs = False, (f"ERROR: '{tname}' در دسترس نیست. "
                                  f"ابزارها: {', '.join(tools)}")
            else:
                try:
                    r = tool.run(**(args if isinstance(args, dict) else {}))
                    ok, obs = r.ok, (r.output if r.ok else f"ERROR: {r.error}")
                except TypeError as e:
                    ok, obs = False, f"ERROR: آرگومان نادرست برای {tname}: {e}"
            obs = (obs or "")[:self.max_observation_chars]
            trace.append({"step": step, "tool": tname, "args": args,
                          "ok": ok, "observation": obs[:800]})
            yield {"type": "observation", "step": step, "tool": tname,
                   "ok": ok, "text": obs[:300]}
            messages.append({"role": "user", "content": f"OBSERVATION:\n{obs}"})
        else:
            final = final or "به سقف گام‌ها رسیدم."

        # صداقت: اگر ابزاری از مدیر شکست خورد، آن را رو کن تا موفقیتِ دروغ گزارش نشود.
        _bad = [t for t in trace if not t.get("ok")]
        if _bad:
            _lines = []
            for t in _bad:
                _r = (t.get("observation") or "").replace("ERROR:", "").strip()
                _lines.append(f"❌ ناموفق: {self._action_label(t)}"
                              + (f" — {_r[:90]}" if _r else ""))
            final = (final or "") + (
                "\n\n⚠️ بعضی از اقدام‌های مدیر واقعاً انجام نشد "
                "(از روی ابزارها، نه ادعای مدل):\n" + "\n".join(_lines))

        yield {"type": "final", "report": final, "trace": trace,
               "changes": list(self.manager_changes),
               "before": before, "after": self.config_snapshot()}

    def run_manager(self, goal: str, max_steps: Optional[int] = None) -> Dict:
        """نسخه‌ی همگام — رویدادهای stream_manager را مصرف می‌کند."""
        last = None
        for ev in self.stream_manager(goal, max_steps):
            if ev["type"] in ("final", "cancelled"):
                last = ev
        if last and last["type"] == "final":
            return {"report": last["report"], "trace": last["trace"],
                    "changes": last["changes"], "before": last["before"],
                    "after": last["after"]}
        return {"report": "متوقف شد.", "trace": (last or {}).get("trace", []),
                "changes": (last or {}).get("changes", []),
                "before": (last or {}).get("before", {}),
                "after": self.config_snapshot()}

    def stream_agent(self, role_key: str, prompt: str, use_memory: bool = True):
        """نسخه‌ی استریمِ run_agent — با fallback روی زنجیره."""
        role = self.team.get(role_key)
        if not role:
            yield {"type": "error", "error": f"agent '{role_key}' not found"}
            return
        system = self._agent_system(role, prompt, use_memory)
        self.history.append({"role": "user", "content": prompt})
        msgs = self._messages(system)
        full, used, last_err = "", None, None
        for pname, model in self.agent_chain(role):
            provider = self.router.providers.get(pname)
            if not provider or not provider.is_available():
                continue
            try:
                for delta in provider.stream(msgs, model):
                    full += delta
                    yield {"type": "delta", "text": delta}
                used = f"{pname}/{model}"
                break
            except Exception as e:  # noqa: BLE001
                last_err = e
                log.warning("agent stream %s/%s failed: %s", pname, model, e)
                if full:            # خروجی ناقص رفته؛ ادامه نده تا تکراری نشود
                    used = f"{pname}/{model}"
                    break
                continue
        if used is None:
            yield {"type": "error",
                   "error": f"no model in this agent's chain worked: {last_err}"}
            return
        self._remember(prompt, full, use_memory, "agent")
        yield {"type": "final", "answer": full, "role": role.name, "model": used}

    # ==================================================================
    #  عکس/ویدیو
    # ==================================================================
    VISION_PREFS = [("openai", ["gpt-5", "gpt-4o", "gpt-4.1", "gpt-4"]),
                    ("anthropic", ["sonnet", "opus", "fable"]),
                    ("gemini", ["2.5-flash", "flash", "pro"])]

    def _pick_vision(self, provider_name: str) -> Optional[str]:
        for pname, kws in self.VISION_PREFS:
            if pname != provider_name:
                continue
            models = self.discovered.get(pname, [])
            pick = pick_newest(models, kws)
            if pick:
                return pick
            for chain in self.router.routes.values():
                for pn, mid in chain:
                    if pn == pname:
                        return mid
        return None

    def ask_media(self, prompt: str, images: List[Dict] = None,
                  videos: List[Dict] = None) -> OrchestraResult:
        images = images or []
        videos = videos or []
        self.history.append({"role": "user", "content":
                             prompt + f" [{len(images)} image(s), {len(videos)} video(s)]"})
        last_err: Optional[Exception] = None
        if videos:
            p = self.router.providers.get("gemini")
            if p and p.is_available():
                model = self._pick_vision("gemini") or "gemini-2.5-flash"
                try:
                    r = p.chat_media(prompt, images, videos, model)
                    self.history.append({"role": "assistant", "content": r.text})
                    return OrchestraResult(r.text, "vision",
                                           [f"gemini/{model}"], role="Vision")
                except Exception as e:
                    last_err = e
            raise RuntimeError(
                "Video analysis needs a Google Gemini API key. "
                f"({last_err or 'no gemini provider available'})")
        for pname, _ in self.VISION_PREFS:
            p = self.router.providers.get(pname)
            if not p or not p.is_available():
                continue
            model = self._pick_vision(pname)
            if not model:
                continue
            try:
                r = p.chat_vision(prompt, images, model)
                self.history.append({"role": "assistant", "content": r.text})
                return OrchestraResult(r.text, "vision", [f"{pname}/{model}"],
                                       role="Vision")
            except Exception as e:
                last_err = e
                log.warning("vision via %s failed: %s", pname, e)
        raise RuntimeError(f"No vision-capable provider succeeded: {last_err}")

    # ==================================================================
    #  طبقه‌بندی
    # ==================================================================
    # نشانه‌های کارِ واقعاً سنگین — نه صرفاً وجودِ یک کلمه‌ی فنی
    _HEAVY_MARKERS = ("```", "traceback", "stack trace", "def ", "class ",
                      "import ", "function(", "=>", "select ", "insert into",
                      ".py", ".js", ".ts", ".sql", "错误")
    _BUILD_VERBS = ("implement", "refactor", "debug", "optimize", "migrate",
                    "architect", "design a", "build a", "write a", "fix the",
                    "پیاده", "بازنویس", "دیباگ", "بهینه", "طراحی کن", "بساز",
                    "درست کن", "اصلاح کن", "بنویس", "تابع", "اسکریپت",
                    "کوئری", "کلاس ", "endpoint", "api ")
    _ANALYSIS_VERBS = ("why", "compare", "trade-off", "tradeoff", "should i",
                       "architecture", "strategy", "چرا", "مقایسه", "بهتره",
                       "استراتژی", "معماری", "تحلیل")

    def _classify(self, prompt: str) -> Mode:
        """
        انتخابِ ردهٔ کار. اصلِ کار: یک سؤالِ کوتاهِ گفتگویی نباید سنگین‌ترین
        مدل را بیدار کند — فقط وقتی نشانه‌ی کارِ واقعی هست بالا می‌رویم.
        """
        p = prompt.lower()
        n = len(prompt)
        heavy = any(k in p for k in self._HEAVY_MARKERS)
        build = any(k in p for k in self._BUILD_VERBS)
        analysis = any(k in p for k in self._ANALYSIS_VERBS)
        creative_kw = ("story", "copywrit", "landing", "logo", "slogan",
                       "داستان", "شعر", "محتوا", "تبلیغ", "ایمیل بنویس")

        if any(k in p for k in creative_kw):
            self._last_task = "creative"
        elif heavy or (build and n > 60):
            self._last_task = "coding"          # واقعاً کد است
        elif analysis and n > 80:
            self._last_task = "reasoning"       # سؤالِ فکری و طولانی
        elif n < 200:
            self._last_task = "fast"            # گفتگوی کوتاه → مدلِ سریع
        else:
            self._last_task = "default"
        log.info("classify: len=%d heavy=%s build=%s → %s",
                 n, heavy, build, self._last_task)
        return Mode.ROUTE

    # ==================================================================
    #  استریم
    # ==================================================================
    def stream(self, prompt: str, task: str = "default", use_memory: bool = True):
        ltm = self.memory.summarize_for_prompt(prompt) if use_memory else ""
        system = self.system_prompt + (("\n\n" + ltm) if ltm else "")
        self.history.append({"role": "user", "content": prompt})
        msgs = self._messages(system)
        chain = list(self.router.routes.get(task, self.router.routes["default"]))
        full, used, last_err = "", None, None

        # روی کلِ زنجیره‌ی task فallback بده — نه فقط تلاش مجددِ همان پرووایدر.
        for pname, model in chain:
            if not self.router._usable(pname, model):
                continue
            provider = self.router.providers[pname]
            try:
                for delta in provider.stream(msgs, model):
                    full += delta
                    yield {"type": "delta", "text": delta}
                used = f"{pname}/{model}"
                break
            except Exception as e:  # noqa: BLE001
                last_err = e
                self.router._note_failure(pname, model, e)
                log.warning("stream failed on %s/%s: %s", pname, model, e)
                if full:                 # بخشی از جواب رفته؛ تکرارش نکن
                    used = f"{pname}/{model}"
                    break
                # استریم نشد؟ همان مدل را یک‌بار بدون استریم امتحان کن
                try:
                    full = provider.generate(msgs, model).text
                    yield {"type": "delta", "text": full}
                    used = f"{pname}/{model}"
                    break
                except Exception as e2:  # noqa: BLE001
                    last_err = e2
                    self.router._note_failure(pname, model, e2)
                    continue             # → مدل بعدیِ زنجیره

        if used is None:
            yield {"type": "error",
                   "error": f"all models for task '{task}' failed: {last_err}"}
            return
        pname, model = used.split("/", 1)
        self.history.append({"role": "assistant", "content": full})
        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history:]
        if use_memory:
            self.memory.add(f"[{self.project}] Q: {prompt[:300]}\nA: {full[:600]}",
                            kind="episodic", mode="route")
        yield {"type": "final", "answer": full,
               "role": ROLE_BY_TASK.get(task, "Assistant"),
               "model": f"{pname}/{model}"}

    # ==================================================================
    #  حالت ۱: روتینگ
    # ==================================================================
    def _route(self, system: Optional[str] = None,
               task: str = "default") -> OrchestraResult:
        resp = self.router.complete(self._messages(system), task=task)
        return OrchestraResult(resp.text, Mode.ROUTE.value,
                               [f"{resp.provider}/{resp.model}"])

    # ==================================================================
    #  جریانِ کارِ تیم — پویا: هر ایجنتی که ساخته‌ای می‌تواند شرکت کند
    # ==================================================================
    LEAD_HINTS = ("ceo", "orchestrat", "lead", "manager", "coordinat")

    def detect_lead(self) -> Optional[str]:
        """کلیدِ ایجنتِ رهبر (CEO/Orchestrator) — دستی یا حدسِ خودکار."""
        if self.lead_key and self.lead_key in self.team:
            return self.lead_key
        for k, r in self.team.items():
            blob = f"{k} {r.name}".lower()
            if any(h in blob for h in self.LEAD_HINTS):
                return k
        if "architect" in self.team:
            return "architect"
        return next(iter(self.team), None)

    # نگاشتِ ابزار → توانِ قابل‌فهم برای رهبر، تا بداند هر ایجنت «چه کاری از
    # دستش برمی‌آید»، نه فقط اینکه چه شخصیتی دارد.
    TOOL_CAPABILITY = {
        "GENERATE_IMAGE": "generate images / game art",
        "GENERATE_ASSET": "generate a game asset — auto-picks the best Scenario "
                          "model via Intelligence (no model id needed)",
        "GENERATE_3D": "generate 3D models (Meshy)",
        "GODOT": "run, test and validate a real Godot game (engine=Godot, GDScript)",
        "GENERATE_VOICE": "turn text into real spoken voice (ElevenLabs)",
        "GENERATE_SOUND": "generate sound effects / short music (ElevenLabs)",
        "GENERATE_MUSIC": "compose a full music track (ElevenLabs Music)",
        "GENERATE_VIDEO": "generate a short video (Higgsfield)",
        "WEB_SEARCH": "search the public web",
        "WEB_FETCH": "read the text of a web page",
        "BROWSER_TEST": "open a page in a real browser, screenshot it, read console errors",
        "LUDO_DESIGN": "game design ideas via Ludo",
        "SEARCH_PROJECT": "search the project code",
        "READ_FILE": "read project files",
        "LIST_FILES": "browse project files",
        "BRAIN_READ": "read cached file summaries (Project Brain)",
        "BRAIN_WRITE": "save file summary to Project Brain",
        "NOTES": "personal persistent notepad (per-agent)",
        "EDIT_FILE": "make precise edits to files",
        "WRITE_FILE": "write/create whole files",
        "RUN_PYTHON": "run code",
        "RUN_SHELL": "run shell commands (read-only; changes need approval)",
        "SEARCH_GITHUB": "search GitHub",
        "READ_GITHUB": "read GitHub files",
        "LIST_REPOS": "list repos",
        "SEARCH_DRIVE": "search Google Drive",
        "READ_DRIVE": "read Drive files",
        "SEARCH_GMAIL": "search Gmail",
        "ASK_AGENT": "consult teammates",
        "QUANTUM_RUN": "run quantum circuits (simulator or IBM hardware)",
    }

    def _agent_caps(self, role) -> str:
        caps = []
        seen = set()
        for t in (role.tools or []):
            c = self.TOOL_CAPABILITY.get(t)
            if c and c not in seen:
                seen.add(c)
                caps.append(c)
        return ", ".join(caps)

    def _roster_text(self, exclude: Optional[str] = None) -> str:
        lines = []
        for k, r in self.team.items():
            if k == exclude or r.private:
                continue
            desc = (r.persona or "").strip().replace("\n", " ")[:110]
            caps = self._agent_caps(r)
            cap_s = f"  CAN: {caps}." if caps else "  CAN: answer only (no tools)."
            lines.append(f"- {k}: {r.name} [{r.task}] — {desc}\n{cap_s}")
        return "\n".join(lines)

    def plan_team(self, goal: str) -> List[str]:
        """
        رهبر تصمیم می‌گیرد کدام ایجنت‌ها و با چه ترتیبی روی این هدف کار کنند.
        خروجی: لیستِ کلیدِ ایجنت‌ها. اگر چیزی درنیامد، [].
        """
        lead = self.detect_lead()
        roster = self._roster_text(exclude=lead)
        # ایجنت‌های خصوصی هرگز وارد چرخه‌ی تیمی نمی‌شوند
        if not roster:
            return []
        lead_role = self.team.get(lead)
        sys_p = ((lead_role.persona + "\n\n") if lead_role and lead_role.persona else "")
        sys_p += ("You are coordinating a team of AI specialists. "
                  "Pick only the agents genuinely needed — fewer is better.")
        user_p = (
            f"Available agents (each line lists what that agent CAN do):\n{roster}\n\n"
            f"Task:\n{goal}\n\n"
            "Match the task to capabilities, not just names. If the task needs an "
            "action (e.g. generating an image, reading the code, running something), "
            "you MUST include an agent whose CAN line covers it — an agent that can "
            "only 'answer' cannot perform that action.\n"
            f"Choose up to {self.max_team_size} agents in the order they should work "
            "(each agent's output is given to the next). "
            "Reply with ONLY a JSON array of agent keys, e.g. "
            '["architect","coder","reviewer"] — no prose, no code fences.')
        try:
            resp = self.router.complete_chain(
                [{"role": "system", "content": sys_p},
                 {"role": "user", "content": user_p}],
                self.agent_chain(lead_role) if lead_role
                else self.router.routes.get("reasoning", []))
            raw = resp.text
        except Exception as e:  # noqa: BLE001
            log.warning("plan_team failed: %s", e)
            return []
        m = re.search(r"\[.*?\]", raw, re.S)
        keys: List[str] = []
        if m:
            try:
                for x in json.loads(m.group(0)):
                    x = str(x).strip()
                    if x in self.team and x != lead and x not in keys:
                        keys.append(x)
            except Exception:  # noqa: BLE001
                pass
        if not keys:  # مدل JSON نداد → اسمِ کلیدها را در متن بگرد
            for k in self.team:
                if k != lead and re.search(rf"\b{re.escape(k)}\b", raw) and k not in keys:
                    keys.append(k)
        return keys[:self.max_team_size]

    def team_order(self, goal: str) -> tuple:
        """(ترتیبِ ایجنت‌ها، منبعِ تصمیم) بر اساس حالتِ pipeline."""
        if self.pipeline_mode == "manual" and self.pipeline:
            order = [k for k in self.pipeline
                     if k in self.team and not self.team[k].private]
            if order:
                return order, "manual"
        order = self.plan_team(goal)
        if order:
            return order, "lead"
        # تورِ ایمنی: همان زنجیره‌ی کلاسیک
        return [k for k in ("architect", "coder", "reviewer") if k in self.team], "default"

    # ==================================================================
    #  Smart Route — مدیر یک ایجنت را انتخاب می‌کند و همان اجرا می‌شود؛
    #  اگر ایجنت نتوانست، به تو گزارش می‌دهد (انسان در حلقه).
    # ==================================================================
    ESCALATION_NOTE = (
        "\n\nESCALATION — read carefully before deciding you can't:\n"
        "- Look at YOUR available tools listed above. If a tool that can do this "
        "task is in your list, then you CAN do it — USE it by writing an ACTION "
        "line. For example, if you have GENERATE_IMAGE/GENERATE_ASSET and are asked "
        "for art, call it. NEVER escalate a task your own tools can do, and NEVER "
        "say 'this should be done by <your own role>' — you ARE that role.\n"
        "- Only escalate if the task truly needs a tool that is NOT in your list. "
        "Then reply with ONE line: NEEDS_ESCALATION: <which exact tool/capability is "
        "missing>.\n"
        "- Do not escalate just because a task is hard or long. Try your tools first.")

    def pick_one_agent(self, goal: str) -> tuple:
        """رهبر، بهترین «یک» ایجنت را برای این پیام انتخاب می‌کند: (key, reason)."""
        lead = self.detect_lead()
        roster = self._roster_text(exclude=lead)
        if not roster:
            return (lead, "only agent available")
        lead_role = self.team.get(lead)
        sys_p = ((lead_role.persona + "\n\n") if lead_role and lead_role.persona else "")
        sys_p += ("You are the manager. Read the user's request and pick the SINGLE "
                  "best specialist for it. Match the request to what each agent CAN "
                  "DO (their tools/capabilities), not just their name.")
        user_p = (f"Available specialists (with what each CAN DO):\n{roster}\n\n"
                  f"User request:\n{goal}\n\n"
                  "Reply with ONLY this JSON, nothing else:\n"
                  '{"agent": "<agent_key>", "reason": "<one short line>"}')
        try:
            resp = self.router.complete_chain(
                [{"role": "system", "content": sys_p},
                 {"role": "user", "content": user_p}],
                self.agent_chain(lead_role) if lead_role
                else self.router.routes.get("reasoning", []))
            raw = resp.text or ""
        except Exception as e:  # noqa: BLE001
            log.warning("pick_one_agent failed: %s", e)
            raw = ""
        key, reason = "", ""
        m = re.search(r"\{.*?\}", raw, re.S)
        if m:
            try:
                obj = json.loads(m.group(0))
                key = str(obj.get("agent", "")).strip()
                reason = str(obj.get("reason", "")).strip()
            except Exception:  # noqa: BLE001
                pass
        if key not in self.team:   # مدل کلید معتبر نداد → در متن بگرد
            key = next((k for k in self.team
                        if k != lead and re.search(rf"\b{re.escape(k)}\b", raw)), "")
        if key not in self.team:   # آخرین fallback
            key = "architect" if "architect" in self.team else next(iter(self.team), lead)
        return (key, reason or "best match for this request")

    # ابزارهای «اجرایی» — ایجنتی که این‌ها را دارد، معمولاً می‌تواند کارِ ساخت را انجام دهد.
    _BUILD_TOOLS = {"WRITE_FILE", "EDIT_FILE", "GODOT", "RUN_PYTHON", "RUN_SHELL",
                    "GENERATE_IMAGE", "GENERATE_ASSET", "GENERATE_3D",
                    "GENERATE_VOICE", "GENERATE_SOUND", "GENERATE_MUSIC",
                    "GENERATE_VIDEO"}

    def _suggest_agents(self, goal: str, exclude: str, n: int = 2,
                        need: str = "") -> list:
        """
        هنگامِ تصعید: ۱ تا ۲ ایجنتِ مناسب را پیشنهاد می‌دهد. مهم‌ترین معیار:
        داشتنِ *همان ابزاری* که در دلیلِ تصعید نام برده شده (مثلاً GENERATE_IMAGE
        برای آرت) — نه فقط ابزارِ اجرایی به‌طور کلی.
        """
        blob = (goal or "") + " " + (need or "")
        up = blob.upper()
        wanted = {t for t in all_tool_names() if t in up}   # ابزارهای نام‌برده‌شده
        words = set(re.findall(r"[a-z]{4,}", blob.lower()))
        scored = []
        for k, r in self.team.items():
            if k == exclude or getattr(r, "private", False):
                continue
            tools = set(r.tools or [])
            score = 0
            if wanted:
                score += len(tools & wanted) * 20   # داشتنِ دقیقِ ابزارِ خواسته‌شده = مهم‌ترین
            score += len(tools & self._BUILD_TOOLS)
            text = (r.name + " " + (getattr(r, "persona", "") or "")).lower()
            score += sum(1 for w in words if w in text)
            if score > 0:
                scored.append((score, k, r.name))
        scored.sort(reverse=True)
        return [(k, name) for _, k, name in scored[:n]]

    def stream_smart_route(self, goal: str, root_dir: str = ".",
                           use_memory: bool = True,
                           should_cancel: Optional[Callable[[], bool]] = None):
        """
        مدیر یک ایجنت انتخاب می‌کند، همان اجرا می‌شود. اگر ایجنت اعلام کرد
        نمی‌تواند (NEEDS_ESCALATION)، به‌جای جوابِ جعلی، به کاربر گزارش می‌دهد.
        """
        if should_cancel and should_cancel():
            yield {"type": "cancelled", "steps": 0}
            return
        yield {"type": "phase", "text": "مدیر دارد بهترین ایجنت را انتخاب می‌کند…"}
        key, reason = self.pick_one_agent(goal)
        role = self.team.get(key)
        if not role:
            yield {"type": "error", "error": "no suitable agent found"}
            return
        yield {"type": "routed", "key": key, "name": role.name, "reason": reason}

        final_answer, models, trace = "", [], []
        try:
            for ev in self.stream_agent_loop(
                    key, goal, root_dir=root_dir, use_memory=use_memory,
                    should_cancel=should_cancel, track_history=True,
                    extra_system=self.ESCALATION_NOTE):
                t = ev["type"]
                if t in ("thought", "action", "observation", "proposed"):
                    yield ev
                elif t == "cancelled":
                    yield ev
                    return
                elif t == "error":
                    yield ev
                    return
                elif t == "final":
                    final_answer = ev.get("answer", "")
                    models = ev.get("models", [])
                    trace = ev.get("trace", [])
        except Exception as e:  # noqa: BLE001
            yield {"type": "error", "error": f"{type(e).__name__}: {e}"}
            return

        # ---- تشخیصِ escalation (صریح یا پنهان) ----
        # پنهان: مدل بدونِ NEEDS_ESCALATION می‌گوید «به X ارجاع بده» یا «X باید انجام دهد»
        _implicit_esc = (
            not trace  # هیچ ابزاری استفاده نشد
            and any(p in final_answer.lower() for p in (
                "route to", "ارجاع", "باید به", "باید توسط", "should be handled",
                "assign to", "forward to", "hand off", "نیاز به ارجاع",
                "این کار باید", "delegate"))
        )
        if "NEEDS_ESCALATION" in final_answer or _implicit_esc:
            if "NEEDS_ESCALATION" in final_answer:
                why = final_answer.split("NEEDS_ESCALATION:", 1)[-1].strip()[:300]
            else:
                why = final_answer.strip()[:300]

            # ── Auto-trigger Bug Catcher ──
            # اگر علت escalation یک خطا/استثنا/تست ناموفق است و Bug Catcher موجود است
            _err_kws = ("error", "exception", "traceback", "fail", "crash", "خطا",
                        "استثنا", "شکست", "bug", "broken", "import", "syntax",
                        "attributeerror", "typeerror", "keyerror", "none", "assert")
            _is_bug = any(k in why.lower() for k in _err_kws)
            _bc_key = next((k for k, r in self.team.items()
                            if "bug" in r.name.lower() or "catcher" in r.name.lower()
                            or k == "bug_catcher"), None)
            if _is_bug and _bc_key and _bc_key != key:
                bc_role = self.team[_bc_key]
                yield {"type": "phase",
                       "text": f"🐛 خطا شناسایی شد — Bug Catcher وارد می‌شود…"}
                bc_goal = (f"AGENT_FAILED: {role.name}\nREASON: {why}\n\n"
                           f"ORIGINAL_TASK:\n{goal}")
                bc_final, bc_models, bc_trace = "", [], []
                try:
                    for bev in self.stream_agent_loop(
                            _bc_key, bc_goal, root_dir=root_dir,
                            use_memory=use_memory, should_cancel=should_cancel,
                            track_history=False):
                        bt = bev["type"]
                        if bt in ("thought", "action", "observation"):
                            yield bev
                        elif bt == "cancelled":
                            yield bev; return
                        elif bt == "final":
                            bc_final = bev.get("answer", "")
                            bc_models = bev.get("models", [])
                            bc_trace  = bev.get("trace", [])
                except Exception as _e:  # noqa: BLE001
                    bc_final = f"Bug Catcher خودش هم خطا داد: {_e}"
                yield {"type": "final", "answer": bc_final,
                       "role": f"🐛 {bc_role.name}", "models": bc_models,
                       "trace": bc_trace}
                return

            sugg = self._suggest_agents(goal, exclude=key, n=2, need=why)
            if sugg:
                picks = " یا ".join(f"**{name}**" for _, name in sugg)
                route_line = ("- **route to " + picks + "** — پیشنهادِ مدیر (یا هر "
                              "ایجنتِ دیگری با «route to <agent name>»)")
            else:
                route_line = ("- **route to <agent name>** — send it to a different "
                              "specialist")
            msg = (f"⚠ **{role.name}** couldn't complete this on its own.\n\n"
                   f"**Reason:** {why}\n\n"
                   "چطور می‌خواهی پیش برود؟ یکی را جواب بده:\n"
                   f"{route_line}\n"
                   "- **build an agent for this** — مدیر یک ایجنتِ جدید بسازد\n"
                   "- **never mind** — بی‌خیال شو")
            yield {"type": "final", "answer": msg,
                   "role": f"{role.name} → manager", "models": models,
                   "trace": trace, "escalated": True}
            return

        yield {"type": "final", "answer": final_answer, "role": role.name,
               "models": models, "trace": trace}

    def stream_team(self, goal: str, use_memory: bool = True,
                    should_cancel: Optional[Callable[[], bool]] = None,
                    root_dir: str = "."):
        """
        نسخه‌ی مولدِ run_team — پیشرفت را حین کار می‌دهد و بین ایجنت‌ها
        امکان توقف واقعی دارد (وگرنه کاربر چند دقیقه صفحه‌ی خالی می‌بیند و
        Stop هم فقط مرورگر را قطع می‌کند نه سرور را).

        ایجنتی که ابزار دارد (مثل ساختِ تصویر) در تیم هم از حلقه‌ی ابزار
        استفاده می‌کند — نه فقط حرف بزند، بلکه واقعاً عمل کند.
        """
        lead = self.detect_lead()
        if should_cancel and should_cancel():
            yield {"type": "cancelled", "steps": 0}
            return
        yield {"type": "phase", "text": "رهبر دارد تیم را انتخاب می‌کند…"}
        order, source = self.team_order(goal)
        yield {"type": "plan", "order": order, "decided_by": source,
               "names": [self.team[k].name for k in order if k in self.team]}

        contributors: List[str] = []
        sections: List[str] = []
        prior = ""
        done = 0

        for k in order:
            if should_cancel and should_cancel():
                yield {"type": "cancelled", "steps": done}
                return
            role = self.team.get(k)
            if not role:
                continue
            yield {"type": "agent_start", "key": k, "name": role.name,
                   "index": done + 1, "total": len(order)}
            has_tools = bool([t for t in (role.tools or [])
                              if t in all_tool_names()])
            task_text = (f"{prior}\n\n" if prior else "") + f"Task:\n{goal}"
            try:
                if has_tools:
                    # ایجنتِ ابزاردار → حلقه‌ی واقعی؛ زیرگام‌هایش را هم زنده بده
                    sub = ""
                    for ev in self.stream_agent_loop(
                            k, task_text, root_dir=root_dir, use_memory=False,
                            should_cancel=should_cancel, track_history=False):
                        et = ev["type"]
                        if et == "action":
                            yield {"type": "agent_step", "name": role.name,
                                   "text": "🔧 " + ev["tool"]}
                        elif et == "proposed":
                            yield {"type": "agent_step", "name": role.name,
                                   "text": "⏸ " + ev["tool"] + " (needs approval)"}
                        elif et == "observation":
                            yield {"type": "agent_step", "name": role.name,
                                   "text": ("✓ " if ev["ok"] else "✗ ") + ev["tool"]}
                        elif et == "cancelled":
                            yield {"type": "cancelled", "steps": done}
                            return
                        elif et == "final":
                            sub = ev["answer"]
                            for m in (ev.get("models") or []):
                                if m not in contributors:
                                    contributors.append(f"{role.name}:{m}")
                    text = sub or "_(بدون خروجی)_"
                    if not any(c.startswith(role.name) for c in contributors):
                        contributors.append(f"{role.name}")
                elif k == "coder":
                    dbg = self.debugger.solve(
                        f"{prior}\n\nهدف اصلی:\n{goal}\n\n"
                        "بر اساس موارد بالا، کدِ کاملِ قابل‌اجرا را بنویس.",
                        chain=self.agent_chain(role))
                    text = (f"```python\n{dbg['code']}\n```\n"
                            f"_(اجرا شد: {dbg['ok']}، تلاش‌ها: {dbg['attempts']})_")
                    contributors.append(f"{role.name}+SelfDebug")
                else:
                    msgs = [{"role": "system", "content": role.system()},
                            {"role": "user", "content": task_text}]
                    resp = self.router.complete_chain(msgs, self.agent_chain(role))
                    text = resp.text
                    contributors.append(f"{role.name}:{resp.provider}/{resp.model}")
            except Exception as e:  # noqa: BLE001
                log.warning("agent %s failed in team run: %s", k, e)
                text = f"_(این ایجنت خطا داد: {e})_"
                contributors.append(f"{role.name}:failed")
            done += 1
            sections.append(f"### {role.name}\n{text}")
            prior += f"\n\n### {role.name}\n{text}"
            yield {"type": "agent_done", "name": role.name,
                   "preview": (text or "")[:140]}

        if should_cancel and should_cancel():
            yield {"type": "cancelled", "steps": done}
            return

        final = ""
        lead_role = self.team.get(lead)
        if lead_role and sections:
            yield {"type": "phase",
                   "text": f"{lead_role.name} دارد جمع‌بندی می‌کند…"}
            try:
                syn = self.router.complete_chain(
                    [{"role": "system", "content":
                        (lead_role.persona or "") +
                        "\n\nSynthesize your team's work into one clear, complete "
                        "answer for the user. Resolve contradictions, keep what "
                        "matters, drop the noise. Do not just list what each agent said."},
                     {"role": "user", "content":
                        f"Original request:\n{goal}\n\nYour team's work:{prior}"}],
                    self.agent_chain(lead_role))
                final = syn.text
                contributors.append(f"{lead_role.name}(lead):{syn.provider}/{syn.model}")
            except Exception as e:  # noqa: BLE001
                log.warning("lead synthesis failed: %s", e)

        answer = final or "\n\n".join(sections) or "تیم خروجی‌ای تولید نکرد."
        if final and sections:
            answer = (final + "\n\n---\n<details><summary>Team working notes</summary>\n\n"
                      + "\n\n".join(sections) + "\n</details>")
        yield {"type": "final", "answer": answer, "contributors": contributors,
               "order": order, "decided_by": source, "lead": lead}

    def run_team(self, goal: str, use_memory: bool = True) -> OrchestraResult:
        """نسخه‌ی همگام — رویدادهای stream_team را مصرف می‌کند."""
        last = None
        for ev in self.stream_team(goal, use_memory=use_memory):
            if ev["type"] in ("final", "cancelled"):
                last = ev
        if not last or last["type"] != "final":
            res = OrchestraResult("اجرا متوقف شد.", "roles", [])
            res.role = "AI Team"
            return res
        res = OrchestraResult(last["answer"], "roles", last["contributors"],
                              detail={"order": last["order"],
                                      "decided_by": last["decided_by"],
                                      "lead": last["lead"]})
        res.role = "AI Team"
        return res

    # ==================================================================
    #  حالت ۲ (قدیمی): زنجیره‌ی ثابت architect -> coder -> reviewer
    # ==================================================================
    def _roles_pipeline(self, goal: str,
                        system: Optional[str] = None) -> OrchestraResult:
        contributors: List[str] = []
        prev = self.history[-6:-1]
        convo = "\n".join(f"{m['role']}: {m['content']}" for m in prev)
        ctx = (f"Conversation context:\n{convo}\n\n" if convo else "")

        # ۱) معمار — از زنجیره‌ی مدلِ ایجنت (Primary -> Fallback -> route)
        arch = self.team["architect"]
        arch_msgs = [{"role": "system", "content": arch.system()},
                     {"role": "user", "content": ctx + goal}]
        plan = self.router.complete_chain(arch_msgs, self.agent_chain(arch))
        contributors.append(f"Architect:{plan.provider}/{plan.model}")

        # ۲) کدنویس + خطایاب — با زنجیره‌ی مدلِ خودِ Coder
        coder = self.team["coder"]
        coder_prompt = (f"نقشه‌ی معمار:\n{plan.text}\n\nهدف اصلی:\n{goal}\n\n"
                        "بر اساس نقشه، کدِ کاملِ قابل‌اجرا را بنویس.")
        dbg = self.debugger.solve(coder_prompt, chain=self.agent_chain(coder))
        contributors.append(f"Coder+SelfDebug(attempts={dbg['attempts']})")

        # ۳) بازبین
        reviewer = self.team["reviewer"]
        rev_msgs = [{"role": "system", "content": reviewer.system()},
                    {"role": "user", "content":
                        f"این کد را بازبینی کن:\n\n```python\n{dbg['code']}\n```"}]
        review = self.router.complete_chain(rev_msgs, self.agent_chain(reviewer))
        contributors.append(f"Reviewer:{review.provider}/{review.model}")

        answer = (
            f"### نقشه‌ی معماری\n{plan.text}\n\n"
            f"### کدِ نهایی (اجرا شد: {dbg['ok']})\n"
            f"```python\n{dbg['code']}\n```\n\n"
            f"### بازبینی\n{review.text}")
        return OrchestraResult(answer, Mode.ROLES.value, contributors,
                               detail={"debug": dbg["history"]})

    # ==================================================================
    #  حالت ۳: رأی‌گیری
    # ==================================================================
    def _ensemble(self, prompt: str, system: Optional[str] = None,
                  task: str = "reasoning", k: int = 3) -> OrchestraResult:
        chain = self.router.routes.get(task, self.router.routes["default"])
        answers: List[str] = []
        contributors: List[str] = []
        seen = 0
        msgs = self._messages(system)
        for provider_name, model in chain:
            provider = self.router.providers.get(provider_name)
            if not provider or not provider.is_available():
                continue
            try:
                resp = provider.generate(msgs, model)
                answers.append(f"[{provider_name}] {resp.text}")
                contributors.append(f"{provider_name}/{model}")
                seen += 1
            except Exception as e:
                log.warning("ensemble member %s failed: %s", provider_name, e)
            if seen >= k:
                break
        if not answers:
            raise RuntimeError("هیچ پرووایدری برای ensemble در دسترس نبود.")
        if len(answers) == 1:
            return OrchestraResult(answers[0], Mode.ENSEMBLE.value, contributors)
        judge_prompt = (
            f"سوال اصلی:\n{prompt}\n\nچند پاسخ از مدل‌های مختلف:\n\n" +
            "\n\n---\n\n".join(answers) +
            "\n\nبه‌عنوان داور، این پاسخ‌ها را ارزیابی کن و یک پاسخِ نهاییِ "
            "واحد، دقیق و بهبودیافته بساز که بهترینِ همه را ترکیب کند.")
        judged = self.router.complete(
            [{"role": "user", "content": judge_prompt}], task="reasoning")
        contributors.append(f"Judge:{judged.provider}")
        return OrchestraResult(judged.text, Mode.ENSEMBLE.value, contributors,
                               detail={"members": answers})


# ---------------------------------------------------------------------------
# بارگذاری تنظیمات
# ---------------------------------------------------------------------------
def load_config(path: str = "config.json") -> Dict:
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8-sig") as f:
        return json.load(f)


def build_orchestra(project: str = "mycs.app",
                    config_path: str = "config.json") -> "AIOrchestra":
    cfg = load_config(config_path)
    routes = cfg.get("routes")
    router = LLMRouter(routes={k: [tuple(x) for x in v] for k, v in routes.items()}
                       ) if routes else LLMRouter()

    def _mk_role(key: str, v: Dict) -> Role:
        """
        ساخت Role از config با پیش‌فرض‌های امن — تا ویرایشِ دستیِ config.json
        شکننده نباشد. اگر کلید یکی از نقش‌های پیش‌فرض باشد، فیلدهای ننوشته
        (name/task/persona) از همان نقشِ پیش‌فرض ارث می‌رسند.
        """
        base = DEFAULT_TEAM.get(key)
        return Role(
            name=v.get("name") or (base.name if base else key.replace("_", " ").title()),
            task=v.get("task") or (base.task if base else "default"),
            persona=v.get("persona") if v.get("persona") is not None
                    else (base.persona if base else ""),
            locked_model=v.get("locked_model"),
            models=v.get("models"),
            cheap_model=v.get("cheap_model"),
            tools=v.get("tools"),
            private=bool(v.get("private", False)))

    team = None
    if cfg.get("roles") or cfg.get("custom_agents"):
        # همیشه از تیمِ پیش‌فرض شروع کن تا نقش‌های هسته‌ای (architect/coder/
        # reviewer) با یک configِ ناقص از بین نروند و pipeline نشکند.
        team = dict(DEFAULT_TEAM)
        for k, v in (cfg.get("roles") or {}).items():
            team[k] = _mk_role(k, v)
        for k, v in (cfg.get("custom_agents") or {}).items():
            team[k] = _mk_role(k, v)

    orch = AIOrchestra(router=router, team=team,
                       project=cfg.get("project", project),
                       config_path=config_path)
    flow = cfg.get("team_flow") or {}
    orch.pipeline_mode = flow.get("mode", "auto")
    orch.lead_key = flow.get("lead")
    orch.pipeline = [k for k in (flow.get("order") or []) if k in orch.team]
    try:
        orch.max_team_size = int(flow.get("max_team_size") or 4)
    except Exception:  # noqa: BLE001
        orch.max_team_size = 4
    orch.auto_models = bool(cfg.get("auto_models", True))
    if orch.auto_models:
        try:
            orch.refresh_models()
        except Exception as e:
            log.warning("بروزرسانیِ خودکارِ مدل‌ها ناموفق بود: %s", e)
    return orch


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def repl(orch: "AIOrchestra", mode: Mode):
    print("🎼 AI Orchestra — حالت چت")
    print("پرووایدرها:", orch.router.available_providers() or "(هیچ کلیدی ست نشده)")
    print("دستورها: /mode auto|route|roles|ensemble · /agents · /project <name> · /stats · /exit\n")
    while True:
        try:
            line = input(f"[{orch.project}·{mode.value}] › ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nخداحافظ 👋")
            break
        if not line:
            continue
        if line.startswith("/"):
            parts = line.split()
            cmd = parts[0]
            if cmd == "/exit":
                break
            if cmd == "/mode" and len(parts) > 1:
                mode = Mode(parts[1]); print("→ حالت:", mode.value); continue
            if cmd == "/project" and len(parts) > 1:
                orch.project = parts[1]; print("→ پروژه:", orch.project); continue
            if cmd == "/agents":
                for a in orch.list_agents():
                    lock = " 🔒" if a["locked"] else ""
                    print(f"  {a['key']:20s} {a['name']:16s} "
                          f"task={a['task']:10s} model={a['model']}{lock}")
                continue
            if cmd == "/stats":
                for name, p in orch.router.providers.items():
                    s = p.stats
                    print(f"  {name}: calls={s.calls} err={s.errors} "
                          f"avg={s.avg_latency_s:.2f}s cost≈${p.est_cost_usd():.4f}")
                continue
            print("دستور ناشناخته."); continue
        try:
            out = orch.ask(line, mode=mode)
            print(f"\n— [{out.mode}] {out.contributors} —\n{out.answer}\n")
        except Exception as e:
            print("خطا:", e, "\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="AI Orchestra — مغز مشترک")
    parser.add_argument("prompt", nargs="?", help="سوال/دستور")
    parser.add_argument("--mode", default="auto",
                        choices=[m.value for m in Mode])
    parser.add_argument("--project", default="mycs.app")
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--chat", action="store_true")
    args = parser.parse_args()
    orch = build_orchestra(project=args.project, config_path=args.config)
    if args.chat or not args.prompt:
        repl(orch, Mode(args.mode))
    else:
        out = orch.ask(args.prompt, mode=Mode(args.mode))
        print(f"\n=== حالت: {out.mode} | مشارکت‌کنندگان: {out.contributors} ===\n")
        print(out.answer)