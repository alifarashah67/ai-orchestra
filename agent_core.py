"""
agent_core.py — هسته‌ی ایجنت خودمختار (Autonomous AI Agent Core)
پروژه: پلتفرم آنتی‌چیت فیزیک‌محور mycs.app  |  2026

معماری کلی
==========
این فایل یک هسته‌ی ماژولار است که سه لایه‌ی جدید را روی حلقه‌ی پایه‌ی
ReAct (Thought -> Action -> Observation -> Response) سوار می‌کند:

  1) LLMRouter        : کلاینت داینامیک چندپرووایدری (OpenAI / Gemini /
                        Anthropic / Together AI) با fallback و انتخاب مدل بر
                        اساس نوع کار (routing).
  2) LongTermMemory   : حافظه‌ی بلندمدتِ اپیزودیک + سِمنتیک با جست‌وجوی
                        شباهتی (embedding در صورت وجود، وگرنه TF-IDF محلی).
  3) SelfDebugger     : لایه‌ی خطایابی خودکار کدهای تولیدی (اجرای امن در
                        sandbox، گرفتن traceback و حلقه‌ی اصلاح).
  4) ReasoningLayer   : لایه‌ی استدلال پیشرفته (Plan -> Act -> Reflect) با
                        خودارزیابی (self-critique) پیش از پاسخ نهایی.

نکته‌ی طراحی: همه‌ی وابستگی‌های بیرونی (SDKها) به‌صورت lazy و اختیاری import
می‌شوند تا هسته حتی بدون نصبِ همه‌ی پرووایدرها بالا بیاید.
"""

from __future__ import annotations

import os
import re
import io
import ast
import json
import time
import math
import uuid
import queue
import shlex
import base64
import logging
import tempfile
import textwrap
import traceback
import subprocess
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# لاگ‌گیری
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=os.getenv("AGENT_LOG_LEVEL", "INFO"),
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
log = logging.getLogger("agent_core")


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


# خطاهایی که با تلاش مجدد درست نمی‌شوند (مدل حذف/غیرسرورلس/نامعتبر).
# برای اینها نه retry می‌کنیم نه backoff — مستقیم می‌رویم سراغ مدل بعدی.
PERMANENT_ERROR_MARKERS = (
    "model_not_available", "non-serverless", "does not exist", "not found",
    "no longer available", "deprecated", "invalid model", "unknown model",
    "model_not_found", "decommissioned", "invalid_api_key",
    "authentication", "permission denied", "unauthorized",
)


def is_permanent_error(err: Exception) -> bool:
    s = str(err).lower()
    return any(k in s for k in PERMANENT_ERROR_MARKERS)


# ===========================================================================
# 1) LLMRouter — کلاینت داینامیک چندپرووایدری
# ===========================================================================
@dataclass
class LLMResponse:
    text: str
    provider: str
    model: str
    raw: Any = None
    usage: Dict[str, Any] = field(default_factory=dict)
    latency_s: float = 0.0


@dataclass
class ProviderStats:
    """آمار زنده‌ی هر پرووایدر برای مانیتورینگ و انتخابِ هوشمند."""
    calls: int = 0
    errors: int = 0
    total_latency_s: float = 0.0
    total_tokens: int = 0
    last_error: str = ""

    @property
    def avg_latency_s(self) -> float:
        return self.total_latency_s / self.calls if self.calls else 0.0

    @property
    def error_rate(self) -> float:
        return self.errors / self.calls if self.calls else 0.0


class BaseProvider(ABC):
    """
    قرارداد مشترک همه‌ی پرووایدرها.

    زیرکلاس‌ها فقط `is_available` و `chat` را پیاده می‌کنند؛ منطقِ مشترکِ
    retry/backoff، جمع‌آوری آمار و امبدینگ اینجا یک‌بار نوشته شده و از طریق
    `generate()` در دسترس است.
    """

    name: str = "base"
    # تعرفه‌ی تقریبی (دلار به‌ازای ۱M توکن) برای تخمین هزینه — قابل‌بازنویسی
    price_per_mtok: float = 0.0

    def __init__(self, api_key: Optional[str] = None,
                 base_url: Optional[str] = None, max_retries: int = 2):
        self.api_key = api_key
        self.base_url = base_url
        self._client = None
        self.max_retries = max_retries
        self.stats = ProviderStats()

    @abstractmethod
    def is_available(self) -> bool:
        ...

    @abstractmethod
    def chat(self, messages: List[Dict[str, str]], model: str, **kw) -> LLMResponse:
        ...

    # ---- امبدینگ اختیاری (پیش‌فرض: پشتیبانی ندارد) ----
    def embed(self, text: str, model: Optional[str] = None) -> Optional[List[float]]:
        return None

    def embed_many(self, texts: List[str],
                   model: Optional[str] = None) -> List[Optional[List[float]]]:
        """امبدینگ دسته‌ای — پیش‌فرض تک‌تک؛ پرووایدرها بهینه‌اش می‌کنند."""
        return [self.embed(t, model) for t in texts]

    # ---- فهرستِ زنده‌ی مدل‌ها (پیش‌فرض: خالی) ----
    def list_models(self) -> List[Dict[str, Any]]:
        """[{'id': str, 'created': epoch|None}] از خودِ پرووایدر."""
        return []

    # ---- استریم (پیش‌فرض: کل پاسخ را یک‌جا می‌دهد) ----
    def stream(self, messages: List[Dict[str, str]], model: str, **kw):
        yield self.chat(messages, model, **kw).text

    # ---- بینایی (عکس) — پیش‌فرض: پشتیبانی ندارد ----
    def chat_vision(self, prompt: str, images: List[Dict[str, str]],
                    model: str) -> "LLMResponse":
        """images: [{'mime': 'image/png', 'b64': '...'}]"""
        raise NotImplementedError(f"{self.name} does not support vision here")

    # ---- فراخوانیِ مقاومِ عمومی با retry و آمار ----
    def generate(self, messages: List[Dict[str, str]], model: str,
                 **kw) -> LLMResponse:
        import random
        attempt = 0
        while True:
            try:
                resp = self.chat(messages, model, **kw)
                self._record_ok(resp)
                return resp
            except Exception as e:  # noqa: BLE001
                attempt += 1
                self.stats.errors += 1
                self.stats.last_error = f"{type(e).__name__}: {e}"
                # خطای دائمی → retry بی‌فایده است، فوراً بالا بده تا fallback بخورد
                if is_permanent_error(e):
                    log.warning("%s خطای دائمی — بدون retry: %s",
                                self.name, str(e)[:120])
                    raise
                if attempt > self.max_retries:
                    raise
                backoff = min(2 ** attempt, 8) + random.random()
                log.warning("%s خطا (تلاش %d) — backoff %.1fs: %s",
                            self.name, attempt, backoff, e)
                time.sleep(backoff)

    def _record_ok(self, resp: LLMResponse):
        self.stats.calls += 1
        self.stats.total_latency_s += resp.latency_s
        try:
            tok = (resp.usage or {}).get("total_tokens", 0)
            self.stats.total_tokens += int(tok or 0)
        except Exception:  # noqa: BLE001
            pass

    def est_cost_usd(self) -> float:
        return self.stats.total_tokens / 1_000_000 * self.price_per_mtok

    # ---- health-check سبک ----
    def health_check(self, model: str) -> bool:
        if not self.is_available():
            return False
        try:
            self.chat([{"role": "user", "content": "ping"}], model, max_tokens=5)
            return True
        except Exception as e:  # noqa: BLE001
            self.stats.last_error = f"health: {e}"
            return False


class OpenAIProvider(BaseProvider):
    name = "openai"
    price_per_mtok = 2.5
    embed_model = "text-embedding-3-small"

    def is_available(self) -> bool:
        return bool(self.api_key or os.getenv("OPENAI_API_KEY"))

    def _ensure(self):
        if self._client is None:
            from openai import OpenAI  # lazy import
            self._client = OpenAI(api_key=self.api_key or os.getenv("OPENAI_API_KEY"))
        return self._client

    def chat(self, messages, model, **kw) -> LLMResponse:
        t0 = time.time()
        client = self._ensure()
        resp = client.chat.completions.create(model=model, messages=messages, **kw)
        return LLMResponse(
            text=resp.choices[0].message.content or "",
            provider=self.name, model=model, raw=resp,
            usage=getattr(resp, "usage", {}) and resp.usage.model_dump(),
            latency_s=time.time() - t0,
        )

    def embed(self, text: str, model: Optional[str] = None) -> Optional[List[float]]:
        client = self._ensure()
        r = client.embeddings.create(model=model or self.embed_model, input=text)
        return r.data[0].embedding

    def embed_many(self, texts, model=None):
        """یک فراخوانی برای هر دسته — بسیار سریع‌تر از تک‌تک."""
        if not texts:
            return []
        client = self._ensure()
        out = []
        BATCH = 96
        for i in range(0, len(texts), BATCH):
            part = [t[:8000] for t in texts[i:i + BATCH]]
            r = client.embeddings.create(model=model or self.embed_model, input=part)
            out.extend(d.embedding for d in
                       sorted(r.data, key=lambda d: getattr(d, "index", 0)))
        return out

    def stream(self, messages, model, **kw):
        client = self._ensure()
        resp = client.chat.completions.create(
            model=model, messages=messages, stream=True, **kw)
        for chunk in resp:
            try:
                delta = chunk.choices[0].delta.content
            except Exception:  # noqa: BLE001
                delta = None
            if delta:
                yield delta

    def list_models(self) -> List[Dict[str, Any]]:
        client = self._ensure()
        out = []
        for m in client.models.list().data:
            out.append({"id": m.id, "created": getattr(m, "created", None)})
        return out

    def chat_vision(self, prompt, images, model) -> LLMResponse:
        t0 = time.time()
        client = self._ensure()
        content = [{"type": "text", "text": prompt}]
        for im in images:
            content.append({"type": "image_url", "image_url":
                            {"url": f"data:{im['mime']};base64,{im['b64']}"}})
        resp = client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": content}])
        return LLMResponse(text=resp.choices[0].message.content or "",
                           provider=self.name, model=model, raw=resp,
                           latency_s=time.time() - t0)


class TogetherProvider(OpenAIProvider):
    """Together AI با API سازگارِ OpenAI — برای DeepSeek-V3 / Llama-3.3 و…"""
    name = "together"
    price_per_mtok = 0.9
    embed_model = "BAAI/bge-large-en-v1.5"

    def is_available(self) -> bool:
        return bool(self.api_key or os.getenv("TOGETHER_API_KEY"))

    def _ensure(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(
                api_key=self.api_key or os.getenv("TOGETHER_API_KEY"),
                base_url=self.base_url or "https://api.together.xyz/v1",
            )
        return self._client

    def list_models(self) -> List[Dict[str, Any]]:
        # اسکیمای Together با SDKِ OpenAI ناسازگار است؛ مستقیم HTTP می‌زنیم.
        # User-Agent لازم است وگرنه Cloudflareِ Together با 403 بلاک می‌کند.
        import urllib.request
        key = self.api_key or os.getenv("TOGETHER_API_KEY")
        req = urllib.request.Request(
            "https://api.together.xyz/v1/models",
            headers={"Authorization": f"Bearer {key}",
                     "Accept": "application/json",
                     "User-Agent": "AI-Orchestra/1.0 (+https://ai.mycs.app)"})
        with urllib.request.urlopen(req, timeout=15) as r:
            data = json.load(r)
        items = data if isinstance(data, list) else data.get("data", [])
        out = []
        for m in items:
            mid = m.get("id") or m.get("name")
            if mid:
                out.append({"id": mid, "created": m.get("created")})
        return out


class CustomOpenAIProvider(OpenAIProvider):
    """
    هر سرویسِ سازگار با OpenAI که کاربر از کنترل‌پنل اضافه می‌کند:
    DeepSeek، Groq، OpenRouter، Fireworks، Mistral، xAI، سرور محلی و…
    فقط base_url + کلید لازم دارد؛ هیچ fallbackی به env ندارد.
    """
    def __init__(self, name: str, api_key: str, base_url: str,
                 price_per_mtok: float = 1.0, **kw):
        super().__init__(api_key=api_key, base_url=base_url, **kw)
        self.name = name or "custom"
        self.price_per_mtok = price_per_mtok

    def is_available(self) -> bool:
        return bool(self.api_key and self.base_url)

    def _ensure(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        return self._client

    def list_models(self) -> List[Dict[str, Any]]:
        # بعضی سرویس‌ها اسکیمای غیراستاندارد دارند؛ اول SDK، بعد HTTP خام
        try:
            return super().list_models()
        except Exception:  # noqa: BLE001
            import urllib.request
            url = self.base_url.rstrip("/") + "/models"
            req = urllib.request.Request(
                url, headers={"Authorization": f"Bearer {self.api_key}",
                              "Accept": "application/json",
                              "User-Agent": "AI-Orchestra/1.0"})
            with urllib.request.urlopen(req, timeout=15) as r:
                data = json.load(r)
            items = data if isinstance(data, list) else data.get("data", [])
            out = []
            for m in items:
                mid = m.get("id") or m.get("name")
                if mid:
                    out.append({"id": mid, "created": m.get("created")})
            return out


class AnthropicProvider(BaseProvider):
    name = "anthropic"

    def is_available(self) -> bool:
        return bool(self.api_key or os.getenv("ANTHROPIC_API_KEY"))

    def _ensure(self):
        if self._client is None:
            import anthropic  # lazy import
            self._client = anthropic.Anthropic(
                api_key=self.api_key or os.getenv("ANTHROPIC_API_KEY")
            )
        return self._client

    # سیستم‌پرامپت‌های بلند‌تر از این آستانه کَش می‌شوند (≈۱۰۲۴ توکن)
    _CACHE_THRESHOLD = 3_800  # characters

    def chat(self, messages, model, **kw) -> LLMResponse:
        t0 = time.time()
        client = self._ensure()
        # جدا کردن system از بقیه‌ی پیام‌ها (فرمت Anthropic)
        sys_text = "\n".join(m["content"] for m in messages if m["role"] == "system")
        conv = [m for m in messages if m["role"] != "system"]
        max_tokens = kw.pop("max_tokens", 4096)

        # --- Prompt Cache: سیستم‌پرامپت‌های بلند را کَش کن ---
        if sys_text and len(sys_text) >= self._CACHE_THRESHOLD:
            system: Any = [{"type": "text", "text": sys_text,
                             "cache_control": {"type": "ephemeral"}}]
            hdrs = dict(kw.pop("extra_headers", {}) or {})
            hdrs["anthropic-beta"] = "prompt-caching-2024-07-31"
            kw["extra_headers"] = hdrs
        else:
            system = sys_text or None
        # -------------------------------------------------------

        resp = client.messages.create(
            model=model, system=system, messages=conv,
            max_tokens=max_tokens, **kw,
        )
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        # --- Usage extraction ---
        u = getattr(resp, "usage", None)
        usage: Dict[str, Any] = {}
        if u:
            usage = {
                "input_tokens":                getattr(u, "input_tokens", 0),
                "output_tokens":               getattr(u, "output_tokens", 0),
                "cache_read_input_tokens":     getattr(u, "cache_read_input_tokens", 0),
                "cache_creation_input_tokens": getattr(u, "cache_creation_input_tokens", 0),
            }
        # ------------------------
        return LLMResponse(text=text, provider=self.name, model=model, raw=resp,
                           usage=usage, latency_s=time.time() - t0)

    def stream(self, messages, model, **kw):
        client = self._ensure()
        sys_text = "\n".join(m["content"] for m in messages if m["role"] == "system")
        conv = [m for m in messages if m["role"] != "system"]
        max_tokens = kw.pop("max_tokens", 4096)
        if sys_text and len(sys_text) >= self._CACHE_THRESHOLD:
            system: Any = [{"type": "text", "text": sys_text,
                             "cache_control": {"type": "ephemeral"}}]
            hdrs = dict(kw.pop("extra_headers", {}) or {})
            hdrs["anthropic-beta"] = "prompt-caching-2024-07-31"
            kw["extra_headers"] = hdrs
        else:
            system = sys_text or None
        with client.messages.stream(model=model, system=system,
                                     messages=conv, max_tokens=max_tokens,
                                     **kw) as s:
            for text in s.text_stream:
                if text:
                    yield text

    def list_models(self) -> List[Dict[str, Any]]:
        client = self._ensure()
        out = []
        for m in client.models.list().data:
            created = None
            ca = getattr(m, "created_at", None)
            if ca:
                try:
                    created = datetime.fromisoformat(
                        str(ca).replace("Z", "+00:00")).timestamp()
                except Exception:  # noqa: BLE001
                    pass
            out.append({"id": m.id, "created": created})
        return out

    def chat_vision(self, prompt, images, model) -> LLMResponse:
        t0 = time.time()
        client = self._ensure()
        content = []
        for im in images:
            content.append({"type": "image", "source":
                            {"type": "base64", "media_type": im["mime"],
                             "data": im["b64"]}})
        content.append({"type": "text", "text": prompt})
        resp = client.messages.create(
            model=model, max_tokens=4096,
            messages=[{"role": "user", "content": content}])
        text = "".join(b.text for b in resp.content
                       if getattr(b, "type", "") == "text")
        return LLMResponse(text=text, provider=self.name, model=model,
                           raw=resp, latency_s=time.time() - t0)


class GeminiProvider(BaseProvider):
    name = "gemini"

    def is_available(self) -> bool:
        return bool(self.api_key or os.getenv("GOOGLE_API_KEY"))

    def _ensure(self):
        if self._client is None:
            import google.generativeai as genai  # lazy import
            genai.configure(api_key=self.api_key or os.getenv("GOOGLE_API_KEY"))
            self._client = genai
        return self._client

    def chat(self, messages, model, **kw) -> LLMResponse:
        t0 = time.time()
        genai = self._ensure()
        sys_msgs = [m["content"] for m in messages if m["role"] == "system"]
        gmodel = genai.GenerativeModel(model, system_instruction="\n".join(sys_msgs) or None)
        # تبدیل نقش‌ها به فرمت Gemini
        history = []
        for m in messages:
            if m["role"] == "system":
                continue
            history.append({"role": "user" if m["role"] == "user" else "model",
                            "parts": [m["content"]]})
        resp = gmodel.generate_content(history, **kw)
        return LLMResponse(text=resp.text or "", provider=self.name, model=model,
                           raw=resp, latency_s=time.time() - t0)

    def stream(self, messages, model, **kw):
        genai = self._ensure()
        sys_msgs = [m["content"] for m in messages if m["role"] == "system"]
        gmodel = genai.GenerativeModel(
            model, system_instruction="\n".join(sys_msgs) or None)
        history = []
        for m in messages:
            if m["role"] == "system":
                continue
            history.append({"role": "user" if m["role"] == "user" else "model",
                            "parts": [m["content"]]})
        for chunk in gmodel.generate_content(history, stream=True):
            try:
                if chunk.text:
                    yield chunk.text
            except Exception:  # noqa: BLE001
                pass

    def list_models(self) -> List[Dict[str, Any]]:
        genai = self._ensure()
        out = []
        for m in genai.list_models():
            methods = getattr(m, "supported_generation_methods", []) or []
            if "generateContent" in methods:
                out.append({"id": m.name.split("/")[-1], "created": None})
        return out

    def chat_vision(self, prompt, images, model) -> LLMResponse:
        return self.chat_media(prompt, images, [], model)

    def chat_media(self, prompt, images, videos, model) -> LLMResponse:
        """عکس و ویدیوی کوتاه (inline base64) — مخصوص Gemini."""
        t0 = time.time()
        genai = self._ensure()
        gmodel = genai.GenerativeModel(model)
        parts: List[Any] = []
        for im in images:
            parts.append({"mime_type": im["mime"],
                          "data": base64.b64decode(im["b64"])})
        for vd in videos:
            parts.append({"mime_type": vd["mime"],
                          "data": base64.b64decode(vd["b64"])})
        parts.append(prompt)
        resp = gmodel.generate_content(parts)
        return LLMResponse(text=resp.text or "", provider=self.name,
                           model=model, raw=resp, latency_s=time.time() - t0)


class LLMRouter:
    """
    مسیریابِ داینامیک: بر اساس «نوع کار» بهترین پرووایدر/مدل را انتخاب می‌کند
    و در صورت خطا به گزینه‌ی بعدی fallback می‌دهد.
    """

    # نگاشتِ نوع کار -> ترتیب اولویت (provider, model)
        # آپدیت 2025-2026
    DEFAULT_ROUTES: Dict[str, List[Tuple[str, str]]] = {
        "reasoning": [
            ("anthropic", "claude-opus-4-8"),
            ("openai", "o3"),
            ("openai", "gpt-4.1"),
            ("together", "deepseek-ai/DeepSeek-R1"),
        ],
        "coding": [
            ("together", "deepseek-ai/DeepSeek-V3"),
            ("openai", "o4-mini"),
            ("openai", "gpt-4.1-mini"),
            ("anthropic", "claude-sonnet-5"),
        ],
        "fast": [
            ("gemini", "gemini-2.5-flash"),
            ("openai", "gpt-4.1-nano"),
            ("openai", "gpt-4o-mini"),
            ("together", "meta-llama/Llama-3.3-70B-Instruct-Turbo"),
        ],
        "creative": [
            ("openai", "gpt-4.1-mini"),
            ("gemini", "gemini-2.5-flash"),
            ("anthropic", "claude-sonnet-5"),
            ("together", "meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8"),
        ],
        "default": [
            ("openai", "gpt-4.1-mini"),
            ("gemini", "gemini-2.5-flash"),
            ("anthropic", "claude-3-5-haiku-latest"),
            ("together", "meta-llama/Llama-3.3-70B-Instruct-Turbo"),
        ],
    }

    def __init__(self, providers: Optional[Dict[str, BaseProvider]] = None,
                 routes: Optional[Dict] = None):
        self.providers = providers or {
            "openai": OpenAIProvider(),
            "together": TogetherProvider(),
            "anthropic": AnthropicProvider(),
            "gemini": GeminiProvider(),
        }
        self.routes = routes or self.DEFAULT_ROUTES
        # مدل‌هایی که «دائمی» در دسترس نیستند (مثلاً non-serverless یا حذف‌شده)
        # تا در فراخوانی‌های بعدی وقت تلف نکنیم.
        self.blocked: set = set()

    @staticmethod
    def _is_permanent(err: Exception) -> bool:
        return is_permanent_error(err)

    def _note_failure(self, provider_name: str, model: str, err: Exception):
        if self._is_permanent(err):
            self.blocked.add((provider_name, model))
            log.warning("مدل %s/%s کنار گذاشته شد (خطای دائمی): %s",
                        provider_name, model, str(err)[:120])

    def _usable(self, provider_name: str, model: str) -> bool:
        if (provider_name, model) in self.blocked:
            return False
        p = self.providers.get(provider_name)
        return bool(p and p.is_available())

    def available_providers(self) -> List[str]:
        return [n for n, p in self.providers.items() if p.is_available()]

    def pick(self, task: str = "default"):
        """اولین پرووایدرِ در دسترس برای یک نوع کار: (provider, name, model)."""
        chain = self.routes.get(task, self.routes["default"])
        for provider_name, model in chain:
            if self._usable(provider_name, model):
                return self.providers[provider_name], provider_name, model
        return None, None, None

    def complete(self, messages: List[Dict[str, str]], task: str = "default",
                 **kw) -> LLMResponse:
        chain = self.routes.get(task, self.routes["default"])
        last_err: Optional[Exception] = None
        for provider_name, model in chain:
            if not self._usable(provider_name, model):
                continue
            provider = self.providers[provider_name]
            try:
                log.info("routing task=%s -> %s/%s", task, provider_name, model)
                return provider.generate(messages, model, **kw)
            except Exception as e:  # noqa: BLE001 — عمداً همه را می‌گیریم تا fallback بدهیم
                last_err = e
                self._note_failure(provider_name, model, e)
                log.warning("provider %s failed: %s — trying next", provider_name, e)
        raise RuntimeError(f"همه‌ی پرووایدرها برای task={task} ناموفق بودند: {last_err}")

    def complete_chain(self, messages: List[Dict[str, str]],
                       chain: List[Tuple[str, str]], **kw) -> LLMResponse:
        """
        اجرای یک زنجیره‌ی مشخصِ (provider, model) به‌ترتیب، با fallback:
        اولین گزینه‌ی در دسترس امتحان می‌شود و در صورت خطا سراغ بعدی می‌رود.
        برای مدلِ per-agent (Primary -> Fallback -> …) استفاده می‌شود.
        """
        last_err: Optional[Exception] = None
        tried = False
        for provider_name, model in chain:
            if not self._usable(provider_name, model):
                continue
            provider = self.providers[provider_name]
            tried = True
            try:
                log.info("agent-chain -> %s/%s", provider_name, model)
                return provider.generate(messages, model, **kw)
            except Exception as e:  # noqa: BLE001
                last_err = e
                self._note_failure(provider_name, model, e)
                log.warning("chain member %s/%s failed: %s — next",
                            provider_name, model, e)
        if not tried:
            # هیچ‌کدام از مدل‌های زنجیره در دسترس نبود → route پیش‌فرض
            return self.complete(messages, task="default", **kw)
        raise RuntimeError(f"کل زنجیره‌ی مدل‌ها ناموفق بود: {last_err}")


# ===========================================================================
# 2) LongTermMemory — حافظه‌ی بلندمدت
# ===========================================================================
@dataclass
class MemoryRecord:
    id: str
    kind: str            # "episodic" | "semantic" | "reflection"
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=_utcnow)
    embedding: Optional[List[float]] = None


class LongTermMemory:
    """
    حافظه‌ی سبک و مستقل از سرویس بیرونی:
      - ذخیره‌ی روی دیسک (JSONL) برای دوام بین اجراها.
      - جست‌وجوی شباهتی: اگر embedding provider ست شده باشد از آن استفاده
        می‌کند، وگرنه به TF-IDF/کسینوسِ محلی برمی‌گردد (بدون وابستگی).
    """

    def __init__(self, path: str = "agent_memory.jsonl",
                 embed_fn: Optional[Callable[[str], List[float]]] = None):
        self.path = Path(path)
        self.embed_fn = embed_fn
        self.records: List[MemoryRecord] = []
        self._load()

    # ---- persistence ----
    def _load(self):
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self.records.append(MemoryRecord(**json.loads(line)))
            log.info("حافظه بارگذاری شد: %d رکورد", len(self.records))

    def _append_disk(self, rec: MemoryRecord):
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")

    # ---- write ----
    def add(self, content: str, kind: str = "episodic", **metadata) -> MemoryRecord:
        rec = MemoryRecord(
            id=str(uuid.uuid4()), kind=kind, content=content, metadata=metadata,
            embedding=self.embed_fn(content) if self.embed_fn else None,
        )
        self.records.append(rec)
        self._append_disk(rec)
        return rec

    # ---- retrieval ----
    def search(self, query: str, k: int = 5, kind: Optional[str] = None) -> List[MemoryRecord]:
        pool = [r for r in self.records if kind is None or r.kind == kind]
        if not pool:
            return []
        if self.embed_fn:
            qv = self.embed_fn(query)
            scored = [(self._cosine(qv, r.embedding), r) for r in pool if r.embedding]
        else:
            scored = [(self._tfidf_sim(query, r.content), r) for r in pool]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [r for _, r in scored[:k]]

    # ---- similarity helpers ----
    @staticmethod
    def _cosine(a: List[float], b: List[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a)) or 1e-9
        nb = math.sqrt(sum(y * y for y in b)) or 1e-9
        return dot / (na * nb)

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return re.findall(r"[\w؀-ۿ]+", text.lower())

    def _tfidf_sim(self, q: str, doc: str) -> float:
        qt, dt = self._tokenize(q), self._tokenize(doc)
        if not qt or not dt:
            return 0.0
        overlap = set(qt) & set(dt)
        # وزن‌دهی ساده‌ی جاکارد + پوشش کوئری
        return len(overlap) / (math.sqrt(len(set(qt)) * len(set(dt))) or 1e-9)

    # ---- هرس و ادغام ----
    # ارزشِ نسبیِ هر نوع حافظه: حقایق و رویه‌ها دستچین‌شده‌اند و می‌مانند،
    # اپیزودیک صرفاً تاریخچه است و اول قربانی می‌شود.
    KIND_VALUE = {"semantic": 3, "procedural": 3, "reflection": 2, "episodic": 1}

    def _jaccard(self, a: str, b: str) -> float:
        ta, tb = set(self._tokenize(a)), set(self._tokenize(b))
        if not ta or not tb:
            return 0.0
        return len(ta & tb) / len(ta | tb)

    def _rank(self, rec: MemoryRecord) -> tuple:
        """هرچه بزرگ‌تر، ارزشمندتر."""
        return (self.KIND_VALUE.get(rec.kind, 1), len(rec.content or ""),
                rec.created_at or "")

    def consolidate(self, max_records: int = 400, sim_threshold: float = 0.82,
                    keep_days: int = 120, dry_run: bool = False) -> Dict[str, Any]:
        """
        ادغام تکراری‌ها و هرس حافظه.
          - رکوردهای بسیار شبیه به هم → فقط ارزشمندترین می‌ماند.
          - اپیزودیکِ خیلی قدیمی حذف می‌شود (حقایق و رویه‌ها هرگز).
          - در نهایت سقف تعداد اعمال می‌شود، باز هم به نفع دستچین‌شده‌ها.
        خروجی: آمار کار. با dry_run=True فقط گزارش می‌دهد.
        """
        before = len(self.records)
        kept: List[MemoryRecord] = []
        dupes = 0
        # ارزشمندترها اول، تا نسخه‌ی بهتر بماند و ضعیف‌ترها به آن چسبانده شوند
        for rec in sorted(self.records, key=self._rank, reverse=True):
            twin = None
            for k in kept:
                if k.kind != rec.kind and 1 in (self.KIND_VALUE.get(k.kind, 1),
                                                self.KIND_VALUE.get(rec.kind, 1)):
                    pass  # اپیزودیک و سمنتیک می‌توانند شبیه باشند؛ باز هم ادغام کن
                if self._jaccard(k.content, rec.content) >= sim_threshold:
                    twin = k
                    break
            if twin is None:
                kept.append(rec)
            else:
                dupes += 1

        # اپیزودیکِ کهنه
        aged = 0
        if keep_days:
            cutoff = (datetime.now(timezone.utc).timestamp() - keep_days * 86400)
            fresh = []
            for r in kept:
                if r.kind == "episodic":
                    try:
                        ts = datetime.fromisoformat(r.created_at).timestamp()
                    except Exception:  # noqa: BLE001
                        ts = cutoff + 1
                    if ts < cutoff:
                        aged += 1
                        continue
                fresh.append(r)
            kept = fresh

        # سقف تعداد
        trimmed = 0
        if max_records and len(kept) > max_records:
            kept.sort(key=self._rank, reverse=True)
            trimmed = len(kept) - max_records
            kept = kept[:max_records]

        stats = {"before": before, "after": len(kept), "merged": dupes,
                 "aged_out": aged, "trimmed": trimmed,
                 "removed": before - len(kept)}
        if dry_run:
            return stats

        # ترتیب زمانی را برگردان و فایل را بازنویسی کن
        kept.sort(key=lambda r: r.created_at or "")
        self.records = kept
        try:
            with self.path.open("w", encoding="utf-8") as f:
                for r in kept:
                    f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
        except OSError as e:
            log.warning("بازنویسی حافظه ناموفق: %s", e)
        log.info("حافظه هرس شد: %s", stats)
        return stats

    def delete(self, rec_id: str) -> bool:
        """حذف دستیِ یک رکورد."""
        n = len(self.records)
        self.records = [r for r in self.records if r.id != rec_id]
        if len(self.records) == n:
            return False
        try:
            with self.path.open("w", encoding="utf-8") as f:
                for r in self.records:
                    f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
        except OSError:
            pass
        return True

    def summarize_for_prompt(self, query: str, k: int = 5) -> str:
        hits = self.search(query, k=k)
        if not hits:
            return ""
        lines = [f"- [{h.kind}] {h.content}" for h in hits]
        return "حافظه‌ی مرتبط:\n" + "\n".join(lines)


# ===========================================================================
# ابزارها (Tools) — READ_FILE / WRITE_FILE / RUN_PYTHON / …
# ===========================================================================
@dataclass
class ToolResult:
    ok: bool
    output: str
    error: str = ""


class Tool(ABC):
    name: str
    description: str

    @abstractmethod
    def run(self, **kwargs) -> ToolResult:
        ...


class ReadFileTool(Tool):
    name = "READ_FILE"
    description = (
        'READ_FILE {"path": "src/x.py"} — خواندن فایل (حداکثر ۳۰۰ خط اول). '
        'برای فایل‌های بزرگ از offset و limit استفاده کن: '
        'READ_FILE {"path": "foo.html", "offset": 200, "limit": 100} '
        '(offset = شماره‌ی خطِ شروع، limit = تعداد خطوط). '
        'اگر نمی‌دانی کجاست، اول SEARCH_PROJECT بزن.'
    )

    # File cache: path → (mtime, size, lines[])  — process-level, zero API cost on hit
    _cache: Dict[str, tuple] = {}

    def __init__(self, root: str = "."):
        self.root = Path(root).resolve()

    def _safe(self, path: str) -> Path:
        p = (self.root / path).resolve()
        if self.root not in p.parents and p != self.root:
            raise PermissionError("دسترسی خارج از ریشه‌ی مجاز مسدود است.")
        return p

    def run(self, path: str = "", offset: int = 0, limit: int = 300, **_) -> ToolResult:
        try:
            p = self._safe(path)
            st = p.stat()
            key = str(p)
            cached = ReadFileTool._cache.get(key)
            if cached and cached[0] == st.st_mtime and cached[1] == st.st_size:
                lines = cached[2]
            else:
                lines = p.read_text(encoding="utf-8").splitlines(keepends=True)
                ReadFileTool._cache[key] = (st.st_mtime, st.st_size, lines)
            total = len(lines)
            chunk = lines[offset: offset + limit]
            header = f"[{path} — lines {offset+1}–{min(offset+limit, total)} of {total}]\n"
            return ToolResult(True, header + "".join(chunk))
        except Exception as e:  # noqa: BLE001
            return ToolResult(False, "", f"{type(e).__name__}: {e}")


class WriteFileTool(Tool):
    name = "WRITE_FILE"
    description = ('نوشتن در یک فایل محلی. args: {path, content, append}. '
                   '⚠ فایل بزرگ (مثل HTML کامل) را هرگز در یک اکشن نفرست — '
                   'JSON خراب می‌شود و path خالی برمی‌گردد. '
                   'همیشه تکه‌تکه بنویس: '
                   'تکه‌ی اول: append:false (ایجاد/بازنویسی). '
                   'تکه‌های بعد: append:true (ادامه). '
                   'هر تکه حداکثر ۸۰ خط.')

    def __init__(self, root: str = "."):
        self.root = Path(root).resolve()

    def _safe(self, path: str) -> Path:
        p = (self.root / path).resolve()
        if self.root not in p.parents and p != self.root:
            raise PermissionError("دسترسی خارج از ریشه‌ی مجاز مسدود است.")
        return p

    def run(self, path: str = "", content: str = "", append: bool = False,
            **_) -> ToolResult:
        try:
            if not str(path).strip():
                return ToolResult(False, "", "path خالی است — یک نامِ فایل بده "
                                             "(مثلاً joulebound-prototype.html). "
                                             "اگر فایل بزرگ است، تکه‌تکه با "
                                             "append:true بنویس.")
            p = self._safe(path)
            if p.is_dir():
                return ToolResult(False, "", f"«{path}» یک پوشه است، نه فایل — "
                                             "یک نامِ فایل بده.")
            p.parent.mkdir(parents=True, exist_ok=True)
            mode = "a" if append else "w"
            with open(p, mode, encoding="utf-8") as f:
                n = f.write(content)
            try:
                total = p.stat().st_size
            except Exception:  # noqa: BLE001
                total = n
            verb = "به انتهای" if append else "در"
            return ToolResult(True, f"{n} کاراکتر {verb} {path} نوشته شد "
                                    f"(حجمِ کل: {total} بایت).")
        except Exception as e:  # noqa: BLE001
            return ToolResult(False, "", f"{type(e).__name__}: {e}")


class RunPythonTool(Tool):
    name = "RUN_PYTHON"
    description = "اجرای امنِ یک قطعه کد پایتون در sandbox جدا. args: {code}"

    def __init__(self, timeout: int = 20):
        self.timeout = timeout

    # کلیدهایی که نباید در env کدِ اجراشده دیده شوند (سکرت‌ها).
    _SECRET_ENV = ("KEY", "SECRET", "TOKEN", "PASSWORD", "PASS", "CREDENTIAL")

    def _safe_env(self) -> dict:
        """env بدون سکرت‌ها — تا کدِ اجراشده نتواند کلیدهای API را بخواند."""
        return {k: v for k, v in os.environ.items()
                if not any(s in k.upper() for s in self._SECRET_ENV)}

    def run(self, code: str = "", **_) -> ToolResult:
        workdir = tempfile.mkdtemp(prefix="orch_run_")
        try:
            with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False,
                                             encoding="utf-8", dir=workdir) as f:
                f.write(code)
                fname = f.name
            proc = subprocess.run(
                ["python", fname], capture_output=True, text=True,
                timeout=self.timeout,
                cwd=workdir,               # پوشه‌ی کاریِ جدا، نه ریشه‌ی سرور
                env=self._safe_env(),      # بدون سکرت‌ها
            )
            os.unlink(fname)
            out = proc.stdout
            if proc.returncode != 0:
                return ToolResult(False, out, proc.stderr)
            return ToolResult(True, out)
        except subprocess.TimeoutExpired:
            return ToolResult(False, "", f"زمان اجرا از {self.timeout}s گذشت.")
        except Exception as e:  # noqa: BLE001
            return ToolResult(False, "", f"{type(e).__name__}: {e}")
        finally:
            try:
                import shutil as _sh
                _sh.rmtree(workdir, ignore_errors=True)
            except Exception:  # noqa: BLE001
                pass


# ===========================================================================
# 3) SelfDebugger — خطایابی خودکار کدهای تولیدی
# ===========================================================================
class SelfDebugger:
    """
    حلقه‌ی «تولید کد -> اجرا -> در صورت خطا، اصلاح با LLM -> اجرای مجدد».
    خروجی: (کدِ کارکننده، خروجی اجرا، تعداد تلاش‌ها).
    """

    def __init__(self, router: LLMRouter, runner: RunPythonTool,
                 max_attempts: int = 4):
        self.router = router
        self.runner = runner
        self.max_attempts = max_attempts

    @staticmethod
    def _extract_code(text: str) -> str:
        m = re.search(r"```(?:python)?\s*(.*?)```", text, re.S)
        return (m.group(1) if m else text).strip()

    @staticmethod
    def _static_check(code: str) -> Optional[str]:
        """بررسی سریع سینتکس قبل از اجرا (بدون هزینه‌ی subprocess)."""
        try:
            ast.parse(code)
            return None
        except SyntaxError as e:
            return f"SyntaxError: {e}"

    def solve(self, task_prompt: str,
              chain: Optional[List[Tuple[str, str]]] = None) -> Dict[str, Any]:
        messages = [
            {"role": "system", "content":
                "تو یک مهندس پایتونِ دقیق هستی. فقط کد صحیح و قابل‌اجرا تولید کن. "
                "کد را داخل بلوک ```python بگذار."},
            {"role": "user", "content": task_prompt},
        ]
        history: List[Dict[str, Any]] = []
        code = ""
        for attempt in range(1, self.max_attempts + 1):
            if chain:
                resp = self.router.complete_chain(messages, chain)
            else:
                resp = self.router.complete(messages, task="coding")
            code = self._extract_code(resp.text)

            syn = self._static_check(code)
            if syn:
                result = ToolResult(False, "", syn)
            else:
                result = self.runner.run(code=code)

            history.append({"attempt": attempt, "ok": result.ok,
                            "error": result.error[:500]})
            log.info("SelfDebugger تلاش %d — ok=%s", attempt, result.ok)

            if result.ok:
                return {"ok": True, "code": code, "output": result.output,
                        "attempts": attempt, "history": history}

            # فیدبک خطا به مدل برای اصلاح
            messages.append({"role": "assistant", "content": resp.text})
            messages.append({"role": "user", "content":
                f"اجرای کد با خطای زیر شکست خورد. آن را اصلاح کن و کل کدِ "
                f"اصلاح‌شده را دوباره بده:\n\n{result.error}"})

        return {"ok": False, "code": code, "output": "",
                "attempts": self.max_attempts, "history": history}


# ===========================================================================
# 4) ReasoningLayer — استدلال پیشرفته (Plan -> Act -> Reflect)
# ===========================================================================
class ReasoningLayer:
    """
    قبل از حلقه‌ی اجرا یک برنامه (plan) تولید می‌کند و بعد از هر پاسخ نهایی
    یک self-critique انجام می‌دهد تا کیفیت خروجی را بالا ببرد.
    """

    def __init__(self, router: LLMRouter):
        self.router = router

    def plan(self, goal: str, context: str = "") -> List[str]:
        prompt = (
            f"هدف:\n{goal}\n\n{context}\n\n"
            "این هدف را به گام‌های اجرایی، کوتاه و مرتب تجزیه کن. "
            "خروجی را فقط به‌صورت لیست شماره‌دار بده."
        )
        resp = self.router.complete(
            [{"role": "user", "content": prompt}], task="reasoning")
        steps = re.findall(r"^\s*\d+[.)]\s*(.+)$", resp.text, re.M)
        return steps or [resp.text.strip()]

    def reflect(self, goal: str, answer: str) -> Dict[str, Any]:
        prompt = (
            f"هدف اصلی:\n{goal}\n\nپاسخ تولیدشده:\n{answer}\n\n"
            "به‌عنوان یک منتقدِ سخت‌گیر بررسی کن: آیا پاسخ هدف را کامل برآورده "
            "کرده؟ نقاط ضعف را فهرست کن و در پایان یک نمره از 0 تا 10 با فرمت "
            "SCORE: <عدد> بده."
        )
        resp = self.router.complete(
            [{"role": "user", "content": prompt}], task="reasoning")
        m = re.search(r"SCORE:\s*(\d+(?:\.\d+)?)", resp.text)
        score = float(m.group(1)) if m else None
        return {"critique": resp.text, "score": score}


# ===========================================================================
# هسته‌ی ایجنت — حلقه‌ی ReAct که همه‌ی لایه‌ها را کنار هم می‌آورد
# ===========================================================================
ACTION_RE = re.compile(
    r"ACTION:\s*(?P<tool>[A-Z_]+)\s*(?P<args>\{.*?\})", re.S)


@dataclass
class AgentConfig:
    root_dir: str = "."
    memory_path: str = "agent_memory.jsonl"
    max_iterations: int = 10
    reflect: bool = True
    reflect_threshold: float = 7.0   # زیر این نمره، یک بازنویسی انجام می‌شود


class AutonomousAgent:
    def __init__(self, config: Optional[AgentConfig] = None,
                 router: Optional[LLMRouter] = None):
        self.cfg = config or AgentConfig()
        self.router = router or LLMRouter()
        self.memory = LongTermMemory(self.cfg.memory_path)
        self.reasoner = ReasoningLayer(self.router)
        self.runner = RunPythonTool()
        self.debugger = SelfDebugger(self.router, self.runner)
        self.tools: Dict[str, Tool] = {
            t.name: t for t in [
                ReadFileTool(self.cfg.root_dir),
                WriteFileTool(self.cfg.root_dir),
                self.runner,
            ]
        }

    # ---- system prompt سازنده‌ی حلقه ----
    def _system_prompt(self) -> str:
        tool_docs = "\n".join(f"  - {t.name}: {t.description}"
                              for t in self.tools.values())
        return textwrap.dedent(f"""\
            تو یک ایجنت خودمختار هستی که با حلقه‌ی زیر کار می‌کنی:
            THOUGHT: استدلال کوتاه درباره‌ی گام بعد.
            ACTION: <TOOL_NAME> {{"arg": "value"}}   (در صورت نیاز به ابزار)
            وقتی به پاسخ نهایی رسیدی:
            FINAL: <پاسخ نهایی>

            ابزارهای موجود:
            {tool_docs}

            در هر پیام فقط یک ACTION یا یک FINAL بده.""")

    def _run_action(self, tool_name: str, args: Dict[str, Any]) -> ToolResult:
        tool = self.tools.get(tool_name)
        if not tool:
            return ToolResult(False, "", f"ابزار ناشناخته: {tool_name}")
        return tool.run(**args)

    # ---- حلقه‌ی اصلی ----
    def run(self, goal: str) -> Dict[str, Any]:
        log.info("هدف دریافت شد: %s", goal)

        # 1) یادآوری از حافظه + برنامه‌ریزی
        mem_ctx = self.memory.summarize_for_prompt(goal)
        plan = self.reasoner.plan(goal, mem_ctx)
        log.info("برنامه: %s", plan)

        messages = [
            {"role": "system", "content": self._system_prompt()},
            {"role": "user", "content":
                f"{mem_ctx}\n\nبرنامه‌ی پیشنهادی:\n" +
                "\n".join(f"{i+1}. {s}" for i, s in enumerate(plan)) +
                f"\n\nهدف: {goal}"},
        ]

        trace: List[Dict[str, Any]] = []
        final_answer = ""

        for step in range(1, self.cfg.max_iterations + 1):
            resp = self.router.complete(messages, task="reasoning")
            content = resp.text
            messages.append({"role": "assistant", "content": content})

            if "FINAL:" in content:
                final_answer = content.split("FINAL:", 1)[1].strip()
                trace.append({"step": step, "type": "final"})
                break

            m = ACTION_RE.search(content)
            if not m:
                # مدل چیزی برای اجرا نداد؛ همان را پاسخ نهایی بگیر
                final_answer = content.strip()
                break

            tool_name = m.group("tool")
            try:
                args = json.loads(m.group("args"))
            except json.JSONDecodeError:
                args = {}
            result = self._run_action(tool_name, args)

            obs = result.output if result.ok else f"ERROR: {result.error}"
            trace.append({"step": step, "tool": tool_name, "ok": result.ok})
            messages.append({"role": "user", "content": f"OBSERVATION:\n{obs}"})

        # 2) لایه‌ی بازتاب (self-critique) و در صورت لزوم بازنویسی
        reflection = None
        if self.cfg.reflect and final_answer:
            reflection = self.reasoner.reflect(goal, final_answer)
            if (reflection["score"] is not None
                    and reflection["score"] < self.cfg.reflect_threshold):
                log.info("نمره پایین (%.1f) — بازنویسی پاسخ", reflection["score"])
                fix = self.router.complete([
                    {"role": "user", "content":
                        f"هدف:\n{goal}\n\nپاسخ قبلی:\n{final_answer}\n\n"
                        f"نقد:\n{reflection['critique']}\n\n"
                        "با توجه به نقد، پاسخِ بهبودیافته‌ی نهایی را بده."}
                ], task="reasoning")
                final_answer = fix.text.strip()

        # 3) ثبت در حافظه‌ی بلندمدت
        self.memory.add(f"هدف: {goal}\nپاسخ: {final_answer[:800]}",
                        kind="episodic")

        return {"goal": goal, "plan": plan, "trace": trace,
                "answer": final_answer, "reflection": reflection}


# ===========================================================================
# لایه‌ی سازگاری با کد فعلی شما (FarashahOrchestraAgent)
# ===========================================================================
class FarashahOrchestraAgent:
    """
    نگه‌دارِ سازگاری با نسخه‌ی قبلی: همان امضاهای __init__ و run_cycle و
    execute_tool را حفظ می‌کند، اما زیر پوسته از AutonomousAgent و لایه‌های
    جدید (حافظه، خطایاب، استدلال، router با fallback) استفاده می‌کند.

    مهاجرت تدریجی: تستِ فعلی شما بدون هیچ تغییری کار می‌کند، و هر جا آماده
    بودید مستقیماً از AutonomousAgent استفاده کنید.
    """

    _PROVIDER_MAP = {"Together AI": "together", "OpenAI": "openai",
                     "Anthropic": "anthropic", "Gemini": "gemini"}

    def __init__(self, provider: str = "Together AI",
                 model: str = "deepseek-ai/DeepSeek-V3", root_dir: str = "."):
        self.provider = provider
        self.model = model
        self.memory: List[Dict[str, str]] = []
        pkey = self._PROVIDER_MAP.get(provider, "together")
        # router را طوری تنظیم می‌کنیم که پیش‌فرض به همان پرووایدر/مدل انتخابی برود
        routes = dict(LLMRouter.DEFAULT_ROUTES)
        routes["default"] = [(pkey, model)] + routes["default"]
        routes["coding"] = [(pkey, model)] + routes["coding"]
        self.agent = AutonomousAgent(AgentConfig(root_dir=root_dir), LLMRouter(routes=routes))

    def execute_tool(self, action_type: str, payload: Dict[str, Any]) -> str:
        """سازگار با امضای قبلی؛ کلیدِ filename را به path نگاشت می‌کند."""
        args = dict(payload)
        if "filename" in args:
            args["path"] = args.pop("filename")
        if action_type == "READ_FILE":
            r = self.agent.tools["READ_FILE"].run(**args)
            return f"SUCCESS:\n{r.output}" if r.ok else f"ERROR: {r.error}"
        if action_type == "WRITE_FILE":
            r = self.agent.tools["WRITE_FILE"].run(**args)
            return f"SUCCESS: {r.output}" if r.ok else f"ERROR: {r.error}"
        return "NO_ACTION"

    def run_cycle(self, user_instruction: str) -> str:
        """یک چرخه‌ی کامل با موتور جدید (شامل plan/act/reflect)."""
        out = self.agent.run(user_instruction)
        self.memory.append({"role": "user", "content": user_instruction})
        self.memory.append({"role": "assistant", "content": out["answer"]})
        print("\n--- 🤖 Live Agent ---")
        print(out["answer"])
        print("---------------------\n")
        return out["answer"]


# ===========================================================================
# نقطه‌ی ورود نمونه
# ===========================================================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Autonomous AI Agent Core")
    parser.add_argument("goal", nargs="?", help="هدفی که ایجنت باید انجام دهد")
    parser.add_argument("--root", default=".", help="ریشه‌ی مجاز فایل‌ها")
    parser.add_argument("--no-reflect", action="store_true")
    args = parser.parse_args()

    agent = AutonomousAgent(AgentConfig(root_dir=args.root,
                                        reflect=not args.no_reflect))
    print("پرووایدرهای در دسترس:", agent.router.available_providers())

    if args.goal:
        out = agent.run(args.goal)
        print("\n=== پاسخ نهایی ===\n", out["answer"])
    else:
        print("استفاده: python agent_core.py \"هدف شما اینجا\"")
