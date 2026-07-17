"""
ai_orchestra.py — مغزِ مشترک اکوسیستم (AI Orchestra)
لایه‌ای که روی agent_core.py سوار می‌شود و «ترکیب همه‌ی AIها» را عملی می‌کند.

سه حالتِ همکاری، طبقِ تصمیمِ «ترکیبی از همه»:
  1) ROUTE    : برای هر کار، بهترین/سریع‌ترین مدل خودکار انتخاب می‌شود.
  2) ROLES    : تیمی از نقش‌های تخصصی (Architect -> Coder -> Reviewer) که
                هر نقش روی مدلِ مناسبِ خودش اجرا می‌شود و زنجیره‌ای کار می‌کنند.
  3) ENSEMBLE : یک سوال به چند مدل می‌رود، جواب‌ها با یک «داور» ادغام/انتخاب
                می‌شوند تا کیفیت بالاتر برود.

حالتِ AUTO خودش بر اساس نوعِ کار یکی از این سه را انتخاب می‌کند.

مصرف‌کننده‌ها: mycs.app (آنتی‌چیت)، Project Cell، Project History — همگی از
همین رابط واحد (`AIOrchestra.ask(...)`) استفاده می‌کنند.
"""

from __future__ import annotations

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

import re
import json
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional

# از هسته‌ی موجود استفاده می‌کنیم (بدون بازنویسی)
from agent_core import (
    LLMRouter, LongTermMemory, SelfDebugger, RunPythonTool, LLMResponse,
)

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
# نقش‌های تخصصی — هر نقش = یک عضو تیم روی مدلِ مناسبِ خودش
# ---------------------------------------------------------------------------
@dataclass
class Role:
    name: str
    task: str          # کلید روتینگ در LLMRouter: reasoning | coding | fast
    persona: str       # system prompt این نقش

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
}


# ---------------------------------------------------------------------------
# کشفِ زنده‌ی مدل‌ها + انتخابِ خودکارِ جدیدترین
# ---------------------------------------------------------------------------
# برای هر نوع کار: ترتیبِ (پرووایدر، کلیدواژه‌های خانواده‌ی مدل).
# سیستم از فهرستِ زنده‌ی هر پرووایدر، جدیدترین مدلِ منطبق را برمی‌دارد.
FAMILY_PREFS: Dict[str, List] = {
    "reasoning": [("anthropic", ["opus", "fable"]),
                  ("openai", ["o3", "o1", "gpt-5", "gpt-4"]),
                  ("together", ["deepseek", "qwen"])],
    "coding":    [("together", ["deepseek", "coder", "qwen"]),
                  ("anthropic", ["opus", "sonnet"]),
                  ("openai", ["gpt-5", "gpt-4"])],
    "fast":      [("together", ["llama", "turbo"]),
                  ("gemini", ["flash"]),
                  ("openai", ["mini"])],
    "creative":  [("openai", ["gpt-5", "gpt-4"]),
                  ("gemini", ["pro", "flash"]),
                  ("anthropic", ["sonnet"])],
    "default":   [("anthropic", ["sonnet", "opus"]),
                  ("openai", ["gpt-5", "gpt-4"]),
                  ("together", ["llama"])],
}


def _version_key(model_id: str):
    nums = re.findall(r"\d+", model_id)
    return tuple(int(n) for n in nums[:5]) if nums else (0,)


def pick_newest(models: List[Dict], keywords: List[str]) -> Optional[str]:
    """
    ترتیبِ کلیدواژه‌ها = اولویتِ رده. برای هر کلیدواژه، اگر مدلی منطبق بود،
    جدیدترینِ همان گروه انتخاب می‌شود؛ وگرنه به کلیدواژه‌ی بعدی می‌رود.
    این باعث می‌شود مثلاً «پیش‌فرض» اول sonnet را بگیرد نه گران‌ترین مدلِ نوتر را.
    """
    for kw in keywords:
        k = kw.lower()
        group = [m for m in models if k in str(m.get("id", "")).lower()]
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
        except Exception as e:  # noqa: BLE001
            log.warning("کشف مدل‌های %s ناموفق: %s", name, e)
            out[name] = []
    return out


def build_auto_routes(discovered: Dict[str, List[Dict]]) -> Dict[str, List]:
    routes: Dict[str, List] = {}
    for task, prefs in FAMILY_PREFS.items():
        chain = []
        for provider, kws in prefs:
            pick = pick_newest(discovered.get(provider, []), kws)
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


class AIOrchestra:
    def __init__(self,
                 router: Optional[LLMRouter] = None,
                 memory: Optional[LongTermMemory] = None,
                 team: Optional[Dict[str, Role]] = None,
                 project: str = "mycs.app"):
        self.router = router or LLMRouter()
        self.memory = memory or LongTermMemory("orchestra_memory.jsonl")
        self.team = team or DEFAULT_TEAM
        self.project = project
        self.debugger = SelfDebugger(self.router, RunPythonTool())
        self.discovered: Dict[str, List[Dict]] = {}
        # حافظه‌ی کوتاه‌مدتِ گفتگو (این نشست)
        self.history: List[Dict[str, str]] = []
        self.max_history = 24
        self.system_prompt = (
            "You are AI Orchestra, the development assistant for the mycs.app "
            "ecosystem. Be precise and concise, follow the prior conversation "
            "context, and reply in the same language the user writes in.")

    def reset(self):
        """پاک‌کردنِ حافظه‌ی کوتاه‌مدت (شروع گفتگوی جدید)."""
        self.history = []

    def _messages(self, system: Optional[str] = None) -> List[Dict[str, str]]:
        msgs: List[Dict[str, str]] = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.extend(self.history[-self.max_history:])
        return msgs

    # ---- کشف و بروزرسانیِ خودکارِ مدل‌ها ----
    def refresh_models(self) -> Dict:
        """از هر پرووایدر مدل‌های زنده را می‌گیرد و جدیدترین‌ها را در روترها می‌نشاند."""
        self.discovered = discover_models(self.router)
        auto = build_auto_routes(self.discovered)
        for task, chain in auto.items():
            if chain:
                self.router.routes[task] = chain
        return {"discovered": self.discovered, "routes": self.router.routes}

    # ---- رابط واحد ----
    def ask(self, prompt: str, mode: Mode = Mode.AUTO,
            use_memory: bool = True) -> OrchestraResult:
        # حافظه‌ی بلندمدت (روی دیسک): موارد مرتبط را به‌عنوان زمینه بیاور
        ltm = self.memory.summarize_for_prompt(prompt) if use_memory else ""
        system = self.system_prompt + (("\n\n" + ltm) if ltm else "")

        # پیام کاربر را به حافظه‌ی کوتاه‌مدتِ گفتگو اضافه کن (قبل از پردازش)
        self.history.append({"role": "user", "content": prompt})

        self._last_task = "default"
        if mode == Mode.AUTO:
            mode = self._classify(prompt)
            log.info("AUTO -> %s (task=%s)", mode.value, self._last_task)

        if mode == Mode.ROLES:
            result = self._roles_pipeline(prompt, system)
        elif mode == Mode.ENSEMBLE:
            result = self._ensemble(prompt, system)
        else:
            result = self._route(system, task=self._last_task)

        # جوابِ دستیار را هم در حافظه‌ی گفتگو نگه دار و طول را محدود کن
        self.history.append({"role": "assistant", "content": result.answer})
        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history:]

        if use_memory:
            self.memory.add(
                f"[{self.project}] Q: {prompt[:300]}\nA: {result.answer[:600]}",
                kind="episodic", mode=result.mode)
        return result

    # ---- عکس/ویدیو: مسیر بینایی ----
    VISION_PREFS = [("openai", ["gpt-5", "gpt-4o", "gpt-4"]),
                    ("anthropic", ["sonnet", "opus", "fable"]),
                    ("gemini", ["flash", "pro"])]

    def _pick_vision(self, provider_name: str) -> Optional[str]:
        for pname, kws in self.VISION_PREFS:
            if pname != provider_name:
                continue
            models = self.discovered.get(pname, [])
            pick = pick_newest(models, kws)
            if pick:
                return pick
            # fallback بدون کشف: از روت‌های فعلی همان پرووایدر
            for chain in self.router.routes.values():
                for pn, mid in chain:
                    if pn == pname:
                        return mid
        return None

    def ask_media(self, prompt: str, images: List[Dict] = None,
                  videos: List[Dict] = None) -> OrchestraResult:
        """تحلیل عکس (OpenAI/Anthropic/Gemini) و ویدیوی کوتاه (فقط Gemini)."""
        images = images or []
        videos = videos or []
        self.history.append({"role": "user", "content":
                             prompt + f" [{len(images)} image(s), {len(videos)} video(s) attached]"})
        last_err: Optional[Exception] = None

        if videos:  # ویدیو فقط از مسیر Gemini
            p = self.router.providers.get("gemini")
            if p and p.is_available():
                model = self._pick_vision("gemini") or "gemini-1.5-flash"
                try:
                    r = p.chat_media(prompt, images, videos, model)
                    self.history.append({"role": "assistant", "content": r.text})
                    return OrchestraResult(r.text, "vision",
                                           [f"gemini/{model}"])
                except Exception as e:  # noqa: BLE001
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
                return OrchestraResult(r.text, "vision", [f"{pname}/{model}"])
            except Exception as e:  # noqa: BLE001
                last_err = e
                log.warning("vision via %s failed: %s", pname, e)
        raise RuntimeError(f"No vision-capable provider succeeded: {last_err}")

    # ---- طبقه‌بندی سبک برای انتخاب حالت + رده‌ی مدل ----
    # هر پیامِ چت جداگانه طبقه‌بندی می‌شود؛ بنابراین وسطِ یک گفتگو،
    # کد به Claude/DeepSeek می‌رود، متن/طراحی به GPT، تحلیل سنگین به ensemble.
    def _classify(self, prompt: str) -> Mode:
        p = prompt.lower()
        coding_kw = ("code", "function", "bug", "python", "کد", "تابع", "باگ",
                     "implement", "پیاده", "class ", "def ", "refactor",
                     "script", "debug", "error", "خطا")
        creative_kw = ("design", "ui", "ux", "story", "write a", "copy",
                       "landing", "logo", "بنویس", "متن", "داستان", "شعر",
                       "طراحی رابط", "محتوا")
        hard_kw = ("architecture", "strategy", "معماری", "استراتژی", "تصمیم",
                   "compare", "trade-off", "چرا", "why", "analyze", "تحلیل")
        if any(k in p for k in coding_kw):
            self._last_task = "coding"
            return Mode.ROLES        # کدنویسی -> تیم + خطایاب
        if any(k in p for k in creative_kw):
            self._last_task = "creative"
            return Mode.ROUTE        # خلاقانه/طراحی -> مدلِ رده‌ی creative (GPT)
        if any(k in p for k in hard_kw) or len(prompt) > 500:
            self._last_task = "reasoning"
            return Mode.ENSEMBLE     # تصمیم‌های سنگین -> رأی‌گیری
        self._last_task = "default"
        return Mode.ROUTE            # بقیه -> سریع‌ترین مسیر

    # ---- حالت ۱: روتینگ (با کلِ تاریخچه‌ی گفتگو) ----
    def _route(self, system: Optional[str] = None,
               task: str = "default") -> OrchestraResult:
        resp = self.router.complete(self._messages(system), task=task)
        return OrchestraResult(resp.text, Mode.ROUTE.value,
                               [f"{resp.provider}/{resp.model}"])

    # ---- حالت ۲: تیم نقش‌ها (زنجیره‌ی معمار -> کدنویس -> بازبین) ----
    def _roles_pipeline(self, goal: str,
                        system: Optional[str] = None) -> OrchestraResult:
        contributors: List[str] = []
        # زمینه‌ی گفتگوی قبلی (به‌جز پیامِ فعلی) تا نقش‌ها ادامه‌دار باشند
        prev = self.history[-6:-1]
        convo = "\n".join(f"{m['role']}: {m['content']}" for m in prev)
        ctx = (f"Conversation context:\n{convo}\n\n" if convo else "")

        # ۱) معمار نقشه می‌کشد
        arch = self.team["architect"]
        plan = self.router.complete(
            [{"role": "system", "content": arch.system()},
             {"role": "user", "content": ctx + goal}], task=arch.task)
        contributors.append(f"Architect:{plan.provider}")

        # ۲) کدنویس + خطایابِ خودکار (اجرا و اصلاح)
        coder = self.team["coder"]
        coder_prompt = (f"نقشه‌ی معمار:\n{plan.text}\n\nهدف اصلی:\n{goal}\n\n"
                        "بر اساس نقشه، کدِ کاملِ قابل‌اجرا را بنویس.")
        dbg = self.debugger.solve(coder_prompt)
        contributors.append(f"Coder+SelfDebug(attempts={dbg['attempts']})")

        # ۳) بازبین نقد می‌کند
        reviewer = self.team["reviewer"]
        review = self.router.complete(
            [{"role": "system", "content": reviewer.system()},
             {"role": "user", "content":
                 f"این کد را بازبینی کن:\n\n```python\n{dbg['code']}\n```"}],
            task=reviewer.task)
        contributors.append(f"Reviewer:{review.provider}")

        answer = (
            f"### نقشه‌ی معماری\n{plan.text}\n\n"
            f"### کدِ نهایی (اجرا شد: {dbg['ok']})\n"
            f"```python\n{dbg['code']}\n```\n\n"
            f"### بازبینی\n{review.text}"
        )
        return OrchestraResult(answer, Mode.ROLES.value, contributors,
                               detail={"debug": dbg["history"]})

    # ---- حالت ۳: رأی‌گیری (چند مدل + داور) ----
    def _ensemble(self, prompt: str, system: Optional[str] = None,
                  task: str = "reasoning", k: int = 3) -> OrchestraResult:
        chain = self.router.routes.get(task, self.router.routes["default"])
        answers: List[str] = []
        contributors: List[str] = []
        seen = 0
        msgs = self._messages(system)  # کلِ تاریخچه به هر عضو
        for provider_name, model in chain:
            provider = self.router.providers.get(provider_name)
            if not provider or not provider.is_available():
                continue
            try:
                resp = provider.generate(msgs, model)
                answers.append(f"[{provider_name}] {resp.text}")
                contributors.append(f"{provider_name}/{model}")
                seen += 1
            except Exception as e:  # noqa: BLE001
                log.warning("ensemble member %s failed: %s", provider_name, e)
            if seen >= k:
                break

        if not answers:
            raise RuntimeError("هیچ پرووایدری برای ensemble در دسترس نبود.")
        if len(answers) == 1:
            return OrchestraResult(answers[0], Mode.ENSEMBLE.value, contributors)

        # داور: بهترین‌ها را ادغام می‌کند
        judge_prompt = (
            f"سوال اصلی:\n{prompt}\n\nچند پاسخ از مدل‌های مختلف:\n\n" +
            "\n\n---\n\n".join(answers) +
            "\n\nبه‌عنوان داور، این پاسخ‌ها را ارزیابی کن و یک پاسخِ نهاییِ "
            "واحد، دقیق و بهبودیافته بساز که بهترینِ همه را ترکیب کند."
        )
        judged = self.router.complete(
            [{"role": "user", "content": judge_prompt}], task="reasoning")
        contributors.append(f"Judge:{judged.provider}")
        return OrchestraResult(judged.text, Mode.ENSEMBLE.value, contributors,
                               detail={"members": answers})


# ---------------------------------------------------------------------------
# بارگذاری تنظیمات از config.json (اختیاری)
# ---------------------------------------------------------------------------
def load_config(path: str = "config.json") -> Dict:
    import os
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8-sig") as f:  # utf-8-sig: BOM را هم تحمل می‌کند
        return json.load(f)


def build_orchestra(project: str = "mycs.app",
                    config_path: str = "config.json") -> "AIOrchestra":
    cfg = load_config(config_path)
    routes = cfg.get("routes")
    router = LLMRouter(routes={k: [tuple(x) for x in v] for k, v in routes.items()}
                       ) if routes else LLMRouter()

    team = None
    if cfg.get("roles"):
        team = {k: Role(v["name"], v["task"], v["persona"])
                for k, v in cfg["roles"].items()}

    orch = AIOrchestra(router=router, team=team,
                       project=cfg.get("project", project))

    # اگر auto_models روشن باشد (پیش‌فرض)، جدیدترین مدل‌ها را زنده کشف و اعمال کن
    if cfg.get("auto_models", True):
        try:
            orch.refresh_models()
        except Exception as e:  # noqa: BLE001
            log.warning("بروزرسانیِ خودکارِ مدل‌ها ناموفق بود: %s", e)

    return orch


# ---------------------------------------------------------------------------
# حالت چتِ تعاملی (برای استفاده‌ی روزانه)
# ---------------------------------------------------------------------------
def repl(orch: "AIOrchestra", mode: Mode):
    print("🎼 AI Orchestra — حالت چت")
    print("پرووایدرها:", orch.router.available_providers() or "(هیچ کلیدی ست نشده)")
    print("دستورها: /mode auto|route|roles|ensemble  ·  /project <name>  ·  /stats  ·  /exit\n")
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
        except Exception as e:  # noqa: BLE001
            print("خطا:", e, "\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="AI Orchestra — مغز مشترک")
    parser.add_argument("prompt", nargs="?", help="سوال/دستور (بدون آن → حالت چت)")
    parser.add_argument("--mode", default="auto",
                        choices=[m.value for m in Mode])
    parser.add_argument("--project", default="mycs.app")
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--chat", action="store_true", help="حالت چت تعاملی")
    args = parser.parse_args()

    orch = build_orchestra(project=args.project, config_path=args.config)

    if args.chat or not args.prompt:
        repl(orch, Mode(args.mode))
    else:
        out = orch.ask(args.prompt, mode=Mode(args.mode))
        print(f"\n=== حالت: {out.mode} | مشارکت‌کنندگان: {out.contributors} ===\n")
        print(out.answer)
