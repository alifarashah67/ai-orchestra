"""
observability.py — لایه‌ی LLMOps

سه چیز که بدون آنها نمی‌شود فهمید سیستم واقعاً بهتر شده یا نه:

  1) TraceStore  : ثبت هر اجرا (مدل‌ها، تأخیر، هزینه، گام‌های ابزار، خطا) روی
                   دیسک، تا بتوان بعداً پرسید «چرا این جواب کند/گران/غلط بود؟».
  2) lint_config : بررسی‌های قطعی و بدون هزینه‌ی مدل روی پیکربندی تیم —
                   مدلِ ناموجود، نبودِ fallback، قرارداد ناقصِ پرامپت و…
  3) run_eval    : اجرای مجموعه‌ی آزمون روی پیکربندی فعلی و مقایسه با اجرای
                   قبلی، تا تغییرِ مدیر خودمختار قابل سنجش باشد.

هیچ‌کدام به پرووایدر خاصی وابسته نیستند و ۲ و ۳ بدون کلید API هم بخشی از
کارشان را انجام می‌دهند.
"""
from __future__ import annotations

import json
import re
import time
import uuid
from pathlib import Path
from typing import Callable, Dict, List, Optional

# ---------------------------------------------------------------------------
# 1) ثبت اجراها
# ---------------------------------------------------------------------------
class TraceStore:
    """ذخیره‌ی append-only روی JSONL با هرس خودکار."""

    def __init__(self, path: str = "traces.jsonl", max_records: int = 3000):
        self.path = Path(path)
        self.max_records = max_records
        self._buf: List[Dict] = []
        self._load()

    def _load(self):
        if not self.path.exists():
            return
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return
        for ln in lines[-self.max_records:]:
            ln = ln.strip()
            if ln:
                try:
                    self._buf.append(json.loads(ln))
                except json.JSONDecodeError:
                    continue

    def add(self, **rec) -> Dict:
        rec.setdefault("id", "t" + uuid.uuid4().hex[:10])
        rec.setdefault("ts", time.time())
        self._buf.append(rec)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except OSError:
            pass
        if len(self._buf) > self.max_records * 1.3:
            self._compact()
        return rec

    def _compact(self):
        self._buf = self._buf[-self.max_records:]
        try:
            with self.path.open("w", encoding="utf-8") as f:
                for r in self._buf:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def recent(self, n: int = 50, kind: str = "", agent: str = "") -> List[Dict]:
        out = [r for r in self._buf
               if (not kind or r.get("kind") == kind)
               and (not agent or r.get("agent") == agent)]
        return list(reversed(out[-n:]))

    def stats(self, window_s: int = 24 * 3600) -> Dict:
        cutoff = time.time() - window_s
        rows = [r for r in self._buf if r.get("ts", 0) >= cutoff]
        if not rows:
            return {"runs": 0, "window_hours": round(window_s / 3600)}
        lat = [r.get("latency_s", 0) for r in rows if r.get("latency_s")]
        lat_sorted = sorted(lat)

        def pct(p):
            if not lat_sorted:
                return 0.0
            i = min(len(lat_sorted) - 1, int(len(lat_sorted) * p))
            return round(lat_sorted[i], 2)

        by_agent: Dict[str, Dict] = {}
        by_model: Dict[str, int] = {}
        for r in rows:
            a = r.get("agent") or r.get("mode") or "?"
            e = by_agent.setdefault(a, {"runs": 0, "errors": 0, "latency": 0.0,
                                        "cost": 0.0, "steps": 0})
            e["runs"] += 1
            e["errors"] += 0 if r.get("ok", True) else 1
            e["latency"] += r.get("latency_s", 0) or 0
            e["cost"] += r.get("cost", 0) or 0
            e["steps"] += r.get("steps", 0) or 0
            for m in (r.get("models") or []):
                by_model[m] = by_model.get(m, 0) + 1
        for e in by_agent.values():
            e["avg_latency"] = round(e["latency"] / max(1, e["runs"]), 2)
            e["cost"] = round(e["cost"], 4)
            e.pop("latency", None)
        errs = sum(1 for r in rows if not r.get("ok", True))
        return {
            "runs": len(rows),
            "errors": errs,
            "error_rate": round(errs / len(rows), 3),
            "avg_latency": round(sum(lat) / len(lat), 2) if lat else 0,
            "p50_latency": pct(0.5),
            "p95_latency": pct(0.95),
            "cost": round(sum(r.get("cost", 0) or 0 for r in rows), 4),
            "tool_steps": sum(r.get("steps", 0) or 0 for r in rows),
            "by_agent": dict(sorted(by_agent.items(),
                                    key=lambda kv: -kv[1]["runs"])[:12]),
            "top_models": dict(sorted(by_model.items(),
                                      key=lambda kv: -kv[1])[:8]),
            "window_hours": round(window_s / 3600),
        }


# ---------------------------------------------------------------------------
# 2) بررسی سلامتِ پیکربندی — قطعی، بدون فراخوانی مدل
# ---------------------------------------------------------------------------
CONTRACT_SECTIONS = ("GOAL", "CONSTRAINTS", "FORMAT")
RISKY_TOOLS = ("WRITE_FILE", "RUN_PYTHON")


def lint_config(orch) -> List[Dict]:
    """
    برمی‌گرداند فهرستی از یافته‌ها: {level: fail|warn|ok, agent, message}
    این‌ها همان چیزهایی‌اند که در عمل سیستم را خراب کردند.
    """
    out: List[Dict] = []

    def add(level, message, agent=""):
        out.append({"level": level, "agent": agent, "message": message})

    try:
        avail = orch.get_all_available_models()
    except Exception:  # noqa: BLE001
        avail = {}
    blocked = set(getattr(orch.router, "blocked", set()) or set())
    have_catalog = bool(avail)

    for key, role in orch.team.items():
        chain = role.chain()
        # مدل‌های ناموجود یا از کار افتاده
        for prov, mid in [tuple(m) for m in chain] + (
                [tuple(role.cheap_model)] if role.cheap_model else []):
            if (prov, mid) in blocked:
                add("fail", f"از مدلِ از کار افتاده استفاده می‌کند: {prov}/{mid}", key)
            elif have_catalog:
                known = avail.get(prov)
                if known is None:
                    add("warn", f"پرووایدر «{prov}» در دسترس نیست ({mid})", key)
                elif mid not in known:
                    add("fail", f"مدل وجود ندارد: {prov}/{mid}", key)
        # مقاومت در برابر قطعی
        if not chain:
            add("warn", "هیچ مدلی پین نشده — کاملاً به مسیر خودکار وابسته است", key)
        elif len(chain) == 1:
            add("warn", "fallback ندارد؛ با یک خطا متوقف می‌شود", key)
        elif chain[0][0] == chain[1][0]:
            add("warn", "Primary و Fallback از یک پرووایدرند — قطعیِ آن سرویس "
                        "هر دو را می‌خواباند", key)
        # قرارداد پرامپت
        persona = role.persona or ""
        if len(persona.strip()) < 40:
            add("warn", "role prompt خیلی کوتاه است", key)
        else:
            missing = [s for s in CONTRACT_SECTIONS if s not in persona.upper()]
            if len(missing) == len(CONTRACT_SECTIONS):
                add("warn", "قرارداد پرامپت ندارد (GOAL/CONSTRAINTS/FORMAT)", key)
            elif missing:
                add("warn", "در قرارداد پرامپت ندارد: " + ", ".join(missing), key)
        # ابزارهای پرخطر
        risky = [t for t in (role.tools or []) if t in RISKY_TOOLS]
        if risky:
            add("warn", "ابزار پرخطر دارد: " + ", ".join(risky), key)

    # جریان تیم
    lead = orch.detect_lead()
    if not lead or lead not in orch.team:
        add("fail", "رهبر تیم مشخص نیست", "")
    if orch.pipeline_mode == "manual":
        missing = [k for k in orch.pipeline if k not in orch.team]
        if missing:
            add("fail", "ترتیب دستی به ایجنت‌های ناموجود اشاره دارد: "
                        + ", ".join(missing), "")
        elif not orch.pipeline:
            add("fail", "حالت دستی است ولی ترتیب خالی است", "")
    if not have_catalog:
        add("warn", "فهرست مدل‌ها در دسترس نبود — بررسیِ مدل‌ها ناقص است", "")

    if not out:
        add("ok", "همه‌چیز سالم است", "")
    return out


# ---------------------------------------------------------------------------
# 3) ارزیابی — آیا تغییرات واقعاً بهتر کرد؟
# ---------------------------------------------------------------------------
DEFAULT_SUITE: List[Dict] = [
    {"id": "code_basic", "agent": "coder",
     "prompt": "Write a Python function `slugify(text)` that lowercases, "
               "replaces non-alphanumeric runs with a single hyphen, and strips "
               "leading/trailing hyphens. Include a docstring.",
     "must_include": ["def slugify", "return"], "must_not_include": ["TODO"]},
    {"id": "review_finds_bug", "agent": "reviewer",
     "prompt": "Review this and name the security problem:\n"
               "```python\ndef login(u, p):\n    return u.password == p\n```",
     "must_include_any": ["plain", "hash", "bcrypt", "plaintext", "متن ساده"]},
    {"id": "format_discipline", "agent": "documentation_writer",
     "prompt": "Document in at most 5 lines how to start this app with docker compose.",
     "must_include_any": ["docker", "compose"], "max_chars": 1200},
]


def _check_case(case: Dict, answer: str) -> Dict:
    """بررسی‌های قطعی — بدون مدل، بدون هزینه، بدون ابهام."""
    a = (answer or "")
    low = a.lower()
    fails: List[str] = []
    for s in case.get("must_include", []):
        if s.lower() not in low:
            fails.append(f"missing: {s!r}")
    anys = case.get("must_include_any") or []
    if anys and not any(s.lower() in low for s in anys):
        fails.append("none of: " + ", ".join(repr(s) for s in anys))
    for s in case.get("must_not_include", []):
        if s.lower() in low:
            fails.append(f"should not contain: {s!r}")
    mx = case.get("max_chars")
    if mx and len(a) > int(mx):
        fails.append(f"too long: {len(a)} > {mx}")
    if not a.strip():
        fails.append("empty answer")
    return {"passed": not fails, "failures": fails}


def run_eval(orch, suite: Optional[List[Dict]] = None,
             runner: Optional[Callable[[Dict], Dict]] = None,
             judge: bool = False) -> Dict:
    """
    اجرای مجموعه آزمون. runner(case) باید {'answer','latency_s','models'} بدهد؛
    اگر ندهیم، خودمان از orch.run_agent استفاده می‌کنیم.
    judge=True یک نمره‌ی کیفی هم با مدل می‌گیرد (هزینه دارد).
    """
    suite = suite or DEFAULT_SUITE
    results: List[Dict] = []
    t_all = time.time()

    for case in suite:
        agent = case.get("agent") or ""
        t0 = time.time()
        answer, models, err = "", [], ""
        try:
            if runner:
                r = runner(case)
                answer = r.get("answer", "")
                models = r.get("models", [])
            elif agent and agent in orch.team:
                res = orch.run_agent(agent, case["prompt"], use_memory=False)
                answer, models = res.answer, res.contributors
            else:
                res = orch.ask(case["prompt"], use_memory=False)
                answer, models = res.answer, res.contributors
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"
        latency = round(time.time() - t0, 2)

        chk = _check_case(case, answer) if not err else {
            "passed": False, "failures": [err]}
        row = {"id": case.get("id", "?"), "agent": agent,
               "passed": chk["passed"], "failures": chk["failures"],
               "latency_s": latency, "models": models,
               "chars": len(answer or ""), "error": err,
               "answer_preview": (answer or "")[:400]}

        if judge and answer and not err:
            try:
                jr = orch.router.complete(
                    [{"role": "user", "content":
                      "Rate how well the ANSWER satisfies the REQUEST, 0-10. "
                      "Reply with only 'SCORE: <n>' then one short line of "
                      f"reasoning.\n\nREQUEST:\n{case['prompt']}\n\n"
                      f"ANSWER:\n{answer[:3000]}"}], task="reasoning")
                m = re.search(r"SCORE:\s*(\d+(?:\.\d+)?)", jr.text or "")
                if m:
                    row["score"] = float(m.group(1))
                    row["judge_note"] = (jr.text or "")[:200]
            except Exception:  # noqa: BLE001
                pass
        results.append(row)

    passed = sum(1 for r in results if r["passed"])
    scores = [r["score"] for r in results if "score" in r]
    return {
        "ts": time.time(),
        "total": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "pass_rate": round(passed / max(1, len(results)), 3),
        "avg_latency": round(
            sum(r["latency_s"] for r in results) / max(1, len(results)), 2),
        "avg_score": round(sum(scores) / len(scores), 2) if scores else None,
        "duration_s": round(time.time() - t_all, 2),
        "results": results,
    }


def compare_runs(prev: Optional[Dict], cur: Dict) -> Dict:
    """تشخیص پس‌رفت نسبت به اجرای قبلی."""
    if not prev:
        return {"baseline": True, "regressions": [], "improvements": []}
    prev_map = {r["id"]: r for r in prev.get("results", [])}
    regressions, improvements = [], []
    for r in cur.get("results", []):
        p = prev_map.get(r["id"])
        if not p:
            continue
        if p["passed"] and not r["passed"]:
            regressions.append({"id": r["id"], "failures": r["failures"]})
        elif not p["passed"] and r["passed"]:
            improvements.append({"id": r["id"]})
    return {
        "baseline": False,
        "pass_rate_delta": round(cur["pass_rate"] - prev.get("pass_rate", 0), 3),
        "latency_delta": round(cur["avg_latency"] - prev.get("avg_latency", 0), 2),
        "regressions": regressions,
        "improvements": improvements,
    }
