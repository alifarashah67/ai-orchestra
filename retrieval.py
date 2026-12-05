"""
retrieval.py — لایه‌ی بازیابی (RAG) روی فایل‌های پروژه

چرا جدا از agent_core: بازیابی یک مسئله‌ی مستقل از مدل است و باید بدون هیچ
پرووایدری قابل تست باشد.

طراحی:
  - فایل‌های متنی پروژه کشف می‌شوند (با احترام به .gitignoreهای رایج و سقف حجم).
  - هر فایل به قطعه‌های همپوشان (chunk) شکسته می‌شود تا جمله‌ها وسط قطع نشوند.
  - امتیازدهی TF-IDF محلی و بدون وابستگی؛ اگر embed_fn داده شود، امتیاز ترکیبی
    (هیبرید) می‌شود تا هم تطابق لفظی و هم معنایی پوشش داده شود.
  - ایندکس با امضای (مسیر، mtime، اندازه) کش می‌شود؛ فقط وقتی چیزی عوض شده
    دوباره ساخته می‌شود.
"""
from __future__ import annotations

import hashlib
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

TEXT_EXT = {
    ".py", ".js", ".ts", ".jsx", ".tsx", ".json", ".md", ".txt", ".html",
    ".css", ".scss", ".c", ".cpp", ".h", ".hpp", ".cs", ".java", ".go",
    ".rs", ".rb", ".php", ".sql", ".sh", ".bash", ".yml", ".yaml", ".toml",
    ".ini", ".cfg", ".env.example", ".vue", ".svelte", ".kt", ".swift",
    ".dockerfile", ".gradle", ".xml", ".tf",
}
SKIP_DIRS = {
    ".git", "node_modules", "__pycache__", ".venv", "venv", "env", "dist",
    "build", ".next", ".nuxt", "target", "vendor", ".idea", ".vscode",
    "site-packages", ".mypy_cache", ".pytest_cache", "coverage", ".cache",
}
MAX_FILE_BYTES = 400_000
MAX_FILES = 600


def is_text_file(p: Path) -> bool:
    if p.suffix.lower() in TEXT_EXT:
        return True
    return p.name.lower() in {"dockerfile", "makefile", "procfile", "readme"}


def iter_text_files(root: Path, max_files: int = MAX_FILES) -> List[Path]:
    out: List[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames
                       if d not in SKIP_DIRS and not d.startswith(".")]
        for fn in filenames:
            p = Path(dirpath) / fn
            try:
                if not is_text_file(p) or p.stat().st_size > MAX_FILE_BYTES:
                    continue
            except OSError:
                continue
            out.append(p)
            if len(out) >= max_files:
                return out
    return out


def chunk_text(text: str, size: int = 900, overlap: int = 150) -> List[str]:
    """
    قطعه‌بندی با همپوشانی، ترجیحاً روی مرزِ خط تا کد وسط تابع قطع نشود.
    """
    if len(text) <= size:
        return [text] if text.strip() else []
    chunks: List[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + size, n)
        if end < n:
            # به عقب برگرد تا نزدیک‌ترین خطِ خالی یا newline
            window = text[start:end]
            cut = window.rfind("\n\n")
            if cut < size * 0.4:
                cut = window.rfind("\n")
            if cut > size * 0.4:
                end = start + cut
        piece = text[start:end]
        if piece.strip():
            chunks.append(piece)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks


_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]+|\d+|[؀-ۿ]+")

# کلمات پرتکرارِ بی‌بار که فقط نویز اضافه می‌کنند
STOPWORDS = {
    "the", "and", "for", "are", "but", "not", "you", "all", "can", "has",
    "have", "was", "were", "with", "this", "that", "from", "they", "will",
    "would", "there", "their", "what", "when", "where", "which", "who",
    "how", "why", "does", "did", "into", "over", "then", "than", "them",
    "some", "such", "only", "other", "about", "also", "been", "being",
    "get", "got", "out", "its", "his", "her", "our", "your", "it's",
    "should", "could", "must", "may", "might", "shall", "here", "very",
    "just", "like", "make", "made", "use", "used", "using", "one", "two",
    "to", "of", "in", "on", "at", "is", "it", "be", "as", "by", "or", "an",
    "if", "do", "we", "my", "so", "no", "up", "am", "any", "was",
    "به", "از", "در", "که", "را", "با", "این", "است", "برای", "های", "می",
    "شود", "کن", "کند", "هم", "یک", "تا", "بر", "یا", "اگر", "بود", "شده",
    "من", "ما", "شما", "آن", "چه", "کجا", "چطور", "چرا", "باید",
}

# پسوندهای رایج انگلیسی برای ریشه‌یابیِ سبک — تا saved با save یکی شود
_SUFFIXES = ("ingly", "edly", "ing", "ers", "ies", "ed", "es", "er", "ly", "s")


def stem(word: str) -> str:
    if len(word) <= 4 or not word.isascii():
        return word
    for suf in _SUFFIXES:
        if word.endswith(suf) and len(word) - len(suf) >= 3:
            base = word[:-len(suf)]
            if suf == "ies":
                return base + "y"
            # دو حرف تکراری انتهایی را ساده کن: stopped -> stop
            if len(base) > 3 and base[-1] == base[-2]:
                base = base[:-1]
            return base
    return word


def _split_camel(t: str) -> List[str]:
    return [p for p in re.split(r"(?<=[a-z0-9])(?=[A-Z])", t) if len(p) > 1]


def tokenize(text: str, keep_stop: bool = False) -> List[str]:
    """
    توکن‌های کد-دوست: snake_case و camelCase را می‌شکند، ریشه‌یابیِ سبک می‌کند
    و کلمات بی‌بار را دور می‌ریزد. فارسی هم پوشش دارد.
    """
    raw = _TOKEN_RE.findall(text)
    out: List[str] = []
    for tok in raw:
        parts = [tok] + _split_camel(tok)
        if "_" in tok:
            parts.extend(x for x in tok.split("_") if len(x) > 1)
        for p in parts:
            p = p.lower()
            if not keep_stop and (p in STOPWORDS or len(p) < 2):
                continue
            out.append(stem(p))
    return out


@dataclass
class Chunk:
    path: str          # نسبت به ریشه‌ی پروژه
    index: int         # شماره‌ی قطعه در فایل
    text: str
    tf: Dict[str, int] = field(default_factory=dict)
    length: int = 0
    embedding: Optional[List[float]] = None


class ProjectIndex:
    """ایندکس قابل‌جست‌وجوی فایل‌های یک پوشه."""

    def __init__(self, root: str,
                 embed_fn: Optional[Callable[[str], List[float]]] = None,
                 embed_many_fn: Optional[Callable[[List[str]], List]] = None):
        self.root = Path(root).resolve()
        self.embed_fn = embed_fn
        # دسته‌ای؛ برای re-rank استفاده می‌شود
        self.embed_many_fn = embed_many_fn
        self.chunks: List[Chunk] = []
        self.df: Dict[str, int] = {}
        self._signature: Optional[frozenset] = None
        self._emb_cache: Dict[str, List[float]] = {}   # sha1(text) -> vector

    # ---- امضای وضعیت فایل‌ها برای تشخیص تغییر ----
    def _sig(self, files: List[Path]) -> frozenset:
        items = []
        for f in files:
            try:
                st = f.stat()
                items.append((str(f), int(st.st_mtime), st.st_size))
            except OSError:
                continue
        return frozenset(items)

    def build(self, force: bool = False) -> "ProjectIndex":
        files = iter_text_files(self.root)
        sig = self._sig(files)
        if not force and sig == self._signature and self.chunks:
            return self                      # چیزی عوض نشده
        self.chunks, self.df = [], {}
        for f in files:
            try:
                text = f.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            try:
                rel = str(f.relative_to(self.root))
            except ValueError:
                rel = f.name
            for i, piece in enumerate(chunk_text(text)):
                toks = tokenize(piece)
                if not toks:
                    continue
                tf: Dict[str, int] = {}
                for t in toks:
                    tf[t] = tf.get(t, 0) + 1
                ch = Chunk(path=rel, index=i, text=piece, tf=tf, length=len(toks))
                self.chunks.append(ch)
                for t in tf:
                    self.df[t] = self.df.get(t, 0) + 1
        self._signature = sig
        return self

    # ---- امبدینگِ تنبل با کش: فقط برای نامزدهای برتر، نه کل پروژه ----
    def _embed_chunks(self, chunks: List[Chunk]) -> None:
        if not (self.embed_many_fn or self.embed_fn):
            return
        todo, keys = [], []
        for ch in chunks:
            key = hashlib.sha1(ch.text.encode("utf-8", "replace")).hexdigest()
            cached = self._emb_cache.get(key)
            if cached is not None:
                ch.embedding = cached
            elif ch.embedding is None:
                todo.append(ch.text[:4000])
                keys.append((key, ch))
        if not todo:
            return
        try:
            if self.embed_many_fn:
                vecs = self.embed_many_fn(todo)
            else:
                vecs = [self.embed_fn(t) for t in todo]
        except Exception:  # noqa: BLE001
            return                      # امبدینگ در دسترس نیست → فقط BM25
        for (key, ch), v in zip(keys, vecs or []):
            if v:
                ch.embedding = v
                self._emb_cache[key] = v

    # ---- امتیازدهی: BM25 ----
    # k1 اشباعِ تکرار را کنترل می‌کند، b شدتِ نرمال‌سازی طول را.
    BM25_K1 = 1.5
    BM25_B = 0.75

    @property
    def avg_len(self) -> float:
        if not self.chunks:
            return 1.0
        return sum(c.length for c in self.chunks) / len(self.chunks)

    def _idf(self, term: str) -> float:
        n = len(self.chunks)
        df = self.df.get(term, 0)
        # idfِ BM25؛ کفِ مثبت می‌گذاریم تا کلمات خیلی رایج منفی نشوند
        return max(0.01, math.log(1 + (n - df + 0.5) / (df + 0.5)))

    def _bm25(self, ch: Chunk, q_terms: set, avg: float) -> float:
        s = 0.0
        for t in q_terms:
            f = ch.tf.get(t)
            if not f:
                continue
            denom = f + self.BM25_K1 * (
                1 - self.BM25_B + self.BM25_B * (ch.length / (avg or 1)))
            s += self._idf(t) * (f * (self.BM25_K1 + 1)) / (denom or 1)
        return s

    @staticmethod
    def _cosine(a: List[float], b: List[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a)) or 1e-9
        nb = math.sqrt(sum(y * y for y in b)) or 1e-9
        return dot / (na * nb)

    def search(self, query: str, k: int = 6,
               path_filter: str = "") -> List[Dict]:
        self.build()
        if not self.chunks:
            return []
        q_terms = tokenize(query)
        if not q_terms:
            return []
        q_set = set(q_terms)
        avg = self.avg_len
        ql = query.lower()
        scored: List[Tuple[float, Chunk]] = []
        for ch in self.chunks:
            if path_filter and path_filter.lower() not in ch.path.lower():
                continue
            s = self._bm25(ch, q_set, avg)
            # تقویت‌ها: عبارت دقیق، و تطابق با مسیر/نام فایل
            if len(ql) > 3 and ql in ch.text.lower():
                s += 3.0
            hit = len(q_set & set(tokenize(ch.path)))
            if hit:
                s += 1.2 * hit
            if s > 0:
                scored.append((s, ch))
        scored.sort(key=lambda x: x[0], reverse=True)

        # ---- re-rank معنایی روی نامزدهای برتر (نه کل پروژه) ----
        if (self.embed_many_fn or self.embed_fn) and scored:
            pool = [ch for _, ch in scored[:max(k * 5, 25)]]
            self._embed_chunks(pool)
            qv = None
            try:
                qv = (self.embed_many_fn([query])[0] if self.embed_many_fn
                      else self.embed_fn(query))
            except Exception:  # noqa: BLE001
                qv = None
            if qv:
                top = max(s for s, _ in scored) or 1.0
                blended = []
                for s, ch in scored:
                    if ch in pool and ch.embedding:
                        # BM25 نرمال‌شده + شباهت معنایی، وزنِ برابر
                        blended.append((s / top + self._cosine(qv, ch.embedding), ch))
                    else:
                        blended.append((s / top, ch))
                blended.sort(key=lambda x: x[0], reverse=True)
                scored = blended

        out: List[Dict] = []
        seen_paths: Dict[str, int] = {}
        for s, ch in scored:
            # حداکثر ۲ قطعه از یک فایل، تا تنوع منابع حفظ شود
            if seen_paths.get(ch.path, 0) >= 2:
                continue
            seen_paths[ch.path] = seen_paths.get(ch.path, 0) + 1
            out.append({"path": ch.path, "chunk": ch.index,
                        "score": round(s, 3), "text": ch.text})
            if len(out) >= k:
                break
        return out

    def stats(self) -> Dict:
        self.build()
        files = {c.path for c in self.chunks}
        return {"files": len(files), "chunks": len(self.chunks),
                "terms": len(self.df), "root": str(self.root)}


# ---- کشِ ایندکس به‌ازای هر پوشه ----
_INDEXES: Dict[str, ProjectIndex] = {}


def get_index(root: str,
              embed_fn: Optional[Callable[[str], List[float]]] = None,
              embed_many_fn: Optional[Callable[[List[str]], List]] = None
              ) -> ProjectIndex:
    key = str(Path(root).resolve())
    idx = _INDEXES.get(key)
    if idx is None:
        idx = ProjectIndex(key, embed_fn=embed_fn, embed_many_fn=embed_many_fn)
        _INDEXES[key] = idx
    else:                       # اگر بعداً کلید API آمد، امبدینگ را وصل کن
        if embed_fn and not idx.embed_fn:
            idx.embed_fn = embed_fn
        if embed_many_fn and not idx.embed_many_fn:
            idx.embed_many_fn = embed_many_fn
    return idx
