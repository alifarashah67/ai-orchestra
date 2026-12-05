# AI Orchestra 🎼

مغزِ مشترکِ اکوسیستم — یک ایجنت که همه‌ی AIها را با هم ترکیب می‌کند و از یک رابطِ واحد در همه‌ی پروژه‌ها (mycs.app، Project Cell، Project History) استفاده می‌شود.

## چه می‌کند

سه حالتِ همکاری دارد و در حالتِ `auto` خودش بر اساس نوعِ کار یکی را انتخاب می‌کند:

- **route** — برای هر کار، بهترین/سریع‌ترین مدل خودکار انتخاب می‌شود.
- **roles** — تیمی از نقش‌های تخصصی: `Architect → Coder (+ خطایابِ خودکار) → Reviewer`.
- **ensemble** — یک سوال به چند مدل می‌رود و یک «داور» جواب‌ها را در یک پاسخِ بهتر ادغام می‌کند.

زیرِ پوسته: روتینگِ چندپرووایدری با fallback، حافظه‌ی بلندمدت، خطایابِ خودکارِ کد، و لایه‌ی استدلال.

## نصب

```bash
pip install -r requirements.txt
cp .env.example .env      # سپس کلیدهای API را داخل .env بگذار
```

فقط پرووایدرهایی که کلید دارند فعال می‌شوند؛ بقیه خودکار نادیده گرفته می‌شوند.

## استفاده

حالت چتِ تعاملی (برای استفاده‌ی روزانه):

```bash
python ai_orchestra.py --chat
```

دستورهای داخل چت: `/mode auto|route|roles|ensemble` · `/project <name>` · `/stats` · `/exit`

یک سوالِ تک‌خطی:

```bash
python ai_orchestra.py "یک تابع پایتون برای فیلتر فازیِ حرکت ماوس بنویس" --mode roles
```

از داخل کدِ پروژه‌ها:

```python
from ai_orchestra import build_orchestra, Mode

orch = build_orchestra(project="mycs.app")
res = orch.ask("این لاگِ حرکت ماوس مشکوک است؟", mode=Mode.AUTO)
print(res.answer, res.mode, res.contributors)
```

## فایل‌ها

- `agent_core.py` — هسته: پرووایدرها (retry/آمار/امبدینگ)، روتر، حافظه، خطایاب، استدلال، ابزارهای فایل.
- `ai_orchestra.py` — مغزِ ارکستر: سه حالتِ ترکیب + حالت چت.
- `config.json` — تنظیمِ مدل‌ها برای هر نوع کار و personaی نقش‌ها (بدون دست‌زدن به کد).
- `.env` — کلیدهای API.

## سفارشی‌سازی

برای عوض‌کردن مدل‌ها یا نقش‌ها فقط `config.json` را ویرایش کن — نیازی به تغییرِ کد نیست. مثلاً اگر بعداً ChatGPT Plus/Pro گرفتی، فقط ترتیبِ `routes` را عوض می‌کنی.
