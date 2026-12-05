FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# --- Chromium برای ابزارِ BROWSER_TEST (اجرا و اسکرین‌شاتِ صفحه/بیلدِ web) ---
RUN playwright install --with-deps chromium

# --- Godot 4 (headless) — تا ایجنت‌ها بازیِ واقعیِ Godot را اجرا/تست/اعتبارسنجی کنند ---
# GDScript و صحنه‌ها (.tscn) متن‌اند، پس ایجنت‌ها با WRITE_FILE می‌سازند و با ابزارِ GODOT تست می‌کنند.
ENV GODOT_VERSION=4.3-stable
RUN apt-get update && apt-get install -y --no-install-recommends \
        wget unzip ca-certificates \
        libx11-6 libxcursor1 libxinerama1 libxrandr2 libxi6 \
        libgl1 libglu1-mesa libfontconfig1 libasound2 \
    && wget -q "https://github.com/godotengine/godot/releases/download/${GODOT_VERSION}/Godot_v${GODOT_VERSION}_linux.x86_64.zip" -O /tmp/godot.zip \
    && unzip -q /tmp/godot.zip -d /tmp/godot \
    && mv /tmp/godot/Godot_v${GODOT_VERSION}_linux.x86_64 /usr/local/bin/godot \
    && chmod +x /usr/local/bin/godot \
    && apt-get purge -y wget unzip && apt-get autoremove -y \
    && rm -rf /tmp/godot* /var/lib/apt/lists/*
# نکته: برای action=export به export templates نیاز است (~۵۰۰MB). وقتی خواستی
# بیلدِ انتشار بگیری، یک‌بار روی سرور نصبشان کن (دستورش در پیام آمده) — تا image سبک بماند.

COPY . .

# داده‌های ماندگار (تاریخچه‌ی چت + ایجنت‌ها) اینجا نگه داشته می‌شوند
VOLUME ["/data"]
ENV ORCHESTRA_STORE=/data/orchestra_store.json
# config روی volume تا ایجنت‌های ساخته‌شده با rebuild پاک نشوند
ENV ORCHESTRA_CONFIG=/data/config.json
ENV HOST=0.0.0.0
ENV PORT=5000
EXPOSE 5000

CMD ["gunicorn", "app:app", "--bind", "0.0.0.0:5000", "--timeout", "600", \
     "--workers", "1", "--threads", "8", "--worker-class", "gthread"]
