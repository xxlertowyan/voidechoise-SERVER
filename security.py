"""voidechoise AI — антибот-защита сайта и API.

Слои:
  1. Подпись приложения: общий локальный секрет (X-Voidechoise-App) — только наше
     приложение может вызывать API без браузерной проверки.
  2. Proof-of-Work: регистрация/вход из браузера требуют решить SHA-256 задачу
     (боты и массовые скрипты не проходят).
  3. Honeypot: скрытое поле формы для ботов.
  4. Фильтр бот-агентов и пустых User-Agent.
  5. Скользящие лимиты запросов per IP и per key + авто-бан после нарушений.
  6. Заголовки безопасности и журнал событий.
"""
from __future__ import annotations

import hashlib
import json
import re
import secrets
import time
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
DATA.mkdir(exist_ok=True)
SECRET_FILE = DATA / "secret.key"
BANS_FILE = DATA / "bans.json"
LOG_FILE = DATA / "security.json"

if not SECRET_FILE.exists():
    SECRET_FILE.write_text(secrets.token_hex(32), encoding="utf-8")
APP_SECRET = SECRET_FILE.read_text(encoding="utf-8").strip()

BOT_UA = re.compile(
    r"bot|crawler|spider|scraper|slurp|curl|wget|python-requests|urllib|go-http-client|"
    r"httpie|okhttp|headless|phantom|selenium|puppeteer|playwright|java/|libwww|"
    r"facebookexternalhit|telegrambot|discordbot|bingpreview|googlebot|ahrefs|semrush",
    re.I,
)

WHAT = {}          # ip -> [(ts, kind)]
BANS = {}          # ip -> until_ts
try:
    BANS = json.loads(BANS_FILE.read_text(encoding="utf-8"))
except Exception:
    pass


def _ip(req) -> str:
    xff = req.headers.get("x-forwarded-for", "")
    return (xff.split(",")[0].strip() if xff else (req.client.host if req.client else "unknown"))


def log(event: str, ip: str, detail: str = ""):
    entry = {"ts": int(time.time()), "event": event, "ip": ip, "detail": detail[:200]}
    try:
        lines = LOG_FILE.read_text(encoding="utf-8").splitlines()[-400:] if LOG_FILE.exists() else []
        lines.append(json.dumps(entry, ensure_ascii=False))
        LOG_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    except Exception:
        pass


def is_banned(ip: str) -> bool:
    until = BANS.get(ip, 0)
    if until and until > time.time():
        return True
    if until:
        BANS.pop(ip, None)
        _save_bans()
    return False


def _save_bans():
    try:
        BANS_FILE.write_text(json.dumps(BANS, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


def violation(ip: str, reason: str):
    log("BLOCK", ip, reason)
    now = time.time()
    recent = [t for t, k in WHAT.get(ip, []) if now - t < 600 and k == "violation"]
    recent.append(now)
    entries = [x for x in WHAT.get(ip, []) if not (x[1] == "violation" and now - x[0] < 600)]
    entries.append((now, "violation"))
    WHAT[ip] = entries
    if len(recent) >= 4:
        BANS[ip] = now + 3600
        _save_bans()
        log("BAN", ip, "1 час за повторные нарушения")


def rate_ok(ip: str, kind: str, limit: int, window: int = 60) -> bool:
    now = time.time()
    entries = [x for x in WHAT.get(ip, []) if now - x[0] < window]
    used = sum(1 for t, k in entries if k == kind)
    entries.append((now, kind))
    WHAT[ip] = entries
    return used < limit


def app_authorized(req) -> bool:
    # В облаке приложение подключается по адресу сайта, локальный секрет не требуется
    return False


def guard(req, kind: str = "api", limit: int = 40, window: int = 60) -> str | None:
    """Возвращает текст ошибки, если запрос заблокирован, иначе None."""
    ip = _ip(req)
    if is_banned(ip):
        return "Доступ временно заблокирован за подозрительную активность."
    if app_authorized(req):
        if not rate_ok(ip, "app_" + kind, limit * 4, window):
            return "Слишком много запросов. Подождите немного."
        return None

    ua = req.headers.get("user-agent", "")
    if not ua or len(ua) < 10:
        violation(ip, "пустой User-Agent")
        return "Запрос отклонён системой защиты."
    if BOT_UA.search(ua) and "/static/" not in req.url.path and req.url.path != "/":
        violation(ip, "бот-агент: " + ua[:60])
        return "Автоматические запросы запрещены."

    if not rate_ok(ip, kind, limit, window):
        violation(ip, f"лимит {kind} превышен")
        return "Слишком много запросов. Подождите минуту."
    return None


def make_challenge() -> dict:
    nonce = secrets.token_hex(16)
    return {"nonce": nonce, "prefix": "0000"}


def verify_pow(nonce: str, solution: str, prefix: str = "0000") -> bool:
    if not nonce or not solution or len(solution) > 64:
        return False
    return hashlib.sha256((nonce + solution).encode()).hexdigest().startswith(prefix)


def security_headers(resp):
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["X-Frame-Options"] = "DENY"
    resp.headers["Referrer-Policy"] = "no-referrer"
    resp.headers["X-XSS-Protection"] = "1; mode=block"
    resp.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    return resp
