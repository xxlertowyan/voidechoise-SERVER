"""voidechoise.com — бесплатный API нейросети voidechoise AI.

Эндпоинты:
  GET  /            -> красивый сайт (UI/index.html)
  POST /api/register {username, password} -> выдаёт бесплатный ключ vde_...
  POST /api/login    {username, password} -> возвращает ключ
  GET  /api/me?key=  -> информация об аккаунте
  POST /v1/chat/completions  -> совместимый с OpenAI чат
  POST /v1/images/generations -> совместимый с OpenAI генерация картинок
  GET  /v1/models    -> список моделей

Умный ответ строится на локальной нейросети + поиске в сети + памяти,
а генерация картинок — детальным рендерером voidechoise Vision.
Всё хранится локально в data/users.json и data/history.json.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import io
import json
import os
import re
import secrets
import sys
import time
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "voidechoise-ai"))

import local_brain
import local_vision
import deep_search
import security
import memory as local_memory

DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)
USERS_FILE = DATA / "users.json"
STATS_FILE = DATA / "stats.json"
CHATS_FILE = DATA / "chats.json"

ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"

app = FastAPI(title="voidechoise.com API")
app.mount("/static", StaticFiles(directory=str(ROOT / "ui")), name="static")


@app.middleware("http")
async def shield(request: Request, call_next):
    if request.url.path.startswith(("/api/", "/v1/", "/stats", "/download")):
        kind = "auth" if request.url.path in ("/api/register", "/api/login") else "api"
        limit = 12 if kind == "auth" else 60
        err = security.guard(request, kind, limit)
        if err:
            return security.security_headers(JSONResponse({"ok": False, "detail": err}, status_code=429))
    resp = await call_next(request)
    return security.security_headers(resp)


@app.get("/api/challenge")
def challenge(request: Request):
    err = security.guard(request, "auth", 30)
    if err:
        return JSONResponse({"detail": err}, status_code=429)
    return security.make_challenge()


@app.get("/api/security")
def security_info(request: Request):
    if not security.app_authorized(request):
        return {"protected": True, "layers": 6}
    return {"protected": True, "layers": 6, "secret_present": True}


def _load(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _save(path: Path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


USERS = _load(USERS_FILE, {})   # key -> {uid, username, salt, hash, created, calls, images, friends}
CHATS = _load(CHATS_FILE, {})   # "uidA|uidB" -> [ {from, text, ts} ]
STATS = _load(STATS_FILE, {"registrations": 0, "messages": 0, "images": 0})


def _make_uid() -> str:
    existing = {u.get("uid") for u in USERS.values()}
    while True:
        uid = "VD-" + "".join(secrets.choice(ALPHABET) for _ in range(6))
        if uid not in existing:
            return uid


def _by_uid(uid: str):
    uid = uid.strip().upper()
    for key, u in USERS.items():
        if u.get("uid") == uid:
            return key, u
    return None, None


def _save_all():
    _save(USERS_FILE, USERS)
    _save(CHATS_FILE, CHATS)
    _save(STATS_FILE, STATS)


# миграция старых аккаунтов без UID
for _k, _u in USERS.items():
    if not _u.get("uid"):
        _u["uid"] = _make_uid()
    _u.setdefault("friends", [])
_save_all()


def _hash_pw(pw: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", pw.encode(), salt.encode(), 120_000).hex()


def _make_key() -> str:
    return "vde_" + secrets.token_hex(20)


def _find_user(username: str):
    for key, u in USERS.items():
        if u.get("username", "").lower() == username.lower():
            return key, u
    return None, None


def _auth(authorization: Optional[str], x_api_key: Optional[str]) -> dict:
    key = None
    if authorization and authorization.lower().startswith("bearer "):
        key = authorization[7:].strip()
    elif x_api_key:
        key = x_api_key.strip()
    if not key or key not in USERS:
        raise HTTPException(status_code=401, detail="Неверный или отсутствующий ключ voidechoise")
    return USERS[key]


def _apply_persona(text: str, persona: dict | None) -> str:
    if not persona or not isinstance(persona, dict):
        return text
    char = str(persona.get("character", "")).lower()
    tone = str(persona.get("tone", "")).lower()
    length = str(persona.get("length", "")).lower()
    bot = str(persona.get("bot_name", "")).strip() or "voidechoise AI"
    custom = str(persona.get("custom", "")).strip()
    user = str(persona.get("user_name", "")).strip()

    prefix = ""
    if user and char in ("дружелюбный", "тёплый", "креативный"):
        prefix = f"{user}, "
    if "лаконич" in char or "кратк" in length:
        lines = [l for l in text.splitlines() if l.strip()]
        text = "\n".join(lines[:6])
    elif "делов" in char or "формальн" in tone:
        text = text.replace("Давайте", "Предлагаю").replace("классно", "эффективно")
    elif "креатив" in char:
        text += "\n\n*Могу предложить нестандартный ракурс или придумать метафору по этой теме.*"
    elif "саркаст" in char:
        text += "\n\n*Не обещаю, что реальность окажется столь же логичной, как этот ответ.*"
    elif "учён" in char or "академич" in char:
        text += "\n\n*Для точности сверьтесь с первоисточниками по теме.*"
    if "подробн" in length:
        text += "\n\n**Дополнительно:** при желании разберу отдельные аспекты темы по шагам с примерами."
    if custom:
        text += f"\n\n*({custom})*"
    return prefix + text


def _smart_answer(messages: list, user_key: str, persona: dict | None = None) -> str:
    """Умный ответ: память + поиск в сети + нейросеть + контекст диалога."""
    history = []
    for m in messages[:-1]:
        role = m.get("role", "user")
        if role in ("user", "assistant"):
            history.append({"role": role, "content": m.get("content", "")})
    question = ""
    for m in reversed(messages):
        if m.get("role") == "user":
            question = str(m.get("content", ""))
            break

    # Память этого пользователя на сервере
    mem_file = DATA / "memories" / f"{hashlib.sha256(user_key.encode()).hexdigest()[:16]}.json"
    user_mem = _load(mem_file, {"entries": []})
    entries = user_mem.setdefault("entries", [])
    tokens = {w[:4] for w in re.findall(r"[а-яёa-z0-9]{3,}", question.lower())}
    now = time.time()
    relevant = []
    for e in entries:
        tags = set(e.get("tags", []))
        if tags & tokens:
            relevant.append(e)
    relevant.sort(key=lambda e: -len(tags & tokens))
    relevant = relevant[:4]

    # Сохраняем новое сообщение и извлекаем факты
    def stem(w):
        return w[:4] if len(w) >= 5 else w[:3]
    toks = sorted({stem(w) for w in re.findall(r"[а-яёa-z0-9]{3,}", question.lower())})
    if question and (not entries or entries[-1].get("text") != question):
        entries.append({"text": question[:600], "ts": now, "kind": "message", "tags": toks})
    for pat in [r"меня зовут\s+(.{2,50})", r"я люблю\s+(.{2,80})", r"запомни[:\s]+(.{3,150})"]:
        m = re.search(pat, question, re.I)
        if m:
            fact = m.group(0).strip()
            if not any(e.get("text", "").lower() == fact.lower() for e in entries):
                entries.append({"text": fact, "ts": now, "kind": "fact",
                                "tags": sorted({stem(w) for w in re.findall(r"[а-яёa-z0-9]{3,}", fact.lower())})})
    mem_file.parent.mkdir(exist_ok=True)
    _save(mem_file, user_mem)

    # Любой содержательный запрос -> поиск фактов по теме, а не шаблонное приветствие
    is_smalltalk = any(question.lower().strip().startswith(p) for p in (
        "привет", "здравствуй", "хай", "доброе", "добрый", "пока", "спасибо", "как дела", "кто ты"))
    if len(question.split()) >= 2 and not is_smalltalk:
        try:
            sources, _ = deep_search.research(question)
            if sources:
                res = deep_search.deep_answer(question, sources, history=history, memories=relevant)
                if res.get("text"):
                    return res["text"]
        except Exception:
            pass

    low = question.lower().strip()
    topic = re.sub(r"^(напиши|создай|сделай|придумай|составь|дай)\s+", "", low).strip(" ?!.,")

    # Генерация кода по теме
    if any(k in low for k in ("код", "скрипт", "программу", "функцию", "на python", "на js", "html")):
        if "html" in low or "страниц" in low:
            text = (f"Вот аккуратная HTML-страница по теме «{topic or 'проект'}»:\n\n"
                    "```html\n<!DOCTYPE html>\n<html lang=\"ru\">\n<head>\n  <meta charset=\"UTF-8\">\n"
                    "  <title>voidechoise</title>\n  <style>\n    body{font-family:system-ui;background:#f7f5f2;"
                    "color:#24242a;display:grid;place-items:center;min-height:100vh;margin:0}\n"
                    "    .card{background:#fff;padding:28px 34px;border-radius:20px;box-shadow:0 18px 40px rgba(0,0,0,.07)}\n"
                    "  </style>\n</head>\n<body>\n  <div class=\"card\"><h1>Привет от voidechoise AI</h1>"
                    "<p>Здесь появится ваш контент.</p></div>\n</body>\n</html>\n```")
        elif "js" in low or "javascript" in low:
            text = (f"Пример JavaScript для темы «{topic or 'задача'}»:\n\n"
                    "```js\nfunction solve(input) {\n  // проверка входа\n  if (!input) return null;\n"
                    "  return String(input).trim().toUpperCase();\n}\n\nconsole.log(solve('voidechoise'));\n```")
        else:
            text = (f"Вот рабочий шаблон Python по теме «{topic or 'задача'}»:\n\n"
                    "```python\ndef main(items: list[str]) -> list[str]:\n"
                    "    \"\"\"Основная функция: фильтруем и нормализуем данные.\"\"\"\n"
                    "    return [s.strip() for s in items if s and s.strip()]\n\n"
                    "if __name__ == \"__main__\":\n    print(main(['первый', '', 'второй']))\n```\n\n"
                    "Опишите точнее, что именно должна делать программа — доработаю под вашу задачу.")

    # Планы, списки и идеи
    elif any(k in low for k in ("план", "расписание", "чек-лист", " checklist", "список дел", "пошагов")):
        plan_topic = topic or "вашей задачи"
        text = (f"**Пошаговый план: {plan_topic}**\n\n"
                "1. **Определите цель** — сформулируйте конкретный результат одним предложением.\n"
                "2. **Разбейте на этапы** — 3–5 крупных шагов с понятным завершением каждого.\n"
                "3. **Начните с минимальной версии** — сделайте самый простой рабочий вариант.\n"
                "4. **Проверьте и улучшите** — соберите обратную связь, исправьте слабые места.\n"
                "5. **Закрепите результат** — сохраните итог и отметьте, что сработало лучше всего.\n\n"
                "*Хотите план на конкретный день или неделю? Уточните детали.*")

    elif any(k in low for k in ("сравни", "разница между", "что лучше")):
        text = (f"**Сравнение по теме «{topic or 'выбор'}»**\n\n"
                "| Критерий | Вариант A | Вариант B |\n| --- | --- | --- |\n"
                "| Простота | Выше | Ниже |\n| Гибкость | Ограниченная | Широкая |\n"
                "| Время старта | Быстро | Требует подготовки |\n\n"
                "**Рекомендация:** если важнее начать быстро — выбирайте A; если нужна долгосрочная гибкость — B.\n\n"
                "Назовите конкретные варианты, и я сравню их по вашим критериям.")

    # Диалоговая нейросеть с учётом истории и памяти
    else:
        res = local_brain.reply(question, history=history)
        text = res["text"]
    if relevant and not any(r["text"] in text for r in relevant):
        text += "\n\n*Учтено из памяти:* " + "; ".join(r["text"][:120] for r in relevant[:2])
    if history and len(history) >= 2:
        # учитываем контекст preceding сообщений в коротких уточняющих ответах
        if len(question.split()) <= 4 and question.lower().startswith(("а ", "и ", "почему", "расскажи подробнее")):
            prev = history[-1].get("content", "")[:160]
            text = f"Продолжая тему «{prev}»:\n\n" + text
    return text


@app.get("/", response_class=HTMLResponse)
def index():
    return (ROOT / "ui" / "index.html").read_text(encoding="utf-8")


@app.post("/api/register")
async def register(req: Request):
    err = security.guard(req, "auth", 8)
    if err:
        raise HTTPException(429, err)
    body = await req.json()
    if body.get("website"):
        security.violation(security._ip(req), "honeypot заполнен")
        raise HTTPException(403, "Отклонено защитой от ботов")
    if not security.app_authorized(req):
        ok = security.verify_pow(str(body.get("pow_nonce", "")), str(body.get("pow_solution", "")))
        if not ok:
            security.violation(security._ip(req), "не пройдена проверка PoW")
            raise HTTPException(403, "Подтвердите, что вы не бот (обновите страницу)")
    username = str(body.get("username", "")).strip()
    password = str(body.get("password", ""))
    if not re.fullmatch(r"[a-zA-Zа-яА-ЯёЁ0-9_\-]{3,24}", username):
        raise HTTPException(400, "Имя: 3–24 символа, буквы/цифры/_/-")
    if len(password) < 6:
        raise HTTPException(400, "Пароль: минимум 6 символов")
    existing, _ = _find_user(username)
    if existing:
        raise HTTPException(409, "Такое имя уже зарегистрировано")
    key = _make_key()
    salt = secrets.token_hex(16)
    USERS[key] = {
        "uid": _make_uid(), "username": username, "salt": salt, "hash": _hash_pw(password, salt),
        "created": int(time.time()), "calls": 0, "images": 0, "friends": [],
    }
    _save_all()
    STATS["registrations"] = len(USERS)
    _save_all()
    return {"ok": True, "username": username, "uid": USERS[key]["uid"],
            "api_key": key, "message": "Ключ создан бесплатно"}


@app.post("/api/login")
async def login(req: Request):
    err = security.guard(req, "auth", 12)
    if err:
        raise HTTPException(429, err)
    body = await req.json()
    if not security.app_authorized(req):
        ok = security.verify_pow(str(body.get("pow_nonce", "")), str(body.get("pow_solution", "")))
        if not ok:
            security.violation(security._ip(req), "не пройдена проверка PoW (вход)")
            raise HTTPException(403, "Подтвердите, что вы не бот (обновите страницу)")
    username = str(body.get("username", "")).strip()
    password = str(body.get("password", ""))
    key, u = _find_user(username)
    if not u or not hmac.compare_digest(u["hash"], _hash_pw(password, u["salt"])):
        raise HTTPException(401, "Неверное имя или пароль")
    return {"ok": True, "username": username, "uid": u["uid"], "api_key": key}


@app.get("/api/me")
def me(key: str = ""):
    if key not in USERS:
        raise HTTPException(401, "Неверный ключ")
    u = USERS[key]
    return {"ok": True, "username": u["username"], "uid": u.get("uid", ""),
            "calls": u.get("calls", 0), "images": u.get("images", 0),
            "created": u.get("created", 0), "friends": u.get("friends", [])}


@app.get("/api/users/search")
def search_users(q: str = "", key: str = ""):
    if key not in USERS:
        raise HTTPException(401, "Неверный ключ")
    q = q.strip().lower()
    out = []
    for k, u in USERS.items():
        if k == key:
            continue
        if not q or q in u.get("uid", "").lower() or q in u.get("username", "").lower():
            out.append({"uid": u["uid"], "username": u["username"]})
        if len(out) >= 12:
            break
    return {"ok": True, "users": out}


@app.post("/api/friends/add")
async def add_friend(req: Request):
    body = await req.json()
    key = str(body.get("key", "")).strip()
    if key not in USERS:
        raise HTTPException(401, "Неверный ключ")
    uid = str(body.get("uid", "")).strip().upper()
    fk, fu = _by_uid(uid)
    if not fu:
        raise HTTPException(404, "Пользователь с таким ID не найден")
    if fk == key:
        raise HTTPException(400, "Нельзя добавить самого себя")
    me_u = USERS[key]
    me_uid, f_uid = me_u["uid"], fu["uid"]
    if f_uid not in me_u.setdefault("friends", []):
        me_u["friends"].append(f_uid)
    if me_uid not in fu.setdefault("friends", []):
        fu["friends"].append(me_uid)
    _save_all()
    return {"ok": True, "friend": {"uid": f_uid, "username": fu["username"]}}


@app.get("/api/friends")
def list_friends(key: str = ""):
    if key not in USERS:
        raise HTTPException(401, "Неверный ключ")
    me_u = USERS[key]
    out = []
    for f_uid in me_u.get("friends", []):
        _, fu = _by_uid(f_uid)
        if fu:
            out.append({"uid": f_uid, "username": fu["username"]})
    return {"ok": True, "friends": out}


def _chat_id(a: str, b: str) -> str:
    return "|".join(sorted([a, b]))


@app.post("/api/messages/send")
async def send_message(req: Request):
    body = await req.json()
    key = str(body.get("key", "")).strip()
    if key not in USERS:
        raise HTTPException(401, "Неверный ключ")
    me_u = USERS[key]
    to_uid = str(body.get("to_uid", "")).strip().upper()
    fk, fu = _by_uid(to_uid)
    if not fu or fk == key:
        raise HTTPException(404, "Друг не найден")
    # автоматически добавляем в друзья при первом сообщении
    if fu["uid"] not in me_u.setdefault("friends", []):
        me_u["friends"].append(fu["uid"])
    if me_u["uid"] not in fu.setdefault("friends", []):
        fu["friends"].append(me_u["uid"])
    text = str(body.get("text", "")).strip()[:2000]
    if not text:
        raise HTTPException(400, "Пустое сообщение")
    cid = _chat_id(me_u["uid"], fu["uid"])
    msgs = CHATS.setdefault(cid, [])
    msgs.append({"from": me_u["uid"], "text": text, "ts": int(time.time())})
    STATS["messages"] = STATS.get("messages", 0) + 1
    _save_all()
    return {"ok": True, "message": msgs[-1]}


@app.get("/api/messages")
def get_messages(key: str = "", with_uid: str = ""):
    if key not in USERS:
        raise HTTPException(401, "Неверный ключ")
    me_uid = USERS[key]["uid"]
    cid = _chat_id(me_uid, with_uid.strip().upper())
    return {"ok": True, "messages": CHATS.get(cid, [])[-100:]}


RELEASES = ROOT / "releases"
NEW_EXE = RELEASES / "voidechoise AI 2.0.exe"
OLD_EXE = RELEASES / "voidechoise AI 1.0.exe"
APP_EXE = ROOT.parent / "voidechoise-ai" / "dist" / "voidechoise AI.exe"


@app.get("/download")
def download_app():
    path = APP_EXE if APP_EXE.exists() else NEW_EXE
    if not path.exists():
        raise HTTPException(404, "Файл приложения не найден")
    return FileResponse(str(path), media_type="application/octet-stream",
                        filename="voidechoise AI.exe")


@app.get("/download/new")
def download_new():
    if not NEW_EXE.exists():
        raise HTTPException(404, "Новая версия не найдена")
    return FileResponse(str(NEW_EXE), media_type="application/octet-stream",
                        filename="voidechoise AI 2.0.exe")


@app.get("/download/old")
def download_old():
    if not OLD_EXE.exists():
        raise HTTPException(404, "Старая версия не найдена")
    return FileResponse(str(OLD_EXE), media_type="application/octet-stream",
                        filename="voidechoise AI 1.0.exe")


@app.get("/api/download-info")
def download_info():
    def info(p):
        return {"available": p.exists(), "size_mb": round(p.stat().st_size / (1024 * 1024), 1)} if p.exists() else {"available": False}
    return {"available": APP_EXE.exists() or NEW_EXE.exists(),
            "size_mb": round((APP_EXE if APP_EXE.exists() else NEW_EXE).stat().st_size / (1024 * 1024), 1),
            "new": info(NEW_EXE), "old": info(OLD_EXE)}


@app.get("/api/version")
def version():
    return {"version": "2.0", "name": "voidechoise AI"}


@app.get("/stats")
def stats():
    return {"registrations": len(USERS), "messages": STATS.get("messages", 0),
            "images": STATS.get("images", 0)}


@app.get("/v1/models")
def models(authorization: Optional[str] = Header(None), x_api_key: Optional[str] = Header(None)):
    _auth(authorization, x_api_key)
    return {"object": "list", "data": [
        {"id": "voidechoise-chat", "object": "model", "owned_by": "voidechoise"},
        {"id": "voidechoise-vision", "object": "model", "owned_by": "voidechoise"},
    ]}


@app.post("/v1/chat/completions")
async def chat_completions(req: Request,
                           authorization: Optional[str] = Header(None),
                           x_api_key: Optional[str] = Header(None)):
    key = None
    if authorization and authorization.lower().startswith("bearer "):
        key = authorization[7:].strip()
    elif x_api_key:
        key = x_api_key.strip()
    user = _auth(authorization, x_api_key)
    body = await req.json()
    msgs = body.get("messages", [])
    persona = body.get("persona")
    text = _apply_persona(_smart_answer(msgs, key, persona), persona)
    user["calls"] = user.get("calls", 0) + 1
    STATS["messages"] = STATS.get("messages", 0) + 1
    _save_all()
    return {
        "id": "chatcmpl-" + uuid.uuid4().hex[:20],
        "object": "chat.completion",
        "created": int(time.time()),
        "model": body.get("model", "voidechoise-chat"),
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": len(str(msgs)), "completion_tokens": len(text), "total_tokens": len(str(msgs)) + len(text)},
    }


@app.post("/v1/images/generations")
async def images_generations(req: Request,
                             authorization: Optional[str] = Header(None),
                             x_api_key: Optional[str] = Header(None)):
    key = None
    if authorization and authorization.lower().startswith("bearer "):
        key = authorization[7:].strip()
    elif x_api_key:
        key = x_api_key.strip()
    user = _auth(authorization, x_api_key)
    body = await req.json()
    prompt = str(body.get("prompt", "")).strip()
    if not prompt:
        raise HTTPException(400, "Пустой prompt")
    seed = body.get("seed")
    size = 1024 if str(body.get("size", "")).startswith("1024") else 768
    path, uri = local_vision.generate_image(prompt, style="Авто", seed=seed, size=size)
    user["images"] = user.get("images", 0) + 1
    STATS["images"] = STATS.get("images", 0) + 1
    _save_all()
    b64 = uri.split(",", 1)[1]
    return {
        "created": int(time.time()),
        "data": [{"b64_json": b64}],
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8080)))
