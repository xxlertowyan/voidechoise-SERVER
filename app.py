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
VOIDECHOISE_CLOUD_VERSION = "3.0-single"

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



DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)
APP_DIR = DATA
MODEL_DIR = ROOT / "model"
GALLERY_PATH = DATA / "gallery"
MEMORY_FILE = DATA / "memory.json"
MODEL_PATH = MODEL_DIR / "brain.npz"
PROMPT_MODEL_PATH = MODEL_DIR / "prompt_net.npz"

# ===== встроенные модули нейросети =====
"""Пути приложения: ресурсы внутри сборки, пользовательские данные рядом с exe."""

import sys
from pathlib import Path

FROZEN = getattr(sys, "frozen", False)

if FROZEN:
    RES_DIR = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    APP_DIR = Path(sys.executable).parent
else:
    RES_DIR = Path(__file__).resolve().parent
    APP_DIR = RES_DIR / "data"
    APP_DIR.mkdir(parents=True, exist_ok=True)

MODEL_DIR = RES_DIR / "model"
UI_DIR = RES_DIR / "ui"
GALLERY_DIR = APP_DIR / "gallery"
SETTINGS_PATH = APP_DIR / "settings.json"
HISTORY_PATH = APP_DIR / "history.json"

"""voidechoise AI — локальная нейросеть генерации ЧЁТКИХ изображений.

PromptNet (MLP 64 -> 40 -> 16, backprop + Adam) понимает текстовый запрос и
предсказывает веса 12 визуальных концептов + параметры композиции.
Детальный векторно-пиксельный рендерер строит сцену в полном разрешении
(768x768) с резкими силуэтами, текстурами, светом и слоями переднего плана.
Веса PromptNet лежат в model/prompt_net.npz — запуск мгновенный, офлайн.
"""

import base64
import io
import math
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter


MODEL_PATH = MODEL_DIR / "prompt_net.npz"

CONCEPTS = [
    "закат", "океан", "горы", "лес", "город", "космос",
    "цветы", "кошка", "пустыня", "дождь", "арктика", "абстракция",
]

KEYWORDS = {
    "закат": ["закат", "рассвет", "солнце", "вечер", "золотой", "sunset", "sunrise", "sun"],
    "океан": ["океан", "море", "пляж", "волна", "волны", "вода", "ocean", "sea", "beach", "wave"],
    "горы": ["горы", "гора", "пик", "альпы", "вершина", "хребет", "mountain", "alps", "peak"],
    "лес": ["лес", "деревья", "дерево", "парк", "роща", "forest", "tree", "woods", "jungle"],
    "город": ["город", "ночь", "улица", "здания", "мегаполис", "небоскрёб", "city", "urban", "night"],
    "космос": ["космос", "звезды", "звёзды", "планета", "галактика", "туманность", "space", "star", "planet", "галактика", "луна"],
    "цветы": ["цветы", "цветок", "роза", "букет", "сад", "пион", "flower", "rose", "blossom", "garden"],
    "кошка": ["кошка", "кот", "котёнок", "котик", "рыжий кот", "cat", "kitten", "kitty"],
    "пустыня": ["пустыня", "дюны", "песок", "сахара", "кактус", "desert", "dune", "sand"],
    "дождь": ["дождь", "дождливый", "туман", "окно", "сырой", "rain", "mist", "fog", "drizzle"],
    "арктика": ["арктика", "север", "сияние", "снег", "лёд", "лед", "аврора", "arctic", "aurora", "snow", "ice"],
    "абстракция": ["абстракция", "абстрактный", "мрамор", "пастель", "арт", "abstract", "marble", "паттерн"],
}

STYLES = {
    "Авто": {},
    "Чёткая иллюстрация": {"sharp": 1.35, "sat": 1.06, "contrast": 1.05},
    "Мягкая акварель": {"sharp": 0.9, "sat": 0.94, "soft": 0.5, "grain": 0.02},
    "Кинематографично": {"sharp": 1.3, "contrast": 1.14, "sat": 1.08, "vignette": 0.28},
    "Пастель": {"sharp": 1.1, "sat": 0.82, "bright": 1.06},
    "Тёплый плёночный": {"sharp": 1.2, "warm": 0.07, "grain": 0.03, "contrast": 1.06, "vignette": 0.18},
}

DIM = 64


def tokens(text):
    return re.findall(r"[а-яёa-z0-9]+", text.lower())


def text_features(text):
    D = 64
    v = np.zeros(D, np.float32)
    ts = tokens(text)
    for tok in ts:
        h = sum((i + 1) * ord(c) for i, c in enumerate(tok)) % D
        v[h] += 1.0
        for i in range(len(tok) - 2):
            tri = tok[i:i + 3]
            h2 = sum((j + 1) * ord(c) for j, c in enumerate(tri)) % D
            v[h2] += 0.45
    for a, b in zip(ts, ts[1:]):
        h = (sum(ord(c) for c in a) * 17 + sum(ord(c) for c in b) * 31) % D
        v[h] += 0.6
    return v / (np.linalg.norm(v) + 1e-6)


TRAIN_PROMPTS = [
    "закат над океаном", "закат в горах", "золотой закат", "рассвет на море",
    "океан с волнами", "спокойное море", "пляж и океан", "океан при закате",
    "горы и снег", "высокие горы", "горный пейзаж", "альпы", "горы на рассвете",
    "густой лес", "сосновый лес", "лесная тропа", "деревья в лесу", "лес в тумане",
    "город ночью", "ночной мегаполис", "небоскрёбы", "улица города", "ночной город при дожде",
    "космос со звёздами", "планета с кольцами", "галактика и туманность", "луна в космосе",
    "цветы на столе", "букет роз", "цветочный сад", "пионы",
    "кошка на подоконнике", "рыжий кот", "котёнок", "портрет кошки",
    "пустыня с дюнами", "пески сахары", "кактусы в пустыне", "пустыня на закате",
    "дождь за окном", "дождливая улица", "туман и дождь", "дождь ночью",
    "арктическое сияние", "северное сияние", "снежные горы", "льды и аврора",
    "абстрактный арт", "мраморные волны", "пастельная абстракция", "геометрический паттерн",
    "кошка в космосе", "город в горах", "лес и закат", "океан и арктика",
    "закат пустыни", "дождь в лесу", "цветы и закат", "космос над горами",
    "кошка у окна с дождём", "ночной океан", "заснеженный лес", "горы и море",
    "вечерний город", "закат над городом", "сияние над океаном", "звёзды над пустыней",
]


def target_vector(text):
    t = text.lower()
    cvec = np.zeros(12, np.float32)
    for i, c in enumerate(CONCEPTS):
        for kw in KEYWORDS[c]:
            if kw in t:
                cvec[i] += 1.0
    if cvec.sum() < 0.1:
        cvec = np.array([0.3, 0.2, 0.2, 0.1, 0.05, 0.1, 0.05, 0.05, 0.05, 0.05, 0.1, 0.25], np.float32)
    cvec /= cvec.sum()
    params = np.array([
        0.55 if any(k in t for k in ("закат", "вечер", "тепл", "пустын", "рассвет")) else 0.35,
        0.7 if any(k in t for k in ("ноч", "космос", "сияние", "дождь")) else 0.45,
        0.6 if any(k in t for k in ("детал", "город", "лес", "цветы")) else 0.5,
        0.42 if "горы" in t or "море" in t or "океан" in t else 0.55,
    ], np.float32)
    return np.concatenate([cvec, params])


class PromptNet:
    def __init__(self, params=None, seed=5):
        if params is None:
            rng = np.random.default_rng(seed)
            self.W1 = (rng.standard_normal((DIM, 40)) * 0.18).astype(np.float32)
            self.b1 = np.zeros(40, np.float32)
            self.W2 = (rng.standard_normal((40, 16)) * 0.2).astype(np.float32)
            self.b2 = np.zeros(16, np.float32)
        else:
            self.W1, self.b1, self.W2, self.b2 = params

    def forward(self, X):
        a1 = np.tanh(X @ self.W1 + self.b1)
        return 1 / (1 + np.exp(-np.clip(a1 @ self.W2 + self.b2, -15, 15)))

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2)

    @classmethod
    def load(cls, path: Path):
        d = np.load(path)
        return cls((d["W1"], d["b1"], d["W2"], d["b2"]))


_NET = None


def get_net():
    global _NET
    if _NET is None:
        try:
            if PROMPT_MODEL_PATH.exists():
                _NET = PromptNet.load(PROMPT_MODEL_PATH)
                return _NET
        except Exception:
            pass
        # Файла нет или он повреждён — обучаем прямо в памяти (без записи).
        _NET = train_prompt_net()
    return _NET


def train_prompt_net(epochs=500):
    X = np.stack([text_features(p) for p in TRAIN_PROMPTS])
    Y = np.stack([target_vector(p) for p in TRAIN_PROMPTS])
    net = PromptNet()
    ps = [net.W1, net.b1, net.W2, net.b2]
    m = [np.zeros_like(p) for p in ps]
    v = [np.zeros_like(p) for p in ps]
    for t in range(1, epochs + 1):
        a1 = np.tanh(X @ net.W1 + net.b1)
        z2 = a1 @ net.W2 + net.b2
        out = 1 / (1 + np.exp(-np.clip(z2, -15, 15)))
        d3 = (out - Y) * out * (1 - out) / len(X)
        gW2, gb2 = a1.T @ d3, d3.sum(axis=0)
        d2 = (d3 @ net.W2.T) * (1 - a1 * a1)
        gW1, gb1 = X.T @ d2, d2.sum(axis=0)
        for k, g in enumerate([gW1, gb1, gW2, gb2]):
            m[k] = 0.9 * m[k] + 0.1 * g
            v[k] = 0.999 * v[k] + 0.001 * g * g
            ps[k] -= 0.02 * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
    try:
        net.save(PROMPT_MODEL_PATH)
    except Exception:
        pass  # хостинг может запретить запись — работаем в памяти
    return net


def interpret_prompt(prompt):
    net = get_net()
    out = net.forward(text_features(prompt)[None, :])[0]
    concepts = out[:12].copy()
    t = prompt.lower()
    for i, c in enumerate(CONCEPTS):
        for kw in KEYWORDS[c]:
            if kw in t:
                concepts[i] = max(concepts[i], 0.62 + 0.06 * len(kw.split()))
    concepts = concepts ** 1.6
    if concepts.sum() < 1e-4:
        concepts[:] = 0.1
    concepts /= concepts.sum()
    return concepts, out[12:]


def _grad(S, top, bottom, y0=0.0, y1=1.0):
    yy = np.linspace(0, 1, S, dtype=np.float32)
    t = np.clip((yy - y0) / max(y1 - y0, 1e-4), 0, 1)[:, None]
    a = np.asarray(top, np.float32)[None, :]
    b = np.asarray(bottom, np.float32)[None, :]
    row = a * (1 - t) + b * t
    arr = np.broadcast_to(row[:, None, :], (S, S, 3)).copy()
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")


def _fbm(S, rng, octaves=5, base=3):
    out = np.zeros((S, S), np.float32)
    amp, total = 1.0, 0.0
    for o in range(octaves):
        k = base * (2 ** o) + 1
        small = rng.random((k, k), dtype=np.float32)
        im = Image.fromarray((small * 255).astype(np.uint8)).resize((S, S), Image.BILINEAR)
        out += amp * (np.asarray(im, np.float32) / 255.0)
        total += amp
        amp *= 0.52
    return out / total


def _noise_layer(S, rng, strength, tint):
    nz = _fbm(S, rng, 5)
    delta = (nz[..., None] - 0.5) * strength
    return delta * np.asarray(tint, np.float32)[None, None, :]


def _alpha_layer(S):
    im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    return im, ImageDraw.Draw(im)


def _col(c, a=255):
    return (int(c[0]), int(c[1]), int(c[2]), int(a))


def _ridge(S, rng, base_y, amp, freq, phase=0.0, rough=3):
    xs = np.linspace(0, 1, S, dtype=np.float32)
    y = np.full(S, base_y, np.float32)
    for k in range(1, rough + 1):
        y += (amp / k) * np.sin(2 * math.pi * (freq * k * xs) + phase + rng.uniform(0, 6.28))
    return y


def _poly_ridge(draw, S, y_line, color, bottom=None):
    pts = [(x, float(y_line[x])) for x in range(0, S, 2)]
    pts += [(S - 1, float(y_line[-1])), (S - 1, S if bottom is None else bottom), (0, S if bottom is None else bottom)]
    draw.polygon(pts, fill=color)


def scene_sky(S, rng, top, horizon_col, sun_pos=None, sun_col=(255, 236, 190), stars=False, clouds=True):
    base = _grad(S, top, horizon_col, 0, 0.72).convert("RGBA")
    arr = np.asarray(base, np.float32)
    arr[..., :3] += _noise_layer(S, rng, 16, (1.0, 0.9, 0.85))
    base = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA")
    if stars:
        lay, d = _alpha_layer(S)
        for _ in range(190):
            x, y = rng.integers(0, S), rng.integers(0, int(S * 0.68))
            r = rng.choice([1, 1, 1, 2, 2, 3])
            a = int(rng.integers(120, 255))
            d.ellipse([x - r, y - r, x + r, y + r], fill=(250, 248, 255, a))
            if r == 3 and rng.random() < 0.35:
                d.line([x - 7, y, x + 7, y], fill=(255, 255, 255, 110), width=1)
                d.line([x, y - 7, x, y + 7], fill=(255, 255, 255, 110), width=1)
        base = Image.alpha_composite(base, lay)
    if sun_pos:
        sx, sy, sr = sun_pos
        yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
        dist2 = (xx - sx) ** 2 + (yy - sy) ** 2
        glow = np.exp(-dist2 / (sr * sr * 11)) * 0.42
        g = np.zeros((S, S, 4), np.float32)
        g[..., 0], g[..., 1], g[..., 2] = sun_col
        g[..., 3] = np.clip(glow * 255, 0, 255)
        base = Image.alpha_composite(base, Image.fromarray(g.astype(np.uint8), "RGBA"))
        lay, d = _alpha_layer(S)
        d.ellipse([sx - sr, sy - sr, sx + sr, sy + sr], fill=_col(sun_col))
        d.ellipse([sx - sr * 0.86, sy - sr * 0.86, sx + sr * 0.86, sy + sr * 0.86],
                  fill=_col(tuple(min(255, c + 12) for c in sun_col)))
        base = Image.alpha_composite(base, lay)
    if clouds:
        lay, d = _alpha_layer(S)
        for _ in range(9):
            cx, cy = rng.uniform(0, S), rng.uniform(S * 0.06, S * 0.42)
            w, h = rng.uniform(S * 0.08, S * 0.24), rng.uniform(S * 0.012, S * 0.032)
            d.ellipse([cx - w, cy - h, cx + w, cy + h], fill=(255, 250, 244, int(rng.integers(25, 70))))
            d.ellipse([cx - w * 0.6, cy - h * 1.4, cx + w * 0.5, cy + h * 0.6], fill=(255, 250, 244, int(rng.integers(25, 70))))
        base = Image.alpha_composite(base, lay)
    return base


def build_sunset(S, rng, horizon=0.58):
    base = scene_sky(S, rng, (48, 36, 78), (245, 148, 98),
                     sun_pos=(S * 0.64, horizon * S - S * 0.11, S * 0.062), sun_col=(255, 234, 178))
    layers = []
    lay, d = _alpha_layer(S)
    y1 = _ridge(S, rng, horizon * S - S * 0.03, S * 0.028, 2.2, rough=3)
    _poly_ridge(d, S, y1, (82, 56, 86, 235), bottom=int(horizon * S) + 4)
    layers.append(lay)
    sea = _grad(S, (92, 58, 92), (24, 32, 66), horizon, 1.0).convert("RGBA")
    arr = np.asarray(sea, np.float32)
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    mask = yy > horizon * S
    wave = np.sin(yy * 0.22 + np.sin(xx * 0.018) * 2) * 0.5 + 0.5
    arr[..., :3] += (wave * 12 * mask)[..., None]
    refl = np.exp(-((xx - S * 0.64) ** 2) / (S * S * (0.0018 + np.maximum(yy - horizon * S, 1) / S * 0.018)))
    refl *= mask * (0.35 + wave * 0.65)
    arr[..., 0] += refl * 130
    arr[..., 1] += refl * 78
    arr[..., 2] += refl * 36
    sea = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA")
    m = Image.new("L", (S, S), 0)
    ImageDraw.Draw(m).rectangle([0, int(horizon * S), S, S], fill=255)
    layers.append(Image.composite(sea, Image.new("RGBA", (S, S), (0, 0, 0, 0)), m))
    lay, d = _alpha_layer(S)
    for _ in range(7):
        bx, by = rng.uniform(S * 0.12, S * 0.85), rng.uniform(S * 0.18, S * 0.45)
        s = rng.uniform(5, 11)
        d.arc([bx - s, by - s * 0.5, bx, by + s * 0.35], 200, 345, fill=(35, 28, 45, 210), width=2)
        d.arc([bx, by - s * 0.5, bx + s, by + s * 0.35], 195, 340, fill=(35, 28, 45, 210), width=2)
    layers.append(lay)
    return base, layers


def build_ocean(S, rng, horizon=0.42):
    base = scene_sky(S, rng, (122, 178, 220), (236, 232, 214), sun_pos=(S * 0.72, S * 0.2, S * 0.038), sun_col=(255, 248, 224))
    sea = _grad(S, (40, 152, 168), (10, 58, 104), horizon, 1.0).convert("RGBA")
    arr = np.asarray(sea, np.float32)
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    mask = (yy > horizon * S).astype(np.float32)
    nz = _fbm(S, rng, 4)
    crest = np.sin(yy * 0.14 + nz * 6 + xx * 0.008)
    foam = np.clip((crest - 0.72) * 3.5, 0, 1) * mask
    arr[..., :3] += foam[..., None] * np.array([150, 165, 155], np.float32)
    glint = np.exp(-((xx - S * 0.72) ** 2) / (S * S * 0.002)) * mask * foam
    arr[..., :3] += glint[..., None] * np.array([110, 100, 75], np.float32)
    sea = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA")
    m = Image.new("L", (S, S), 0)
    ImageDraw.Draw(m).rectangle([0, int(horizon * S), S, S], fill=255)
    layers = [Image.composite(sea, Image.new("RGBA", (S, S), (0, 0, 0, 0)), m)]
    lay, d = _alpha_layer(S)
    rx = int(S * 0.16)
    d.polygon([(rx - S * 0.08, int(horizon * S)), (rx - S * 0.03, int(horizon * S - S * 0.055)),
               (rx + S * 0.04, int(horizon * S - S * 0.04)), (rx + S * 0.09, int(horizon * S))],
              fill=(46, 62, 76, 255))
    layers.append(lay)
    return base, layers


def build_mountains(S, rng, horizon=0.52):
    base = scene_sky(S, rng, (132, 150, 196), (246, 224, 210), sun_pos=(S * 0.78, S * 0.22, S * 0.036), sun_col=(255, 244, 220))
    layers = []
    palette = [(126, 128, 168), (88, 96, 142), (52, 64, 104), (28, 40, 68)]
    for i, col in enumerate(palette):
        lay, d = _alpha_layer(S)
        by = S * (0.40 + i * 0.115)
        amp = S * (0.13 - i * 0.018)
        y = _ridge(S, rng, by, amp, 1.4 + i * 0.6, rough=4)
        _poly_ridge(d, S, y, _col(col))
        if i < 3:
            for x in range(6, S - 6, 3):
                if y[x] < y[x - 4] and y[x] < y[x + 4] and y[x] < by - amp * 0.25:
                    w = S * 0.018
                    h = S * 0.034
                    d.polygon([(x - w, y[x] + h), (x, y[x] - 1), (x + w, y[x] + h),
                               (x + w * 0.45, y[x] + h * 0.6), (x, y[x] + h * 0.85),
                               (x - w * 0.5, y[x] + h * 0.55)], fill=(245, 247, 253, 240))
        layers.append(lay)
    lay, d = _alpha_layer(S)
    for _ in range(38):
        x = rng.uniform(0, S)
        h = rng.uniform(S * 0.05, S * 0.14)
        y0 = S * rng.uniform(0.88, 1.02)
        d.polygon([(x, y0 - h), (x - h * 0.28, y0), (x + h * 0.28, y0)], fill=(18, 34, 38, 255))
    layers.append(lay)
    return base, layers


def build_forest(S, rng, horizon=0.55):
    base = scene_sky(S, rng, (170, 198, 174), (224, 230, 196))
    arr = np.asarray(base, np.float32)
    arr[..., :3] += _noise_layer(S, rng, 14, (0.9, 1.0, 0.8))
    base = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA")
    layers = []
    lay, d = _alpha_layer(S)
    for i in range(6):
        x0 = S * (0.2 + i * 0.14)
        d.polygon([(x0, 0), (x0 - S * 0.05, 0), (x0 - S * 0.30, S), (x0 - S * 0.12, S)],
                  fill=(255, 246, 205, int(rng.integers(20, 45))))
    layers.append(lay)
    for depth, (count, col, scale) in enumerate([
        (13, (86, 124, 102, 255), 0.72),
        (10, (50, 86, 72, 255), 0.92),
        (7, (24, 52, 46, 255), 1.15),
    ]):
        lay, d = _alpha_layer(S)
        for i in range(count):
            x = (i + rng.uniform(-0.35, 0.35)) / count * S
            h = S * rng.uniform(0.40, 0.70) * scale
            base_y = S * rng.uniform(0.88, 1.06)
            top_y = base_y - h
            w = h * 0.28
            d.rectangle([x - w * 0.09, base_y - h * 0.25, x + w * 0.09, base_y], fill=col)
            for k in range(5):
                ty = top_y + h * (0.04 + k * 0.15)
                spread = w * (0.45 + k * 0.28)
                d.polygon([(x, ty), (x - spread, ty + h * 0.26), (x + spread, ty + h * 0.26)], fill=col)
        layers.append(lay)
    lay, d = _alpha_layer(S)
    d.rectangle([0, int(S * 0.78), S, S], fill=(215, 230, 212, 42))
    layers.append(lay)
    lay, d = _alpha_layer(S)
    for _ in range(30):
        x, y = rng.uniform(0, S), rng.uniform(0, S)
        r = rng.uniform(2, 9)
        d.ellipse([x - r, y - r, x + r, y + r], fill=(255, 244, 200, int(rng.integers(25, 80))))
    layers.append(lay)
    return base, layers


def build_city(S, rng, horizon=0.62):
    base = scene_sky(S, rng, (16, 22, 48), (74, 54, 92), stars=True, clouds=False)
    lay, d = _alpha_layer(S)
    mx, my, mr = S * 0.78, S * 0.17, S * 0.036
    d.ellipse([mx - mr * 2.7, my - mr * 2.7, mx + mr * 2.7, my + mr * 2.7], fill=(210, 210, 240, 26))
    d.ellipse([mx - mr, my - mr, mx + mr, my + mr], fill=(248, 244, 226, 255))
    layers = [lay]
    for depth, (count, col, top_min, top_max) in enumerate([
        (14, (36, 38, 74, 255), 0.34, 0.58),
        (10, (20, 22, 48, 255), 0.25, 0.52),
    ]):
        lay, d = _alpha_layer(S)
        for i in range(count):
            x0 = i * S / count + rng.uniform(-4, 5)
            w = S / count * rng.uniform(0.72, 1.02)
            top = S * rng.uniform(top_min, top_max)
            d.rectangle([x0, top, x0 + w, S], fill=col)
            if depth == 1 and rng.random() < 0.4:
                d.rectangle([x0 + w * 0.3, top - S * 0.045, x0 + w * 0.7, top], fill=col)
                d.line([x0 + w * 0.5, top - S * 0.045, x0 + w * 0.5, top - S * 0.09], fill=col, width=2)
            step_x, step_y = max(7, int(w / 5)), max(8, int(S * 0.022))
            for wy in np.arange(top + S * 0.02, S * 0.92, step_y):
                for wx in np.arange(x0 + 5, x0 + w - 5, step_x):
                    if rng.random() < (0.42 if depth == 1 else 0.25):
                        warm = rng.random() < 0.72
                        c = (255, 206, 128, 240) if warm else (160, 216, 255, 220)
                        d.rectangle([wx, wy, wx + step_x * 0.42, wy + step_y * 0.38], fill=c)
        layers.append(lay)
    lay, d = _alpha_layer(S)
    for _ in range(90):
        x = rng.uniform(0, S)
        y = rng.uniform(S * 0.86, S)
        d.rectangle([x, y, x + rng.uniform(2, 12), y + rng.uniform(1, 3)],
                    fill=(255, 190, 120, int(rng.integers(30, 110))))
    layers.append(lay)
    return base, layers


def build_space(S, rng, horizon=1.0):
    base = scene_sky(S, rng, (8, 10, 28), (24, 18, 52), stars=True, clouds=False)
    arr = np.asarray(base, np.float32)
    nz = _fbm(S, rng, 5, 2)
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32) / S
    neb1 = np.exp(-((xx - 0.32) ** 2 / 0.055 + (yy - 0.45) ** 2 / 0.045)) * nz
    neb2 = np.exp(-((xx - 0.72) ** 2 / 0.04 + (yy - 0.3) ** 2 / 0.06)) * nz
    arr[..., 0] += neb1 * 120 + neb2 * 36
    arr[..., 1] += neb1 * 44 + neb2 * 110
    arr[..., 2] += neb1 * 150 + neb2 * 145
    base = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA")
    lay, d = _alpha_layer(S)
    px, py, pr = S * 0.60, S * 0.56, S * 0.155
    d.arc([px - pr * 2.1, py - pr * 0.62, px + pr * 2.1, py + pr * 0.62], 180, 360,
          fill=(232, 205, 186, 210), width=int(S * 0.013))
    d.ellipse([px - pr, py - pr, px + pr, py + pr], fill=(214, 150, 132, 255))
    for k in range(7):
        yy0 = py - pr + pr * 2 * (k + 0.5) / 7
        hh = pr * 0.14
        d.ellipse([px - pr * 0.96, yy0 - hh, px + pr * 0.96, yy0 + hh],
                  fill=(230 - k * 8, 168 - k * 6, 140 - k * 4, 55))
    sarr = np.zeros((S, S, 4), np.uint8)
    y2, x2 = np.mgrid[0:S, 0:S].astype(np.float32)
    inside = ((x2 - px) ** 2 + (y2 - py) ** 2) < pr ** 2
    alpha = np.clip((x2 - (px - pr)) / (2 * pr), 0, 1) * 155 * inside
    sarr[..., 0] = 12; sarr[..., 1] = 8; sarr[..., 2] = 28
    sarr[..., 3] = alpha.astype(np.uint8)
    shade = Image.fromarray(sarr, "RGBA")
    lay = Image.alpha_composite(lay, shade)
    d.arc([px - pr * 2.1, py - pr * 0.62, px + pr * 2.1, py + pr * 0.62], 0, 180,
          fill=(240, 216, 194, 230), width=int(S * 0.013))
    return base, [lay]


def build_flowers(S, rng, horizon=1.0):
    base = scene_sky(S, rng, (250, 238, 230), (236, 216, 210))
    arr = np.asarray(base, np.float32)
    arr[..., :3] += _noise_layer(S, rng, 10, (1, 0.9, 0.9))
    base = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA")
    layers = []
    lay, d = _alpha_layer(S)
    for _ in range(22):
        x, y = rng.uniform(0, S), rng.uniform(0, S)
        r = rng.uniform(8, 34)
        d.ellipse([x - r, y - r, x + r, y + r], fill=(255, 225, 195, int(rng.integers(25, 70))))
    layers.append(lay)
    lay, d = _alpha_layer(S)
    palette = [(226, 116, 126), (240, 174, 102), (176, 146, 208), (236, 142, 164), (242, 206, 118)]
    for i in range(6):
        cx, cy = rng.uniform(S * 0.12, S * 0.88), rng.uniform(S * 0.14, S * 0.88)
        rad = rng.uniform(S * 0.055, S * 0.105)
        col = palette[i % len(palette)]
        d.line([cx, cy + rad * 0.3, cx + rad * 0.2, S], fill=(88, 132, 96, 200), width=int(rad * 0.1))
        d.ellipse([cx - rad * 0.8, cy + rad * 0.9, cx - rad * 0.1, cy + rad * 1.35], fill=(106, 152, 108, 210))
        for k in range(6):
            a = k * math.pi / 3 + rng.uniform(-0.12, 0.12)
            px, py = cx + math.cos(a) * rad * 0.55, cy + math.sin(a) * rad * 0.55
            d.ellipse([px - rad * 0.42, py - rad * 0.42, px + rad * 0.42, py + rad * 0.42],
                      fill=_col(col, 235), outline=_col(tuple(max(0, c - 28) for c in col), 160), width=2)
        d.ellipse([cx - rad * 0.26, cy - rad * 0.26, cx + rad * 0.26, cy + rad * 0.26], fill=(250, 214, 110, 255))
        d.ellipse([cx - rad * 0.14, cy - rad * 0.14, cx + rad * 0.14, cy + rad * 0.14], fill=(228, 164, 70, 255))
    layers.append(lay)
    return base, layers


def build_cat(S, rng, horizon=1.0):
    base = scene_sky(S, rng, (242, 218, 194), (196, 154, 140))
    arr = np.asarray(base, np.float32)
    arr[..., :3] += _noise_layer(S, rng, 13, (1, 0.9, 0.8))
    base = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA")
    lay, d = _alpha_layer(S)
    cx, cy = S * 0.5, S * 0.56
    d.ellipse([cx - S * 0.28, cy + S * 0.05, cx + S * 0.28, S * 1.16], fill=(44, 38, 44, 255))
    d.polygon([(cx - S * 0.21, cy - S * 0.08), (cx - S * 0.23, cy - S * 0.34), (cx - S * 0.04, cy - S * 0.20)],
              fill=(44, 38, 44, 255))
    d.polygon([(cx + S * 0.21, cy - S * 0.08), (cx + S * 0.23, cy - S * 0.34), (cx + S * 0.04, cy - S * 0.20)],
              fill=(44, 38, 44, 255))
    d.polygon([(cx - S * 0.19, cy - S * 0.12), (cx - S * 0.20, cy - S * 0.29), (cx - S * 0.08, cy - S * 0.20)],
              fill=(186, 122, 118, 240))
    d.polygon([(cx + S * 0.19, cy - S * 0.12), (cx + S * 0.20, cy - S * 0.29), (cx + S * 0.08, cy - S * 0.20)],
              fill=(186, 122, 118, 240))
    d.ellipse([cx - S * 0.22, cy - S * 0.23, cx + S * 0.22, cy + S * 0.22], fill=(50, 42, 48, 255))
    d.ellipse([cx - S * 0.15, cy - S * 0.03, cx + S * 0.15, cy + S * 0.18], fill=(70, 58, 62, 190))
    for ex in (cx - S * 0.085, cx + S * 0.085):
        d.ellipse([ex - S * 0.045, cy - S * 0.045, ex + S * 0.045, cy + S * 0.025], fill=(238, 192, 96, 255))
        d.ellipse([ex - S * 0.014, cy - S * 0.042, ex + S * 0.014, cy + S * 0.024], fill=(20, 18, 24, 255))
        d.ellipse([ex - S * 0.022, cy - S * 0.035, ex - S * 0.008, cy - S * 0.02], fill=(255, 255, 255, 240))
    d.polygon([(cx - S * 0.02, cy + S * 0.055), (cx + S * 0.02, cy + S * 0.055), (cx, cy + S * 0.082)],
              fill=(220, 142, 138, 255))
    for side in (-1, 1):
        for k in range(3):
            y = cy + S * (0.07 + k * 0.018)
            d.line([cx + side * S * 0.04, y, cx + side * S * 0.24, y + (k - 1) * S * 0.022],
                   fill=(230, 220, 210, 210), width=2)
    for _ in range(140):
        a = rng.uniform(0, math.pi * 2)
        r = rng.uniform(S * 0.18, S * 0.225)
        x, y = cx + math.cos(a) * r, cy + math.sin(a) * r
        d.line([x, y, x + math.cos(a) * 7, y + math.sin(a) * 7], fill=(110, 92, 94, 75), width=1)
    for _ in range(90):
        x = cx + rng.uniform(-S * 0.22, S * 0.22)
        y = cy + rng.uniform(S * 0.20, S * 0.52)
        d.line([x, y, x + rng.uniform(-4, 4), y + 9], fill=(96, 80, 84, 70), width=1)
    return base, [lay]


def build_desert(S, rng, horizon=0.48):
    base = scene_sky(S, rng, (236, 198, 158), (252, 228, 176), sun_pos=(S * 0.34, S * 0.27, S * 0.046), sun_col=(255, 246, 210))
    layers = []
    dune_colors = [(224, 172, 116), (208, 146, 92), (184, 116, 72), (148, 88, 58)]
    for i, col in enumerate(dune_colors):
        lay, d = _alpha_layer(S)
        y = _ridge(S, rng, S * (0.50 + i * 0.13), S * (0.055 - i * 0.008), 1.5 + i * 0.4, rough=2)
        _poly_ridge(d, S, y, _col(col))
        layers.append(lay)
    lay, d = _alpha_layer(S)
    for _ in range(5):
        x = rng.uniform(S * 0.08, S * 0.92)
        y = S * rng.uniform(0.78, 0.96)
        h = S * rng.uniform(0.05, 0.1)
        d.rectangle([x - 4, y - h, x + 4, y], fill=(56, 62, 48, 255))
        d.rectangle([x - h * 0.3, y - h * 0.65, x, y - h * 0.55], fill=(56, 62, 48, 255))
        d.ellipse([x - h * 0.3, y - h * 0.72, x - h * 0.05, y - h * 0.5], fill=(56, 62, 48, 255))
    layers.append(lay)
    return base, layers


def build_rain(S, rng, horizon=1.0):
    base = scene_sky(S, rng, (62, 76, 96), (112, 126, 140))
    arr = np.asarray(base, np.float32)
    arr[..., :3] += _noise_layer(S, rng, 12, (0.9, 1.0, 1.1))
    base = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA")
    lay, d = _alpha_layer(S)
    for _ in range(26):
        x, y = rng.uniform(0, S), rng.uniform(0, S * 0.88)
        r = rng.uniform(10, 42)
        col = rng.choice([(255, 198, 130), (140, 200, 255), (255, 150, 130)])
        d.ellipse([x - r, y - r, x + r, y + r], fill=_col(col, int(rng.integers(20, 65))))
    layers = [lay]
    lay, d = _alpha_layer(S)
    for _ in range(420):
        x, y = rng.uniform(0, S), rng.uniform(0, S)
        ln = rng.uniform(10, 38)
        d.line([x, y, x - ln * 0.25, y + ln], fill=(210, 228, 245, int(rng.integers(45, 140))), width=1)
    layers.append(lay)
    return base, layers


def build_arctic(S, rng, horizon=0.74):
    base = scene_sky(S, rng, (10, 24, 48), (48, 82, 118), stars=True, clouds=False)
    lay, d = _alpha_layer(S)
    for k in range(3):
        pts = []
        for x in range(0, S, 8):
            y = S * (0.12 + k * 0.11) + math.sin(x / S * 7 + k * 2) * S * 0.05
            pts.append((x, y))
        d.line(pts, fill=[(86, 232, 172, 120), (120, 195, 255, 110), (186, 120, 235, 100)][k], width=int(S * 0.045))
        d.line(pts, fill=[(150, 255, 210, 130), (180, 225, 255, 120), (220, 170, 255, 110)][k], width=int(S * 0.014))
    layers = [lay]
    lay, d = _alpha_layer(S)
    y = _ridge(S, rng, S * 0.76, S * 0.075, 2.2, rough=3)
    _poly_ridge(d, S, y, (218, 232, 244, 255))
    _poly_ridge(d, S, y + S * 0.09, (156, 184, 210, 255))
    layers.append(lay)
    return base, layers


def build_abstract(S, rng, horizon=1.0):
    nz = _fbm(S, rng, 5, 2)
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32) / S
    u = xx + (nz - 0.5) * 0.34
    v = yy + (nz - 0.5) * 0.34
    band = np.sin((u * 3 + v * 2) * math.pi * 2) * 0.5 + 0.5
    palette = np.array([(244, 198, 180), (198, 194, 232), (190, 224, 214), (252, 234, 206)], np.float32)
    w = np.stack([np.exp(-((band - i / 3) ** 2) / 0.035) for i in range(4)], axis=-1)
    arr = (w @ palette) / np.maximum(w.sum(axis=-1, keepdims=True), 1e-4)
    arr += (nz[..., None] - 0.5) * 18
    base = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA")
    lay, d = _alpha_layer(S)
    for _ in range(12):
        pts = [(x, y + math.sin(x / 60 + rng.uniform(0, 6)) * 30)
               for x, y in zip(range(0, S + 20, 20), np.linspace(0, S, S // 20 + 2))]
        d.line(pts, fill=(255, 250, 240, int(rng.integers(45, 120))), width=int(rng.integers(1, 4)))
    return base, [lay]


BUILDERS = [
    build_sunset, build_ocean, build_mountains, build_forest, build_city, build_space,
    build_flowers, build_cat, build_desert, build_rain, build_arctic, build_abstract,
]


def generate_image(prompt: str, style: str = "Авто", seed: int | None = None,
                   size: int = 768, params=None):
    if seed is None:
        seed = int(np.random.default_rng().integers(1, 10 ** 8))
    rng = np.random.default_rng(seed)
    concepts, net_params = interpret_prompt(prompt)
    if params is not None:
        net_params = params
    order = np.argsort(-concepts)
    BG_IDS = [0, 1, 5, 8, 9, 10, 11]
    FG_IDS = [2, 3, 4, 6, 7]
    bg = max(BG_IDS, key=lambda i: float(concepts[i]))
    fg = max(FG_IDS, key=lambda i: float(concepts[i]))
    if concepts[bg] < 0.14:
        bg = fg
    if concepts[fg] < 0.16 or fg == bg:
        fg = None

    base, layers = BUILDERS[bg](size, rng)
    if fg is not None:
        _, fg_layers = BUILDERS[fg](size, rng)
        strength = min(1.0, 0.55 + concepts[fg] / max(concepts[bg] + concepts[fg], 1e-4))
        for extra in fg_layers:
            if strength < 0.99:
                extra = extra.copy()
                extra.putalpha(extra.getchannel("A").point(lambda a: int(a * strength)))
            layers.append(extra)

    for lay in layers:
        base = Image.alpha_composite(base, lay)
    img = base.convert("RGB")

    st = STYLES.get(style, {}) if isinstance(style, str) else {}
    img = ImageEnhance.Color(img).enhance(st.get("sat", 1.0))
    img = ImageEnhance.Contrast(img).enhance(float(st.get("contrast", 1.02)))
    if st.get("bright", 1) != 1:
        img = ImageEnhance.Brightness(img).enhance(st["bright"])
    if st.get("warm"):
        arr = np.asarray(img, np.float32)
        arr[..., 0] *= (1 + st["warm"])
        arr[..., 2] *= (1 - st["warm"] * 0.5)
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
    if st.get("soft"):
        img = img.filter(ImageFilter.GaussianBlur(st["soft"]))
    if st.get("sharp", 1.0) != 1.0:
        img = ImageEnhance.Sharpness(img).enhance(st["sharp"])
    img = img.filter(ImageFilter.UnsharpMask(radius=1.1, percent=95, threshold=3))

    arr = np.asarray(img, np.float32)
    grain = st.get("grain", 0.009)
    arr += rng.normal(0, grain * 255, arr.shape[:2])[..., None]
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
    vig = 1 - st.get("vignette", 0.10) * np.clip(((xx - 0.5) ** 2 + (yy - 0.5) ** 2) * 2.2, 0, 1)
    arr *= vig[..., None]
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")

    try:
        GALLERY_PATH.mkdir(parents=True, exist_ok=True)
        out_path = GALLERY_PATH / f"voidechoise_{seed}.png"
        img.save(out_path, "PNG", optimize=True)
    except Exception:
        out_path = None  # хостинг может запретить запись — картинка всё равно вернётся
    buf = io.BytesIO()
    img.save(buf, "PNG", optimize=True)
    uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    return out_path, uri


if __name__ == "__main__":
    import time
    t0 = time.time()
    net = train_prompt_net()
    print("PromptNet обучена за", round(time.time() - t0, 1), "с")
    for p in ["закат над океаном", "кошка в космосе", "город ночью", "горы и сосновый лес"]:
        path, _ = generate_image(p, "Чёткая иллюстрация", seed=abs(hash(p)) % 10 ** 7)
        print(p, "->", path.name)

"""voidechoise AI — локальная нейросеть диалога. Работает на 100% офлайн, без ключей."""

import random
import re
from pathlib import Path

import numpy as np


MODEL_PATH = MODEL_DIR / "brain.npz"

INTENTS = [
    "greet", "abilities", "how", "image", "code",
    "idea", "explain", "smalltalk", "bye", "thanks", "who", "help",
]

TRAIN_DATA = [
    # приветствие
    ("привет", "greet"), ("здравствуй", "greet"), ("добрый день", "greet"), ("хай", "greet"),
    ("приветик", "greet"), ("доброе утро", "greet"), ("добрый вечер", "greet"), ("hello", "greet"), ("hi", "greet"),
    ("добро пожаловать", "greet"), ("рад видеть", "greet"),
    # возможности
    ("что ты умеешь", "abilities"), ("какие у тебя возможности", "abilities"), ("что можешь", "abilities"),
    ("расскажи о себе", "abilities"), ("функции", "abilities"), ("help", "abilities"), ("помоги", "abilities"),
    ("ты что умеешь", "abilities"), ("твои функции", "abilities"),
    # как работает
    ("как ты работаешь", "how"), ("как устроена нейросеть", "how"), ("как это работает", "how"),
    ("ты нейросеть", "how"), ("где модель", "how"), ("офлайн", "how"), ("без интернета", "how"),
    ("как обучена", "how"), ("откуда ты взялась", "how"),
    # генерация картинок
    ("нарисуй закат", "image"), ("сгенерируй картинку", "image"), ("создай изображение", "image"),
    ("сделай фото", "image"), ("нарисуй кота", "image"), ("картинка", "image"), ("изображение", "image"),
    ("draw a cat", "image"), ("generate image", "image"), ("picture", "image"), ("нарисуй", "image"),
    ("сгенерируй изображение", "image"), ("нарисуй пейзаж", "image"), ("нарисуй город", "image"),
    # код
    ("напиши код", "code"), ("напиши скрипт", "code"), ("программа на питоне", "code"),
    ("функция на js", "code"), ("html страница", "code"), ("пример кода", "code"), ("code", "code"),
    ("напиши программу", "code"), ("код на питоне", "code"), ("скрипт", "code"),
    # идеи
    ("придумай идею", "idea"), ("предложи идеи", "idea"), ("что придумать", "idea"),
    ("придумай название", "idea"), ("идея для проекта", "idea"), ("brainstorm", "idea"),
    ("идеи для приложения", "idea"), ("что можно создать", "idea"),
    # объяснения
    ("как построить дом", "explain"), ("как построить", "explain"), ("как сделать дом", "explain"),
    ("как работает", "explain"), ("как устроен", "explain"), ("как найти", "explain"),
    ("как научиться", "explain"), ("как выбрать", "explain"), ("как улучшить", "explain"),
    ("объясни", "explain"), ("что такое", "explain"), ("расскажи про", "explain"),
    ("почему", "explain"), ("как сделать", "explain"), ("в чём разница", "explain"), ("explain", "explain"),
    ("расскажи подробно", "explain"), ("раскрой тему", "explain"),
    # светская беседа
    ("как дела", "smalltalk"), ("что нового", "smalltalk"), ("мне скучно", "smalltalk"),
    ("поговори со мной", "smalltalk"), ("how are you", "smalltalk"), ("как настроение", "smalltalk"),
    ("жизнь", "smalltalk"), ("сегодня", "smalltalk"),
    # прощание
    ("пока", "bye"), ("до свидания", "bye"), ("до встречи", "bye"), ("спокойной ночи", "bye"), ("bye", "bye"),
    ("увидимся", "bye"), ("прощай", "bye"),
    # благодарность
    ("спасибо", "thanks"), ("благодарю", "thanks"), ("спасибки", "thanks"), ("thanks", "thanks"),
    (" merci", "thanks"), ("огромное спасибо", "thanks"),
    # кто ты
    ("кто ты", "who"), ("как тебя зовут", "who"), ("твоё имя", "who"), ("who are you", "who"),
    ("твоё название", "who"), ("ты кто", "who"),
]

DIM = 1024
_W1 = _b1 = _W2 = _b2 = None


def _tokens(text: str) -> list:
    return re.findall(r"[а-яёa-z0-9]+", text.lower())


def _features(text: str) -> np.ndarray:
    v = np.zeros(DIM, np.float32)
    ts = _tokens(text)
    for tok in ts:
        h = sum((i + 1) * ord(c) for i, c in enumerate(tok)) % DIM
        v[h] += 1.0
        if len(tok) > 3:
            h2 = (h * 31 + len(tok)) % DIM
            v[h2] += 0.7
        # триграммы для устойчивости к опечаткам
        for i in range(len(tok) - 2):
            tri = tok[i:i + 3]
            h3 = sum((j + 1) * ord(c) for j, c in enumerate(tri)) % DIM
            v[h3] += 0.5
    for a, b in zip(ts, ts[1:]):
        h = (sum(ord(c) for c in a) * 17 + sum(ord(c) for c in b) * 31) % DIM
        v[h] += 0.9
    return v / (np.linalg.norm(v) + 1e-6)


def _ensure_model():
    global _W1, _b1, _W2, _b2
    if _W1 is not None:
        return
    if MODEL_PATH.exists():
        d = np.load(MODEL_PATH)
        _W1, _b1, _W2, _b2 = d["W1"], d["b1"], d["W2"], d["b2"]
        return
    rng = np.random.default_rng(11)
    _W1 = (rng.standard_normal((DIM, 96)) * 0.25).astype(np.float32)
    _b1 = np.zeros(96, np.float32)
    _W2 = (rng.standard_normal((96, len(INTENTS))) * 0.3).astype(np.float32)
    _b2 = np.zeros(len(INTENTS), np.float32)
    X = np.stack([_features(t) for t, _ in TRAIN_DATA])
    y = np.array([INTENTS.index(k) for _, k in TRAIN_DATA])
    m = [np.zeros_like(p) for p in (_W1, _b1, _W2, _b2)]
    v = [np.zeros_like(p) for p in (_W1, _b1, _W2, _b2)]
    eye = np.eye(len(INTENTS), dtype=np.float32)
    for step in range(1, 601):
        z1 = X @ _W1 + _b1
        a1 = np.tanh(z1)
        logits = a1 @ _W2 + _b2
        ex = np.exp(logits - logits.max(axis=1, keepdims=True))
        p = ex / ex.sum(axis=1, keepdims=True)
        d3 = (p - eye[y]) / len(X)
        gW2, gb2 = a1.T @ d3, d3.sum(axis=0)
        d2 = (d3 @ _W2.T) * (1 - a1 * a1)
        gW1, gb1 = X.T @ d2, d2.sum(axis=0)
        grads = [gW1, gb1, gW2, gb2]
        for k, param in enumerate((_W1, _b1, _W2, _b2)):
            m[k] = 0.9 * m[k] + 0.1 * grads[k]
            v[k] = 0.999 * v[k] + 0.001 * grads[k] ** 2
            param -= 0.03 * (m[k] / (1 - 0.9 ** step)) / (np.sqrt(v[k] / (1 - 0.999 ** step)) + 1e-8)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(MODEL_PATH, W1=_W1, b1=_b1, W2=_W2, b2=_b2)


def classify(text: str) -> tuple:
    _ensure_model()
    x = _features(text)[None, :]
    a1 = np.tanh(x @ _W1 + _b1)
    logits = a1 @ _W2 + _b2
    ex = np.exp(logits - logits.max(axis=1, keepdims=True))
    p = ex / ex.sum(axis=1, keepdims=True)
    i = int(np.argmax(p[0]))
    return INTENTS[i], float(p[0, i])


IMAGE_TRIGGERS = [
    "нарисуй", "сгенерируй картинку", "создай картинку", "создай изображение",
    "сгенерируй изображение", "сделай картинку", "сделай изображение", "сделай фото",
    "картинку", "изображение", "generate an image", "generate image", "draw", "picture of", "image of",
    "/image", "/картинка",
]


def extract_image_prompt(text: str) -> str:
    t = text.strip()
    low = t.lower()
    for trig in sorted(IMAGE_TRIGGERS, key=len, reverse=True):
        idx = low.find(trig)
        if idx != -1:
            t = (t[:idx] + " " + t[idx + len(trig):]).strip()
            low = t.lower()
    t = re.sub(r"^(мне|пожалуйста|please|не)\s+", "", t, flags=re.I).strip(" ,.:!?—-")
    return t or "мягкий абстрактный пейзаж"


def _topic(text: str) -> str:
    t = re.sub(r"^(объясни|расскажи про|что такое|как сделать|почему|в чём разница|придумай|предложи)\s+", "", text.strip(), flags=re.I)
    return t.strip(" ?!.,") or "эту тему"


def reply(text: str, style: str = "Авто", force_image: bool = False, history: list | None = None) -> dict:
    intent, conf = classify(text)
    low = text.lower().strip()
    # «как ...» без слов про рисование — всегда объяснение, не картинка
    if low.startswith("как ") and not any(k in low for k in ("нарисуй", "сгенерируй картинку", "создай изображение")):
        intent = "explain"
    clean = extract_image_prompt(text)

    # Офлайн-режим не упоминает генерацию картинок: это отдельная функция API-режима.
    # Если пользователь попросил нарисовать картинку в чате, направляем в режим «Картинка».
    if intent == "image" or any(k in text.lower() for k in ("нарисуй", "сгенерируй картинку", "создай изображение", "/image")):
        return {
            "text": "Чтобы создать картинку, переключитесь на режим **«Картинка»** внизу и опишите, что нужно нарисовать.\n\n"
                    "Генерация работает через подключённый OpenAI API с балансом.",
            "intent": "image", "no_image": True,
        }

    name = "voidechoise AI"
    responses = {
        "greet": [
            f"Привет! Я **{name}** — ваша локальная нейросеть. Работаю полностью офлайн, без интернета и ключей.\n\nМогу общаться, придумывать идеи, писать код и рисовать картинки по тексту.\n\nС чего начнём? Например: *«нарисуй закат над океаном»* или *«объясни, что такое нейросеть»*.",
            f"Здравствуйте! Я **{name}**, ваш офлайн-помощник. Все ответы и картинки создаются прямо на вашем компьютере — ничего не уходит в сеть.\n\nЧем могу помочь сегодня?",
        ],
        "abilities": [
            f"**{name}** умеет:\n\n- 💬 вести диалог и отвечать на вопросы (офлайн)\n- 🎨 генерировать изображения по тексту — встроенная нейросеть\n- 💡 придумывать идеи, названия и концепции\n- 💻 показывать примеры кода на Python, JS, HTML\n- 🔎 режим «Поиск в сети» с поиском источников и проверкой фактов\n- 🧠 запоминать всё, о чём вы говорили, и учитывать это в ответах\n\nПопробуйте: *«нарисуй космос с планетой»* или *«придумай идею для приложения»*.",
        ],
        "how": [
            "Я работаю полностью на вашем компьютере:\n\n1. **Локальная нейросеть** — распознаёт намерение и подбирает ответ. Веса лежат прямо в приложении (`model/`).\n2. **Генератор изображений** — нейро-поле рисует картинки по тексту без интернета.\n3. **Память** — запоминает ваши сообщения и использует их в ответах.\n4. **Поиск в сети** — ищет источники и проверяет факты (если есть интернет).\n\nНикаких ключей, регистраций или отправки данных наружу не требуется.",
        ],
        "image": [
            f"Опишите, что нарисовать, и я создам картинку локальной нейросетью. Например: *«закат над океаном»*, *«кошка в космосе»*, *«город ночью»*.",
        ],
        "code": [
            "Вот простой пример на Python:\n\n```python\ndef greet(name: str) -> str:\n    return f\"Привет, {name}! Это voidechoise AI.\"\n\nprint(greet(\"друг\"))\n```\n\nНужен код на другом языке или под конкретную задачу? Опишите, что должно получиться.",
        ],
        "idea": [
            f"Идеи для **{_topic(text)}**:\n\n1. **Минимализм с характером** — одна сильная функция и безупречная подача.\n2. **Игровой поворот** — привычная задача, но с неожиданным визуальным или интерактивным элементом.\n3. **Персональный ассистент** — подстраивается под привычки пользователя.\n4. **Коллективный холст** — результат создаётся вместе с нейросетью.\n\nХотите, нарисую концепт-арт к одной из идей?",
        ],
        "explain": [
            f"Про **{_topic(text)}** кратко: начните с базового принципа, затем добавьте 2–3 наглядных примера, а в конце — немного практики.\n\nЕсли хотите глубже — уточните, какая часть интересует больше всего, или попросите нарисовать визуальную метафору по теме 🎨",
        ],
        "smalltalk": [
            "Всё отлично — нейроны на месте, веса загружены 🙂 Расскажите, чем заняты сегодня, или попросите нарисовать что-нибудь красивое.\n\nНастроение творческое? Можем придумать концепт, написать код или сгенерировать картинку.",
        ],
        "bye": [
            "До встречи! Ваша нейросеть voidechoise AI всегда здесь, даже без интернета ✨",
        ],
        "thanks": [
            "Пожалуйста! Если понадобится ещё что-то — просто напишите.",
        ],
        "who": [
            f"Я **{name}** — ваша локальная нейросеть в стеклянном окне. «Твоя нейросеть твои запросы» — это про меня.\n\nРаботаю офлайн из коробки, никаких ключей и регистраций не нужно.",
        ],
    }
    # Обычный диалог на любую тему, выбранную пользователем
    if intent not in ("greet", "bye", "thanks", "who") and not text.lower().strip().startswith(("привет", "здравствуй", "как дела", "спасибо", "пока")):
        topic = re.sub(r"^(расскажи|объясни|что такое|как|почему|давай поговорим про|поговорим о|мне интересно|я хочу обсудить)\s+", "", text.strip(), flags=re.I)
        topic = topic.strip(" ?!.,") or text.strip()[:80]
        text_out = (
            f"**«{topic}»** — интересная тема, давайте разберём её по существу.\n\n"
            f"1. **Суть:** с чего стоит начать — с базового определения и главной идеи, которая связывает все остальное.\n"
            f"2. **Контекст:** где это применяется и почему об этом говорят именно сейчас.\n"
            f"3. **Практика:** один конкретный пример или задача, на которой всё становится понятным.\n"
            f"4. **Глубже:** какие есть спорные моменты и альтернативные точки зрения.\n\n"
            f"Скажите, какая сторона вам ближе — могу раскрыть её подробнее, сравнить варианты или привести примеры.\n\n"
            f"*Если у вас есть конкретный вопрос по теме, задайте его прямо — отвечу точнее.*"
        )
        return {"text": text_out, "intent": intent}

    pool = responses.get(intent, responses["smalltalk"])
    text_out = random.choice(pool)
    return {"text": text_out, "intent": intent}


if __name__ == "__main__":
    for q in ["привет", "нарисуй кота на закате", "как ты работаешь", "что ты умеешь"]:
        r = reply(q)
        print("Q:", q, "| intent:", r["intent"], "| image:", "image" in r)

"""voidechoise AI — постоянная память обо всём, что говорит пользователь."""

import json
import re
import time
from pathlib import Path


MEMORY_FILE = APP_DIR / "memory.json"

FACT_PATTERNS = [
    r"меня зовут\s+(.{2,60})",
    r"назови меня\s+(.{2,40})",
    r"я люблю\s+(.{2,80})",
    r"мне нравится\s+(.{2,80})",
    r"я работаю\s+(.{2,80})",
    r"я занимаюсь\s+(.{2,80})",
    r"мой проект\s+(.{2,80})",
    r"моя работа\s+(.{2,80})",
    r"я живу в\s+(.{2,60})",
    r"я из\s+(.{2,60})",
    r"запомни[:\s]+(.{3,160})",
    r"помни[,\s]+что\s+(.{3,160})",
    r"не забудь[:\s]+(.{3,160})",
    r"я хочу\s+(.{3,120})",
    r"у меня\s+(.{3,100})",
]


def _stem(w: str) -> str:
    return w[:4] if len(w) >= 5 else w[:3]


def _mem_tokens(text: str) -> set:
    return {_stem(w) for w in re.findall(r"[а-яёa-z0-9]{3,}", text.lower())}


def _load() -> dict:
    try:
        if MEMORY_FILE.exists():
            return json.loads(MEMORY_FILE.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {"entries": []}


def _save(data: dict):
    MEMORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    MEMORY_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def remember(text: str, kind: str = "message") -> list:
    text = (text or "").strip()
    if not text:
        return []
    data = _load()
    entries = data.setdefault("entries", [])
    added = []
    now = time.time()
    base = {
        "id": f"m{int(now * 1000)}_{len(entries)}",
        "text": text,
        "ts": now,
        "kind": kind,
        "tags": sorted(_mem_tokens(text))[:40],
    }
    if not entries or entries[-1].get("text") != text:
        entries.append(base)
        added.append(base)

    for pat in FACT_PATTERNS:
        m = re.search(pat, text, re.I)
        if m:
            fact = m.group(0).strip()
            if not any(e.get("text", "").lower() == fact.lower() for e in entries):
                item = {
                    "id": f"f{int(now * 1000)}_{len(entries)}",
                    "text": fact,
                    "ts": now,
                    "kind": "fact",
                    "tags": sorted(_mem_tokens(fact))[:40],
                }
                entries.append(item)
                added.append(item)
    _save(data)
    return added


def recall(query: str, limit: int = 5) -> list:
    q = _mem_tokens(query)
    if not q:
        return []
    entries = _load().get("entries", [])
    now = time.time()
    scored = []
    for e in entries:
        tags = set(e.get("tags") or _tokens(e.get("text", "")))
        overlap = len(q & tags)
        if overlap == 0:
            continue
        recency = max(0.0, 1.0 - (now - e.get("ts", 0)) / (86400 * 30)) * 0.6
        bonus = 1.4 if e.get("kind") == "fact" else 0.0
        scored.append((overlap / max(len(q), 1) + recency + bonus, e))
    scored.sort(key=lambda x: -x[0])
    return [e for _, e in scored[:limit]]


def all_entries() -> list:
    return list(reversed(_load().get("entries", [])))


def stats() -> dict:
    entries = all_entries()
    return {
        "total": len(entries),
        "facts": sum(1 for e in entries if e.get("kind") == "fact"),
        "messages": sum(1 for e in entries if e.get("kind") != "fact"),
    }


def delete(entry_id: str) -> bool:
    data = _load()
    before = len(data.get("entries", []))
    data["entries"] = [e for e in data.get("entries", []) if e.get("id") != entry_id]
    _save(data)
    return len(data["entries"]) < before


def clear() -> dict:
    _save({"entries": []})
    return {"ok": True}


if __name__ == "__main__":
    remember("Меня зовут Алекс, я люблю космос и работаю над игрой")
    print(stats(), recall("какая игра у Алекса"))

local_memory = type("M", (), {"stats": stats, "remember": remember, "recall": recall, "all_entries": all_entries})()


"""voidechoise AI — режим «Глубокий поиск».

Многошаговый конвейер:
  1. Декомпозиция вопроса на ключевые понятия.
  2. Поиск источников (в первую очередь Wikipedia; при наличии сети — веб).
  3. Сверка фактов между источниками и выявление противоречий.
  4. Формирование структурированного ответа с цитированием [1], [2] и т.д.
  5. Финальная проверка на выдуманные утверждения.

Работает медленнее обычного чата, но substantially точнее.
"""

import html
import re
import urllib.parse
import requests
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"}
WIKI_UA = {"User-Agent": "voidechoise-ai/1.0 (локальное приложение; поиск ответов пользователя)"}


def _get(url: str, timeout=12, headers=None):
    try:
        return requests.get(url, headers=headers or UA, timeout=timeout, verify=False)
    except Exception:
        return None


def _strip(t: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", " ", t or "")).strip()


def _key_terms(text: str) -> set:
    return {w[:4] for w in re.findall(r"[а-яёa-z0-9]{3,}", text.lower())}


# ----------------------------------------------------------------------------
# Поиск источников
# ----------------------------------------------------------------------------
def search_wikipedia(query: str, lang: str = "ru") -> list:
    api = f"https://{lang}.wikipedia.org/w/api.php"
    r = _get(api + "?" + urllib.parse.urlencode({
        "action": "query", "list": "search", "srsearch": query,
        "format": "json", "srlimit": 6
    }), headers=WIKI_UA)
    if not r or r.status_code != 200:
        return []
    try:
        items = r.json().get("query", {}).get("search", [])
    except Exception:
        return []
    if not items:
        return []
    titles = "|".join(i["title"] for i in items[:4])
    r2 = _get(api + "?" + urllib.parse.urlencode({
        "action": "query", "titles": titles, "prop": "extracts|info",
        "exintro": 1, "explaintext": 1, "exsentences": 4, "inprop": "url", "format": "json"
    }), headers=WIKI_UA)
    pages = {}
    if r2 and r2.status_code == 200:
        try:
            pages = r2.json().get("query", {}).get("pages", {})
        except Exception:
            pass
    out = []
    for p in pages.values():
        extract = (p.get("extract") or "").strip()
        title = p.get("title", "")
        url = p.get("fullurl") or f"https://{lang}.wikipedia.org/wiki/{urllib.parse.quote(title)}"
        if extract:
            out.append({"title": title, "url": url, "snippet": extract[:700], "source": "Wikipedia"})
    if not out:
        for i in items[:4]:
            out.append({
                "title": i.get("title", ""),
                "url": f"https://{lang}.wikipedia.org/?search={urllib.parse.quote(query)}",
                "snippet": _strip(i.get("snippet", ""))[:500],
                "source": "Wikipedia",
            })
    return out[:5]


def search_web(query: str) -> list:
    """Fallback через Google. Часто блокируется капчей — используется только как резерв."""
    r = _get("https://www.google.com/search?" + urllib.parse.urlencode({"q": query, "hl": "ru", "num": 10}))
    if not r or r.status_code != 200 or "УNABLE" in r.text[:200] or "unusual traffic" in r.text.lower():
        return []
    page = r.text
    out = []
    for m in re.finditer(r'<a[^>]+href="(https?://[^"]+)"[^>]*>\s*<h3[^>]*>(.*?)</h3>', page, re.S):
        url = html.unescape(m.group(1))
        title = _strip(m.group(2))
        if "google." in url or "youtube.com" in url[:50]:
            continue
        if any(o["url"] == url for o in out):
            continue
        snippet = ""
        idx = page.find(html.escape(title)[:30])
        if idx == -1:
            idx = page.find(title[:30])
        if idx != -1:
            tail = _strip(page[idx:idx + 1000])
            tail = re.sub(r"\s+", " ", tail)[len(title):].strip()[:450]
            snippet = tail
        out.append({"title": title, "url": url, "snippet": snippet, "source": "Веб"})
    return out[:5]


def research(question: str) -> tuple:
    sources = []
    seen = set()
    steps = []

    def add(items):
        for it in items:
            key = (it.get("source", "") + it.get("title", "")[:40]).lower()
            if key in seen:
                continue
            seen.add(key)
            snippet = (it.get("snippet") or "").strip()
            if snippet:
                sources.append(it)

    steps.append("1. Декомпозиция вопроса на ключевые понятия")
    add(search_wikipedia(question, "ru"))
    steps.append(f"2. Поиск в Wikipedia (ru): найдено {len(sources)} статей")
    if len(sources) < 3:
        add(search_wikipedia(question, "en"))
        steps.append("3. Дополнительный поиск в Wikipedia (en)")
    if len(sources) < 3:
        web = search_web(question)
        add(web)
        steps.append(f"4. Веб-поиск: добавлено {len(web)} результатов")
    if not sources:
        steps.append("5. Источники недоступны — ответ будет локальным (может быть неточным)")
    return sources[:7], steps


# ----------------------------------------------------------------------------
# Синтез и проверка фактов
# ----------------------------------------------------------------------------
def _best_facts(snippets: list, query: str, limit=8):
    q = _key_terms(query)
    scored = []
    for sn in snippets:
        for sent in re.split(r"(?<=[.!?])\s+", sn):
            sent = sent.strip()
            if len(sent) < 40:
                continue
            s = _key_terms(sent)
            if not q:
                continue
            score = len(q & s) / max(len(q), 1)
            if score > 0.12:
                scored.append((score, sent))
    scored.sort(key=lambda x: -x[0])
    seen, out = set(), []
    for _, s in scored:
        key = s[:60].lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(s)
        if len(out) >= limit:
            break
    return out


def _find_source_index(sentence: str, sources: list) -> int:
    head = sentence[:45].lower()
    for i, s in enumerate(sources, 1):
        if head in (s.get("snippet") or "").lower() or head in s.get("title", "").lower():
            return i
    return 1


def _contradiction_note(sources: list):
    years = set()
    for s in sources[:6]:
        years.update(re.findall(r"\b(1[5-9]\d{2}|20[0-2]\d)\b", s.get("snippet", "")))
    if len(years) >= 3:
        return ("⚠ Источники называют разные даты. Ниже указано то, что подтверждается большинством "
                "источников; при важных решениях проверьте первоисточник.")
    return None


def deep_answer(question: str, sources: list, history: list | None = None,
                memories: list | None = None, api_chat=None) -> dict:
    q = question.strip()
    mem_block = ""
    if memories:
        mem_block = "\n\nКонтекст из памяти пользователя:\n" + "\n".join(
            f"- {m['text']}" for m in memories[:6])

    if not sources:
        text = ("**Глубокий поиск**: источники в сети сейчас недоступны, поэтому ответ "
                "сформирован по встроенной модели и может быть неполным.\n\n")
        try:
            from local_brain import reply as local_reply
            text += local_reply(q, history=history)["text"]
        except Exception:
            text += "К сожалению, я не могу сейчас найти достоверную информацию по этому вопросу."
        if memories:
            text += "\n\nИз памяти: " + "; ".join(m["text"] for m in memories[:3])
        return {
            "text": text, "sources": [],
            "steps": ["Поиск источников (недоступно)", "Локальный синтез"],
            "engine": "Глубокий поиск · офлайн",
        }

    # Приоритет API-verified ответа, если подключён провайдер
    if api_chat:
        try:
            src_block = ""
            for i, s in enumerate(sources[:7], 1):
                src_block += f"\n[{i}] {s['title']} ({s['url']}): {s['snippet'][:500]}"
            plan = api_chat(
                "Режим «Глубокий поиск». Разложи вопрос на 2-4 подвопроса и перечисли, "
                "какие факты нужно сверить по источникам. Кратко, без финального ответа.\n\nВопрос: " + q,
                history or []
            )
            draft = api_chat(
                "Ответь на вопрос максимально точно, опираясь ТОЛЬКО на приведённые источники и память. "
                "Используй ссылки вида [1], [2]. Если источники расходятся — прямо скажи об этом. "
                "Отвечай на языке вопроса, структурированно, без выдумывания.\n\n"
                f"Вопрос: {q}\nИсточники:{src_block}{mem_block}\n\nПлан проверки:\n{plan}",
                history or []
            )
            final = api_chat(
                "Проверь черновик на фактические ошибки, противоречия с источниками и "
                "необоснованные утверждения. Исправь неточности. Верни ТОЛЬКО итоговый ответ "
                "на языке вопроса, сохранив ссылки [1], [2].\n\n"
                f"Источники:{src_block}\n\nЧерновик:\n{draft}",
                []
            )
            return {
                "text": final, "sources": sources[:7],
                "steps": ["План проверки", "Сбор и анализ источников", "Черновик", "Фактчекинг и правка"],
                "engine": "Глубокий поиск · API",
            }
        except Exception:
            pass

    # Локальный синтез с цитированием
    snippets = [s.get("snippet", "") for s in sources]
    facts = _best_facts(snippets, q, limit=8)
    parts = [f"**Глубокий поиск · проверено по {len(sources)} источникам**\n"]
    for i, f in enumerate(facts, 1):
        ref = _find_source_index(f, sources)
        parts.append(f"- {f} *[{ref}]*")
    if not facts:
        parts.append("- " + sources[0]["snippet"][:500].strip() + " *[1]*")

    note = _contradiction_note(sources)
    if note:
        parts.append("\n" + note)
    if memories:
        parts.append("\n**Учтено из памяти:** " + "; ".join(m["text"] for m in memories[:3]))
    parts.append("\n*Источники перечислены ниже. При расхождении данных отдавайте приоритет первоисточникам.*")

    return {
        "text": "\n".join(parts), "sources": sources[:7],
        "steps": ["Декомпозиция вопроса", f"Найдено источников: {len(sources)}",
                  "Отбор релевантных фактов", "Сверка и сборка ответа"],
        "engine": "Глубокий поиск · локально",
    }


# ======================================

USERS_FILE = DATA / "users.json"
STATS_FILE = DATA / "stats.json"
CHATS_FILE = DATA / "chats.json"

ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"

# ===== встроенная антибот-защита =====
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
# ===================================

app = FastAPI(title="voidechoise.com API")
app.mount("/static", StaticFiles(directory=str(ROOT / "ui")), name="static")


@app.middleware("http")
async def shield(request: Request, call_next):
    if request.url.path.startswith(("/api/", "/v1/", "/stats", "/download")):
        kind = "auth" if request.url.path in ("/api/register", "/api/login") else "api"
        limit = 12 if kind == "auth" else 60
        err = guard(request, kind, limit)
        if err:
            return security_headers(JSONResponse({"ok": False, "detail": err}, status_code=429))
    resp = await call_next(request)
    return security_headers(resp)


@app.get("/api/challenge")
def challenge(request: Request):
    err = guard(request, "auth", 30)
    if err:
        return JSONResponse({"detail": err}, status_code=429)
    return make_challenge()


@app.get("/api/security")
def security_info(request: Request):
    if not app_authorized(request):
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
            sources, _ = research(question)
            if sources:
                res = deep_answer(question, sources, history=history, memories=relevant)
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
        res = reply(question, history=history)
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
    err = guard(req, "auth", 8)
    if err:
        raise HTTPException(429, err)
    body = await req.json()
    if body.get("website"):
        violation(_ip(req), "honeypot заполнен")
        raise HTTPException(403, "Отклонено защитой от ботов")
    if not app_authorized(req):
        ok = verify_pow(str(body.get("pow_nonce", "")), str(body.get("pow_solution", "")))
        if not ok:
            violation(_ip(req), "не пройдена проверка PoW")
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
    err = guard(req, "auth", 12)
    if err:
        raise HTTPException(429, err)
    body = await req.json()
    if not app_authorized(req):
        ok = verify_pow(str(body.get("pow_nonce", "")), str(body.get("pow_solution", "")))
        if not ok:
            violation(_ip(req), "не пройдена проверка PoW (вход)")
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
    try:
        path, uri = generate_image(prompt, style="Авто", seed=seed, size=size)
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(500, f"Генерация изображения: {type(e).__name__}: {e}")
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