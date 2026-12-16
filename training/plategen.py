# -*- coding: utf-8 -*-
"""한국 자동차 번호판 합성 이미지 만들기.

실제 번호판에서 오려 낸 글자 그림(glyphs/, MIT 라이선스)과 한글 글꼴(fonts/, OFL)을 섞어
번호판을 그린 뒤, 카메라로 찍은 것처럼 기울이고 흐리게 하고 잡음을 넣습니다.
결과는 앱이 모델에 넣는 그림과 똑같은 모양(회색조, 높이 48 x 너비 192)입니다.

  - 한 줄 번호판: 글자 줄만 여유 있게 잘라 늘려 맞춤
  - 두 줄 번호판: 윗줄(지역+숫자)과 아랫줄(한글+숫자 4개)을 잘라 옆으로 이어 붙임
"""
import glob
import os
import random

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
IN_H, IN_W = 48, 192

DIGITS = '0123456789'
# 번호판 가운데 한글 (자가용·영업용·렌터카·택배)
PLATE_HANGUL = ('가나다라마거너더러머버서어저고노도로모보소오조구누두루무부수우주'
                '바사아자배하허호')
REGIONS = ['서울', '부산', '대구', '인천', '광주', '대전', '울산', '세종', '경기', '강원',
           '충북', '충남', '전북', '전남', '경북', '경남', '제주']
REGION_CHARS = sorted(set(''.join(REGIONS)))
CHARSET = DIGITS + ''.join(sorted(set(PLATE_HANGUL) | set(REGION_CHARS)))   # 0번은 CTC 빈칸

# glyphs/ 파일 이름 → 글자 (두벌식 자판 키: r=ㄱ, k=ㅏ ...)
_CHO = {'r': 0, 's': 2, 'e': 3, 'f': 5, 'a': 6, 'q': 7, 't': 9, 'd': 11, 'w': 12, 'g': 18}
_JUNG = {'k': 0, 'j': 4, 'h': 8, 'n': 13}
_REGION_KEYS = dict(zip('ABCDEFGHIJKLMNOP', ['서울', '경기', '인천', '강원', '충남', '대전', '충북', '부산',
                                              '울산', '대구', '경북', '경남', '전남', '광주', '전북', '제주']))


def _key2char(k):
    return chr(0xAC00 + (_CHO[k[0]] * 21 + _JUNG[k[1]]) * 28)


def _ink_mask(bgr):
    """흰/노란 바탕의 검은 글자 그림 → 0~1 글자 마스크 (글자 부분만 잘라 냄)"""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bg, ink = np.percentile(g, 90), np.percentile(g, 3)
    m = np.clip((bg - g) / max(bg - ink, 1), 0, 1)
    ys, xs = np.where(m > 0.5)
    return m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


class GlyphBank:
    def __init__(self, glyph_dir=os.path.join(HERE, 'glyphs'), font_dir=os.path.join(HERE, 'fonts')):
        self.real = {}            # 글자 → [마스크, ...]  (실제 번호판 글자)
        for sub in ['num', 'num_y', 'char1', 'char1_y']:
            for p in glob.glob(os.path.join(glyph_dir, sub, '*.jpg')):
                k = os.path.basename(p)[:-4]
                ch = k if k.isdigit() else _key2char(k)
                self.real.setdefault(ch, []).append(_ink_mask(cv2.imread(p)))
        self.region = {}          # 지역명 → [마스크(두 글자 한 덩어리)]
        for p in glob.glob(os.path.join(glyph_dir, 'region_y', '*.jpg')):
            self.region.setdefault(_REGION_KEYS[os.path.basename(p)[0]], []).append(_ink_mask(cv2.imread(p)))
        self.fonts = []
        for p in sorted(glob.glob(os.path.join(font_dir, '*.[ot]tf'))):
            try:
                f = ImageFont.truetype(p, 120)
                if 'wght' in p or 'Noto' in p:
                    try:
                        f.set_variation_by_name('Bold')
                    except Exception:
                        pass
                self.fonts.append(f)
            except OSError:
                pass
        if not self.fonts:
            raise SystemExit('fonts/ 폴더에 한글 글꼴이 없습니다. 먼저 python prepare.py 를 실행하세요.')
        self._cache = {}

    def font_mask(self, ch, fi):
        key = (ch, fi)
        if key not in self._cache:
            f = self.fonts[fi]
            im = Image.new('L', (200, 200), 0)
            ImageDraw.Draw(im).text((30, 20), ch, font=f, fill=255)
            a = np.asarray(im, np.float32) / 255
            ys, xs = np.where(a > 0.5)
            self._cache[key] = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        return self._cache[key]

    def get(self, ch, style, rng):
        """style: None = 실제 글자 그림, 숫자 = 글꼴 번호"""
        if style is None and ch in self.real:
            return rng.choice(self.real[ch])
        return self.font_mask(ch, style if style is not None else rng.randrange(len(self.fonts)))


# ---------------------------------------------------------------- 번호판 그리기
PALETTES = {
    'white':  ((236, 238, 236), (25, 25, 25)),
    'yellow': ((40, 205, 245), (20, 20, 20)),     # BGR
    'ev':     ((235, 200, 150), (60, 35, 20)),
    'green':  ((60, 130, 30), (240, 240, 240)),
}


def _jit(c, rng, d=25):
    return tuple(int(np.clip(v + rng.uniform(-d, d), 0, 255)) for v in c)


def _paste(canvas, mask, x, y, w, h, ink):
    m = cv2.resize(mask, (max(1, int(round(w))), max(1, int(round(h)))), interpolation=cv2.INTER_AREA)
    x, y = int(round(x)), int(round(y))
    H, W = canvas.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + m.shape[1], W), min(y + m.shape[0], H)
    if x1 <= x0 or y1 <= y0:
        return
    m = m[y0 - y:y1 - y, x0 - x:x1 - x, None]
    canvas[y0:y1, x0:x1] = canvas[y0:y1, x0:x1] * (1 - m) + np.array(ink, np.float32) * m


def _row(bank, canvas, items, cx, cy, h, ink, style, rng, max_w):
    """items: [(글자 또는 지역명, 종류)] 를 가로로 늘어놓고 전체 상자 반환"""
    dw = h * rng.uniform(0.55, 0.68)
    hw = h * rng.uniform(0.78, 0.98)
    gap = h * rng.uniform(0.02, 0.10)
    widths = []
    for t, kind in items:
        widths.append(dw if kind == 'd' else hw if kind == 'h' else hw * 1.9)
    extra = [gap + (h * rng.uniform(0.05, 0.3) if kind == 'h' or (i and items[i - 1][1] == 'h') else 0)
             for i, (t, kind) in enumerate(items)]
    total = sum(widths) + sum(extra[1:])
    s = min(1.0, max_w / total)
    widths = [w * s for w in widths]
    extra = [e * s for e in extra]
    total *= s
    x = cx - total / 2
    for i, ((t, kind), w) in enumerate(zip(items, widths)):
        if i:
            x += extra[i]
        hh = h * (rng.uniform(0.86, 0.98) if kind == 'h' else 1)
        if kind == 'r':
            ms = bank.region.get(t) if style is None else None
            if ms:
                _paste(canvas, rng.choice(ms), x, cy - hh / 2, w, hh, ink)
            else:   # 두 글자를 따로
                for j, c in enumerate(t):
                    _paste(canvas, bank.get(c, style, rng), x + j * w / 2 + w * 0.03, cy - hh / 2, w / 2 * 0.94, hh, ink)
        else:
            _paste(canvas, bank.get(t, style, rng), x, cy - hh / 2, w, hh, ink)
        x += w
    return (cx - total / 2, cy - h / 2, cx + total / 2, cy + h / 2)


def random_plate_text(rng, kind):
    front = str(rng.randint(10, 99)) if (kind != 'long' or rng.random() < 0.4) else str(rng.randint(100, 699))
    if kind == 'two' and rng.random() < 0.15:
        front = str(rng.randint(100, 699))
    return front, rng.choice(PLATE_HANGUL), '%04d' % rng.randint(0, 9999)


def draw_plate(bank, rng):
    """번호판 하나를 그려 (BGR 그림, 정답, 글자 상자들) 반환"""
    kind = rng.choices(['long', 'short', 'two'], [0.55, 0.15, 0.30])[0]
    if kind == 'two':
        color = rng.choices(['yellow', 'white', 'green'], [0.6, 0.3, 0.1])[0]
    elif kind == 'short':
        color = rng.choices(['white', 'yellow', 'green'], [0.75, 0.15, 0.1])[0]
    else:
        color = rng.choices(['white', 'ev', 'yellow'], [0.65, 0.2, 0.15])[0]
    bg, ink = PALETTES[color]
    bg, ink = _jit(bg, rng), _jit(ink, rng, 15)
    W, H = {'long': (520, 110), 'short': (335, 155), 'two': (335, 170)}[kind]
    sc = 1.3
    W, H = int(W * sc), int(H * sc)
    canvas = np.empty((H, W, 3), np.float32)
    canvas[:] = bg
    # 밝기 기울기 (빛 받는 쪽)
    gx = np.linspace(rng.uniform(-25, 25), rng.uniform(-25, 25), W, dtype=np.float32)
    canvas += gx[None, :, None]
    style = None if rng.random() < 0.6 else rng.randrange(len(bank.fonts))
    front, han, back = random_plate_text(rng, kind)
    boxes = {}
    if kind == 'two':
        region = rng.choice(REGIONS) if rng.random() < 0.75 else ''
        top_h = H * rng.uniform(0.24, 0.30)      # 실제 두 줄 번호판: 윗줄과 아랫줄 사이에 틈이 있음
        bot_h = H * rng.uniform(0.44, 0.50)
        top_items = ([(region, 'r')] if region else []) + [(c, 'd') for c in front]
        boxes['top'] = _row(bank, canvas, top_items, W / 2 + rng.uniform(-8, 8), H * 0.06 + top_h / 2 + rng.uniform(0, H * 0.03),
                            top_h, ink, style, rng, W * 0.8)
        bot_items = [(han, 'h')] + [(c, 'd') for c in back]
        boxes['bottom'] = _row(bank, canvas, bot_items, W / 2 + rng.uniform(-8, 8), H * 0.95 - bot_h / 2 - rng.uniform(0, H * 0.03),
                               bot_h, ink, style, rng, W * 0.92)
        label = region + front + han + back
    else:
        h = H * (rng.uniform(0.66, 0.80) if kind == 'long' else rng.uniform(0.50, 0.62))
        items = [(c, 'd') for c in front] + [(han, 'h')] + [(c, 'd') for c in back]
        left = 0
        if color == 'ev' or (color == 'yellow' and kind == 'long' and rng.random() < 0.5):
            left = W * 0.09        # 왼쪽 표지(태극·EV 또는 세로 지역명) 자리
            if color == 'ev':
                cv2.circle(canvas, (int(W * 0.05), int(H / 2)), int(H * 0.2), _jit((200, 120, 40), rng), -1)
            else:
                r = rng.choice(REGIONS)
                for j, c in enumerate(r):
                    _paste(canvas, bank.get(c, style, rng), W * 0.025, H * 0.12 + j * H * 0.39, W * 0.06, H * 0.35, ink)
        boxes['line'] = _row(bank, canvas, items, (W + left) / 2 + rng.uniform(-10, 10), H / 2 + rng.uniform(-4, 4),
                             h, ink, style, rng, (W - left) * 0.94)
        label = front + han + back
    # 테두리 · 볼트 구멍
    if rng.random() < 0.8:
        cv2.rectangle(canvas, (2, 2), (W - 3, H - 3), _jit((40, 40, 40), rng, 30), rng.randint(1, 4))
    if rng.random() < 0.5:
        for bx in ([W * 0.12, W * 0.88] if kind == 'long' else [W * 0.2, W * 0.8]):
            cv2.circle(canvas, (int(bx), int(H * rng.uniform(0.08, 0.5) if kind == 'two' else H * 0.5)),
                       int(H * 0.045), _jit((120, 120, 120), rng, 60), -1)
    # 때 · 얼룩
    for _ in range(rng.randint(0, 6)):
        cv2.circle(canvas, (rng.randrange(W), rng.randrange(H)), rng.randint(1, 6), _jit(bg, rng, 60), -1)
    return np.clip(canvas, 0, 255).astype(np.uint8), label, boxes, kind


# ---------------------------------------------------------------- 사진처럼 만들기
def _scene(plate, rng):
    """번호판(회색조)을 차 사진 속처럼 배경에 놓고 원근 변형. 번호판 좌표를 옮기는 행렬도 반환"""
    h, w = plate.shape[:2]
    mx, my = int(w * rng.uniform(0.3, 0.8)), int(h * rng.uniform(0.5, 1.2))
    SW, SH = w + 2 * mx, h + 2 * my
    base = rng.randrange(256)
    small = np.random.default_rng(rng.randrange(1 << 30)).normal(base, rng.uniform(2, 18), (SH // 4 + 1, SW // 4 + 1))
    for _ in range(rng.randint(0, 5)):      # 차체 · 범퍼 같은 큰 덩어리
        p1 = (rng.randrange(SW // 4), rng.randrange(SH // 4))
        p2 = (p1[0] + rng.randint(-SW // 8, SW // 8), p1[1] + rng.randint(-SH // 16, SH // 16))
        cv2.rectangle(small, p1, p2, float(np.clip(base + rng.uniform(-90, 90), 0, 255)), -1 if rng.random() < 0.5 else 1)
    scene = cv2.resize(np.clip(small, 0, 255).astype(np.uint8), (SW, SH), interpolation=cv2.INTER_LINEAR)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dx, dy = w * 0.08, h * 0.12
    dst = src + np.float32([[mx, my]] * 4) + np.float32([[rng.uniform(-dx, dx), rng.uniform(-dy, dy)] for _ in range(4)])
    if rng.random() < 0.3:      # 걸어가며 비스듬히 본 번호판: 한쪽이 작아 보이는 원근
        side = rng.choice([0, 1]); k = rng.uniform(0.1, 0.3) * h
        for i in ((1, 2) if side else (0, 3)):
            dst[i, 1] += k if i in (0, 1) else -k
    if rng.random() < 0.2:      # 기울어진 세로획 (위아래로 비껴 본 번호판)
        sh = rng.uniform(-0.25, 0.25) * h
        dst[0, 0] += sh; dst[1, 0] += sh
    ang = np.deg2rad(rng.uniform(-6, 6) if rng.random() < 0.7 else rng.uniform(-15, 15))
    c = dst.mean(0)
    R = np.float32([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    dst = (dst - c) @ R.T + c
    M = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
    cv2.warpPerspective(plate, M, (SW, SH), dst=scene, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_TRANSPARENT)
    return scene, M


def _tf_box(M, b):
    pts = np.float32([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]])[None]
    q = cv2.perspectiveTransform(pts, M)[0]
    return q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()


def _crop(img, b, rng, padv, padh):
    x0, y0, x1, y1 = b
    ch = y1 - y0
    x0 -= ch * rng.uniform(*padh); x1 += ch * rng.uniform(*padh)
    y0 -= ch * rng.uniform(*padv); y1 += ch * rng.uniform(*padv)
    H, W = img.shape[:2]
    x0, y0 = int(max(0, x0)), int(max(0, y0))
    x1, y1 = int(min(W, x1)), int(min(H, y1))
    return img[y0:y1, x0:x1]


def _degrade(g, rng):
    """g: 회색조 uint8. 작은 해상도 · 흐림 · 잡음 · JPEG · 밝기"""
    h, w = g.shape
    # 글자 높이가 화면에서 8~40픽셀 정도로 작게 찍힌 상황
    tgt = rng.uniform(22, 80)
    if h > tgt:
        s = tgt / h
        g = cv2.resize(g, (max(4, int(w * s)), max(4, int(h * s))), interpolation=rng.choice([cv2.INTER_AREA, cv2.INTER_LINEAR]))
    if rng.random() < 0.35:
        g = cv2.GaussianBlur(g, (3, 3), rng.uniform(0.3, 1.1))
    if rng.random() < 0.3:     # 걸으며 찍을 때 생기는 흔들림 (아무 방향, 길이 3~9)
        k = min(rng.choice([3, 3, 5, 5, 7, 9]), max(3, (g.shape[0] // 6) | 1))
        kern = np.zeros((k, k), np.float32)
        kern[k // 2, :] = 1 / k
        R = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), rng.uniform(0, 180), 1)
        kern = cv2.warpAffine(kern, R, (k, k))
        kern /= max(kern.sum(), 1e-6)
        g = cv2.filter2D(g, -1, kern)
    f = g.astype(np.float32)
    dark = rng.random() < 0.2  # 저녁 · 지하주차장처럼 어두운 곳: 어둡고 잡음 많음
    if dark:
        f = f * rng.uniform(0.2, 0.5) + rng.uniform(0, 15)
    # 대비 · 밝기 · 감마
    if not dark:
        f = (f - 128) * rng.uniform(0.55, 1.4) + 128 + rng.uniform(-45, 45)
    if rng.random() < 0.3:     # 그림자 / 빛 번짐
        x = np.linspace(0, 1, f.shape[1], dtype=np.float32)
        cut = rng.uniform(0.1, 0.9)
        f += (x > cut if rng.random() < 0.5 else x < cut)[None, :] * rng.uniform(-80, 50)
    f = 255 * np.clip(f / 255, 0, 1) ** rng.uniform(0.6, 1.6)
    f += np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(4, 22) if dark else rng.uniform(0, 14), f.shape)
    g = np.clip(f, 0, 255).astype(np.uint8)
    if rng.random() < 0.7:
        ok, enc = cv2.imencode('.jpg', g, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(15, 90)])
        g = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
    return g


def to_model_input(parts, rng=None):
    """잘라 낸 회색조 조각(1개 또는 위·아래 2개)을 모델 입력 48x192 로 (앱과 같은 방식)"""
    if len(parts) == 2:
        top, bot = parts
        a = cv2.resize(top, (max(1, round(top.shape[1] * IN_H / top.shape[0])), IN_H), interpolation=cv2.INTER_AREA)
        b = cv2.resize(bot, (max(1, round(bot.shape[1] * IN_H / bot.shape[0])), IN_H), interpolation=cv2.INTER_AREA)
        img = np.concatenate([a, b], 1)
    else:
        img = parts[0]
    interp = cv2.INTER_AREA if rng is None else rng.choice([cv2.INTER_AREA, cv2.INTER_LINEAR])
    return cv2.resize(img, (IN_W, IN_H), interpolation=interp)


def make_sample(bank, rng):
    plate, label, boxes, kind = draw_plate(bank, rng)
    gray, M = _scene(cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY), rng)
    if rng.random() < 0.15:   # 일부는 자르기 전에 흐리게 (크기는 그대로)
        gray = cv2.resize(_degrade(gray, rng), gray.shape[::-1], interpolation=cv2.INTER_LINEAR)
    s = None
    if kind == 'two':
        pb = _tf_box(M, (0, 0, plate.shape[1], plate.shape[0]))
        bt = _tf_box(M, boxes['bottom'])
        tt = _tf_box(M, boxes['top'])
        ch = bt[3] - bt[1]
        # 앱: 윗부분 = 아랫줄 글자 폭(여유 포함) x (번호판 위쪽 끝 ~ 아랫줄 글자 위)
        top_box = (bt[0] - rng.uniform(0.0, 0.8) * ch, min(pb[1], tt[1]) + rng.uniform(-0.15, 0.15) * ch,
                   bt[2] + rng.uniform(0.0, 0.8) * ch, bt[1] - rng.uniform(-0.1, 0.12) * ch)
        top = _crop(gray, top_box, rng, (0, 0.05), (0, 0.05))
        bot = _crop(gray, bt, rng, (0.08, 0.5), (0.15, 1.0))
        if min(top.shape) < 4 or min(bot.shape) < 4:
            return make_sample(bank, rng)
        parts = [_degrade(top, rng), _degrade(bot, rng)] if rng.random() < 0.5 else None
        if parts is None:
            d = _degrade(np.concatenate([cv2.resize(top, (top.shape[1] * bot.shape[0] // max(1, top.shape[0]) or 1, bot.shape[0])), bot], 1), rng)
            s = to_model_input([d], rng)
        else:
            s = to_model_input(parts, rng)
    else:
        b = _tf_box(M, boxes['line'])
        if rng.random() < 0.2:      # 번호판 전체를 넉넉히
            b = _tf_box(M, (0, 0, plate.shape[1], plate.shape[0]))
            c = _crop(gray, b, rng, (0, 0.15), (0, 0.3))
        else:
            c = _crop(gray, b, rng, (0.05, 0.6), (0.1, 1.2))
        s = to_model_input([_degrade(c, rng)], rng)
    return s, label


def encode(label):
    return [CHARSET.index(c) + 1 for c in label]


if __name__ == '__main__':      # 미리 보기: python plategen.py → preview.png
    bank = GlyphBank()
    rng = random.Random(0)
    rows = []
    for i in range(24):
        s, l = make_sample(bank, rng)
        print(l)
        rows.append(s)
    grid = np.concatenate([np.concatenate(rows[i:i + 3], 1) for i in range(0, 24, 3)], 0)
    cv2.imwrite(os.path.join(HERE, 'preview.png'), grid)
