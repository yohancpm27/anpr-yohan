# -*- coding: utf-8 -*-
"""번호판 위치 찾기(검출) 모델의 학습 자료 만들기.

실제 자동차 사진(OpenLPR 자료, Apache-2.0, det_prepare.py 가 내려받음)에서 번호판 둘레를
앱의 노란 네모(가로:세로 = 2.35:1)처럼 잘라 냅니다. 절반 넘게는 원래 번호판 자리에
합성 한국 번호판(plategen.py)을 원근에 맞춰 덮어씌워 한국 번호판 모양도 배우게 합니다.

  python det_data.py --n 24000 --name train
  python det_data.py --n 1500 --name val --split val --seed 7

결과: data/det_<name>.npz  (x: N x 160 x 384 x 3 BGR uint8, boxes: N x 2 x 5 (x0,y0,x1,y1,표시) 표시 1=번호판 0=무시 -1=없음)
"""
import argparse
import json
import math
import os
import random
import sqlite3

import cv2
import numpy as np

import plategen as P

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, 'det_src', 'open-lpr-dataset-plate-detection')
IN_W, IN_H = 384, 160          # 앱 노란 네모 비율(2.35:1)에 가까운 크기 (32의 배수)
ASPECT = 2.35


def load_source(split):
    db = os.path.join(SRC, split + '.db')
    out = []
    for f, a in sqlite3.connect(db).execute('select filename, imgareas from annotations where isdeleted = 0'):
        boxes = [(b['x'], b['y'], b['x'] + b['width'], b['y'] + b['height']) for b in json.loads(a or '[]')]
        boxes = [b for b in boxes if b[2] - b[0] > 8 and b[3] - b[1] > 4]
        if boxes:
            out.append((os.path.join(SRC, split, f), boxes))
    return out


def paste_korean(img, box, bank, rng):
    """원래 번호판 자리에 합성 한국 번호판을 그려 넣고, 새 번호판 상자를 돌려줌"""
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    want_long = bw / bh > 3.0
    for _ in range(20):
        plate, _, _, kind = P.draw_plate(bank, rng)
        if (kind == 'long') == want_long:
            break
    ph, pw = plate.shape[:2]
    # 한국 번호판 비율에 가깝게: 원래 상자 가운데에 놓되 비율은 반쯤 맞춤
    a_src, a_kr = bw / bh, pw / ph
    a = math.exp((math.log(a_src) + 2 * math.log(a_kr)) / 3)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    area = bw * bh * rng.uniform(1.0, 1.15)
    w = math.sqrt(area * a); h = area / w
    src = np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]])
    dst = np.float32([[cx - w / 2, cy - h / 2], [cx + w / 2, cy - h / 2], [cx + w / 2, cy + h / 2], [cx - w / 2, cy + h / 2]])
    dst += np.float32([[rng.uniform(-0.04, 0.04) * w, rng.uniform(-0.08, 0.08) * h] for _ in range(4)])
    M = cv2.getPerspectiveTransform(src, dst)
    H_, W_ = img.shape[:2]
    # 원래 번호판 둘레 밝기에 맞춤 (그늘·밤 사진)
    reg = img[max(0, int(y0)):int(y1) + 1, max(0, int(x0)):int(x1) + 1]
    lum = float(reg.mean()) if reg.size else 128
    k = np.clip(lum / 170 * rng.uniform(0.85, 1.25), 0.35, 1.15)
    plate = np.clip(plate.astype(np.float32) * k, 0, 255).astype(np.uint8)
    # 번호판 크기가 작으면 미리 줄여서 계단 현상 줄이기
    sc = w / pw
    if sc < 0.6:
        plate = cv2.resize(plate, (max(4, int(pw * sc * 1.5)), max(2, int(ph * sc * 1.5))), interpolation=cv2.INTER_AREA)
        M = cv2.getPerspectiveTransform(np.float32([[0, 0], [plate.shape[1], 0], [plate.shape[1], plate.shape[0]], [0, plate.shape[0]]]), dst)
    warped = cv2.warpPerspective(plate, M, (W_, H_), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.full(plate.shape[:2], 255, np.uint8), M, (W_, H_), flags=cv2.INTER_LINEAR)
    m = (mask.astype(np.float32) / 255)[..., None]
    img[:] = (warped * m + img * (1 - m)).astype(np.uint8)
    return (float(dst[:, 0].min()), float(dst[:, 1].min()), float(dst[:, 0].max()), float(dst[:, 1].max()))


def degrade(x, rng):
    x = x.astype(np.float32)
    # 밝기 · 대비 · 색
    x = (x - 128) * rng.uniform(0.6, 1.3) + 128 + rng.uniform(-50, 40)
    x *= np.float32([rng.uniform(0.85, 1.15) for _ in range(3)])
    if rng.random() < 0.15:       # 어두운 곳
        x *= rng.uniform(0.25, 0.6)
    x = np.clip(x, 0, 255).astype(np.uint8)
    if rng.random() < 0.08:
        x = cv2.cvtColor(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    r = rng.random()
    if r < 0.25:
        k = rng.choice([3, 5])
        x = cv2.GaussianBlur(x, (k, k), 0)
    elif r < 0.45:                # 걸으며 찍은 흔들림
        n = rng.choice([3, 5, 7, 9])
        ker = np.zeros((n, n), np.float32)
        ang = rng.uniform(0, math.pi)
        for i in range(n):
            t = i - n // 2
            ker[int(round(n // 2 + t * math.sin(ang))), int(round(n // 2 + t * math.cos(ang)))] = 1
        x = cv2.filter2D(x, -1, ker / ker.sum())
    if rng.random() < 0.4:
        x = np.clip(x + np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(2, 10), x.shape), 0, 255).astype(np.uint8)
    if rng.random() < 0.6:
        _, enc = cv2.imencode('.jpg', x, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(30, 92)])
        x = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return x


def make_sample(item, bank, rng, cache):
    path, boxes = item
    if path not in cache:
        img = cv2.imread(path)
        if img is None:
            return None
        s = min(1.0, 1600 / max(img.shape[:2]))
        if s < 1:
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        cache[path] = (img, s)
    img, s0 = cache[path]
    img = img.copy()
    H, W = img.shape[:2]
    bx = [tuple(v * s0 for v in b) for b in boxes]
    if rng.random() < 0.6:
        bx = [paste_korean(img, b, bank, rng) for b in bx]
    neg = rng.random() < 0.1
    t = rng.choice(bx)
    pw = t[2] - t[0]
    # 노란 네모 크기: 번호판이 네모 폭의 7%~70%
    frac = math.exp(rng.uniform(math.log(0.07), math.log(0.6)))
    ww = min(pw / frac, max(pw * 1.3, W * rng.uniform(0.9, 1.2)))   # 사진보다 훨씬 큰 네모는 만들지 않음
    wh = ww / ASPECT
    if neg:
        ww = W * rng.uniform(0.3, 1.0); wh = ww / ASPECT
        cx, cy = rng.uniform(ww / 2, max(ww / 2, W - ww / 2)), rng.uniform(wh / 2, max(wh / 2, H - wh / 2))
    else:
        # 번호판이 네모 안에 들어가게 (가운데 쪽에 더 자주)
        sx = max(0.0, ww - pw); sy = max(0.0, wh - (t[3] - t[1]))
        u = (rng.random() + rng.random()) / 2 if rng.random() < 0.6 else rng.random()
        v = (rng.random() + rng.random()) / 2 if rng.random() < 0.6 else rng.random()
        cx = t[0] + pw / 2 + (u - 0.5) * sx
        cy = t[1] + (t[3] - t[1]) / 2 + (v - 0.5) * sy
    ang = rng.uniform(-8, 8) if rng.random() < 0.5 else 0
    # 네모 → 입력 크기 변환 (회전 포함)
    s = IN_W / ww
    Mr = cv2.getRotationMatrix2D((cx, cy), ang, s)
    Mr[0, 2] += IN_W / 2 - cx; Mr[1, 2] += IN_H / 2 - cy
    border = rng.choice([cv2.BORDER_CONSTANT, cv2.BORDER_REPLICATE])   # 거울 반사는 번호판이 복제되어 안 씀
    fill = (rng.randrange(256),) * 3
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    if s < 0.5:     # 많이 줄일 때는 먼저 줄여서 매끄럽게
        f = s * 1.5
        small = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        Mr = cv2.getRotationMatrix2D((cx * f, cy * f), ang, s / f)
        Mr[0, 2] += IN_W / 2 - cx * f; Mr[1, 2] += IN_H / 2 - cy * f
        x = cv2.warpAffine(small, Mr, (IN_W, IN_H), flags=cv2.INTER_LINEAR, borderMode=border, borderValue=fill)
        Mb = Mr.copy(); Mb[:, :2] *= f
    else:
        x = cv2.warpAffine(img, Mr, (IN_W, IN_H), flags=interp, borderMode=border, borderValue=fill)
        Mb = Mr
    out = []
    for b in bx:
        pts = np.float32([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]])
        q = pts @ Mb[:, :2].T + Mb[:, 2]
        x0, y0, x1, y1 = q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()
        # 마지막 값: 1 = 번호판, 0 = 네모 밖으로 많이 나가 '없음'으로 가르치면 안 되는 번호판(무시)
        vis = (min(x1, IN_W) - max(x0, 0)) * (min(y1, IN_H) - max(y0, 0)) / max(1e-6, (x1 - x0) * (y1 - y0))
        if x1 <= 0 or y1 <= 0 or x0 >= IN_W or y0 >= IN_H:
            continue
        out.append((x0, y0, x1, y1, 0 if vis < 0.75 or (x1 - x0) < 6 else 1))
    if rng.random() < 0.5:          # 좌우 뒤집기 (위치 찾기에는 상관없음)
        x = x[:, ::-1].copy()
        out = [(IN_W - b[2], b[1], IN_W - b[0], b[3], b[4]) for b in out]
    x = degrade(x, rng)
    out = (out + [(0, 0, 0, 0, -1)] * 2)[:2]
    return x, np.float32(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=24000)
    ap.add_argument('--name', default='train')
    ap.add_argument('--split', default='train')
    ap.add_argument('--seed', type=int, default=1)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    np.random.seed(a.seed)
    bank = P.GlyphBank()
    items = load_source(a.split)
    print('원본 사진', len(items))
    X = np.empty((a.n, IN_H, IN_W, 3), np.uint8)
    B = np.empty((a.n, 2, 5), np.float32)
    cache = {}
    order = []
    i = 0
    while i < a.n:
        if not order:
            order = list(range(len(items))); rng.shuffle(order)
        cache.clear()                      # 사진은 한 번 읽어 3장씩 만들고 버림 (메모리 절약)
        it = items[order.pop()]
        for _ in range(3):
            r = make_sample(it, bank, rng, cache)
            if r is None or i >= a.n:
                break
            X[i], B[i] = r
            i += 1
            if i % 2000 == 0:
                print(i)
    os.makedirs(os.path.join(HERE, 'data'), exist_ok=True)
    np.savez(os.path.join(HERE, 'data', f'det_{a.name}.npz'), x=X, boxes=B)
    print('저장', a.n)


if __name__ == '__main__':
    main()
