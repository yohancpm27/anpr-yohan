# -*- coding: utf-8 -*-
"""번호판 위치 찾기(검출) 모델 학습 + 웹용 변환.

노란 네모 안 그림(384x160, 색) → 8칸마다 '번호판 가운데일 확률'과 상자 크기를 내는 작은 모델
(CenterNet 방식, 직접 만든 가벼운 구조라 라이선스 걱정 없음).

  python det_prepare.py                       # 실제 자동차 사진 내려받기
  python det_data.py --n 8000 --name train1 --seed 1   (train2, train3 도 같은 방법)
  python det_data.py --n 1500 --name val --split val --seed 77
  python det_train.py --epochs 12             # → model/plate_det.pt, ../model/plate_det.onnx
"""
import argparse
import glob
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
IN_W, IN_H, STRIDE = 384, 160, 8
GW, GH = IN_W // STRIDE, IN_H // STRIDE


def cbr(i, o, k=3, s=1, g=1):
    return nn.Sequential(nn.Conv2d(i, o, k, s, k // 2, groups=g, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class Block(nn.Module):
    """깊이별 3x3 + 1x1 (같은 크기면 지름길 더하기)"""
    def __init__(self, i, o, s=1):
        super().__init__()
        self.dw = cbr(i, i, 3, s, i)
        self.pw = nn.Sequential(nn.Conv2d(i, o, 1, bias=False), nn.BatchNorm2d(o))
        self.res = s == 1 and i == o

    def forward(self, x):
        y = self.pw(self.dw(x))
        return F.relu(x + y if self.res else y)


class PlateDet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(cbr(3, 16, 3, 2), cbr(16, 16))                     # /2
        self.s2 = nn.Sequential(Block(16, 32, 2), Block(32, 32))                      # /4
        self.s3 = nn.Sequential(Block(32, 64, 2), Block(64, 64), Block(64, 64))       # /8
        self.s4 = nn.Sequential(Block(64, 96, 2), Block(96, 96), Block(96, 96))       # /16
        self.s5 = nn.Sequential(Block(96, 128, 2), Block(128, 128), Block(128, 128))  # /32
        self.l5, self.l4, self.l3 = nn.Conv2d(128, 64, 1), nn.Conv2d(96, 64, 1), nn.Conv2d(64, 64, 1)
        self.m4, self.m3 = Block(64, 64), Block(64, 64)
        self.head = nn.Sequential(cbr(64, 64), nn.Conv2d(64, 5, 1))
        nn.init.constant_(self.head[-1].bias, 0)
        with torch.no_grad():
            self.head[-1].bias[0] = -4.0      # 처음에는 '번호판 없음' 쪽으로

    def forward(self, x):
        # x: N x 3 x 160 x 384, 0~1 (RGB)
        x = self.s2(self.stem(x))
        c3 = self.s3(x); c4 = self.s4(c3); c5 = self.s5(c4)
        p4 = self.m4(self.l4(c4) + F.interpolate(self.l5(c5), scale_factor=2.0, mode='nearest'))
        p3 = self.m3(self.l3(c3) + F.interpolate(p4, scale_factor=2.0, mode='nearest'))
        return self.head(p3)                    # N x 5 x 20 x 48: 확률(로짓), dx, dy, log w, log h


def make_targets(boxes):
    """boxes: N x 2 x 5 → heat(N,GH,GW), mask(무시 영역=0), reg(N,4,GH,GW), regmask(N,GH,GW)"""
    n = len(boxes)
    heat = np.zeros((n, GH, GW), np.float32)
    mask = np.ones((n, GH, GW), np.float32)
    reg = np.zeros((n, 4, GH, GW), np.float32)
    rm = np.zeros((n, GH, GW), np.float32)
    ys, xs = np.mgrid[0:GH, 0:GW].astype(np.float32)
    for i in range(n):
        for x0, y0, x1, y1, flag in boxes[i]:
            if flag < 0:
                continue
            cx, cy = (x0 + x1) / 2 / STRIDE, (y0 + y1) / 2 / STRIDE
            if flag == 0:     # 무시: 그 둘레는 '없음'으로 가르치지 않음
                gx0, gx1 = int(max(0, math.floor(x0 / STRIDE) - 1)), int(min(GW, math.ceil(x1 / STRIDE) + 1))
                gy0, gy1 = int(max(0, math.floor(y0 / STRIDE) - 1)), int(min(GH, math.ceil(y1 / STRIDE) + 1))
                mask[i, gy0:gy1, gx0:gx1] = 0
                continue
            w, h = (x1 - x0) / STRIDE, (y1 - y0) / STRIDE
            sx, sy = max(0.5, w / 6), max(0.5, h / 4)
            g = np.exp(-((xs + 0.5 - cx) ** 2) / (2 * sx * sx) - ((ys + 0.5 - cy) ** 2) / (2 * sy * sy))
            heat[i] = np.maximum(heat[i], g)
            ix, iy = int(min(GW - 1, max(0, cx))), int(min(GH - 1, max(0, cy)))
            heat[i, iy, ix] = 1
            # 가운데 칸과 바로 옆 칸에서 상자를 배움
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    jx, jy = ix + dx, iy + dy
                    if 0 <= jx < GW and 0 <= jy < GH:
                        reg[i, :, jy, jx] = (cx - jx, cy - jy, math.log(max(w, 0.3)), math.log(max(h, 0.3)))
                        rm[i, jy, jx] = 1 if dx == 0 and dy == 0 else max(rm[i, jy, jx], 0.3)
    return heat, mask, reg, rm


def loss_fn(out, heat, mask, reg, rm):
    p = torch.sigmoid(out[:, 0]).clamp(1e-4, 1 - 1e-4)
    pos = (heat == 1).float()
    neg = (1 - pos) * mask
    lp = -(torch.log(p) * (1 - p) ** 2 * pos).sum()
    ln = -(torch.log(1 - p) * p ** 2 * (1 - heat) ** 4 * neg).sum()
    npos = pos.sum().clamp(min=1)
    lh = (lp + ln) / npos
    lr = (F.smooth_l1_loss(out[:, 1:5], reg, reduction='none', beta=0.1).sum(1) * rm).sum() / rm.sum().clamp(min=1)
    return lh + lr, lh.item(), lr.item()


def decode(out, thr=0.3, k=3):
    """모델 출력 → [(score, x0, y0, x1, y1)] (입력 384x160 좌표)"""
    res = []
    hm = torch.sigmoid(out[:, 0:1])
    peak = (hm == F.max_pool2d(hm, 3, 1, 1)).float() * hm
    for i in range(out.shape[0]):
        s, idx = peak[i, 0].flatten().topk(k)
        r = []
        for sc, j in zip(s.tolist(), idx.tolist()):
            if sc < thr:
                continue
            gy, gx = divmod(j, GW)
            dx, dy, lw, lh = out[i, 1:5, gy, gx].tolist()
            cx, cy = (gx + dx) * STRIDE, (gy + dy) * STRIDE
            w, h = math.exp(lw) * STRIDE, math.exp(lh) * STRIDE
            r.append((sc, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
        res.append(r)
    return res


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / max(1e-6, u)


def to_tensor(x):
    # BGR uint8 N,H,W,3 → RGB float N,3,H,W
    return torch.from_numpy(x[..., ::-1].copy()).permute(0, 3, 1, 2).float().div_(255)


def evaluate(model, X, B, thr=0.3):
    """번호판 있는 그림: 가장 확신하는 상자가 IoU>=0.5 로 맞으면 정답. 없는 그림: 아무것도 안 내면 정답"""
    model.eval()
    hit = tot = fp = neg = 0
    with torch.no_grad():
        for i in range(0, len(X), 128):
            dets = decode(model(to_tensor(X[i:i + 128])), thr)
            for d, bx in zip(dets, B[i:i + 128]):
                gts = [b[:4] for b in bx if b[4] == 1]
                ign = [b[:4] for b in bx if b[4] == 0]
                if gts:
                    tot += 1
                    if d and max(iou(d[0][1:], g) for g in gts) >= 0.5:
                        hit += 1
                elif not ign:
                    neg += 1
                    fp += bool(d)
    model.train()
    return hit / max(1, tot), fp / max(1, neg), tot, neg


def export(model, path):
    model.eval()
    dummy = torch.zeros(1, 3, IN_H, IN_W)
    torch.onnx.export(model, dummy, path, input_names=['image'], output_names=['out'],
                      dynamic_axes={'image': {0: 'n'}, 'out': {0: 'n'}}, opset_version=17, dynamo=False)
    meta = {'width': IN_W, 'height': IN_H, 'stride': STRIDE, 'channels': 'rgb', 'range': '0-1',
            'outputs': 'logit, dx, dy, log(w/stride), log(h/stride)'}
    with open(os.path.splitext(path)[0] + '.json', 'w') as f:
        json.dump(meta, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=12)
    ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--init', default='')
    a = ap.parse_args()
    torch.set_num_threads(os.cpu_count() or 4)
    files = sorted(glob.glob(os.path.join(HERE, 'data', 'det_train*.npz')))
    parts = [np.load(f) for f in files]
    X = np.concatenate([p['x'] for p in parts]); B = np.concatenate([p['boxes'] for p in parts])
    v = np.load(os.path.join(HERE, 'data', 'det_val.npz')); Xv, Bv = v['x'], v['boxes']
    print('학습', len(X), '검사', len(Xv))
    model = PlateDet()
    if a.init:
        model.load_state_dict(torch.load(a.init))
    print('변수 수', sum(p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=1e-4)
    steps = a.epochs * (len(X) // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)
    os.makedirs(os.path.join(HERE, 'model'), exist_ok=True)
    best = -1
    for ep in range(a.epochs):
        perm = np.random.permutation(len(X))
        t0, s = time.time(), [0, 0, 0]
        for k in range(len(X) // a.bs):
            j = np.sort(perm[k * a.bs:(k + 1) * a.bs])
            x = to_tensor(X[j])
            # 밝기·대비 조금씩 더 흔들기
            x = ((x - 0.5) * torch.empty(len(j), 1, 1, 1).uniform_(0.8, 1.2) + 0.5 + torch.empty(len(j), 1, 1, 1).uniform_(-0.1, 0.1)).clamp(0, 1)
            heat, mask, reg, rm = map(torch.from_numpy, make_targets(B[j]))
            loss, lh, lr_ = loss_fn(model(x), heat, mask, reg, rm)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            s[0] += lh; s[1] += lr_; s[2] += 1
            if k % 200 == 0:
                print(f'  {ep} {k} 확률 {s[0] / s[2]:.3f} 상자 {s[1] / s[2]:.3f} ({time.time() - t0:.0f}초)', flush=True)
        acc, fpr, tot, neg = evaluate(model, Xv, Bv)
        print(f'{ep}회: 맞게 찾음 {acc * 100:.1f}% ({tot}장) · 없는데 찾음 {fpr * 100:.1f}% ({neg}장) · {time.time() - t0:.0f}초', flush=True)
        if acc - fpr * 0.5 > best:
            best = acc - fpr * 0.5
            torch.save(model.state_dict(), os.path.join(HERE, 'model', 'plate_det.pt'))
    model.load_state_dict(torch.load(os.path.join(HERE, 'model', 'plate_det.pt')))
    export(model, os.path.join(HERE, '..', 'model', 'plate_det.onnx'))
    print('저장: ../model/plate_det.onnx')


if __name__ == '__main__':
    main()
