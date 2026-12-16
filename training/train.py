# -*- coding: utf-8 -*-
"""번호판 글자 인식 모델(CRNN + CTC) 학습.

  python train.py                         # 합성 자료로 처음부터 학습
  python train.py --real my_photos/       # 이미 학습한 모델을 내 사진으로 더 학습 (미세 조정)

my_photos/ 안의 사진 파일 이름이 정답입니다.  예) 12가3456.png, 서울12바3456_2.jpg
(앱의 '학습용 사진 저장' 버튼으로 저장한 사진을 그대로 넣으면 됩니다.)
결과: model/plate_rec.pt  (웹용 변환은 export_onnx.py)
"""
import argparse
import glob
import os
import random
import re
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import plategen as P

HERE = P.HERE
NUM_CLASSES = len(P.CHARSET) + 1


def conv(i, o, k=3, p=1):
    return nn.Sequential(nn.Conv2d(i, o, k, padding=p, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class PlateNet(nn.Module):
    """입력: (N,1,48,192) 밝기 0~1  →  출력: (N,48,글자수) 각 세로줄의 글자 확률"""

    def __init__(self, nc=NUM_CLASSES):
        super().__init__()
        self.cnn = nn.Sequential(
            conv(1, 32), nn.MaxPool2d(2),                        # 24x96
            conv(32, 64), nn.MaxPool2d(2),                       # 12x48
            conv(64, 96), conv(96, 96), nn.MaxPool2d((2, 1)),    # 6x48
            conv(96, 128), conv(128, 128), nn.MaxPool2d((2, 1)),  # 3x48
            conv(128, 192, (3, 1), 0),                           # 1x48
        )
        self.seq = nn.Sequential(
            nn.Conv1d(192, 192, 5, padding=2), nn.BatchNorm1d(192), nn.ReLU(inplace=True),
            nn.Conv1d(192, 192, 5, padding=2), nn.BatchNorm1d(192), nn.ReLU(inplace=True),
        )
        self.drop = nn.Dropout(0.15)
        self.fc = nn.Conv1d(192, nc, 1)

    def forward(self, x):
        # 사진마다 밝기·대비를 맞춤 (어둡거나 흐린 사진도 같은 기준)
        m = x.mean(dim=(2, 3), keepdim=True)
        s = x.std(dim=(2, 3), keepdim=True) + 0.02
        x = (x - m) / s
        f = self.cnn(x).squeeze(2)          # N,192,48
        f = f + self.seq(f)
        return self.fc(self.drop(f)).permute(0, 2, 1)   # N,48,C (로짓)


def decode(logits):
    """가장 그럴듯한 글자를 이어 붙이기 (CTC greedy)"""
    out = []
    for seq in logits.argmax(-1).cpu().numpy():
        s, prev = [], 0
        for k in seq:
            if k != prev and k != 0:
                s.append(P.CHARSET[k - 1])
            prev = k
        out.append(''.join(s))
    return out


def load_real(folder):
    import cv2
    X, Y = [], []
    for p in sorted(glob.glob(os.path.join(folder, '**', '*.*'), recursive=True)):
        name = os.path.splitext(os.path.basename(p))[0]
        label = re.split(r'[_ ()\-]', name)[0]
        if not label or any(c not in P.CHARSET for c in label):
            print('  건너뜀(이름이 번호가 아님):', os.path.basename(p))
            continue
        img = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        X.append(cv2.resize(img, (P.IN_W, P.IN_H), interpolation=cv2.INTER_AREA))
        Y.append(label)
    print(f'내 사진 {len(X)}장')
    return np.array(X, np.uint8).reshape(-1, P.IN_H, P.IN_W), np.array(Y)


def batches(X, Y, bs, shuffle=True, augment=False):
    idx = np.random.permutation(len(X)) if shuffle else np.arange(len(X))
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        x = torch.from_numpy(X[j]).float().div_(255).unsqueeze(1)
        if augment:     # 좌우로 조금 밀기
            sh = random.randint(-6, 6)
            x = torch.roll(x, sh, dims=3)
        ys = [P.encode(y) for y in Y[j]]
        yield x, torch.tensor(sum(ys, []), dtype=torch.long), torch.tensor([len(y) for y in ys], dtype=torch.long), Y[j]


def evaluate(model, X, Y, bs=512):
    model.eval()
    ok = 0
    with torch.no_grad():
        for x, _, _, y in batches(X, Y, bs, shuffle=False):
            ok += sum(a == b for a, b in zip(decode(model(x.to(next(model.parameters()).device))), y))
    model.train()
    return ok / max(1, len(X))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=os.path.join(HERE, 'data', 'synth_train.npz'))
    ap.add_argument('--val', default=os.path.join(HERE, 'data', 'synth_val.npz'))
    ap.add_argument('--real', default='', help='내 사진 폴더 (미세 조정)')
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--bs', type=int, default=128)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--out', default=os.path.join(HERE, 'model', 'plate_rec.pt'))
    ap.add_argument('--init', default='', help='이 모델에서 이어서 학습 (예: model/plate_rec.pt)')
    a = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('장치:', dev)

    d = np.load(a.data)
    X, Y = d['x'], d['y']
    v = np.load(a.val)
    Xv, Yv = v['x'], v['y']
    model = PlateNet()
    if a.real:
        # 미세 조정: 기존 모델에서 시작, 내 사진을 여러 번 섞어서 합성 자료와 함께 학습
        model.load_state_dict(torch.load(a.out, map_location='cpu'))
        Xr, Yr = load_real(a.real)
        if len(Xr):
            rep = max(1, len(X) // 4 // len(Xr))
            keep = np.random.permutation(len(X))[:len(Xr) * rep]
            X = np.concatenate([X[keep], np.repeat(Xr, rep, 0)])
            Y = np.concatenate([Y[keep], np.repeat(Yr, rep, 0)])
            Xv, Yv = Xr, Yr
        a.lr /= 4
    if a.init and not a.real:
        # 이어서 학습: 이미 배운 모델에서 시작하므로 적은 자료 · 낮은 학습률로 충분
        model.load_state_dict(torch.load(a.init, map_location='cpu'))
        a.lr /= 3
    model.to(dev, memory_format=torch.channels_last)
    print('모델 크기:', sum(p.numel() for p in model.parameters()) // 1000, '천 개 숫자')
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * ((len(X) + a.bs - 1) // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    best, t0, step = -1, time.time(), 0
    for ep in range(a.epochs):
        tot = 0
        for x, tgt, tl, _ in batches(X, Y, a.bs, augment=True):
            x = x.to(dev, memory_format=torch.channels_last)
            lp = F.log_softmax(model(x), -1).permute(1, 0, 2)     # T,N,C
            loss = ctc(lp, tgt, torch.full((x.shape[0],), lp.shape[0], dtype=torch.long), tl)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            opt.step(); sched.step()
            tot += loss.item(); step += 1
            if step % 200 == 0:
                print(f'  {step}/{steps} 단계  오차 {tot / 200:.3f}  ({(time.time() - t0) / 60:.1f}분)', flush=True)
                tot = 0
            if step % 1000 == 0:   # 중간 저장 (오래 걸릴 때 확인용)
                torch.save(model.state_dict(), a.out.replace('.pt', '_last.pt'))
                print(f'  중간 검사 정답률 {evaluate(model, Xv[:1000], Yv[:1000]) * 100:.1f}%', flush=True)
        acc = evaluate(model, Xv, Yv)
        print(f'[{ep + 1}/{a.epochs}회] 검사용 사진 정답률 {acc * 100:.1f}%', flush=True)
        if acc >= best:
            best = acc
            torch.save(model.state_dict(), a.out)
    print(f'끝. 가장 좋은 정답률 {best * 100:.1f}% → {a.out}')


if __name__ == '__main__':
    main()
