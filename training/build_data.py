# -*- coding: utf-8 -*-
"""합성 번호판 학습 자료 만들기 → data/synth_<이름>.npz

사용 예:  python build_data.py --n 300000 --name train
          python build_data.py --n 5000 --name val --seed 999
"""
import argparse
import multiprocessing as mp
import os
import random

import cv2
import numpy as np

import plategen as P

_bank = None


def _init():
    global _bank
    cv2.setNumThreads(1)
    _bank = P.GlyphBank()


def _work(args):
    seed, n = args
    rng = random.Random(seed)
    X = np.empty((n, P.IN_H, P.IN_W), np.uint8)
    Y = []
    for i in range(n):
        X[i], y = P.make_sample(_bank, rng)
        Y.append(y)
    return X, Y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=300000)
    ap.add_argument('--name', default='train')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--workers', type=int, default=os.cpu_count())
    a = ap.parse_args()
    chunk = 2000
    jobs = [(a.seed * 1000003 + i, min(chunk, a.n - i * chunk)) for i in range((a.n + chunk - 1) // chunk)]
    Xs, Ys = [], []
    with mp.Pool(a.workers, initializer=_init) as pool:
        for k, (X, Y) in enumerate(pool.imap(_work, jobs)):
            Xs.append(X); Ys += Y
            print(f'\r{min((k + 1) * chunk, a.n)}/{a.n} 장', end='', flush=True)
    os.makedirs(os.path.join(P.HERE, 'data'), exist_ok=True)
    out = os.path.join(P.HERE, 'data', f'synth_{a.name}.npz')
    np.savez(out, x=np.concatenate(Xs), y=np.array(Ys))
    print('\n저장:', out)


if __name__ == '__main__':
    main()
