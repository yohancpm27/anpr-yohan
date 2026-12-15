# -*- coding: utf-8 -*-
"""학습한 모델(model/plate_rec.pt)을 웹 브라우저용(ONNX)으로 바꾸기.

  python export_onnx.py
결과: ../model/plate_rec.onnx, ../model/plate_rec.json  (앱 폴더의 model/ 에 바로 들어감)
"""
import argparse
import json
import os

import numpy as np
import torch

import plategen as P
from train import PlateNet


class WithSoftmax(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return torch.softmax(self.m(x), -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pt', default=os.path.join(P.HERE, 'model', 'plate_rec.pt'))
    ap.add_argument('--out', default=os.path.join(P.HERE, '..', 'model'))
    a = ap.parse_args()
    m = PlateNet()
    m.load_state_dict(torch.load(a.pt, map_location='cpu'))
    m.eval()
    net = WithSoftmax(m).eval()
    os.makedirs(a.out, exist_ok=True)
    onnx_path = os.path.join(a.out, 'plate_rec.onnx')
    x = torch.rand(1, 1, P.IN_H, P.IN_W)
    torch.onnx.export(net, x, onnx_path, input_names=['image'], output_names=['probs'],
                      dynamic_axes={'image': {0: 'n'}, 'probs': {0: 'n'}}, opset_version=17, dynamo=False)
    with open(os.path.join(a.out, 'plate_rec.json'), 'w', encoding='utf-8') as f:
        json.dump({'charset': P.CHARSET, 'height': P.IN_H, 'width': P.IN_W, 'blank': 0}, f, ensure_ascii=False)
    # 변환이 맞는지 확인
    import onnxruntime as ort
    sess = ort.InferenceSession(onnx_path)
    val = os.path.join(P.HERE, 'data', 'synth_val.npz')
    xs = (np.load(val)['x'][:8] if os.path.exists(val) else np.random.rand(8, P.IN_H, P.IN_W) * 255)
    xs = (xs[:, None] / 255).astype(np.float32)
    with torch.no_grad():
        ref = net.eval()(torch.from_numpy(xs)).numpy()
    got = sess.run(None, {'image': xs})[0]
    print('저장:', os.path.abspath(onnx_path), f'({os.path.getsize(onnx_path) / 1e6:.1f}MB)',
          '차이', float(np.abs(ref - got).max()))


if __name__ == '__main__':
    main()
