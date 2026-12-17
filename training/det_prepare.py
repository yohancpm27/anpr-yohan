# -*- coding: utf-8 -*-
"""번호판 위치 찾기 학습용 실제 자동차 사진 내려받기 → det_src/

OpenLPR plate detection 자료 (https://github.com/faisalthaheem/open-lpr-dataset-plate-detection, Apache-2.0)
약 2,600장의 자동차 사진과 번호판 위치. 사진 자체는 이 저장소에 넣지 않습니다.
"""
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
URL = 'https://github.com/faisalthaheem/open-lpr-dataset-plate-detection'
dst = os.path.join(HERE, 'det_src', 'open-lpr-dataset-plate-detection')
if not os.path.isdir(dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    subprocess.check_call(['git', 'clone', '--depth', '1', URL, dst])
print('준비 끝:', dst)
