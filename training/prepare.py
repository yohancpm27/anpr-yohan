# -*- coding: utf-8 -*-
"""학습 준비: 한글 글꼴 내려받기 (구글 폰트, OFL 무료 글꼴) → fonts/"""
import os
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = 'https://raw.githubusercontent.com/google/fonts/main/ofl/'
FONTS = {
    'NanumGothic-Bold.ttf': 'nanumgothic/NanumGothic-Bold.ttf',
    'NanumGothic-ExtraBold.ttf': 'nanumgothic/NanumGothic-ExtraBold.ttf',
    'NanumGothicCoding-Bold.ttf': 'nanumgothiccoding/NanumGothicCoding-Bold.ttf',
    'NotoSansKR-wght.ttf': 'notosanskr/NotoSansKR%5Bwght%5D.ttf',
    'BlackHanSans-Regular.ttf': 'blackhansans/BlackHanSans-Regular.ttf',
    'DoHyeon-Regular.ttf': 'dohyeon/DoHyeon-Regular.ttf',
    'GothicA1-Bold.ttf': 'gothica1/GothicA1-Bold.ttf',
    'IBMPlexSansKR-Bold.ttf': 'ibmplexsanskr/IBMPlexSansKR-Bold.ttf',
}

os.makedirs(os.path.join(HERE, 'fonts'), exist_ok=True)
for name, path in FONTS.items():
    dst = os.path.join(HERE, 'fonts', name)
    if not os.path.exists(dst):
        print('내려받는 중:', name)
        urllib.request.urlretrieve(BASE + path, dst)
print('글꼴 준비 끝')
