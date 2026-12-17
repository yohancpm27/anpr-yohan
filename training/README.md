# 번호판 인식 모델 학습하기 (쉬운 안내)

이 폴더는 앱이 쓰는 모델 두 개를 만드는 곳입니다. 둘 다 이미 만들어서 앱에 넣어 두었습니다.

- **위치 찾기 모델** (`../model/plate_det.onnx`): 노란 네모 안에서 번호판이 어디 있는지 찾습니다. (맨 아래 5번)
- **글자 읽기 모델** (`../model/plate_rec.onnx`): 찾은 번호판의 글자를 읽습니다. (1~4번)

아래는 **더 잘 되게 다시 학습하고 싶을 때**만 따라 하면 됩니다.

## 이 모델이 하는 일

- 앱이 노란 네모 안에서 번호판을 찾으면, 그 부분 그림을 모델에 넣습니다.
- 모델은 `12가3456`, `123가4567`, `서울12바3456`(두 줄 번호판) 같은 글자를 읽습니다.
- 모델이 자신 없을 때는 예전 방식(Tesseract)이 대신 읽습니다.
- 모든 계산은 휴대폰 브라우저 안에서 합니다 (사진을 밖으로 보내지 않음).

## 무엇으로 학습했나요?

컴퓨터로 **가짜(합성) 번호판 사진 32만 장**을 만들어 학습했습니다.

- 실제 번호판에서 오려 낸 글자 그림 (`glyphs/`, MIT 라이선스, Korean-license-plate-Generator 프로젝트)
- 무료 한글 글꼴 (나눔고딕, 본고딕 등, 구글 폰트 OFL 라이선스. `prepare.py` 가 내려받음)
- 흰색·노란색·전기차(파란색)·초록색, 한 줄·두 줄 번호판
- 기울기, 흐림, 어두움, 그림자, 잡음을 일부러 넣어 실제 카메라 사진처럼 만듦

진짜 사진으로 조금 더 학습하면(아래 3번) 실제 현장에서 더 정확해집니다.

---

## 1. 다시 학습하기 (구글 Colab, 무료, 설치 필요 없음)

1. 아래 주소를 크롬에서 엽니다. (구글 계정 로그인 필요)
   https://colab.research.google.com/github/yohancpm27/anpr-yohan/blob/main/training/train_colab.ipynb
2. 위쪽 메뉴 **런타임 → 런타임 유형 변경 → T4 GPU** 를 고르고 **저장**.
3. 메뉴 **런타임 → 모두 실행** 을 누릅니다.
   - "경고: 이 노트는 Google에서 작성하지 않았습니다" 가 나오면 **무시하고 계속** 을 누릅니다.
4. 1~2시간 기다리면 마지막 칸에서 `plate_rec.onnx` 파일이 내 컴퓨터로 내려받아집니다.

## 2. 새 모델을 앱에 넣기

1. GitHub 저장소 화면에서 `model` 폴더로 들어갑니다.
2. **Add file → Upload files** 를 누르고, 내려받은 `plate_rec.onnx` 를 끌어다 놓습니다.
3. 아래 **Commit changes** 를 누릅니다.
4. `config.js` 파일을 열어 연필(✏) 버튼을 누르고, `modelVersion: '1'` 의 숫자를 하나 올립니다 (예: `'2'`).
   이렇게 해야 휴대폰이 예전 모델 대신 새 모델을 받아 옵니다. **Commit changes**.
5. 1~2분 뒤 휴대폰에서 앱을 새로 고칩니다.

## 3. 내 사진으로 더 똑똑하게 만들기 (선택)

실제 현장 사진을 몇십~몇백 장 넣어 주면 정확도가 많이 올라갑니다.

1. 앱의 **⚙ 설정 → "인식 과정 보기 (시험용)"** 을 켭니다.
2. 카메라로 번호판을 비추고, 화면 오른쪽 아래 **"학습용 사진 저장"** 을 누릅니다.
   누른 순간의 **노란 네모 안 화면**이 원래 화질 그대로 저장됩니다. 학습할 때 위치 찾기 모델이 그 안에서 번호판을 찾아 잘라 씁니다.
3. 번호를 묻는 창이 뜨면 **사진 속 진짜 번호**를 정확히 적습니다 (예: `12가3456`, 두 줄 번호판은 `서울12바3456`).
   파일 이름이 곧 정답이므로 틀리지 않게 적어 주세요. 번호를 모르면 비워 두면 `번호모름_…jpg` 로 저장되고, 글자 학습에는 쓰이지 않습니다.
4. 모은 사진을 컴퓨터로 옮겨 `my_photos.zip` 으로 압축합니다.
5. Colab 노트에서 **"3. 내 사진으로 더 학습"** 칸의 안내대로 zip 파일을 올리고 실행합니다.
6. 새로 나온 `plate_rec.onnx` 를 2번 방법으로 앱에 넣습니다.

> 사진 속 번호판은 개인정보가 될 수 있습니다. 모은 사진은 공개 저장소(GitHub)에 올리지 마세요.

## 4. 더 많은 실제 사진이 필요하면

- **AI Hub** (https://aihub.or.kr): '번호판' 으로 검색하면 차량·번호판 사진 자료가 있습니다.
  회원 가입 후 신청해야 하고, 사용 조건(국내 이용, 다른 곳에 재배포 금지 등)을 꼭 읽어 보세요.
  내려받은 사진은 번호판 부분만 잘라 `번호.jpg` 이름으로 바꾸면 3번과 같은 방법으로 쓸 수 있습니다.
- 인터넷에서 아무 사진이나 모으는 것은 저작권·개인정보 문제가 있을 수 있으니 피하세요.

---

## 5. 번호판 위치 찾기 모델 (다시 학습할 때만)

- 앱은 먼저 이 모델로 번호판 상자를 찾고, 그 둘레에서 글자 줄을 찾아 읽습니다.
  모델이 못 찾으면 예전 방식(밝기·윤곽 규칙)으로 화면 가운데 흰 칸 둘레 → 노란 네모 전체 순서로 찾습니다.
- 학습 자료: 실제 자동차 사진 약 2,600장과 번호판 위치
  ([OpenLPR plate detection 자료](https://github.com/faisalthaheem/open-lpr-dataset-plate-detection), Apache-2.0).
  외국 번호판이 많아서, 절반 넘게는 원래 번호판 자리에 합성 한국 번호판을 원근에 맞춰 덮어씌웁니다.
  사진은 이 저장소에 넣지 않고 `det_prepare.py` 가 내려받습니다.
- 모델 입력은 노란 네모 안 그림(색, 384x160), 출력은 8칸마다 '번호판 가운데일 확률'과 상자 크기입니다.
  직접 만든 작은 구조(약 16만 개 변수, 0.6MB)라 라이선스 걱정이 없습니다.

```bash
python prepare.py
python det_prepare.py
python det_data.py --n 8000 --name train1 --seed 1
python det_data.py --n 8000 --name train2 --seed 2
python det_data.py --n 8000 --name train3 --seed 3
python det_data.py --n 1500 --name val --split val --seed 77
python det_train.py --epochs 10        # → ../model/plate_det.onnx (CPU 4코어로 약 1시간)
```

새 모델을 넣은 뒤에는 2번처럼 `config.js` 의 `modelVersion` 숫자를 하나 올리세요.
내 사진에 번호판 위치를 표시해 더 학습시키는 기능은 아직 없습니다.

## (개발자용) 파일 설명

| 파일 | 하는 일 |
|---|---|
| `prepare.py` | 한글 글꼴 내려받기 → `fonts/` |
| `plategen.py` | 합성 번호판 그리기 (`python plategen.py` → `preview.png` 미리 보기) |
| `build_data.py` | 합성 자료 만들기 → `data/synth_train.npz`, `data/synth_val.npz` |
| `train.py` | CRNN+CTC 모델 학습 (`--real 폴더` 로 실제 사진 미세 조정) → `model/plate_rec.pt` |
| `export_onnx.py` | 웹용 변환 → `../model/plate_rec.onnx`, `../model/plate_rec.json` |
| `train_colab.ipynb` | 위 과정을 Colab 에서 한 번에 |
| `det_prepare.py` | 위치 찾기 학습용 실제 자동차 사진 내려받기 → `det_src/` |
| `det_data.py` | 위치 찾기 학습 자료 만들기 (노란 네모 모양으로 자르고 한국 번호판 합성) → `data/det_*.npz` |
| `det_train.py` | 위치 찾기 모델 학습 + 웹용 변환 → `model/plate_det.pt`, `../model/plate_det.onnx`, `../model/plate_det.json` |

내 컴퓨터에서 직접 돌릴 때 (Python 3.10 이상):

```bash
pip install torch onnx onnxruntime opencv-python-headless pillow numpy
python prepare.py
python build_data.py --n 6000 --name val --seed 999
python build_data.py --n 320000 --name train
python train.py --epochs 8
python export_onnx.py
```

모델 입력은 회색조 48x192 그림입니다. 한 줄 번호판은 글자 줄을, 두 줄 번호판은
윗줄과 아랫줄을 각각 높이 48로 맞춰 옆으로 이어 붙인 뒤 192 폭으로 늘립니다 (앱의 `PlateModel` 과 같음).
출력은 48칸 x (빈칸 + 글자 수) 확률이며, 같은 글자가 이어지면 하나로 합치는 방식(CTC)으로 읽습니다.
