// 번호판 확인 앱 설정 파일
// 이 파일만 고쳐서 commit 하면, 1~2분 뒤 홈페이지에 반영됩니다. (index.html 은 고칠 필요 없음)

window.ANPR_CONFIG = {
  // 중계 서버(구글 Apps Script 웹앱) 주소. 새로 배포해서 주소가 바뀌면 여기만 바꾸세요.
  relayUrl: 'https://script.google.com/macros/s/AKfycbwGLh5Jy4rqxa-GB2mY2RwUHBFQg_bmHRNPi1eFxyyRFDjBocAQPnwCAx8gwGw72BkcdQ/exec',

  // (선택) 기본 등록차량 엑셀 공유 링크. 비워 두면 각 휴대폰의 ⚙ 설정에서 넣습니다.
  sheetUrl: '',

  // (선택) 중계 서버 Code.gs 에 API_KEY 를 넣은 경우에만 같은 값을 적으세요.
  apiKey: '',

  // 번호판 인식 모델(model/plate_rec.onnx)을 새로 올렸으면 이 숫자를 하나 올리세요. (휴대폰이 새 모델을 받아 옴)
  modelVersion: '2',

  // ---- 걸어 다니며 비출 때의 인식 설정 (보통은 그대로 두세요) ----
  // 같은 번호판을 몇 번 읽어서 투표로 확정할지. 늘리면 더 확실하지만 조금 늦게 뜹니다. (2~5)
  voteFrames: 3,
  // 투표에 쓰는 시간(초). 이보다 오래된 읽기 결과는 버립니다.
  voteWindowSec: 3,
  // 글자마다 같은 값이 나와야 하는 비율 (0.5~0.9). 높이면 더 엄격합니다.
  voteAgree: 0.6,
  // 이보다 흐린 장면은 읽지 않고 건너뜁니다. ⚙ 설정의 '인식 과정 보기'를 켜면 화면에 '선명도' 숫자가 보입니다.
  // 0 이면 건너뛰지 않음. 흐린 장면에서 엉뚱한 번호가 자주 나오면 0.1 정도로 올려 보세요.
  minSharpness: 0.04,
  // 휴대폰이 1초에 이 각도(도)보다 빨리 돌아가는 순간은 건너뜁니다. 0 이면 끔.
  maxRotation: 90,
  // 번호판을 놓친 뒤 이 시간(초) 동안은 방금 있던 자리 주변부터 찾습니다.
  trackSec: 1,
  // 같은 차는 이 시간(분) 동안 다시 진동으로 알리지 않습니다. (화면 표시는 그대로)
  repeatAlertMin: 3
};
