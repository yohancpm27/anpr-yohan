// 번호판 확인 앱 설정 파일
// 이 파일만 고쳐서 commit 하면, 1~2분 뒤 홈페이지에 반영됩니다. (index.html 은 고칠 필요 없음)

window.ANPR_CONFIG = {
  // 중계 서버(구글 Apps Script 웹앱) 주소. 새로 배포해서 주소가 바뀌면 여기만 바꾸세요.
  relayUrl: 'https://script.google.com/macros/s/AKfycbwGLh5Jy4rqxa-GB2mY2RwUHBFQg_bmHRNPi1eFxyyRFDjBocAQPnwCAx8gwGw72BkcdQ/exec',

  // (선택) 기본 등록차량 엑셀 공유 링크. 비워 두면 각 휴대폰의 ⚙ 설정에서 넣습니다.
  sheetUrl: '',

  // (선택) 중계 서버 Code.gs 에 API_KEY 를 넣은 경우에만 같은 값을 적으세요.
  apiKey: ''
};
