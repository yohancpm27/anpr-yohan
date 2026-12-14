/**
 * 등록차량 중계 서버 (Google Apps Script 웹앱)
 *
 * 하는 일
 *  - "링크가 있는 모든 사용자" 로 공유된 구글 드라이브 엑셀(xlsx) 주소를 받아 내려받는다.
 *  - 차량번호 · 동 · 호 · 연락처를 골라 JSON 으로 돌려준다. (이름은 내보내지 않음)
 *  - 해지일이 적힌 차량은 목록에서 뺀다.
 *  - 파일 내용이 그대로면 캐시된 결과를 바로 돌려준다.
 *
 * 부르는 법:  웹앱주소?url=드라이브공유링크
 *            (url 을 빼면 아래 DEFAULT_URL 을 쓴다)
 *
 * 필요 설정: 편집기 왼쪽 "서비스 +" 에서 "Drive API" 추가 (xlsx → 시트 임시 변환용)
 */
const DEFAULT_URL = '';   // 기본으로 쓸 공유 링크 (비워 두면 앱이 url 을 꼭 보내야 함)
const API_KEY = '';       // 비워 두면 누구나 호출 가능. 넣으면 ?key= 가 맞아야 응답

const CACHE_SECONDS = 6 * 60 * 60;
const CHUNK = 90 * 1024;           // CacheService 값 하나당 100KB 제한

function doGet(e) {
  const p = (e && e.parameter) || {};
  if (API_KEY && p.key !== API_KEY) return json_({ ok: false, error: 'unauthorized' });
  try {
    return json_(getVehicles_(p.url || DEFAULT_URL, p.refresh === '1'));
  } catch (err) {
    return json_({ ok: false, error: String(err && err.message || err) });
  }
}

function getVehicles_(url, forceRefresh) {
  const id = extractFileId(url);
  if (!id) throw new Error('구글 드라이브 공유 링크가 아닙니다: ' + url);

  const blob = download_(id);
  const hash = Utilities.base64EncodeWebSafe(
    Utilities.computeDigest(Utilities.DigestAlgorithm.SHA_256, blob.getBytes()));
  const cacheKey = 'v_' + hash.slice(0, 40);
  const cache = CacheService.getScriptCache();

  if (!forceRefresh) {
    const hit = getChunks_(cache, cacheKey);
    if (hit) return JSON.parse(hit);
  }

  const parsed = parseVehicleRows(readRows_(blob));
  const result = {
    ok: true,
    fileId: id,
    generated: new Date().toISOString(),
    count: parsed.vehicles.length,
    vehicles: parsed.vehicles,   // [{ p:'22가6064', d:'901', h:'101', t:'010-1234-5678' }, ...]
    skipped: parsed.skipped      // 형식이 이상해서 뺀 행 (행 번호, 값)
  };
  putChunks_(cache, cacheKey, JSON.stringify(result));
  return result;
}

/** 공유 링크에서 파일 ID 를 뽑는다. (/d/ID/ , ?id=ID , ID 만 넣은 경우 모두 허용) */
function extractFileId(url) {
  url = String(url || '').trim();
  let m = url.match(/\/d\/([a-zA-Z0-9_-]{20,})/) || url.match(/[?&]id=([a-zA-Z0-9_-]{20,})/);
  if (m) return m[1];
  if (/^[a-zA-Z0-9_-]{20,}$/.test(url)) return url;
  return null;
}

/** 공개 링크 파일을 xlsx 로 내려받는다. (업로드한 엑셀 / 구글 시트 둘 다 지원) */
function download_(id) {
  const tries = [
    'https://drive.google.com/uc?export=download&id=' + id,
    'https://docs.google.com/spreadsheets/d/' + id + '/export?format=xlsx'
  ];
  for (const u of tries) {
    const res = UrlFetchApp.fetch(u, { muteHttpExceptions: true, followRedirects: true });
    const bytes = res.getContent();
    // xlsx 는 zip 이라 'PK' 로 시작한다. 아니면 (로그인 화면 등) 다음 방법을 시도
    if (res.getResponseCode() === 200 && bytes.length > 4 && bytes[0] === 0x50 && bytes[1] === 0x4B) {
      return Utilities.newBlob(bytes,
        'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet', 'vehicles.xlsx');
    }
  }
  throw new Error('파일을 내려받지 못했습니다. 공유가 "링크가 있는 모든 사용자" 인지 확인하세요.');
}

/** xlsx 를 임시 구글 시트로 바꿔 첫 시트 값을 읽고, 임시 파일은 휴지통으로 보낸다. */
function readRows_(blob) {
  const tmp = Drive.Files.create({ name: '_tmp_차량목록_변환', mimeType: MimeType.GOOGLE_SHEETS }, blob);
  try {
    // 시트가 여러 개면 모두 이어 붙인다 (시트마다 헤더가 있어도 됨)
    let rows = [];
    for (const sh of SpreadsheetApp.openById(tmp.id).getSheets()) {
      rows = rows.concat(sh.getDataRange().getDisplayValues(), [[]]);
    }
    return rows;
  } finally {
    DriveApp.getFileById(tmp.id).setTrashed(true);
  }
}

/**
 * 등록차량 엑셀을 해석한다. (순수 함수: 테스트 가능)
 * 지원 서식
 *  - 인쇄용 "차량 현황" 서식 (동 / 호 / 차량[지역 · 번호] / 해지일 / 연락처, 페이지마다 헤더 반복)
 *  - 간략 서식 (동 / 호 / 차량[지역 · 번호] / 연락처)
 *  - 시스템 내보내기 서식 (PRT_APT_NO / PRT_APT_ROOM / CAR_ZONE_NO / CAR_NO_NO / CAR_MONOUT_DAT / PRT_CAR_TEL_NO)
 * 헤더 이름으로 열 위치를 찾으므로 열 순서가 달라도 된다.
 * 동 · 호는 묶음 첫 줄에만 있어도 아래로 채운다. 소계 · 합계 · 반복 헤더는 건너뛴다.
 */
const HEADER_ALIASES = {
  dong:   ['동', 'PRT_APT_NO', 'APT_NO'],
  ho:     ['호', 'PRT_APT_ROOM', 'APT_ROOM'],
  region: ['지역', 'CAR_ZONE_NO'],
  num:    ['번호', 'CAR_NO_NO'],
  full:   ['차량번호', 'CAR_NO'],
  cancel: ['해지일', 'CAR_MONOUT_DAT'],
  phone:  ['연락처', 'PRT_CAR_TEL_NO', '전화번호', '휴대폰']
};

function parseVehicleRows(rows) {
  const s = v => String(v == null ? '' : v).replace(/\s+/g, '');
  const find = (r, key) => {
    for (const a of HEADER_ALIASES[key]) { const k = r.findIndex(c => c.toUpperCase() === a.toUpperCase()); if (k >= 0) return k; }
    return -1;
  };
  let col = null;
  let dong = '', ho = '';
  const vehicles = [], skipped = [], seen = {};
  const plateRe = /^([가-힣]{2})?\d{2,3}[가-힣]\d{4}$/;

  for (let i = 0; i < rows.length; i++) {
    const r = rows[i].map(s);

    // 헤더 행 찾기 (동 · 호가 있고, 같은 줄이나 바로 아래 줄에 번호 열이 있는 행)
    const di = find(r, 'dong'), hi = find(r, 'ho');
    if (di >= 0 && hi >= 0) {
      const next = (rows[i + 1] || []).map(s);
      let src = r, used = false;
      if (find(r, 'num') < 0 && find(r, 'full') < 0 && find(next, 'num') >= 0) { src = next; used = true; }
      const c = {
        dong: di, ho: hi,
        region: find(src, 'region'), num: find(src, 'num'), full: find(src, 'full'),
        cancel: find(r, 'cancel') >= 0 ? find(r, 'cancel') : find(src, 'cancel'),
        phone: find(r, 'phone') >= 0 ? find(r, 'phone') : find(src, 'phone')
      };
      if (c.num >= 0 || c.full >= 0) {
        col = c; dong = ''; ho = '';
        if (used) i++;
        continue;
      }
    }
    if (!col) continue;

    const first = r[col.dong];
    if (first === '소계' || first === '합계') { dong = ''; ho = ''; continue; }
    if (/^\d+$/.test(first)) { dong = first; }
    if (/^\d+$/.test(r[col.ho])) { ho = r[col.ho]; }

    let plate;
    if (col.num >= 0) {
      const region = col.region >= 0 ? r[col.region] : '';
      let num = r[col.num];
      if (!region && !num) continue;              // 빈 줄 · 날짜 줄 등
      if (/^\d{1,3}$/.test(num)) num = ('0000' + num).slice(-4); // 숫자 셀로 앞자리 0이 빠진 경우
      plate = region + num;
    } else {
      plate = r[col.full];
      if (!plate) continue;
    }
    if (col.cancel >= 0 && r[col.cancel]) continue;  // 해지된 차량

    if (!plateRe.test(plate)) { skipped.push({ row: i + 1, value: plate }); continue; }
    if (seen[plate]) continue;
    seen[plate] = true;
    const tel = col.phone >= 0 ? String(rows[i][col.phone] || '').trim() : '';
    vehicles.push({ p: plate, d: dong, h: ho, t: tel });
  }
  return { vehicles: vehicles, skipped: skipped };
}

/* ---------- 도우미 ---------- */

function json_(obj) {
  return ContentService.createTextOutput(JSON.stringify(obj))
    .setMimeType(ContentService.MimeType.JSON);
}

function putChunks_(cache, key, str) {
  const n = Math.ceil(str.length / CHUNK);
  const map = {};
  for (let k = 0; k < n; k++) map[key + '_' + k] = str.substr(k * CHUNK, CHUNK);
  map[key + '_n'] = String(n);
  cache.putAll(map, CACHE_SECONDS);
}

function getChunks_(cache, key) {
  const n = Number(cache.get(key + '_n'));
  if (!n) return null;
  const keys = [];
  for (let k = 0; k < n; k++) keys.push(key + '_' + k);
  const got = cache.getAll(keys);
  let out = '';
  for (const k of keys) { if (got[k] == null) return null; out += got[k]; }
  return out;
}

/** 편집기에서 실행해 결과를 로그로 확인하는 테스트용 함수 */
function testRun() {
  const url = DEFAULT_URL || '여기에_시험할_공유링크';
  const r = getVehicles_(url, true);
  Logger.log('등록차량 %s대, 제외 %s행', r.count, r.skipped.length);
  Logger.log(JSON.stringify(r.vehicles.slice(0, 5)));
  Logger.log(JSON.stringify(r.skipped));
}

if (typeof module !== 'undefined') module.exports = { parseVehicleRows, extractFileId };
