'use strict';
const $ = id => document.getElementById(id);
const video = document.querySelector('video');
const canvas = document.createElement('canvas');
const ctx = canvas.getContext('2d');
const token = document.querySelector('meta[name=session]').content;
const txt = (id, v) => { $(id).textContent = v; };
const wait = ms => new Promise(resolve => setTimeout(resolve, ms));

// Canonical convention: yaw < 0 => user's left cheek ("왼얼사"), yaw > 0 => user's right cheek ("오얼사")
const fmtYaw = y => Math.abs(y) <= 1 ? '정면' : (y < 0 ? '왼얼사 ' : '오얼사 ') + Math.abs(Math.round(y)) + '°';

let key = '', stream = null, active = false, stage = 'home', busy = false;
let buckets = [-30, -20, -10, 0, 10, 20, 30];
let spriteSignMult = -1;
let photos = {};
let sortedBucketKeys = [];
let previewIndex = 0;
let recommendedYaw = null;
let chosenSat = null;

async function api(path, body = '', tab = key, keepalive = false) {
  const res = await fetch('/' + path, {
    method: 'POST',
    headers: { 'X-App': token, 'X-Tab': tab },
    body,
    keepalive,
  });
  const data = await res.json();
  if (!res.ok) throw Error(data.error || '서비스를 다시 실행해 주세요.');
  return data;
}

function show(page) {
  stage = page;
  $('retake').hidden = page !== 'result';
  document.querySelector('.privacy').hidden = page === 'result';
  for (const id of ['home', 'capture', 'analyzing', 'result', 'steps']) {
    $(id).hidden = (id === 'steps' ? 'home' : id) !== page;
  }
  $('error').hidden = true;
  window.scrollTo(0, 0);
}

function stopCam() {
  if (stream) stream.getTracks().forEach(t => t.stop());
  stream = null;
  video.srcObject = null;
  canvas.width = 1;
}

function clear() {
  const old = key;
  key = ''; active = false; busy = false; stopCam();
  if (old) api('clear', '', old, true).catch(() => {});
  $('strip').replaceChildren();
  $('angleBars').replaceChildren();
  $('sideBars').replaceChildren();
  $('curveSvg').replaceChildren();
  $('zoom').close();
  $('largePhoto').removeAttribute('src');
  $('compare').open = false;
  photos = {}; sortedBucketKeys = []; chosenSat = null;
  for (const b of $('satBtns').children) b.setAttribute('aria-pressed', 'false');
  $('fbSend').disabled = true; txt('fbStatus', ''); $('fbYaw').value = '';
  $('go').hidden = false; $('go').disabled = true;
  $('finishBtn').hidden = true; $('finishBtn').disabled = true;
  $('start').disabled = false; $('save').disabled = false;
  txt('saved', ''); txt('live', ''); txt('actual', '');
  txt('hint', '카메라 권한을 허용해 주세요.');
  txt('motion', '카메라 준비 중');
  txt('counter', '미리보기');
  $('lightPill').className = 'pill pill-neutral';
  txt('lightPill', '조명 측정 대기');
  $('pitchPill').className = 'pill pill-neutral';
  txt('pitchPill', '상하 각도 측정 대기');
  $('pitchDot').className = 'pitch-dot';
  $('pitchDot').style.top = '46%';
  $('distPill').className = 'pill pill-neutral';
  txt('distPill', '거리 측정 대기');
  $('oval').className = 'oval';
  for (const cell of $('ticks').children) cell.className = '';
  show('home');
}

function fail(err) {
  clear();
  const msg = {
    NotAllowedError: '브라우저 주소창에서 카메라 사용을 허용해 주세요.',
    NotFoundError: '연결된 카메라가 없어요.',
    NotReadableError: '다른 앱에서 카메라를 사용 중인지 확인하세요.',
  };
  $('error').querySelector('span').textContent = msg[err.name] || err.message || '다시 시작해 주세요.';
  $('error').hidden = false;
}

document.querySelectorAll('.reset').forEach(el => { el.onclick = clear; });
window.addEventListener('pagehide', clear);

function buildTicks() {
  $('ticks').replaceChildren();
  buckets.forEach(() => $('ticks').append(document.createElement('i')));
}
buildTicks();

// Dial marks (-30..+30 highlighted inside ±40° arc)
for (let degree = -40; degree <= 40; degree += 2) {
  const tick = document.createElementNS('http://www.w3.org/2000/svg', 'line');
  tick.setAttribute('x1', 180);
  tick.setAttribute('x2', 180);
  tick.setAttribute('y1', 10);
  tick.setAttribute('y2', degree === 0 ? 68 : (degree % 10 === 0 ? 22 : 16));
  tick.setAttribute('transform', 'rotate(' + degree + ' 180 250)');
  $('marks').append(tick);
}

$('start').onclick = async () => {
  const id = key = crypto.randomUUID();
  $('start').disabled = true;
  show('capture');
  try {
    const camera = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' },
      audio: false,
    });
    if (key !== id) { camera.getTracks().forEach(t => t.stop()); return; }
    stream = camera; video.srcObject = stream; await video.play();
    if (key !== id) return;
    for (let i = 0; i < 50 && (video.readyState < 2 || video.videoWidth === 0 || video.videoHeight === 0); i++) {
      await wait(60);
      if (key !== id || stage !== 'capture') return;
    }
    const init = await api('start', '', id);
    if (key !== id) {
      api('clear', '', id, true).catch(() => {});
      return;
    }
    if (Array.isArray(init.buckets) && init.buckets.length) {
      buckets = init.buckets.map(Number);
      buildTicks();
    }
    if (init.sprite_sign_mult === 1 || init.sprite_sign_mult === -1) spriteSignMult = init.sprite_sign_mult;
    loop(id);
    pollStatus(id);
  } catch (e) {
    if (key === id) fail(e);
  }
};

$('go').onclick = () => {
  active = true;
  $('go').hidden = true;
  $('finishBtn').hidden = false;
  txt('goal', '고개를 좌우(±30°)로 천천히 돌려 보세요');
};

$('finishBtn').onclick = async () => {
  const id = key;
  if (!id || busy) return;
  busy = true;
  $('finishBtn').disabled = true;
  stopCam();
  show('analyzing');
  try {
    await api('finish', '', id);
    await waitForResult(id);
  } catch (e) {
    if (key === id) fail(e);
  } finally {
    busy = false;
  }
};

function updateLightPill(dl, warn) {
  const el = $('lightPill');
  if (dl === null || dl === undefined) {
    el.className = 'pill pill-neutral';
    txt('lightPill', '정면(0°)을 잠깐 바라봐 조명을 확인하세요');
    return;
  }
  const absDl = Math.abs(dl).toFixed(2);
  if (warn) {
    el.className = 'pill pill-warn';
    txt('lightPill', '측면 조명 주의 (ΔL=' + absDl + ') · 정면광 권장');
  } else {
    el.className = 'pill pill-ok';
    txt('lightPill', '조명 균일 (ΔL=' + absDl + ')');
  }
}

function updatePitchUI(pitch, pitchOk, range) {
  const pill = $('pitchPill');
  const dot = $('pitchDot');
  if (pitch === null || pitch === undefined) {
    pill.className = 'pill pill-neutral';
    txt('pitchPill', '상하 각도 측정 대기');
    dot.className = 'pitch-dot';
    dot.style.top = '46%';
    return;
  }
  const lo = Array.isArray(range) && range.length === 2 ? Number(range[0]) : -6;
  const hi = Array.isArray(range) && range.length === 2 ? Number(range[1]) : 10;
  const clamped = Math.max(-25, Math.min(25, Number(pitch)));
  const pct = ((25 - clamped) / 50) * 100;
  dot.style.top = pct.toFixed(1) + '%';
  dot.className = 'pitch-dot ' + (pitchOk ? 'is-ok' : 'is-warn');
  const r = Math.round(Number(pitch));
  const fmt = (r >= 0 ? '+' : '') + r + '°';
  if (pitchOk) {
    pill.className = 'pill pill-ok';
    txt('pitchPill', '상하 각도 적정 (' + fmt + ')');
  } else if (Number(pitch) > hi) {
    pill.className = 'pill pill-warn';
    txt('pitchPill', '고개 들림 (' + fmt + ') · 턱을 내려 주세요');
  } else if (Number(pitch) < lo) {
    pill.className = 'pill pill-warn';
    txt('pitchPill', '고개 숙임 (' + fmt + ') · 턱을 들어 주세요');
  } else {
    pill.className = 'pill pill-warn';
    txt('pitchPill', '상하 각도 조정 (' + fmt + ')');
  }
}

function updateDistUI(distState, faceRatio) {
  const pill = $('distPill');
  const oval = $('oval');
  if (distState === 'ok') {
    pill.className = 'pill pill-ok';
    txt('distPill', '거리 적정 · 타원 크기 맞춤');
    oval.className = 'oval is-ok';
  } else if (distState === 'too_far') {
    pill.className = 'pill pill-warn';
    txt('distPill', '너무 멀어요 · 조금 더 가까이');
    oval.className = 'oval is-warn';
  } else if (distState === 'too_close') {
    pill.className = 'pill pill-warn';
    txt('distPill', '너무 가까워요 · 조금 뒤로');
    oval.className = 'oval is-warn';
  } else {
    pill.className = 'pill pill-neutral';
    txt('distPill', '거리 측정 대기');
    oval.className = 'oval';
  }
}

async function loop(id) {
  try {
    while (id === key && stage === 'capture') {
      if (!stream.active || video.readyState < 2 || video.videoWidth === 0 || video.videoHeight === 0) {
        await wait(60);
        continue;
      }
      const scale = Math.min(1, 640 / Math.max(video.videoWidth, video.videoHeight));
      const w = canvas.width = Math.round(video.videoWidth * scale);
      const h = canvas.height = Math.round(video.videoHeight * scale);
      ctx.drawImage(video, 0, 0, w, h);
      const image = await new Promise(resolve => canvas.toBlob(resolve, 'image/jpeg', 0.90));
      if (!image) { await wait(60); continue; }
      if (key !== id || stage !== 'capture') return;
      const s = await api(active ? 'frame' : 'preview', image, id);
      if (key !== id || stage !== 'capture') return;

      $('go').disabled = (s.yaw === null || !s.pitch_ok || !s.roll_ok || !s.dist_ok);
      $('finishBtn').disabled = !s.can_finish;
      txt('actual', s.yaw === null ? '얼굴 찾는 중' : fmtYaw(s.yaw));
      txt('hint', s.yaw_sign_ok === false ? '카메라 좌우 반전 설정을 확인해 주세요.' : s.hint);
      txt('counter', s.count + ' / ' + s.total + ' 구간 (' + (Array.isArray(s.full_done) ? s.full_done.length : s.count) + ' 안정화)');
      txt('motion', active ? (s.complete ? '분석 준비 완료!' : '천천히 좌우로 회전하세요') : '정면을 바라보세요');
      updateLightPill(s.lighting_imbalance, s.lighting_warning);
      updatePitchUI(s.pitch, s.pitch_ok, s.pitch_range);
      updateDistUI(s.dist_state, s.face_ratio);

      [...$('ticks').children].forEach((el, i) => {
        const b = buckets[i];
        const sc = (s.sample_counts && Number(s.sample_counts[String(b)] || 0)) || (s.done.includes(b) ? 1 : 0);
        const need = Number(s.min_samples_complete || 2);
        el.classList.toggle('done', sc >= need);
        el.classList.toggle('part', sc > 0 && sc < need);
        el.classList.toggle('now', s.yaw !== null && Math.abs(b - s.yaw) <= 3.0);
      });

      if (s.complete && active) {
        stopCam();
        show('analyzing');
        await waitForResult(id);
        return;
      }
      await wait(60);
    }
  } catch (e) {
    if (key === id) fail(e);
  }
}

async function pollStatus(id) {
  try {
    while (id === key && stage === 'capture') {
      const s = await api('status', '', id);
      if (id !== key || stage !== 'capture') return;
      txt('live', s.loading ? 'AI 모델 불러오는 중…' : '실시간 분석 ' + s.scored + ' / ' + s.total);
      await wait(700);
    }
  } catch (e) {
    if (key === id && stage === 'capture') txt('live', e.message);
  }
}

async function waitForResult(id) {
  while (id === key && stage === 'analyzing') {
    const s = await api('status', '', id);
    if (id !== key) return;
    const capTotal = Math.max(1, Number(s.count || s.total || 7));
    txt('anProgress', s.loading ? 'AI 모델 불러오는 중…' : (s.analyzing ? '4개 부위 근거 계산 중…' : '프레임 점수 계산 ' + s.scored + ' / ' + capTotal));
    $('anBar').value = s.result ? 1 : (s.analyzing ? 0.85 : 0.75 * s.scored / capTotal);
    if (s.result) {
      photos = await api('photos', '', id);
      if (id !== key) return;
      render(s.result);
      show('result');
      requestAnimationFrame(updateArrows);
      return;
    }
    await wait(350);
  }
}

function showAngle(yaw) {
  const hasYaw = yaw !== null && yaw !== undefined && Number.isFinite(Number(yaw));
  const y = hasYaw ? Number(yaw) : 0;
  const idx = Math.max(0, Math.min(16, Math.floor((spriteSignMult * y + 40) / 5 + 0.5)));
  const sheet = $('angleSheet');
  const head = $('head');
  const draw = () => {
    const width = sheet.naturalWidth / 6;
    const height = sheet.naturalHeight / 3;
    const context = head.getContext('2d');
    context.clearRect(0, 0, head.width, head.height);
    context.drawImage(sheet, (idx % 6) * width, Math.floor(idx / 6) * height, width, height, 0, 0, head.width, head.height);
  };
  if (sheet.complete && sheet.naturalWidth) draw();
  else sheet.onload = draw;
  const pointer = $('pointer');
  if (!hasYaw) {
    pointer.style.display = 'none';
  } else {
    pointer.style.display = '';
    pointer.setAttribute('transform', 'rotate(' + Math.max(-35, Math.min(35, y)) + ' 180 250)');
  }
}

function renderBars(containerId, xaiBlock) {
  const box = $(containerId);
  box.replaceChildren();
  const reasons = (xaiBlock && Array.isArray(xaiBlock.reasons)) ? xaiBlock.reasons : [];
  if (!reasons.length || xaiBlock.abstained) return;
  const maxAbs = Math.max(1e-6, ...reasons.map(r => Math.abs(Number(r.delta || 0))));
  const sorted = reasons.slice().sort((a, b) => {
    const da = Number(a.delta || 0);
    const db = Number(b.delta || 0);
    const aPos = da > 0 ? 1 : 0;
    const bPos = db > 0 ? 1 : 0;
    if (aPos !== bPos) return bPos - aPos;
    return Math.abs(db) - Math.abs(da);
  });
  sorted.forEach(r => {
    const d = Number(r.delta || 0);
    const row = document.createElement('div');
    row.className = 'xai-bar-row' + (r.active && d > 0 ? ' is-active' : '') + (d < 0 ? ' is-negative' : '');
    const lbl = document.createElement('span');
    lbl.className = 'xai-bar-label';
    lbl.textContent = r.label_ko || r.region_id;
    const track = document.createElement('div');
    track.className = 'xai-bar-track';
    const fill = document.createElement('div');
    fill.className = 'xai-bar-fill';
    fill.style.width = Math.max(2, (Math.abs(d) / maxAbs) * 100) + '%';
    track.append(fill);
    const val = document.createElement('span');
    val.className = 'xai-bar-val';
    val.textContent = (d >= 0 ? '+' : '') + d.toFixed(3);
    row.append(lbl, track, val);
    box.append(row);
  });
}

function renderCurve(curve, optYaw) {
  const card = document.querySelector('.curve-card');
  const svg = $('curveSvg');
  svg.replaceChildren();
  if (!Array.isArray(curve) || curve.length < 2) {
    if (card) card.hidden = true;
    return;
  }
  if (card) card.hidden = false;
  const W = 600, H = 180, padL = 42, padR = 24, padT = 18, padB = 34;
  const xs = curve.map(p => Number(p.yaw_deg));
  const ys = curve.map(p => Number(p.score));
  const xmin = Math.min(...xs), xmax = Math.max(...xs);
  const ymin = Math.min(...ys), ymax = Math.max(...ys);
  const mid = 0.5 * (ymin + ymax);
  const span = Math.max(ymax - ymin, 0.05);
  const yLo = mid - 0.5 * span;
  const yHi = mid + 0.5 * span;
  const sx = x => padL + ((x - xmin) / Math.max(1e-6, xmax - xmin)) * (W - padL - padR);
  const sy = y => H - padB - ((y - yLo) / Math.max(1e-6, yHi - yLo)) * (H - padT - padB);

  const ns = 'http://www.w3.org/2000/svg';
  const el = (tag, attrs) => {
    const node = document.createElementNS(ns, tag);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
    return node;
  };
  if (xmin <= 0 && xmax >= 0) {
    svg.append(el('line', { x1: sx(0), x2: sx(0), y1: padT, y2: H - padB, stroke: '#c7d6d1', 'stroke-dasharray': '4 4' }));
  }
  const d = curve.map((p, i) => (i === 0 ? 'M' : 'L') + sx(p.yaw_deg).toFixed(1) + ' ' + sy(p.score).toFixed(1)).join(' ');
  svg.append(el('path', { d, fill: 'none', stroke: '#1d6f63', 'stroke-width': 3, 'stroke-linecap': 'round' }));
  if (optYaw !== null && optYaw !== undefined) {
    const best = curve.reduce((a, b) => Math.abs(b.yaw_deg - optYaw) < Math.abs(a.yaw_deg - optYaw) ? b : a);
    svg.append(el('circle', { cx: sx(best.yaw_deg), cy: sy(best.score), r: 6, fill: '#f66140', stroke: '#fff', 'stroke-width': 2 }));
  }
  const ticks = [xmin];
  if (xmin < -1 && xmax > 1) ticks.push(0);
  if (xmax - xmin > 1) ticks.push(xmax);
  ticks.forEach(xv => {
    const t = el('text', { x: sx(xv), y: H - 10, 'text-anchor': 'middle', fill: '#4f6d66', 'font-size': 12 });
    t.textContent = fmtYaw(xv);
    svg.append(t);
  });
}

function render(r) {
  if (r.sprite_sign_mult === 1 || r.sprite_sign_mult === -1) spriteSignMult = r.sprite_sign_mult;
  recommendedYaw = (r.optimal_yaw_deg !== null && r.optimal_yaw_deg !== undefined) ? Number(r.optimal_yaw_deg) : null;
  const ex = r.explanation || {};

  txt('headline', ex.headline || (recommendedYaw !== null ? fmtYaw(recommendedYaw) : '판정 보류'));
  const sideMap = {
    left: '왼얼사 우세',
    right: '오얼사 우세',
    symmetric_within_noise: '좌우 균형',
    abstained: '판정 보류',
  };
  txt('sideBadge', sideMap[r.better_side] || r.better_side);
  $('lightResultBadge').hidden = !r.lighting_warning;

  if (Array.isArray(r.recommended_bands) && r.recommended_bands.length) {
    const bandTxt = r.recommended_bands.map(([lo, hi]) => fmtYaw(lo) + '~' + fmtYaw(hi)).join(' / ');
    txt('bandBadge', '추천 대역: ' + bandTxt);
    $('bandBadge').hidden = false;
  } else {
    $('bandBadge').hidden = true;
  }

  showAngle(recommendedYaw);
  txt('angleExplain', ex.angle_text || '');
  txt('sideExplain', ex.side_text || '');
  renderBars('angleBars', r.xai && r.xai.angle_xai);
  renderBars('sideBars', r.xai && r.xai.side_xai);
  renderCurve(r.yaw_curve, recommendedYaw);

  sortedBucketKeys = Object.keys(photos).map(Number).sort((a, b) => a - b);
  const nearestBucket = (recommendedYaw !== null && sortedBucketKeys.length)
    ? sortedBucketKeys.reduce((a, b) => Math.abs(b - recommendedYaw) < Math.abs(a - recommendedYaw) ? b : a)
    : null;
  $('strip').replaceChildren();
  const fbYaw = $('fbYaw');
  fbYaw.replaceChildren();
  const emptyOpt = document.createElement('option'); emptyOpt.value = ''; emptyOpt.textContent = '직접 고른 각도 (선택)'; fbYaw.append(emptyOpt);

  sortedBucketKeys.forEach((b, idx) => {
    const tile = document.createElement('button');
    const im = new Image(); im.src = photos[String(b)]; im.alt = '';
    tile.append(im, fmtYaw(b));
    if (nearestBucket !== null && b === nearestBucket) tile.setAttribute('aria-current', 'true');
    tile.onclick = () => openZoom(idx);
    $('strip').append(tile);

    const opt = document.createElement('option');
    opt.value = String(b);
    opt.textContent = fmtYaw(b);
    fbYaw.append(opt);
  });
  txt('saved', ''); $('save').disabled = false;
}

function openZoom(idx) {
  previewIndex = idx;
  const b = sortedBucketKeys[idx];
  $('largePhoto').src = photos[String(b)];
  txt('zoomTitle', fmtYaw(b));
  txt('position', (idx + 1) + ' / ' + sortedBucketKeys.length);
  $('prevPhoto').disabled = idx === 0;
  $('nextPhoto').disabled = idx === sortedBucketKeys.length - 1;
  if (!$('zoom').open) $('zoom').showModal();
}
$('dismiss').onclick = () => $('zoom').close();
$('prevPhoto').onclick = () => openZoom(previewIndex - 1);
$('nextPhoto').onclick = () => openZoom(previewIndex + 1);

const strip = $('strip');
function updateArrows() {
  $('earlier').disabled = strip.scrollLeft <= 1;
  $('later').disabled = strip.scrollLeft + strip.clientWidth >= strip.scrollWidth - 1;
}
strip.onscroll = updateArrows;
window.addEventListener('resize', updateArrows);
$('earlier').onclick = () => strip.scrollBy({ left: -240, behavior: 'smooth' });
$('later').onclick = () => strip.scrollBy({ left: 240, behavior: 'smooth' });

for (const b of $('satBtns').children) {
  b.onclick = () => {
    chosenSat = Number(b.dataset.s);
    for (const btn of $('satBtns').children) btn.setAttribute('aria-pressed', String(btn === b));
    $('fbSend').disabled = false;
  };
}
$('fbSend').onclick = async () => {
  const id = key;
  $('fbSend').disabled = true;
  try {
    const fbRes = await api('feedback', JSON.stringify({
      user_satisfaction_1to5: chosenSat,
      user_selected_yaw_deg: $('fbYaw').value === '' ? null : Number($('fbYaw').value),
    }), id);
    if (!fbRes || !fbRes.saved) throw Error('피드백을 저장하지 못했어요.');
    if (id === key) txt('fbStatus', '고마워요! 익명 수치만 기록했어요.');
  } catch (e) {
    if (id === key) { txt('fbStatus', e.message); $('fbSend').disabled = false; }
  }
};

$('save').onclick = async () => {
  const id = key; $('save').disabled = true;
  try {
    const d = await api('save', '', id);
    if (id === key) txt('saved', '저장 완료 · ' + d.path);
  } catch (e) {
    if (id === key) { txt('saved', e.message); $('save').disabled = false; }
  }
};
