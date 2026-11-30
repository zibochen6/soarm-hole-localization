'use strict';

const $ = (id) => document.getElementById(id);
const truthNames = { installed: '有螺丝', missing: '没螺丝', unclear: '看不清' };
const splitNames = { train: '训练', validation: '验证', test: '独立盲测' };
const recordNames = { saved: '已保存', pending: '待确认', discarded: '已作废' };
const landmarks = { R17: '右侧连杆中间', R03: '右侧夹爪圆板', L09: '左腕接线板' };
const pendingKey = 'soarm-collect-pending';
const truthInputs = [...document.querySelectorAll('input[name="truth"]')];
const photos = {};
let state, guides, observed, lastRecord, editing, selected, drawnHole;
let busy = false, cameraReady = false, guideToken = 0;

async function request(path = '', body) {
  const response = await fetch('/api/collect' + path, {
    method: body === undefined ? 'GET' : 'POST',
    headers: body === undefined ? {} : { 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
    signal: AbortSignal.timeout(path === '/capture' || path === '/resolve' ? 25000 : 6500),
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || '请求失败');
  return result;
}

async function action(work, errorBox = 'notice') {
  if (busy) return;
  busy = true;
  buttons();
  $(errorBox).textContent = '';
  try {
    await work();
  } catch (error) {
    $(errorBox).textContent = error.message;
  } finally {
    busy = false;
    buttons();
  }
}

const photoURL = (row, kind) => '/collect-photo/' + row.id + '/' + kind;
const dateLabel = (row) => new Date(row.created * 1000).toLocaleString('zh-CN', { hour12: false });

function buttons() {
  const current = state?.settings;
  const recovering = Boolean(localStorage.getItem(pendingKey));
  const locked = busy || recovering || !current;
  $('hole').disabled = locked;
  $('only-unshot').disabled = locked;
  $('state-field').disabled = locked;
  $('split').disabled = locked;
  $('new-round').disabled = locked || !current?.confirmed;
  $('blocked').disabled = locked || !current?.confirmed || !cameraReady;
  $('primary').disabled = busy || (!recovering && (!current ||
    (current.confirmed && !cameraReady)));
  $('primary').textContent = recovering ? '核对上次拍照' :
    current?.confirmed ? '拍照' : '确认状态，开始拍照';
  $('pending-open').disabled = busy;
  $('more').disabled = busy;
  $('apply-center').disabled = busy || !editing || (!selected && !editing.has_crop);
  $('mark-unclear').disabled = busy || !editing || (!selected && !editing.has_crop);
  $('discard').disabled = busy || !editing;
}

function ring(context, x, y, radius = 14) {
  context.beginPath();
  context.arc(x, y, radius, 0, 2 * Math.PI);
  context.strokeStyle = '#212722';
  context.lineWidth = 7;
  context.stroke();
  context.strokeStyle = '#ffdf42';
  context.lineWidth = 4;
  context.stroke();
}

function drawCloseup(canvas, image, width, height, x, y) {
  const size = width / 5;
  const left = Math.max(0, Math.min(width - size, x - size / 2));
  const top = Math.max(0, Math.min(height - size, y - size / 2));
  const context = canvas.getContext('2d');
  context.drawImage(image, left, top, size, size, 0, 0, canvas.width, canvas.height);
  ring(context, (x - left) * canvas.width / size, (y - top) * canvas.height / size,
    canvas.width * 19 / 220);
}

async function drawGuide(hole) {
  const token = ++guideToken;
  const side = hole[0];
  const guide = guides[side];
  if (!photos[side]) {
    const img = new Image();
    img.src = '/collect-guide/' + side;
    photos[side] = img;
  }
  const img = photos[side];
  try {
    await img.decode();
  } catch (error) {
    delete photos[side];
    throw error;
  }
  if (token !== guideToken) return;
  const [x, y] = guide.points[hole];
  const main = $('arm').getContext('2d');
  main.drawImage(img, 0, 0, 450, 800);
  ring(main, x, y, 17);
  drawCloseup($('close'), img, img.naturalWidth, img.naturalHeight,
    x * img.naturalWidth / guide.width, y * img.naturalHeight / guide.height);
  drawnHole = hole;
}

function renderCamera() {
  const canvas = $('camera');
  const context = canvas.getContext('2d');
  const closeup = $('camera-close');
  const placeholder = $('camera-placeholder');
  if (!cameraReady || !observed) {
    context.clearRect(0, 0, canvas.width, canvas.height);
    closeup.hidden = true;
    placeholder.hidden = false;
    placeholder.textContent = '相机暂未收到新画面';
    return;
  }
  const { bitmap, meta } = observed;
  context.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  const point = meta.points.find((p) => p.id === state?.settings.hole &&
    p.x >= 0 && p.y >= 0 && p.x < meta.width && p.y < meta.height);
  closeup.hidden = !point;
  placeholder.hidden = Boolean(point);
  if (point) {
    ring(context, point.x * canvas.width / meta.width, point.y * canvas.height / meta.height);
    drawCloseup(closeup, bitmap, bitmap.width, bitmap.height,
      point.x * bitmap.width / meta.width, point.y * bitmap.height / meta.height);
  } else {
    placeholder.textContent = '还没找到这颗孔。请对照参考图转动机械臂。';
  }
}

function renderHistory(rows, append = false) {
  if (!append) $('records').replaceChildren();
  for (const row of rows) {
    const entry = document.createElement('li');
    const detail = document.createElement('span');
    detail.textContent = [dateLabel(row), truthNames[row.label || row.truth], splitNames[row.split],
      recordNames[row.status], '帧 ' + row.seq].join(' · ');
    const open = document.createElement('button');
    open.className = 'text-button';
    open.type = 'button';
    open.textContent = '查看照片';
    open.onclick = () => openPhoto(row);
    entry.append(detail, open);
    $('records').append(entry);
  }
  if (rows.length) $('more').dataset.before = rows[rows.length - 1].id;
}

function renderHoleList() {
  const selectedHole = state.settings.hole;
  const target = Object.values(state.targets).reduce((sum, n) => sum + n, 0);
  const status = {};
  for (const hole of state.holes) {
    const {installed, missing, unclear, pending} = state.hole_progress[hole];
    status[hole] = installed >= target && missing >= target ? '已采完' :
      installed + missing + unclear + pending > 0 ? '采集中' : '未拍';
  }
  const counts = {'已采完': 0, '采集中': 0, '未拍': 0};
  for (const value of Object.values(status)) counts[value]++;
  const tones = {'已采完': 'complete', '采集中': 'active', '未拍': 'unshot'};
  const markers = {'已采完': '🟢', '采集中': '🟠', '未拍': '⚪'};
  $('hole-summary').replaceChildren(...Object.entries(counts).map(([label, count]) => {
    const badge = document.createElement('span');
    badge.dataset.tone = tones[label];
    badge.textContent = label + ' ' + count;
    return badge;
  }));
  $('hole-status').hidden = false;
  const complete = status[selectedHole] === '已采完';
  $('hole-status').dataset.tone = tones[status[selectedHole]];
  $('hole-status').textContent = complete ? '✓ 已采完 · 两种状态均达标' : status[selectedHole];
  $('hole').replaceChildren();
  const onlyUnshot = $('only-unshot').checked;
  const option = (hole) => {
    const name = landmarks[hole] ? ' · ' + landmarks[hole] : '';
    const marker = markers[status[hole]];
    return new Option(marker + ' ' + hole + ' · ' + status[hole] + name, hole);
  };
  if (onlyUnshot && status[selectedHole] !== '未拍') {
    const current = document.createElement('optgroup');
    current.label = '当前孔位';
    current.append(option(selectedHole));
    $('hole').append(current);
  }
  for (const [side, title] of [['L', '左侧'], ['R', '右侧']]) {
    const group = document.createElement('optgroup');
    group.label = title;
    for (const hole of state.holes.filter((id) => id.startsWith(side))) {
      if (!onlyUnshot || status[hole] === '未拍') group.append(option(hole));
    }
    if (group.children.length) $('hole').append(group);
  }
  $('hole').value = selectedHole;
  return target;
}

async function load() {
  if (!guides) guides = await request('/guides');
  state = await request('/progress');
  const current = state.settings;
  const target = renderHoleList();
  $('target').textContent = landmarks[current.hole] ||
    ((current.hole.startsWith('L') ? '左侧' : '右侧') + ' · ' + current.hole);
  if (drawnHole !== current.hole) await drawGuide(current.hole);
  for (const input of truthInputs) input.checked = input.value === current.truth;
  if (current.split) $('split').value = current.split;
  for (const truth of ['installed', 'missing']) {
    const count = Object.values(state.totals).reduce((sum, group) => sum + group[truth], 0);
    $(truth).textContent = count + ' / ' + target;
    $(truth + '-bar').max = target;
    $(truth + '-bar').value = count;
  }
  const countInRoundGroup = current.confirmed ? state.totals[current.split][current.truth] : 0;
  const instructions = current.confirmed ?
    splitNames[current.split] + ' · ' + truthNames[current.truth] + ' ' + countInRoundGroup + '/' +
      state.targets[current.split] + '。换个角度，摆稳后拍照。' :
    '对照实物选状态，确认后就可以连续拍。';
  $('instruction').textContent = current.confirmed && countInRoundGroup >= state.targets[current.split] &&
    current.split !== 'test' ? '这一组够了，可在「轮次和拍摄进度」切换用途。' : instructions;
  $('breakdown').textContent = Object.entries(state.totals).map(([split, counts]) =>
    splitNames[split] + ' ' + counts.installed + '/' + state.targets[split] + ' 有 · ' +
    counts.missing + '/' + state.targets[split] + ' 无 · 看不清 ' +
    counts.unclear + (split === 'test' ? '/5' : '')).join('　｜　');
  const pendingCount = state.hole_progress[current.hole].pending;
  $('pending-open').hidden = !state.pending_photo;
  $('pending-open').textContent = '核对待确认照片（' + pendingCount + ' 张）';
  lastRecord = state.history[0];
  $('latest').hidden = !lastRecord;
  if (lastRecord) {
    $('latest-crop').hidden = !lastRecord.has_crop;
    if (lastRecord.has_crop) {
      $('latest-crop').src = photoURL(lastRecord, 'crop') + '?v=' + Date.now();
    } else {
      $('latest-crop').removeAttribute('src');
    }
    $('latest-info').textContent = recordNames[lastRecord.status] + ' · ' + dateLabel(lastRecord);
  }
  if ($('history').open) renderHistory(state.history);
  $('more').hidden = !state.more;
  renderCamera();
}

async function changeSettings(values) {
  try {
    await request('/settings', { revision: state.settings.revision, ...values });
  } finally {
    await load();
  }
}

async function recover() {
  const id = localStorage.getItem(pendingKey);
  if (!id) return;
  const { record } = await request('/resolve', { id });
  localStorage.removeItem(pendingKey);
  await load();
  $('notice').textContent = record ? '已恢复上一张照片的记录。' : '上次没有保存，请摆稳后重新拍照。';
}

async function capture(unclear = false) {
  const id = crypto.randomUUID().replaceAll('-', '');
  localStorage.setItem(pendingKey, id);
  $('notice').textContent = '正在保存照片…';
  let record;
  try {
    record = await request('/capture', { id, revision: state.settings.revision, unclear });
  } catch (error) {
    try {
      await recover();
    } catch {
      throw new Error('连接中断。恢复后点「核对上次拍照」。');
    }
    if (!state.history.some((row) => row.id === id)) throw error;
    return;
  }
  $('notice').textContent = record.status === 'pending' ?
    '原图已保存，孔心可以稍后核对。可以继续拍。' : '照片已保存。';
  if (unclear) openPhoto(record, unclear);
  try {
    await load();
    localStorage.removeItem(pendingKey);
  } catch {
    // Keep the previous revision locked until the committed photo is read back.
    $('notice').textContent = '照片已保存，正在同步进度。';
  }
}

function showMarker() {
  const point = selected || editing;
  $('marker').hidden = point.x === null || editing.status === 'discarded';
  if (!$('marker').hidden) {
    $('marker').style.left = point.x * 100 / editing.width + '%';
    $('marker').style.top = point.y * 100 / editing.height + '%';
  }
}

function openPhoto(row, unclear = false) {
  if (!row) return;
  editing = row;
  selected = null;
  $('original').src = photoURL(row, 'original');
  $('review-title').textContent = row.hole + ' · ' + dateLabel(row);
  $('review-meta').textContent = [splitNames[row.split], '轮次 ' + row.round_id.slice(0, 8),
    '帧 ' + row.seq, row.model, {v8:'V8 圈选', manual:'手动点选'}[row.source]].filter(Boolean).join(' · ');
  $('view-crop').hidden = !row.has_crop;
  $('view-crop').href = photoURL(row, 'crop');
  $('frozen-scroll').classList.remove('zoomed');
  $('zoom').setAttribute('aria-pressed', 'false');
  $('zoom').textContent = '放大原图';
  $('review-instruction').textContent = row.status === 'discarded' ? '这张照片已作废。' :
    (row.reason ? row.reason + '。' : '') + '可在原图点正确孔心，再保存。';
  $('review-message').textContent = '';
  $('apply-center').textContent = row.status === 'pending' ? '确认并保存' : '保存孔心';
  document.querySelector('.review-actions').hidden = row.status === 'discarded';
  $('mark-unclear').classList.toggle('primary', unclear || row.label === 'unclear');
  showMarker();
  buttons();
  if (!$('review').open) $('review').showModal();
}

async function updatePhoto(command) {
  const data = { id: editing.id, action: command };
  if (selected && command !== 'discard') {
    Object.assign(data, selected, { action: 'center', unclear: command === 'unclear' });
  }
  await request('/review', data);
  $('review').close();
  await load();
  $('notice').textContent = command === 'discard' ? '照片已作废，可以重拍。' : '照片记录已更新。';
}

$('primary').onclick = () => action(async () => {
  if (localStorage.getItem(pendingKey)) return recover();
  if (!state.settings.confirmed) {
    return changeSettings({ confirm: true, split: $('split').value });
  }
  return capture();
});
$('hole').onchange = () => action(() => changeSettings({ hole: $('hole').value }));
$('only-unshot').onchange = renderHoleList;
for (const input of truthInputs) {
  input.onchange = () => action(() => changeSettings({ truth: input.value }));
}
$('new-round').onclick = () => action(async () => {
  await changeSettings({ confirm: true, split: $('split').value });
  $('notice').textContent = '已开始' + splitNames[state.settings.split] + '轮次。';
});
$('latest-open').onclick = () => openPhoto(lastRecord);
$('pending-open').onclick = () => openPhoto(state.pending_photo);
$('blocked').onclick = () => action(() => capture(true));
$('apply-center').onclick = () => action(() => updatePhoto('confirm'), 'review-message');
$('mark-unclear').onclick = () => action(() => updatePhoto('unclear'), 'review-message');
$('discard').onclick = () => action(() => updatePhoto('discard'), 'review-message');
$('zoom').onclick = () => {
  const frame = $('frozen-scroll');
  const zoomed = frame.classList.toggle('zoomed');
  $('zoom').setAttribute('aria-pressed', String(zoomed));
  $('zoom').textContent = zoomed ? '缩回原图' : '放大原图';
  const point = selected || editing;
  frame.scrollTo(zoomed ? (point.x ?? editing.width / 2) - frame.clientWidth / 2 : 0,
    zoomed ? (point.y ?? editing.height / 2) - frame.clientHeight / 2 : 0);
};
$('original').onclick = (event) => {
  if (busy || editing.status === 'discarded' || !$('original').naturalWidth) return;
  const bounds = event.currentTarget.getBoundingClientRect();
  selected = {
    x: (event.clientX - bounds.left) * editing.width / bounds.width,
    y: (event.clientY - bounds.top) * editing.height / bounds.height,
  };
  showMarker();
  buttons();
};

for (const [button, canvas] of [['show-arm', 'arm'], ['show-close', 'close']]) {
  $(button).onclick = () => {
    $('reference-img').src = $(canvas).toDataURL();
    $('reference').showModal();
  };
}
$('more').onclick = () => action(async () => {
  const page = await request('/progress?before=' + $('more').dataset.before);
  if (page.settings.hole !== state.settings.hole) return load();
  renderHistory(page.history, true);
  $('more').hidden = !page.more;
});
$('history').addEventListener('toggle', () => {
  if (!$('history').open || !state) return;
  renderHistory(state.history);
  $('more').hidden = !state.more;
});

function delay(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function preview() {
  let after = '-1';
  while (true) {
    if (document.hidden) {
      await delay(600);
      continue;
    }
    const wasReady = cameraReady;
    let received = false;
    try {
      const response = await fetch('/api/preview?after=' + after, { signal: AbortSignal.timeout(4000) });
      if (!response.ok) throw new Error();
      const meta = JSON.parse(response.headers.get('X-Holes'));
      const frame = response.headers.get('X-Hole-Frame');
      if (!meta || !frame) throw new Error();
      after = frame;
      if (observed && observed.meta.seq === meta.seq && observed.meta.stream === meta.stream) {
        await response.body.cancel();
        if (performance.now() - observed.at > 1900) throw new Error();
      } else {
        const bitmap = await createImageBitmap(await response.blob());
        observed?.bitmap.close();
        observed = { meta, bitmap, at: performance.now() };
        cameraReady = true;
        received = true;
      }
    } catch {
      cameraReady = false;
      after = '-1';
    }
    if (received || wasReady !== cameraReady) renderCamera();
    if (wasReady !== cameraReady) buttons();
    if ((!state || drawnHole !== state.settings.hole || localStorage.getItem(pendingKey)) && !busy) {
      void action(async () => {
        await load();
        await recover();
      });
    }
    // Each request already waits for a different frame using the cursor above.
    if (!received) await delay(cameraReady ? 40 : 600);
  }
}

window.addEventListener('offline', () => {
  cameraReady = false;
  renderCamera();
  buttons();
});
void action(async () => {
  await load();
  await recover();
});
void preview();
