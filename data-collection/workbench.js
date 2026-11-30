'use strict';
const el = (id) => document.getElementById(id);
const names = {
  installed: '已安装',
  unclear: '无法确定',
  missing: '未安装',
  mislocated: '历史错位',
  '': '待标注',
};
const classes = ['installed', 'unclear', 'missing'];
const size = 16;
const pref = (key, fallback = '') => localStorage.getItem('soarm3.' + key) || fallback;
const savePref = (key, value) => localStorage.setItem('soarm3.' + key, value);
let tab = 'labels',
  stats,
  hole = pref('hole', 'R17'),
  rows = [],
  filtered = [],
  selected = null,
  filmPage = 0;
let editBusy = false,
  queueVersion = 0,
  previewVersion = 0,
  cameraOnline = false,
  taking = false,
  noticeTimer;
let runTimer,
  runVersion = 0,
  frozen = null,
  previewAbort = null,
  trainingBusy = false;
function node(tag, text, cls) {
  const n = document.createElement(tag);
  if (text != null) n.textContent = text;
  if (cls) n.className = cls;
  return n;
}
function notice(message, sticky = false) {
  clearTimeout(noticeTimer);
  el('notice').textContent = message;
  if (!sticky)
    noticeTimer = setTimeout(() => {
      el('notice').textContent = '';
    }, 4200);
}
function fail(error) {
  notice(error.message || String(error), true);
}
async function api(url, data) {
  const options =
    data === undefined
      ? {}
      : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data) };
  const res = await fetch(url, options);
  const body = await res.json();
  if (!res.ok) throw Error(body.error || '请求失败');
  return body;
}
function controls() {
  for (const b of document.querySelectorAll('[data-vote]')) b.disabled = editBusy || !selected;
  el('previous').disabled = editBusy || !selected || filtered.indexOf(selected) <= 0;
  el('next').disabled = editBusy || !selected || filtered.indexOf(selected) >= filtered.length - 1;
  el('undo').disabled = editBusy || !pref('lastAction');
  el('zoom').disabled = el('original').disabled = !selected;
}
async function updateSummary() {
  stats = await api('/api/summary');
  el('globalCount').textContent = stats.frames + ' 张原图 · ' + stats.total.toLocaleString() + ' 张裁图';
  el('overall').textContent = '已标 ' + stats.reviewed + ' / ' + stats.total.toLocaleString();
  el('progress').max = stats.total || 1;
  el('progress').value = stats.reviewed;
  renderHoles();
  el('classCounts').replaceChildren(
    ...classes.map((k) => {
      const n = node('div', names[k]);
      n.append(node('strong', stats.labels[k]));
      return n;
    }),
  );
  setTrainButton();
}
function renderHoles() {
  const query = el('search').value.trim().toUpperCase(),
    box = el('holes');
  box.replaceChildren();
  for (const side of ['L', 'R']) {
    const group = stats.by_hole.filter((h) => h.hole.startsWith(side) && h.hole.includes(query));
    if (!group.length) continue;
    box.append(node('h3', side === 'L' ? '左侧' : '右侧'));
    const grid = node('div', null, 'holeGrid');
    for (const h of group) {
      const b = node('button', h.hole);
      b.dataset.hole = h.hole;
      b.title = h.hole + ' · 已标 ' + h.reviewed + ' / ' + h.total + (h.hole === 'L25' ? ' · 暂编号' : '');
      b.setAttribute('aria-current', String(h.hole === hole));
      b.append(node('small', h.reviewed + '/' + h.total));
      b.onclick = () => {
        if (!editBusy) loadHole(h.hole).catch(fail);
      };
      grid.append(b);
    }
    box.append(grid);
  }
}
el('search').oninput = renderHoles;
function applyFilter() {
  const type = el('filter').value;
  filtered = rows.filter((r) => type === 'all' || (type === 'pending' ? !r.vote : r.vote === type));
}
async function loadHole(next, id) {
  const token = ++queueVersion;
  const data = await api('/api/hole?hole=' + encodeURIComponent(next));
  if (token !== queueVersion) return;
  hole = next;
  rows = data;
  savePref('hole', hole);
  applyFilter();
  const restore = id || pref('cursor.' + hole);
  const item = filtered.find((r) => r.id === restore) || filtered.find((r) => !r.vote) || filtered[0] || null;
  draw(item);
  if (stats) renderHoles();
}
function draw(row) {
  selected = row || null;
  el('subject').textContent = hole + (hole === 'L25' ? ' · 暂编号' : '');
  el('holeProgress').textContent = '已标 ' + rows.filter((r) => r.vote).length + ' / ' + rows.length + ' 张';
  if (selected) {
    const i = filtered.indexOf(row);
    filmPage = Math.floor(Math.max(i, 0) / size);
    savePref('cursor.' + hole, row.id);
    el('patch').src = '/crop?id=' + row.id;
    el('contextPatch').src = '/context?id=' + row.id;
    el('contextPatch').hidden = false;
    el('empty').hidden = true;
    el('patch').hidden = false;
    el('position').textContent = i + 1 + ' / ' + filtered.length;
    el('fileInfo').textContent = '原图第 ' + row.number + ' 张';
    el('batchInfo').textContent = row.batch;
    el('sizeInfo').textContent = '';
    const patch = el('patch');
    patch.decode().then(() => {
      if (selected?.id === row.id) {
        el('sizeInfo').textContent = '原生裁图 ' + patch.naturalWidth + ' × ' + patch.naturalHeight + ' px';
      }
    }).catch(() => {});
    el('currentVote').textContent = names[row.vote] || '待标注';
  } else {
    el('empty').hidden = false;
    el('empty').textContent = '当前筛选下没有裁图';
    el('patch').hidden = true;
    el('patch').removeAttribute('src');
    el('contextPatch').hidden = true;
    el('contextPatch').removeAttribute('src');
    filmPage = 0;
    for (const id of ['position', 'fileInfo', 'batchInfo', 'sizeInfo', 'currentVote'])
      el(id).textContent = '';
  }
  renderFilm();
  controls();
}
function renderFilm() {
  const pages = Math.ceil(filtered.length / size);
  filmPage = Math.max(0, Math.min(filmPage, pages - 1));
  el('pageInfo').textContent = pages ? filmPage + 1 + ' / ' + pages : '0';
  el('prevPage').disabled = !filmPage;
  el('nextPage').disabled = filmPage + 1 >= pages;
  const box = el('film');
  box.replaceChildren();
  for (const r of filtered.slice(filmPage * size, (filmPage + 1) * size)) {
    const b = node('button');
    b.setAttribute('aria-current', String(selected?.id === r.id));
    b.title = r.batch + ' · 第 ' + r.number + ' 张 · ' + names[r.vote];
    const image = new Image();
    image.alt = '';
    image.src = '/crop?id=' + r.id;
    b.append(image, node('span', '#' + r.number + ' · ' + names[r.vote]));
    b.onclick = () => {
      if (!editBusy) draw(r);
    };
    box.append(b);
  }
}
el('prevPage').onclick = () => {
  filmPage--;
  renderFilm();
};
el('nextPage').onclick = () => {
  filmPage++;
  renderFilm();
};
el('filter').value = pref('filter', 'all');
el('filter').onchange = () => {
  savePref('filter', el('filter').value);
  applyFilter();
  draw(filtered.find((r) => r.id === selected?.id) || filtered[0]);
};
function move(step) {
  if (!editBusy && selected) draw(filtered[filtered.indexOf(selected) + step] || selected);
}
el('previous').onclick = () => move(-1);
el('next').onclick = () => move(1);
async function vote(value) {
  if (editBusy || !selected) return;
  const original = selected,
    index = rows.indexOf(selected);
  editBusy = true;
  controls();
  try {
    const result = await api('/api/vote', { id: original.id, revision: original.revision, vote: value });
    if (result.previous !== value)
      savePref(
        'lastAction',
        JSON.stringify({ hole, id: original.id, revision: result.revision, previous: result.previous }),
      );
    original.vote = value;
    original.revision = result.revision;
    applyFilter();
    const ordered = rows.slice(index + 1).concat(rows.slice(0, index));
    const next =
      ordered.find((r) => !r.vote && filtered.includes(r)) ||
      ordered.find((r) => filtered.includes(r)) ||
      (filtered.includes(original) ? original : null);
    draw(next);
    await updateSummary();
    notice(hole + ' · 第 ' + original.number + ' 张已保存为' + names[value]);
  } catch (error) {
    fail(error);
    await loadHole(hole, original.id);
  } finally {
    editBusy = false;
    controls();
  }
}
for (const b of document.querySelectorAll('[data-vote]')) b.onclick = () => vote(b.dataset.vote).catch(fail);
el('undo').onclick = async () => {
  if (editBusy || !pref('lastAction')) return;
  editBusy = true;
  controls();
  const last = JSON.parse(pref('lastAction'));
  try {
    await api('/api/vote', { id: last.id, revision: last.revision, vote: last.previous });
    el('filter').value = 'all';
    savePref('filter', 'all');
    savePref('lastAction', '');
    await loadHole(last.hole, last.id);
    await updateSummary();
    notice('已撤销，恢复为' + names[last.previous]);
  } catch (error) {
    fail(error);
    await loadHole(hole);
  } finally {
    editBusy = false;
    controls();
  }
};
document.addEventListener('keydown', (e) => {
  if (
    e.repeat ||
    e.metaKey ||
    e.ctrlKey ||
    e.altKey ||
    tab !== 'labels' ||
    el('detail').open ||
    ['SELECT', 'INPUT', 'TEXTAREA'].includes(e.target.tagName)
  )
    return;
  if (['1', '2', '3'].includes(e.key)) {
    e.preventDefault();
    vote(classes[Number(e.key) - 1]).catch(fail);
  }
  if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
    e.preventDefault();
    move(e.key === 'ArrowLeft' ? -1 : 1);
  }
});
function showDialog(title, children) {
  el('detailTitle').textContent = title;
  el('detailBody').replaceChildren(...children);
  if (!el('detail').open) el('detail').showModal();
}
el('closeDetail').onclick = () => el('detail').close();
async function originalCanvas(url, row) {
  const img = new Image();
  img.src = url;
  await img.decode();
  const c = node('canvas');
  c.width = img.naturalWidth;
  c.height = img.naturalHeight;
  const ctx = c.getContext('2d');
  ctx.drawImage(img, 0, 0);
  ctx.strokeStyle = '#ffde52';
  ctx.lineWidth = Math.max(3, c.width * 0.003);
  ctx.beginPath();
  ctx.arc(row.x, row.y, Math.max(12, row.diameter * 0.78), 0, 2 * Math.PI);
  ctx.stroke();
  return c;
}
el('original').onclick = async () => {
  try {
    const r = selected;
    const c = await originalCanvas('/original?id=' + r.id, r);
    showDialog(r.hole + ' · 原图第 ' + r.number + ' 张', [
      c,
      node('span', r.batch + ' / ' + r.file, 'mono muted'),
    ]);
  } catch (e) {
    fail(e);
  }
};
el('zoom').onclick = () => {
  const img = new Image();
  img.src = '/crop?id=' + selected.id;
  img.alt = '放大的孔口';
  img.className = 'largePatch';
  showDialog(hole + ' · 孔口放大', [img]);
};

function roundName() {
  const d = new Date(),
    pad = (n) => String(n).padStart(2, '0');
  return (
    d.getFullYear() +
    pad(d.getMonth() + 1) +
    pad(d.getDate()) +
    '-' +
    pad(d.getHours()) +
    pad(d.getMinutes()) +
    pad(d.getSeconds())
  );
}
el('round').value = pref('round', roundName());
savePref('round', el('round').value);
el('round').onchange = () => savePref('round', el('round').value.trim());
el('newRound').onclick = () => {
  el('round').value = roundName();
  el('round').onchange();
};
function paint(img, meta) {
  const c = el('camera'),
    ctx = c.getContext('2d');
  c.width = 450;
  c.height = 800;
  ctx.drawImage(img, 0, 0, 450, 800);
  ctx.font = 'bold 12px sans-serif';
  for (const p of meta.points) {
    const x = (p.x * 450) / meta.width,
      y = (p.y * 800) / meta.height;
    ctx.strokeStyle = '#83f4be';
    ctx.lineWidth = 1.7;
    ctx.beginPath();
    ctx.arc(x, y, 6, 0, 2 * Math.PI);
    ctx.stroke();
    const name = p.hole || p.id;
    ctx.fillStyle = '#172b22df';
    ctx.fillRect(x + 6, y - 14, 28, 14);
    ctx.fillStyle = '#d6ffe2';
    ctx.fillText(name, x + 8, y - 3);
  }
}
function stopPreview() {
  previewVersion++;
  previewAbort?.abort();
  cameraOnline = false;
}
async function preview() {
  stopPreview();
  const version = previewVersion;
  frozen = null;
  let previous = -1;
  el('liveTitle').textContent = '定位预览';
  el('resume').hidden = true;
  el('cameraState').textContent = '正在连接相机';
  el('take').disabled = true;
  while (tab === 'capture' && version === previewVersion) {
    try {
      previewAbort = new AbortController();
      const res = await fetch('/api/preview?after=' + previous, { signal: previewAbort.signal });
      if (!res.ok) throw Error('相机暂不可用，正在重连');
      const meta = JSON.parse(res.headers.get('X-Holes'));
      const img = await createImageBitmap(await res.blob());
      if (version !== previewVersion) {
        img.close();
        return;
      }
      paint(img, meta);
      img.close();
      previous = Number(res.headers.get('X-Hole-Frame'));
      el('cameraState').textContent = res.headers.get('X-SOARM-Hole-Model') + ' · 帧 ' + meta.seq;
      cameraOnline = true;
      el('take').disabled = taking;
    } catch (error) {
      if (version !== previewVersion) return;
      cameraOnline = false;
      el('take').disabled = true;
      el('cameraState').textContent = '相机暂不可用，正在重连';
      await new Promise((resolve) => setTimeout(resolve, 950));
    }
  }
}
async function showCapture(r) {
  stopPreview();
  frozen = r;
  const img = new Image();
  img.src = '/capture-original?id=' + encodeURIComponent(r.request_id);
  await img.decode();
  if (frozen !== r || tab !== 'capture') return;
  paint(img, r);
  el('liveTitle').textContent = '本次保存的原图';
  el('cameraState').textContent = r.model + ' · 帧 ' + r.seq;
  el('resume').hidden = false;
  el('take').disabled = false;
  el('captureInfo').textContent = r.count
    ? '已保存原图，新增 ' + r.count + ' 张待标注裁图。'
    : '已保存原图。这一帧没有可用裁图，请调整摆位再拍。';
  const list = el('captureHoles');
  list.replaceChildren();
  for (const p of r.points.filter((p) => p.present)) {
    const b = node('button', p.hole);
    b.onclick = async () => {
      el('filter').value = 'all';
      savePref('filter', 'all');
      switchTab('labels');
      await loadHole(p.hole, p.id);
    };
    list.append(b);
  }
}
el('resume').onclick = () => preview().catch(fail);
el('take').onclick = async () => {
  if (taking || (!cameraOnline && !frozen)) return;
  const round = el('round').value.trim();
  if (!/^[\p{L}\p{N}_.-]{1,48}$/u.test(round)) {
    notice('请填写有效的采集轮次');
    return;
  }
  const pending = JSON.parse(pref('captureRequest', 'null'));
  const request = pending?.round === round ? pending : { request_id: crypto.randomUUID(), round };
  savePref('captureRequest', JSON.stringify(request));
  savePref('round', round);
  taking = true;
  el('take').disabled = true;
  el('captureInfo').textContent = '正在保存原帧并定位孔心…';
  stopPreview();
  try {
    const result = await api('/api/captures', request);
    savePref('captureRequest', '');
    await showCapture(result);
    await updateSummary();
    await loadHole(hole);
  } catch (error) {
    fail(error);
    if (tab === 'capture') preview().catch(fail);
  } finally {
    taking = false;
    el('take').disabled = tab === 'capture' && !frozen && !cameraOnline;
  }
};

function setTrainButton() {
  el('train').disabled = trainingBusy || !stats || classes.some((k) => !stats.labels[k]);
}
function setTrainingBusy(value) {
  trainingBusy = value;
  setTrainButton();
}
async function reportDetail(id, error, row) {
  const base = '/runs/' + id;
  const img = new Image();
  img.className = 'smallPatch';
  img.src = base + '/crop/' + error.id;
  img.alt = '训练快照中的原始裁图';
  const ctx = await originalCanvas(base + '/original/' + error.id, row);
  showDialog(error.hole + ' · 标注' + names[error.actual] + ' / 模型' + names[error.predicted], [
    img,
    ctx,
    node('span', row.batch + ' / ' + row.file, 'mono muted'),
  ]);
}
function addEvaluation(box, id, subset, ev) {
  const title = subset === 'test' ? '留出测试' : '验证';
  box.append(node('h3', title + ' · 这台机械臂换摆位后的效果'));
  const detail = node(
    'p',
    ev.missing_total
      ? '未安装判为已安装 ' + ev.false_installed + ' / ' + ev.missing_total + ' 张'
      : '本集合的未安装样本为 0 张，尚无法评估缺装误放。',
  );
  box.append(detail);
  const table = node('table'),
    head = table.createTHead().insertRow();
  head.append(node('th', '人工标注 ↓ / 模型预测 →'));
  for (const k of classes) head.append(node('th', names[k]));
  const body = table.createTBody();
  ev.matrix.forEach((values, i) => {
    const tr = body.insertRow();
    tr.append(node('th', names[classes[i]]));
    for (const n of values) tr.append(node('td', n));
  });
  box.append(table);
  if (!ev.errors.length) {
    box.append(node('p', '该集合没有误判。', 'muted'));
    return;
  }
  const holder = node('div', null, 'errorList');
  let shown = 0;
  const more = node('button', '查看更多错例');
  function addPage() {
    for (const e of ev.errors.slice(shown, shown + 12)) {
      const b = node('button');
      const img = new Image();
      img.src = '/runs/' + id + '/crop/' + e.id;
      img.alt = '';
      b.append(img, document.createTextNode(e.hole + ' · ' + names[e.actual] + ' → ' + names[e.predicted]));
      b.onclick = () => reportDetail(id, e, e).catch(fail);
      holder.append(b);
    }
    shown += 12;
    more.hidden = shown >= ev.errors.length;
  }
  box.append(node('p', '误判图片 ' + ev.errors.length + ' 张', 'muted'), holder, more);
  more.onclick = addPage;
  addPage();
}
async function displayRun(id) {
  clearTimeout(runTimer);
  const token = ++runVersion,
    box = el('runResult');
  if (!id) {
    box.textContent = classes.some((k) => !stats?.labels[k])
      ? '三类都有人工作出标注后，可以开始训练。'
      : '三类样本已齐，可以开始训练。';
    setTrainingBusy(false);
    return;
  }
  const run = await api('/api/runs/' + id);
  if (token !== runVersion || tab !== 'training') return;
  box.replaceChildren();
  const busy = ['queued', 'running'].includes(run.status);
  setTrainingBusy(busy);
  box.append(
    node('p', run.message + (busy ? ' · ' + run.epoch + ' / ' + run.epochs + ' 轮' : ''), 'resultBlock'),
  );
  const counts = node('div', null, 'muted');
  for (const [split, title] of [
    ['train', '训练'],
    ['validation', '验证'],
    ['test', '测试'],
  ]) {
    const n = run.counts[split];
    counts.append(node('p', title + ' · ' + classes.map((k) => names[k] + ' ' + n[k]).join(' / ')));
  }
  box.append(counts);
  const links = node('div', null, 'downloads');
  const files =
    run.status === 'completed'
      ? [
          ['model.onnx', '下载 ONNX 模型'],
          ['classes.json', '类别表'],
          ['report.json', '训练报告'],
        ]
      : [];
  for (const [f, title] of [...files, ['dataset.zip', '本次标注快照']]) {
    const a = node('a', title);
    a.href = '/runs/' + id + '/' + f;
    a.download = f;
    links.append(a);
  }
  box.append(links);
  if (run.report) {
    const ev = run.report.evaluations;
    if (!ev.test && !ev.validation)
      box.append(node('p', '本次生成候选模型。补采独立轮次后可查看混淆矩阵和错例。', 'resultBlock'));
    for (const subset of ['test', 'validation'])
      if (ev[subset]) {
        const block = node('div', null, 'resultBlock');
        addEvaluation(block, id, subset, ev[subset]);
        box.append(block);
      }
  }
  if (busy) runTimer = setTimeout(() => displayRun(id).catch(fail), 1700);
}
async function loadRuns(forceId) {
  const saved = el('runSelect').value,
    list = await api('/api/runs'),
    selector = el('runSelect');
  selector.replaceChildren(
    ...list.map((r) => new Option(new Date(r.created * 1000).toLocaleString('zh-CN'), r.id)),
  );
  selector.hidden = !list.length;
  selector.value = forceId || (list.some((r) => r.id === saved) && saved) || list[0]?.id || '';
  await displayRun(selector.value);
}
el('runSelect').onchange = () => displayRun(el('runSelect').value).catch(fail);
el('train').onclick = async () => {
  if (trainingBusy) return;
  setTrainingBusy(true);
  try {
    const result = await api('/api/runs', {});
    await loadRuns(result.id);
  } catch (e) {
    setTrainingBusy(false);
    fail(e);
  }
};
function switchTab(next) {
  tab = next;
  clearTimeout(runTimer);
  runVersion++;
  stopPreview();
  for (const id of ['labels', 'capture', 'training']) el(id).hidden = id !== next;
  for (const b of document.querySelectorAll('[data-tab]'))
    b.setAttribute('aria-current', b.dataset.tab === next ? 'page' : 'false');
  el('notice').textContent = '';
  if (next === 'capture') preview().catch(fail);
  if (next === 'training') loadRuns().catch(fail);
}
for (const b of document.querySelectorAll('[data-tab]')) b.onclick = () => switchTab(b.dataset.tab);
async function init() {
  const params = new URLSearchParams(location.search);
  if (params.has('hole') && params.has('sample')) el('filter').value = 'all';
  await updateSummary();
  const requested = params.get('hole') || hole;
  await loadHole(stats.holes.includes(requested) ? requested : 'R17', params.get('sample'));
  if (params.get('tab') === 'training') switchTab('training');
  if (params.get('tab') === 'capture') switchTab('capture');
}
init().catch(fail);
