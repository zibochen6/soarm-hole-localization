'use strict';
const el = (id) => document.getElementById(id);
const parts = {
  R17: {
    name: '右侧连杆中间',
    tip: '白色长连杆圆头上，四颗外围螺丝围着的正中心。参考照片里中心是空的。',
    x: 293,
    y: 1305,
  },
  R03: {
    name: '右侧夹爪圆板',
    tip: '夹爪根部白色圆板上，找近照黄圈标出的外围螺丝。旁边能看到红黑电线。',
    x: 696,
    y: 391,
  },
  L09: { name: '左腕接线板', tip: '左腕红黑电线旁的白色小方板，找近照黄圈标出的那颗。', x: 817, y: 914 },
};
const pilotIds = Object.keys(parts);
let ids = pilotIds;
let guides;
const names = {
  normal: '正常距离',
  near: '靠近镜头',
  blocked: '遮挡',
  train: '训练',
  validation: '选方案',
  test: '独立盲测',
};
let state,
  round,
  hole = 'R17',
  view = 'normal',
  shot,
  phase = 'intro',
  busy = false,
  live = 0,
  model = null,
  extra = false;
const confirmed = () => JSON.parse(localStorage.getItem('v8-checked-' + round.id) || '[]');
const order = () => [...new Set([round.missing || ids[0], ...ids])];
async function api(path, data) {
  const res = await fetch(
    '/api/v8/' + path,
    data === undefined
      ? {}
      : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data) },
  );
  const body = await res.json();
  if (!res.ok) throw Error(body.error || '请求失败');
  return body;
}
function msg(value) {
  el('notice').textContent = value;
}
function act(fn) {
  return async (...args) => {
    if (busy) return;
    busy = true;
    el('primary').disabled = true;
    msg('');
    try {
      await fn(...args);
    } catch (e) {
      msg(e.message);
    } finally {
      busy = false;
      el('primary').disabled = false;
    }
  };
}
function showPart() {
  const p = parts[hole];
  el('part').textContent = p.name + ' · ' + hole;
  const pilot = pilotIds.includes(hole);
  el('whole').src = pilot ? '/v8-guide/' + hole + '-arm.jpg' : '/collect-guide/' + hole[0];
  el('closeup').closest('figure').hidden = !pilot;
  if (pilot) el('closeup').src = '/v8-guide/' + hole + '.jpg';
  el('pin').style.left = (100 * p.x) / (pilot ? 1440 : guides[hole[0]].width) + '%';
  el('pin').style.top = (100 * p.y) / (pilot ? 2560 : guides[hole[0]].height) + '%';
  el('landmark').textContent = p.tip;
  for (const b of el('targetList').children) b.setAttribute('aria-pressed', b.dataset.id === hole);
}
function display(title, text, button) {
  el('title').textContent = title;
  el('instruction').textContent = text;
  el('primary').textContent = button || '';
  el('primary').hidden = !button;
  el('targetList').hidden = phase !== 'intro';
  el('camFig').hidden = !['prepare', 'take'].includes(phase);
  el('visuals').classList.toggle('noCamera', el('camFig').hidden);
  el('visuals').hidden = phase === 'done' || phase === 'center';
  el('showGuide').setAttribute('aria-expanded', 'false');
  el('showGuide').textContent = '再看参考照片';
  el('zoom').textContent = '放大到原始尺寸';
  el('frozenPane').hidden = phase !== 'center';
  el('unavailable').hidden = phase !== 'center';
  el('blindLink').hidden = el('another').hidden = phase !== 'done';
  showPart();
  if (el('camFig').hidden) {
    live++;
    el('preview').getContext('2d').clearRect(0, 0, 450, 800);
  } else {
    void preview();
  }
}
function intro() {
  phase = 'intro';
  el('step').textContent = '找位置';
  display('先照着照片找到螺丝', '先认位置，现在不用拆。看全景里的黄圈，再对照旁边的近照。', '开始跟图操作');
}
function next() {
  if (!round) {
    intro();
    return;
  }
  const remaining = order().filter((h) => !confirmed().includes(h));
  if (remaining.length) {
    phase = 'prepare';
    hole = remaining[0];
    const empty = round.missing === hole;
    el('step').textContent = '核对实物 · ' + (ids.length + 1 - remaining.length) + ' / ' + ids.length;
    display(
      empty ? '让黄圈里的位置空出来' : '确认黄圈里装着螺丝',
      parts[hole].name +
        '。' +
        (empty
          ? '如果这里有螺丝，只取下这一颗。已经是空孔就直接确认。'
          : '看一眼实物。这里若是空的，先把螺丝装回，再确认。'),
      empty ? '我看见空孔了' : '我看见螺丝了',
    );
    return;
  }
  let target;
  if (extra) {
    target = { hole, view: 'blocked' };
  } else {
    for (const h of order()) {
      for (const v of ['normal', 'near']) {
        const existing = round.shots.find((s) => s.hole === h && s.view === v);
        if (!existing?.centered) {
          target = { hole: h, view: v };
          break;
        }
      }
      if (target) break;
    }
    const index = state.rounds.length - 1 - state.rounds.findIndex((r) => r.id === round.id);
    const blockedHole = ids[index % ids.length];
    if (!target && !round.shots.some((s) => s.hole === blockedHole && s.view === 'blocked' && s.centered))
      target = { hole: blockedHole, view: 'blocked' };
  }
  if (!target) {
    phase = 'done';
    el('step').textContent = '这一轮完成';
    display(
      '照片拍好了',
      '请另一位不知道拆装情况的同事打开匿名页，只看孔口照片做判断。你可以先把螺丝装回原位。',
      '',
    );
    return;
  }
  hole = target.hole;
  view = target.view;
  shot = round.shots.find((s) => s.hole === hole && s.view === view);
  if (extra && shot?.centered) {
    extra = false;
    next();
    return;
  }
  if (shot) {
    phase = 'center';
    el('step').textContent = '指一下刚拍的位置';
    display('点一下照片里这颗螺丝的中心', '空孔就点孔中心。照片里认不出来，可以选下面的“找不到”。', '');
    el('frozen').classList.remove('zoom');
    el('frozen').src = '/capture-original?id=' + shot.id;
    return;
  }
  phase = 'take';
  el('step').textContent =
    view === 'blocked'
      ? '最后一张 · 遮挡对照'
      : '拍照 · ' + (1 + round.shots.filter((s) => s.view !== 'blocked' && s.centered).length) + ' / ' + (2*ids.length);
  const title = {
    normal: '按平常距离拍这颗',
    near: '把同一颗转正、靠近镜头',
    blocked: '挡住目标孔，保留旁边的部件',
  }[view];
  display(
    title,
    '对照黄圈找到' +
      parts[hole].name +
      '。' +
      (view === 'near'
        ? '让孔口朝向镜头，旁边留一两颗螺丝，停稳后拍。'
        : view === 'blocked'
          ? '用手指挡住这一颗，旁边的部件仍留在画面中，然后拍照。'
          : '看现场画面，摆稳后拍。') +
      ' 每张自动保存。',
    '拍下这张',
  );
}
async function preview() {
  const t = ++live;
  let after = -1;
  const ctx = el('preview').getContext('2d');
  while (t === live && !document.hidden) {
    try {
      const res = await fetch('/api/preview?after=' + after, { signal: AbortSignal.timeout(4800) });
      if (!res.ok) throw Error();
      const m = JSON.parse(res.headers.get('X-Holes'));
      const frame = await createImageBitmap(await res.blob());
      if (t !== live) {
        frame.close();
        return;
      }
      after = res.headers.get('X-Hole-Frame');
      ctx.drawImage(frame, 0, 0, 450, 800);
      frame.close();
      const p = m.points.find((p) => (p.id || p.hole) === hole);
      if (p) {
        const x = (p.x * 450) / m.width,
          y = (p.y * 800) / m.height;
        ctx.beginPath();
        ctx.arc(x, y, 15, 0, Math.PI * 2);
        ctx.strokeStyle = '#222';
        ctx.lineWidth = 6;
        ctx.stroke();
        ctx.strokeStyle = '#ffe000';
        ctx.lineWidth = 4;
        ctx.stroke();
        el('cameraInfo').textContent = '现场黄圈指向目标，请对照实物。';
      } else {
        el('cameraInfo').textContent = '镜头还没圈到这颗。对照参考图，能找到这个部件就可以拍。';
      }
    } catch {
      if (t === live) {
        ctx.clearRect(0, 0, 450, 800);
        el('cameraInfo').textContent = '等待工位相机重连';
      }
    }
    await new Promise((r) => setTimeout(r, 230));
  }
}
async function refresh(id) {
  state = await api('overview');
  round =
    state.rounds.find((r) => r.id === (id || round?.id || localStorage.getItem('v8-round'))) ||
    state.rounds[0];
  if (!guides && state.eligible) {
    const res = await fetch('/api/collect/guides');
    if (!res.ok) throw Error('无法读取孔位参考图');
    guides = await res.json();
    for (const h of state.eligible) {
      if (!parts[h]) {
        const [x,y] = guides[h[0]].points[h];
        parts[h] = {name:(h[0]==='L'?'左面 ':'右面 ')+h,x,y,tip:'对照整臂黄圈核实该孔。'};
      }
      el('next-target').append(new Option(h,h));
    }
  }
  ids = round?.target ? [round.target] : pilotIds;
  if (!ids.includes(hole)) hole = ids[0];
  setTargets();
  if (round) localStorage.setItem('v8-round', round.id);
  el('rounds').replaceChildren(
    ...state.rounds.map(
      (r, i) => new Option(names[r.split] + ' · ' + new Date(r.created * 1000).toLocaleTimeString(), r.id),
    ),
  );
  if (round) el('rounds').value = round.id;
  el('readers').textContent = '已判 ' + state.reviewed + ' / ' + state.readable_queue + ' 张。';
  const report = await api('human-report');
  const paired = report.pairs;
  el('diagnosis').textContent =
    '成对盲判 ' +
    (paired.paired || 0) +
    ' 组，手点能判对而自动定位未判对 ' +
    (paired.manual_correct_auto_failed || 0) +
    ' 组，两种裁法都看不清 ' +
    (paired.both_unreadable || 0) +
    ' 组。';
  if (report.counts.length) {
    const d = document.createElement('details');
    const summ = document.createElement('summary');
    summ.textContent = '各位置与视角';
    d.append(summ);
    for (const c of report.counts) {
      const l = document.createElement('p');
      l.textContent =
        parts[c.hole].name +
        ' · ' +
        names[c.view] +
        ' · ' +
        (c.method === 'auto' ? '自动' : '手点') +
        '，判对 ' +
        (c.correct || 0) +
        ' / ' +
        c.total +
        '，看不清 ' +
        (c.unclear || 0) +
        '，没裁到 ' +
        (c.unavailable || 0) +
        '，待判 ' +
        (c.pending || 0);
      d.append(l);
    }
    el('diagnosis').append(d);
  }
  model = state.comparisons[0];
  el('model').textContent = model?.message || '等待实物对照。';
  el('assess').disabled = !['frozen', 'assessed'].includes(model?.status);
  el('release').disabled = model?.status !== 'assessed';
  el('compare').disabled = ['queued', 'running'].includes(model?.status);
  el('outcome').replaceChildren();
  if (['frozen', 'assessed'].includes(model?.status)) {
    const result = await api('report?id=' + model.id);
    renderReport(result);
  }
}
const methods = { reference: '参考图匹配', gated: '先看画质再判有无', direct: '直接三分类' };
const labels = { installed: '已安装', unclear: '无法确定', missing: '未安装' };
function table(caption, headings, rows) {
  const t = document.createElement('table');
  t.className = 'report-table';
  t.createCaption().textContent = caption;
  const head = t.createTHead().insertRow();
  for (const title of headings) {
    const cell = document.createElement('th');
    cell.scope = 'col';
    cell.textContent = title;
    head.append(cell);
  }
  const body = t.createTBody();
  for (const values of rows) {
    const row = body.insertRow();
    for (const v of values) row.insertCell().textContent = v;
  }
  return t;
}
function photoLink(url, title) {
  const a = document.createElement('a');
  a.href = url;
  a.textContent = title;
  a.target = '_blank';
  a.rel = 'noopener';
  return a;
}
function reviewCases(title, cases) {
  const box = document.createElement('details');
  const name = document.createElement('summary');
  name.textContent = title;
  box.append(name);
  for (const [i, e] of cases.entries()) {
    const row = document.createElement('p');
    row.append(i + 1 + '. 实际' + labels[e.expected] + '，显示' + labels[e.predicted] + '。');
    if (e.crop) row.append(photoLink('/v8-crop/' + e.crop, '看孔口'), ' · ');
    if (e.reason) row.append(e.reason + '。');
    row.append(photoLink('/capture-original?id=' + e.shot, e.other_target ? '看同摆位原图' : '看原图'));
    box.append(row);
  }
  return box;
}
function renderReport(result) {
  const area = el('outcome');
  for (const [hole, choice] of Object.entries(result.choices)) {
    const heading = document.createElement('h3');
    heading.textContent = parts[hole].name + ' · ' + methods[choice.method];
    area.append(heading);
    const alternatives = Object.entries(result.validation[hole]).map(([key, v]) => {
      const total =
        v.initial_observations ??
        ['installed', 'missing']
          .flatMap((code) => Object.values(v.matrix[code] || {}))
          .reduce((n, value) => n + value, 0);
      return [
        methods[key],
        v.false_installed + ' / ' + v.missing_total,
        v.first_unclear + ' / ' + total,
        v.ms_per_crop,
      ];
    });
    const timingDevice = result.scoring_device || '工作台';
    area.append(
      table(
        '同一批摆位选方案',
        ['方法', '空孔误报已装', '首张需补看', timingDevice + ' 毫秒/孔'],
        alternatives,
      ),
    );
    const test = result.test[hole];
    if (!test) continue;
    const codes = Object.keys(labels);
    const counts = codes.map((c) => [labels[c], ...codes.map((p) => test.matrix[c]?.[p] || 0)]);
    area.append(
      table(
        '独立盲测 · ' + (test.pass ? '通过' : '待改进'),
        ['实物或遮挡', ...Object.values(labels).map((v) => '判' + v)],
        counts,
      ),
    );
    const falseGreen = test.errors.filter((e) => e.expected === 'missing' && e.predicted === 'installed');
    const title = '实际空孔亮绿灯 ' + test.false_installed + ' / ' + test.missing_total + ' 组';
    if (falseGreen.length) area.append(reviewCases(title + '，展开看照片', falseGreen));
    else {
      const line = document.createElement('p');
      line.textContent = title;
      area.append(line);
    }
    const other = test.errors.filter((e) => !(e.expected === 'missing' && e.predicted === 'installed'));
    if (other.length) area.append(reviewCases('其他误判及需补看 · ' + other.length + ' 组', other));
  }
  area.append(photoLink('/api/v8/report?id=' + result.run, '完整数据'));
}
async function newRound() {
  const r = await api('round', { id: crypto.randomUUID().replaceAll('-', ''), split: el('split').value, target: el('next-target').value });
  extra = false;
  await refresh(r.id);
  el('advanced').open = false;
  next();
}
el('primary').onclick = act(async () => {
  if (phase === 'intro') {
    await newRound();
    return;
  }
  if (phase === 'prepare') {
    localStorage.setItem('v8-checked-' + round.id, JSON.stringify([...new Set([...confirmed(), hole])]));
    next();
    return;
  }
  if (phase === 'take') {
    await api('capture', { round_id: round.id, hole, view, confirmed: true });
    await refresh(round.id);
    next();
  }
});
async function center(coords) {
  await api('center', { shot: shot.id, ...coords });
  extra = false;
  await refresh(round.id);
  next();
}
el('frozen').onclick = act(async (e) => {
  if (phase !== 'center' || !e.target.naturalWidth) return;
  const r = e.target.getBoundingClientRect();
  await center({
    x: ((e.clientX - r.left) * e.target.naturalWidth) / r.width,
    y: ((e.clientY - r.top) * e.target.naturalHeight) / r.height,
  });
});
el('zoom').onclick = () => {
  const enlarged = el('frozen').classList.toggle('zoom');
  el('zoom').textContent = enlarged ? '缩回整张照片' : '放大到原始尺寸';
};
el('showGuide').onclick = () => {
  const open = el('visuals').hidden;
  el('visuals').hidden = !open;
  el('showGuide').setAttribute('aria-expanded', String(open));
  el('showGuide').textContent = open ? '收起参考照片' : '再看参考照片';
};
el('unavailable').onclick = act(() => center({ unavailable: true }));
el('new').onclick = el('another').onclick = act(newRound);
el('rounds').onchange = act(async () => {
  extra = false;
  await refresh(el('rounds').value);
  next();
});
el('extra').onclick = () => {
  if (!round) {
    msg('先开始一轮实物采集');
    return;
  }
  extra = true;
  hole = el('extraHole').value;
  el('advanced').open = false;
  next();
};
function setTargets() {
 if (el('targetList').dataset.ids === ids.join()) return;
 el('targetList').dataset.ids = ids.join();
 el('targetList').replaceChildren();
 el('extraHole').replaceChildren();
 for (const h of ids) {
  const b = document.createElement('button');
  b.textContent = parts[h].name;
  b.dataset.id = h;
  b.onclick = () => {
    hole = h;
    showPart();
  };
  el('targetList').append(b);
  el('extraHole').append(new Option(parts[h].name, h));
 }
}
setTargets();
for (const id of ['compare', 'assess', 'release'])
  el(id).onclick = act(async () => {
    const r = await api(id, { id: model?.id });
    await refresh();
    msg(r.message || '已完成');
  });
document.addEventListener('visibilitychange', () => {
  if (document.hidden) live++;
  else if (!el('camFig').hidden) void preview();
});
intro();
refresh()
  .then(() => next())
  .catch((e) => msg(e.message));
setInterval(() => {
  if (!busy && ['queued', 'running'].includes(model?.status)) refresh().catch((e) => msg(e.message));
}, 4000);
