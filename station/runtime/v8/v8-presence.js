/* Color only live, unambiguous points whose current texture still matches native evidence. */
(() => {
  const targets = { R17: '右侧连杆中间', R03: '右侧夹爪圆板', L09: '左腕接线板' };
  const landmarks = {
    R17: '白色长连杆的圆头，四颗外围螺丝围着的正中心。',
    R03: '夹爪根部的白色小圆板，找圈出的外围螺丝。',
    L09: '左腕红黑电线旁的白色小方板，找圈出的位置。',
  };
  let focused = '';
  const titles = { installed: '已安装', unclear: '无法确定', missing: '未安装', waiting: '待看' };
  const colors = { installed: '#289b61', missing: '#df534b', unclear: '#e5b438' };
  const stage = document.getElementById('cam');
  if (!stage) return;
  const camera = stage.parentElement,
    aside = document.querySelector('main aside') || document.querySelector('.view-meta')?.parentElement;
  if (!aside) return;
  const panel = document.createElement('section');
  panel.id = 'v8-presence';
  panel.setAttribute('aria-label', '螺丝装配状态');
  const style = document.createElement('style');
  style.textContent =
    '#v8-presence{display:block;padding:8px 0;font-size:14px}#v8-presence h2{margin:4px 0;font-size:17px}#v8-presence .screw{display:flex;justify-content:space-between;gap:8px;align-items:center;margin:3px 0}#v8-presence .screw span{white-space:nowrap}#v8-presence [data-state]{border-left:4px solid #83938c;padding-left:6px}#v8-presence [data-state=installed]{border-color:#289b61}#v8-presence [data-state=missing]{border-color:#df534b}#v8-presence [data-state=unclear]{border-color:#e5b438}#v8-presence small{display:block;font-size:12px;margin-top:4px}#v8-colors{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}';
  document.head.append(style);
  const heading = document.createElement('h2');
  heading.textContent = '螺丝装配';
  panel.append(heading);
  const items = {};
  for (const [id, name] of Object.entries(targets)) {
    const row = document.createElement('div');
    row.className = 'screw';
    row.title = id;
    const pick = document.createElement('button');
    pick.textContent = name;
    pick.style.cssText =
      'font:inherit;color:inherit;background:transparent;border:0;padding:3px 0;text-decoration:underline;cursor:pointer';
    pick.onclick = () => {
      focused = focused === id ? '' : id;
      paintStatus();
    };
    const status = document.createElement('b');
    row.append(pick, status);
    panel.append(row);
    items[id] = status;
  }
  const tip = document.createElement('small');
  panel.append(tip);
  if (aside.tagName === 'ASIDE') aside.insertBefore(panel, aside.querySelector('#ids'));
  else aside.querySelector('.view-meta').after(panel);
  const timings = document.createElement('details'),
    summary = document.createElement('summary'),
    stats = document.createElement('small');
  summary.textContent = '本次观察用时';
  timings.append(summary, stats);
  panel.append(timings);
  const canvas = document.createElement('canvas');
  canvas.id = 'v8-colors';
  canvas.width = 450;
  canvas.height = 800;
  camera.append(canvas);
  const ctx = canvas.getContext('2d');
  let data = null,
    expiry = 0,
    liveToken = 0;
  const episodes = new Map(),
    delays = [];
  let undecided = 0,
    seen = 0;
  function match(ref, patch) {
    if (!patch || ref?.length !== 121) return false;
    let sum = 0,
      sq = 0,
      cross = 0,
      err = 0,
      mid = 0;
    for (let i = 0; i < 121; i++) {
      const a = ref[i],
        b = patch.values[i],
        d = Math.abs(a - b);
      sum += a;
      sq += a * a;
      cross += a * b;
      err += d;
      if (i % 11 >= 3 && i % 11 <= 7 && i >= 33 && i < 88) mid += d;
    }
    const variance = sq - (sum * sum) / 121;
    return (
      variance >= 36 * 121 &&
      err <= 7 * 121 &&
      mid <= 155 &&
      (cross - (sum * patch.sum) / 121) / Math.sqrt(variance * patch.variance) >= 0.94
    );
  }
  function paintStatus() {
    const active =
      typeof picture !== 'undefined' &&
      picture &&
      running &&
      !document.hidden &&
      performance.now() - lastVideoAt < 500;
    const current = active ? exactDetection(picture) : null;
    const now = performance.now();
    const valid =
      active &&
      data &&
      data.stream === picture.stream &&
      now < expiry &&
      Number(data.seq) <= Number(picture.seq) &&
      Number(picture.arrival) >= data.stamp &&
      Number(picture.arrival) - data.stamp < 1.55;
    const list = current?.points || [];
    ctx.clearRect(0, 0, 450, 800);
    let needsLook = false;
    for (const id of Object.keys(targets)) {
      const points = list.filter((p) => p.id === id);
      const p = points[0],
        drawn = active && meta?.points?.find((q) => q.id === id);
      let state = drawn ? 'unclear' : 'waiting',
        reason = '',
        verified = false;
      if (p && valid && current.side === data.side && points.length === 1) {
        const r = data.holes.find((r) => r.hole === id);
        if (
          r &&
          Math.hypot(r.x - p.x, r.y - p.y) <= 2 &&
          !list.some((q) => q !== p && Math.hypot(q.x - p.x, q.y - p.y) < 6)
        ) {
          verified = match(r.signature, samplePatch(p));
          reason = r.reason || '';
          if (verified && data.approved.includes(id)) state = r.state;
        }
      }
      if (p && drawn && state !== 'waiting') {
        ctx.beginPath();
        ctx.arc(p.x, p.y, 7.2, 0, Math.PI * 2);
        ctx.strokeStyle = colors[state];
        ctx.lineWidth = 2.4;
        ctx.stroke();
      }
      const item = items[id];
      if (item.dataset.state !== state) {
        item.dataset.state = state;
        item.textContent = titles[state];
      }
      item.title = reason;
      if (state === 'unclear') needsLook = true;
      let ep = episodes.get(id);
      if (!active || !drawn) {
        if (ep && (!active || now - ep.last > 450)) {
          if (!ep.done) undecided++;
          episodes.delete(id);
        }
        continue;
      }
      if (!ep || ep.stream !== picture.stream || Math.hypot(ep.x - drawn.x, ep.y - drawn.y) > 3) {
        if (ep && !ep.done) undecided++;
        ep = { x: drawn.x, y: drawn.y, start: now, last: now, done: false, stream: picture.stream };
        episodes.set(id, ep);
        seen++;
      }
      ep.last = now;
      if (!ep.done && verified && (state === 'installed' || state === 'missing')) {
        ep.done = true;
        delays.push(Math.round(now - ep.start));
        if (delays.length > 500) delays.shift();
      }
    }
    const advice = !active
      ? '等待实时画面'
      : !data?.approved?.length
        ? '试点正在采实物对照，三颗螺丝都待验收。'
        : needsLook
          ? '请把看不清的位置转正或靠近一次。'
          : '待看的位置请转向镜头。';
    if (tip.textContent !== advice) tip.textContent = advice;
    panel.dataset.sourceSeq = data?.seq || '';
    panel.dataset.stableObservations = seen;
    panel.dataset.unresolved = undecided;
    if (focused) {
      const point = list.find((p) => p.id === focused);
      tip.textContent = landmarks[focused] + (point ? ' 画面白圈是这颗。' : ' 请将这个部件转向镜头。');
      if (point) {
        ctx.beginPath();
        ctx.arc(point.x, point.y, 13, 0, Math.PI * 2);
        ctx.strokeStyle = 'white';
        ctx.lineWidth = 2.5;
        ctx.stroke();
      }
    }
    panel.dataset.feedbackP95Ms = delays.length
      ? [...delays].sort((a, b) => a - b)[Math.ceil(delays.length * 0.95) - 1]
      : '';
    if (timings.open) {
      stats.textContent =
        '记录到 ' +
        delays.length +
        ' 次明确提示。停稳到提示 P95 ' +
        (panel.dataset.feedbackP95Ms ? panel.dataset.feedbackP95Ms + ' 毫秒' : '待测') +
        '。';
    }
  }
  window.addEventListener('pagehide', () => {
    try {
      sessionStorage.setItem(
        'v8-上次观察',
        JSON.stringify({ observations: seen, unresolved: undecided, feedback_ms: delays, at: Date.now() }),
      );
    } catch {}
  });
  const observer = new MutationObserver(paintStatus);
  observer.observe(stage, {
    attributes: true,
    attributeFilter: ['data-seq', 'data-overlay', 'data-points'],
  });
  document.getElementById('toggle')?.addEventListener('click', () => {
    data = null;
    expiry = 0;
    liveToken++;
    paintStatus();
  });
  document.addEventListener('visibilitychange', () => {
    data = null;
    expiry = 0;
    liveToken++;
    paintStatus();
  });
  async function poll() {
    const token = liveToken;
    try {
      if (!document.hidden && running) {
        const start = performance.now();
        const res = await fetch('/api/presence', { cache: 'no-store', signal: AbortSignal.timeout(2200) });
        if (!res.ok) throw Error();
        const v = await res.json();
        if (token === liveToken) {
          data = v;
          expiry = start + Math.max(0, 1550 - (v.age_ms || 0));
          paintStatus();
        }
      }
    } catch {
      data = null;
      expiry = 0;
      paintStatus();
    } finally {
      setTimeout(poll, 220);
    }
  }
  paintStatus();
  setInterval(paintStatus, 160);
  poll();
})();
