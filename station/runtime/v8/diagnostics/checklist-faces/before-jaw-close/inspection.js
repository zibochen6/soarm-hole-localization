(() => {
  'use strict';
  const el = id => document.getElementById(id);
  const faceName = {L:'左面', R:'右面'};
  const labels = {unseen:'未扫到', seen:'已扫待核', installed:'已查 · 有螺丝', empty:'已查 · 空孔'};
  const signs = {unseen:'○', seen:'●', installed:'✓', empty:'−'};
  const ringColors = {seen:'#f5d597', installed:'#76e99f', empty:'#ff9387'};
  let sheet, online = false, saving = false, target = null, finishTarget = null;
  let drawn = '', loadedPhoto = null, displayedPhoto = null;
  const status = item => item?.verdict || (item?.photo ? 'seen' : 'unseen');
  const done = s => s === 'installed' || s === 'empty';
  const text = (id,value) => { if (el(id).textContent !== value) el(id).textContent = value; };

  // Add review colors to the locator's existing current-frame marks only.
  const paintLocations = paint;
  paint = function paintInspection() {
    paintLocations();
    const piece = sheet?.piece;
    if (!previousImage || !meta || !piece || piece.ended) return;
    const canvas = el('marks'), g = canvas.getContext('2d');
    g.save();
    g.setTransform(canvas.width/meta.width,0,0,canvas.height/meta.height,0,0);
    for (const p of meta.points) {
      const color = ringColors[status(piece.holes[p.id])];
      if (!color || p.id === selected) continue;
      g.strokeStyle = color; g.lineWidth = 1.9;
      g.beginPath(); g.arc(p.x,p.y,4.5,0,2*Math.PI); g.stroke();
    }
    g.restore();
  };

  function message(id,value) {
    text(id,value);
    el(id).hidden = !value;
  }
  function apply(data) {
    const old = sheet?.piece, next = data.piece;
    if (old && (!next || next.id < old.id || (next.id === old.id && next.revision < old.revision))) return;
    sheet = data;
    online = true;
    if (target && target.piece !== next?.id) el('review').close();
    if (finishTarget && (finishTarget.id !== next?.id || next?.ended)) el('finish').close();
    render();
  }
  function counts(ids,holes) {
    const c = {unseen:0, seen:0, installed:0, empty:0};
    for (const id of ids) c[status(holes[id])]++;
    c.done = c.installed + c.empty;
    return c;
  }
  function guide(piece,holes,c) {
    if (!piece) return '放好工件后点“开始本台”。左面或右面都可以先扫。';
    if (piece.ended) return '本台记录已保存。下一台就位后，点“开始下一台”。';
    if (!c.unseen && !c.seen) return '两面孔位均已核实，可以结束本台记录。';
    if (!c.unseen) return '两面孔位均已拍到。点黄色孔号，核对同帧照片或实物。';
    const absent = Object.keys(faceName).filter(s => sheet.catalog[s].every(n => !holes[n]?.photo));
    if (absent.length === 2) return '让任意一面朝向相机，停稳片刻。';
    if (absent.length === 1) return '转到'+faceName[absent[0]]+'可继续采集，两面的记录会一起保留。';
    const jaw = ['L','R'].flatMap(s => sheet.jaws[s].filter(n => !holes[n]?.photo));
    if (jaw.length) return '夹爪还需取景 '+jaw.join('、')+'。转动手腕，让这些孔朝向相机。';
    return '选择“未扫到”可查看还要补拍的孔。点黄色孔号可核实照片。';
  }
  function renderFaces(holes) {
    const filter = el('filter').value;
    const list = document.createDocumentFragment();
    for (const side of ['L','R']) {
      const ids = sheet.catalog[side], c = counts(ids,holes);
      const face = document.createElement('section'); face.className = 'face'; face.dataset.side = side;
      const heading = document.createElement('div'); heading.className = 'face-heading';
      const title = document.createElement('h3'); title.textContent = faceName[side];
      const summary = document.createElement('small');
      summary.textContent = '已查 '+c.done+'/'+ids.length+' · 未扫 '+c.unseen;
      heading.append(title,summary); face.append(heading);
      const jaw = new Set(sheet.jaws[side]);
      for (const [name,members] of [['夹爪',ids.filter(id => jaw.has(id))],['臂身',ids.filter(id => !jaw.has(id))]]) {
        const chips = document.createElement('div'); chips.className = 'chips';
        for (const hole of members) {
          const s = status(holes[hole]);
          const include = {all:true, open:!done(s), done:done(s), unseen:s==='unseen', seen:s==='seen'};
          if (!include[filter]) continue;
          const b = document.createElement('button'); b.className = 'chip '+s;
          b.dataset.hole = hole; b.textContent = signs[s]+' '+hole;
          b.setAttribute('aria-label',hole+' '+labels[s]); b.title = labels[s];
          b.onclick = () => openHole(hole);
          chips.append(b);
        }
        if (!chips.childElementCount) continue;
        const row = document.createElement('div'); row.className = 'group';
        const label = document.createElement('span'); label.className = 'group-name'; label.textContent = name;
        row.append(label,chips); face.append(row);
      }
      if (face.children.length === 1) {
        const p = document.createElement('p'); p.className = 'face-empty'; p.textContent = '本面没有符合筛选的孔位'; face.append(p);
      }
      list.append(face);
    }
    el('faces').replaceChildren(list);
  }
  function render() {
    if (!sheet) return;
    const piece = sheet.piece, holes = piece?.holes || {};
    const ids = [...sheet.catalog.L,...sheet.catalog.R], c = counts(ids,holes);
    text('piece-name',piece ? '工件 #'+piece.id+' · '+(piece.ended?'已结束':'检查中') : '尚未开始');
    text('work-action',!piece?'开始本台':piece.ended?'开始下一台':'结束本台');
    el('work-action').disabled = !online || saving;
    el('work-action').classList.toggle('start',!piece || !!piece.ended);
    text('done-total',String(c.done)); text('seen-total',String(c.seen)); text('unseen-total',String(c.unseen));
    text('guide',guide(piece,holes,c));
    const signature = [piece?.id,piece?.revision,el('filter').value].join('/');
    if (signature !== drawn) { renderFaces(holes); drawn = signature; paint(); }
    if (target) renderHole();
  }
  function highlight(id) {
    // The video renderer highlights only IDs that it currently verifies on camera.
    selected = id;
    if (meta) { refresh(); paint(); }
  }
  function openHole(hole) {
    const item = sheet.piece?.holes[hole];
    target = {piece:sheet.piece?.id,hole,revision:item?.revision,frozen:!!item?.photo};
    displayedPhoto = loadedPhoto = null;
    message('review-error','');
    highlight(hole);
    renderHole();
    el('review').showModal();
  }
  function renderHole() {
    const {hole} = target, piece = sheet.piece, item = piece?.holes[hole], s = status(item);
    const jaw = sheet.jaws[hole[0]].includes(hole);
    text('review-title',faceName[hole[0]]+' · '+(jaw?'夹爪':'臂身')+' '+hole);
    text('review-status',labels[s]+(done(s) && item.operator ? ' · '+item.operator : ''));
    const hasPhoto = Boolean(item?.photo);
    if (hasPhoto && !target.frozen) { target.revision = item.revision; target.frozen = true; }
    const stale = target.frozen && item?.revision !== target.revision;
    el('evidence').hidden = !hasPhoto;
    if (hasPhoto && displayedPhoto !== item.photo) {
      loadedPhoto = null; displayedPhoto = item.photo;
      const img = new Image();
      img.id = 'photo'; img.alt = hole+' 同帧局部照片';
      img.onload = () => { if (target?.hole === hole && displayedPhoto === item.photo) { loadedPhoto = item.photo; renderHole(); } };
      img.onerror = () => { if (target?.hole === hole && displayedPhoto === item.photo) message('review-error','照片读取失败，请关闭后重新打开。'); };
      el('photo').replaceWith(img);
      img.src = '/api/inspection/photo?'+new URLSearchParams({piece:piece.id,hole,photo:item.photo});
    }
    if (!hasPhoto) displayedPhoto = loadedPhoto = null;
    text('photo-frame',hasPhoto?'取景帧 #'+item.frame+' · 虚线圈内为目标孔':'');
    const instruction = !piece?'开始本台后可记录这个孔。':piece.ended?'本台记录已结束。':
      hasPhoto?'核对照片或实物后记录结果。看不清时可重新取景。':'将该孔朝向相机并停稳，连续定位后会保存照片。';
    text('review-guide',stale?'该孔记录刚有更新，请关闭后重新打开核对。':instruction);
    const canEdit = hasPhoto && !piece.ended;
    el('judge').hidden = !canEdit;
    for (const b of el('judge').querySelectorAll('button')) {
      b.disabled = !online || saving || !canEdit || stale || loadedPhoto !== item?.photo;
      if (b.dataset.action === 'pending') b.hidden = !done(s);
    }
  }
  async function change(data,errorId) {
    if (saving) return false;
    saving = true;
    message(errorId,''); render();
    try {
      const res = await fetch('/api/inspection',{method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify(data),signal:AbortSignal.timeout(5000)});
      const body = await res.json();
      if (!res.ok) throw Error(body.error || '保存失败。');
      apply(body);
      return true;
    } catch (e) {
      message(errorId,e.message || '工位连接失败。');
      await sync();
      return false;
    } finally { saving = false; render(); }
  }
  async function sync() {
    try {
      const res = await fetch('/api/inspection',{cache:'no-store',signal:AbortSignal.timeout(3500)});
      if (!res.ok) throw Error();
      const data = await res.json();
      if (!online) message('work-error','');
      apply(data);
    } catch {
      online = false; render();
      message('work-error','工位记录连接中，稍后会继续显示已保存的进度。');
    }
  }
  async function poll() {
    if (!document.hidden) await sync();
    setTimeout(poll,700);
  }
  el('filter').onchange = render;
  el('work-action').onclick = async () => {
    const p = sheet.piece;
    if (!p || p.ended) { await change({action:'start',piece:p?.id ?? null},'work-error'); return; }
    finishTarget = {id:p.id,revision:p.revision};
    text('finish-text','工件 #'+p.id+' 已查 '+el('done-total').textContent+' 孔，已扫待核 '+el('seen-total').textContent+
      ' 孔，未扫到 '+el('unseen-total').textContent+' 孔。结束后保存这一台的记录。');
    el('finish').showModal();
  };
  el('cancel-finish').onclick = () => el('finish').close();
  el('finish').onclose = () => { finishTarget = null; };
  el('confirm-finish').onclick = async () => {
    const p = finishTarget;
    el('finish').close();
    if (p) await change({action:'finish',piece:p.id,revision:p.revision},'work-error');
  };
  el('close-review').onclick = () => el('review').close();
  el('review').onclose = () => { target = displayedPhoto = loadedPhoto = null; highlight(''); };
  try { el('operator').value = localStorage.getItem('soarm.inspector') || ''; } catch {}
  for (const b of el('judge').querySelectorAll('button')) b.onclick = async () => {
    if (!target) return;
    const operator = el('operator').value.trim();
    if (!operator) { message('review-error','先填写检查人工号或姓名。'); el('operator').focus(); return; }
    try { localStorage.setItem('soarm.inspector',operator); } catch {}
    const data = {action:b.dataset.action,piece:target.piece,hole:target.hole,revision:target.revision,operator};
    if (await change(data,'review-error') && el('review').open) el('review').close();
  };
  void poll();
})();
