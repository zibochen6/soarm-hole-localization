(() => {
  'use strict';
  const recording = document.documentElement.hasAttribute('data-replay') ? window.inspectionRecording : null;
  const el = id => document.getElementById(id);
  // A tab can receive the previous HTML just before a live asset update.
  if (!el('connection') && location.pathname === '/') { location.reload(); return; }
  const languageKey = 'soarm.inspection.language';
  const preference = key => {
    try { return localStorage.getItem('soarm.inspection.'+key); } catch { return null; }
  };
  function savePreference(key, value) {
    try { localStorage.setItem('soarm.inspection.'+key, value); } catch {}
  }
  let language = 'zh-CN';
  try { if (localStorage.getItem(languageKey) === 'en') language = 'en'; } catch {}
  const tr = (zh, en) => language === 'en' ? en : zh;
  const translations = [];
  for (const [selector, attribute, key] of [
    ['[data-en]', 'textContent', 'en'],
    ['[data-en-label]', 'aria-label', 'enLabel'],
    ['[data-en-alt]', 'alt', 'enAlt'],
  ]) {
    for (const node of document.querySelectorAll(selector)) {
      const zh = attribute === 'textContent' ? node.textContent : node.getAttribute(attribute);
      translations.push({node, attribute, zh, en: node.dataset[key]});
    }
  }
  const labels = {
    unseen: ['请让孔口入镜', 'Bring the hole into view'],
    seen: ['可复看孔口', 'Review the hole'],
    unclear: ['请核对孔口', 'Check the hole'],
    installed: ['已确认有螺丝', 'Confirmed installed'],
    missing: ['缺螺丝', 'Missing screw'],
  };
  const statusLabel = state => tr(...labels[state]);
  const reasons = new Map([
    ['孔位未可靠定位', 'Hole position could not be verified'],
    ['孔口出画或原图像素不足', 'Hole is out of frame or too small to inspect'],
    ['孔口过曝', 'Hole is overexposed'],
    ['孔内阴影过重', 'Hole is too dark'],
    ['孔口模糊', 'Hole is blurred'],
    ['孔缘或尺寸不清', 'Hole rim or size is unclear'],
    ['孔号冲突或边缘', 'Hole is near the frame edge or its ID is ambiguous'],
    ['待实物验收', 'Awaiting validation with physical workpieces'],
    ['只看见孔壁，请调整角度露出孔底', 'Only the hole wall is visible. Tilt to show the bottom.'],
    ['孔口与已装样本相似，请换角度复看', 'The hole resembles an installed sample. Check from another angle.'],
    ['历史判定有冲突，请重新对齐', 'Earlier results conflict. Realign the hole for a fresh check.'],
    ['正在收集更多清晰原帧', 'Collecting more clear frames'],
    ['孔口判定不稳定，请调整角度', 'Classification is inconsistent. Adjust the viewing angle.'],
    ['已请求重新检查，请对齐此孔', 'Recheck requested. Bring this hole into view.'],
  ]);
  const errors = new Map([
    ['本台记录已结束或已换台，请核对当前工件。', 'This record is closed. Verify the current workpiece.'],
    ['本台还有孔位未确认有螺丝。', 'Some holes on this workpiece still need confirmation.'],
    ['本工位根据机器证据自动记录。', 'This station records inspection evidence automatically.'],
    ['工位模式已切换，请刷新后核对当前工件。', 'The station mode changed. Refresh and verify the current workpiece.'],
    ['请核对当前工件和孔号。', 'Verify the current workpiece and hole ID.'],
    ['工件记录已更新，请核对后重试。', 'The workpiece record changed. Review it and try again.'],
    ['请先让原工件清楚入镜。', 'Bring the original workpiece clearly into view first.'],
    ['此孔当前没有可重开的已装结论。', 'This hole has no confirmed installation to reopen.'],
    ['此孔状态已更新，请核对后再确认。', 'This hole changed. Verify it before confirming again.'],
    ['只有试运行可以清除检测状态。', 'Reset is available only in trial mode.'],
    ['请核对当前工件和相机画面。', 'Verify the current workpiece and camera view.'],
    ['无效的工件操作。', 'Invalid workpiece action.'],
    ['工位无法保存记录，请稍后重试。', 'The station could not save the record. Try again shortly.'],
    ['工位记录暂不可用', 'The workpiece record is temporarily unavailable.'],
    ['同帧图像已失效，请对准此孔重试。', 'This frame is no longer available. Align the hole and try again.'],
    ['请刷新页面后核对孔位。', 'Refresh the page and verify the hole.'],
    ['记录暂停，请稍后重试。', 'Recording paused. Try again shortly.'],
    ['当前没有交接或待核工件', 'There is no workpiece awaiting confirmation or changeover.'],
  ]);
  const icons = {unseen:'?',seen:'?',unclear:'?',installed:'✓',missing:'×'};
  let sheet, focus = '', viewing = null, online = false, busy = false, detailsKey = '', errorMessage = '';
  let resetTarget = null;
  let pollTimer, pollDue = 0, eventSource;
  let liveUntil = 0, cameraStream = null, cameraChangedAt = 0, lastSheetRequest = -1;
  let statusExpiry, counts = null, zoomSubject = '', promptSide = null, offeredTurn = null;
  const RESULT_FRESH_MS = 1500;
  const emptyPhases = new Set(['waiting', 'trial_ready', 'await_entry']);
  const hasWorkpiece = () => Boolean(sheet?.piece && !emptyPhases.has(sheet.workflow.phase) && !sheet.workflow.auto_handoff);
  function text(id, value) {
    if (el(id).textContent !== value) el(id).textContent = value;
  }
  function state(h) {
    if (sheet.manual?.[h]) return 'installed';
    return sheet.machine[h]?.state || (sheet.piece?.holes[h]?.photo ? 'seen' : 'unseen');
  }
  function holeStatus(h) {
    return sheet.manual?.[h] ? tr('人工确认已安装','Operator confirmed installed') : statusLabel(state(h));
  }
  function reviewPhoto(h) {
    const decision=sheet.machine[h], captured=sheet.piece?.holes[h], floor=sheet.photo_floors?.[h] || 0;
    if (decision?.photo > floor) return decision;
    if (captured?.photo > floor) return captured;
    return decision || captured;
  }
  function canConfirm(h) {
    return !recording && online && !sheet?.workflow.recording_paused && sheet?.workflow.phase === 'inspecting'
      && state(h) !== 'installed' && Boolean(sheet.hole_versions?.[h]);
  }
  const faceName = side => side === 'L' ? tr('左面', 'left side') : tr('右面', 'right side');
  function describe(h) {
    const side = h[0] === 'L' ? tr('左','Left') : tr('右','Right');
    return side + (sheet.jaws[h[0]].includes(h) ? tr('夹爪 ', ' gripper ') : tr('侧 ', ' side ')) + h;
  }
  function needsReview(h) {
    const decision = sheet.machine[h];
    return state(h) === 'unclear' && decision.reason
      && decision.reason !== '正在收集更多清晰原帧';
  }
  function cameraSource() {
    if (document.hidden) return null;
    if (recording) return previousImage ? 'replay' : null;
    return typeof picture !== 'undefined' && picture && running && performance.now()-lastVideoAt < CAMERA_TIMEOUT_MS
      ? picture.stream : null;
  }
  function syncCamera() {
    const next = cameraSource();
    if (next === cameraStream) return;
    cameraStream = next;
    cameraChangedAt = performance.now();
    renderConnection();
    renderPrompt();
    if (next && !recording && pollDue) schedulePoll(0);
  }
  function renderConnection() {
    const connected = Boolean(cameraStream);
    el('connection').dataset.online = String(connected);
    text('connection', recording ? tr('画面回放','Replay') : connected ?
      tr('相机在线','Camera online') : tr('相机连接中','Connecting camera'));
  }
  function currentFrameSide() {
    const w=sheet?.workflow, side=w?.active_side;
    if (!online || !hasWorkpiece() || w.recording_paused || !['inspecting','passed'].includes(w.phase)
        || (side!=='L' && side!=='R')) return null;
    if (recording) return side;
    const capturedAt=Number(picture?.arrival);
    if (!picture || picture.stream!==w.stream || meta?.seq!==picture.seq || meta.side!==side
        || w.active_from==null || !Number.isFinite(capturedAt) || capturedAt<w.active_from
        || performance.now()-lastVideoAt>=CAMERA_TIMEOUT_MS) return null;
    const detection=exactDetection(picture);
    return detection?.preview_only || meta.preview_only || (detection && detection.side!==side) ? null : side;
  }
  function activeGuidance(side) {
    const w=sheet?.workflow, g=w?.guidance;
    if (!g || !side || w.phase!=='inspecting' || g.piece!==sheet.piece?.id || g.side!==side
        || g.stream!==w.stream || g.active_from!==w.active_from || !sheet.catalog[side]?.includes(g.hole)
        || state(g.hole)==='installed' || !picture || picture.stream!==g.stream
        || !Number.isFinite(Number(g.seq)) || Number(picture.seq)<Number(g.seq)) return null;
    return g;
  }
  function guidanceAction(reason) {
    if (reason==='locate') return tr('请让这个孔进入画面并停稳','Bring this hole into view and hold still');
    if (/曝|反光/.test(reason)) return tr('请稍微倾斜工件，避开孔口反光','Tilt slightly to move the reflection off the hole');
    if (/模糊|清晰度/.test(reason)) return tr('请放稳工件，让镜头看清孔口','Set the arm down and hold it still');
    return tr('请将这个孔正对镜头并停稳','Face this hole toward the camera and hold still');
  }
  function stationInstruction(frameSide) {
    const message = (kind, title, note = '', hole = '') => ({kind,title,note,hole});
    if (!online || !sheet) return message('offline', tr('正在连接工位','Connecting to station'));
    const w = sheet.workflow, phase = w.phase;
    const pilot = w.mode === 'binary_pilot';
    if (w.recording_paused) return message('blocked', tr('请暂缓换台','Keep this arm in place'), tr('记录暂停，正在恢复','Inspection records are being restored'));
    if (!cameraStream) return message('offline', tr('等待相机画面','Waiting for camera'), tr('请保持机械臂在原位','Keep the arm in place'));
    if (!recording && w.stream && w.stream !== cameraStream) return message('offline', tr('正在同步工位','Syncing station'));
    if (pilot && !w.classifier_ready) return message('blocked', tr('请暂缓换台','Keep this arm in place'), tr('检测暂不可用','Inspection unavailable'));
    if (emptyPhases.has(phase)) return message('ready', tr('从右侧取一台','Take an arm from the right'), tr('按左、右面标记放稳','Set the arm at the left or right position'));
    if (w.can_resume) return message('hold', tr('请核对是不是同一台','Check that this is the same arm'), tr('确认后继续本台检查','Resume once the arm is verified'));
    if (phase === 'handoff_hold') {
      if (w.auto_handoff) return message('ready', tr('请将下一台放稳','Set the next arm in place'), tr('按左、右面标记放稳，自动开始检查','Set it in either marked position to start inspection'));
      if (pilot) return message('hold', tr('请让中央工位空一下','Briefly clear the center'), tr('再放入下一台即可自动检查','Then place the next arm in the center to start inspection'));
      return message('hold', tr('请核对是否已换台','Check the changeover'), tr('交接时相机视野被遮挡','The camera view was obstructed'));
    }
    if (phase === 'return_required' && w.return_in_view)
      return message('hold', w.serial_known ? tr('请让原工件识别码入镜','Show the original workpiece ID') : tr('请核对原工件','Verify the original arm'));
    if (phase === 'return_required' || phase === 'identity_hold')
      return message('hold', tr('请放回原工件','Return the original arm'), tr('本台检查已暂停','This inspection is paused'));
    if (!hasWorkpiece()) return message('hold', tr('等待工件记录','Waiting for workpiece record'));
    const freshResult = recording || (lastSheetRequest>=cameraChangedAt && performance.now()-lastSheetRequest<RESULT_FRESH_MS);
    if (phase === 'passed') {
      if (!freshResult)
        return message('hold', tr('正在核对本台结果','Verifying this result'));
      if (pilot || w.trial) return message('pass', tr('试检通过','Trial passed'), tr('可换下一台试检','Ready for the next trial arm'));
      if (w.mode === 'formal' && w.released === true) return message('pass', tr('通过','Passed'), tr('请放左侧','Place it on the left'));
      return message('hold', tr('等待正式放行','Awaiting release approval'));
    }
    if (phase !== 'inspecting' || !counts) return message('hold', tr('正在核对本台状态','Checking this workpiece'));

    const {all,yes,photographed} = counts;
    if (yes.L+yes.R===all.length) return message('hold', tr('53 孔已确认','53 holes confirmed'), Object.keys(sheet.manual || {}).length || w.released
      ? tr('等待机器复检','Awaiting machine verification') : tr('等待实物验收','Physical validation pending'));
    if (!pilot && photographed===all.length && w.approved.every(h=>state(h)==='installed'))
      return message('hold', tr('已拍齐，待验证','All holes captured'), tr('机器判定待实物验收','Classification awaits validation'));

    // A held close-up may stay on screen during a brief tracking loss. Only a
    // paired camera frame can tell the worker that the side in view is finished.
    const side = frameSide || w.face?.side || w.active_side || w.review?.hole[0];
    if (!side) return message('align',tr('请将任一面朝向相机','Face either side toward the camera'));
    const holes = sheet.catalog[side];
    const remaining = holes.filter(h=>state(h)!=='installed');
    const progress = yes[side]+' / '+holes.length;
    if (!remaining.length) {
      const turn = [sheet.piece.id,w.stream,side,w.face?.since ?? w.active_from].join('/');
      if (!freshResult || !w.face?.current) offeredTurn=null;
      if (frameSide && freshResult) offeredTurn=turn;
      if (!freshResult) return message('hold', tr('正在核对本面结果','Verifying this side'));
      if (offeredTurn!==turn) return message('scan',tr(faceName(side)+'已确认',side==='L'?'Left side confirmed':'Right side confirmed'),
        tr('请保持这一面朝向相机','Keep this side toward the camera'));
      const next = side==='L' ? 'R' : 'L';
      return message('turn', tr('请翻到'+faceName(next),'Turn to the '+faceName(next)),
        tr(faceName(side)+' '+progress+' 孔已确认', (side==='L'?'Left':'Right')+' side · '+progress+' confirmed'));
    }

    offeredTurn=null;
    const visible = new Set(meta?.side===side && picture?.stream===w.stream ? meta.points.map(p=>p.id) : []);
    const nearest = ids => ids.find(h=>visible.has(h)) || ids[0];
    const missing = remaining.filter(h=>state(h)==='missing');
    const unclear = remaining.filter(h=>needsReview(h) && (pilot || w.approved.includes(h)));
    const guidance = activeGuidance(side);
    const hole = (remaining.includes(w.review?.hole) ? w.review.hole : '') || nearest(missing) || guidance?.hole || nearest(unclear);
    if (hole) {
      const absent = state(hole)==='missing';
      const title = hole+' '+(absent ? (pilot ? tr('可能缺螺丝','may be missing a screw') : tr('缺螺丝','is missing a screw')) : tr('看不清','needs a clearer view'));
      let note = absent ? tr('核对孔口，补装后重拍近照','Check the hole and retake the photo after fitting.') : tr('请调整角度，让孔口朝向相机','Tilt the hole toward the camera');
      if (hole!==zoomSubject && visible.size && !visible.has(hole)) note=tr('请让这个孔进入画面','Bring this hole into view');
      if (!absent && guidance?.hole===hole) note=guidanceAction(guidance.reason);
      return message(absent?'missing':'review',title,note,hole);
    }
    const count = tr('本面已确认 ','Confirmed on this side · ')+progress;
    const note = w.face && !w.face.current
      ? count+' · '+tr('请保持这一面朝向相机','Keep this side toward the camera') : count;
    if (remaining.length===1 && w.face && !w.face.current && !visible.has(remaining[0])) {
      const h = remaining[0];
      return message('align', tr('请让 '+h+' 朝向镜头','Point '+h+' at the camera'),note,h);
    }
    return message('scan', side==='L' ? tr('正在检查左面','Checking the left side') : tr('正在检查右面','Checking the right side'),note);
  }
  function renderPrompt(side = currentFrameSide()) {
    promptSide=side;
    const {kind,title,note,hole} = stationInstruction(side);
    const station = el('station');
    if (station.dataset.state!==kind) station.dataset.state=kind;
    text('guide',title);
    text('guide-note',note);
    el('guide-note').hidden=!note;
    const w = sheet?.workflow;
    el('resume').hidden = kind!=='hold' || !w?.can_resume;
    el('handoff').hidden = kind!=='hold' || w?.phase!=='handoff_hold' || w.auto_handoff;
    el('resume').disabled = el('handoff').disabled = busy || !online;
    focus=hole;
  }
  function renderDetails() {
    if (!el('details').open || !hasWorkpiece()) return;
    const scores = currentDebugFrame();
    const key = JSON.stringify([language,sheet.piece?.id,sheet.piece?.revision,sheet.machine,
      sheet.workflow.approved,debugEnabled,scores?.stream,scores?.seq]);
    if (key === detailsKey) return;
    detailsKey = key;
    el('debug-status').hidden = !debugEnabled;
    if (debugEnabled) {
      const label = sheet.workflow.mode === 'binary_pilot' ?
        tr('单帧分数 · 有 / 无','Frame scores · Present / Absent') :
        tr('试判分数 · 有 / 无','Trial scores · Present / Absent');
      text('debug-status',label + (recording ? tr(' · 回放无实时分数',' · Replay has no live scores') :
        scores ? '' : tr(' · 等待有效分数',' · Waiting for valid scores')));
    }
    const root = el('faces');
    const existing = new Map([...root.querySelectorAll('button')].map(b=>[b.dataset.hole,b]));
    for (const s of ['L','R']) {
      let chips = root.querySelector('[data-side="'+s+'"]');
      if (!chips) {
        const box = document.createElement('section'), title = document.createElement('h3');
        box.className = 'face';
        chips = document.createElement('div'); chips.className = 'chips'; chips.dataset.side = s;
        box.append(title,chips); root.append(box);
      }
      chips.previousElementSibling.textContent = s === 'L' ? tr('左面','Left side') : tr('右面','Right side');
      for (const h of sheet.catalog[s]) {
        let btn = existing.get(h);
        if (!btn) {
          btn = document.createElement('button'); btn.type='button'; btn.dataset.hole = h;
          btn.onclick = () => openHole(h); chips.append(btn);
        }
        const value = state(h);
        btn.className = 'chip '+value; btn.textContent = icons[value]+' '+h;
        let label = h+' '+holeStatus(h);
        if (debugEnabled) {
          const score = scores?.holes[h], line = document.createElement('span');
          line.className = 'chip-score';
          if (Number.isFinite(score?.installed) && Number.isFinite(score?.missing)) {
            const percent = Math.round(score.installed*100);
            line.textContent = percent+'% / '+(100-percent)+'%';
            label += ' · '+tr('有 ','Present ')+percent+'% · '+tr('无 ','Absent ')+(100-percent)+'%';
          } else {
            line.textContent = '—';
          }
          btn.append(line);
          if (score?.review) {
            const review = document.createElement('span');
            review.className = 'chip-review';
            review.textContent = tr('待复看','Review');
            label += ' · '+review.textContent;
            btn.append(review);
          }
        }
        btn.setAttribute('aria-label',label); btn.title = label;
      }
    }
  }
  function currentLiveSample() {
    const sample=sheet?.live_sample, w=sheet?.workflow;
    return online && !document.hidden && sample && performance.now()<liveUntil && w.phase==='inspecting'
      && sample.piece===sheet.piece?.id && sample.stream===w.stream && sample.side===w.active_side
      && sample.active_from===w.active_from && typeof picture!=='undefined' && picture?.stream===sample.stream
      && meta?.side===sample.side && Number(picture.seq)>=Number(sample.seq)
      && performance.now()-lastVideoAt<CAMERA_TIMEOUT_MS ? sample : null;
  }
  function renderLiveFeedback(sample) {
    const line=el('live-feedback');
    line.hidden=!sample;
    if (!sample) return;
    const totals={installed:0,missing:0,unclear:0};
    for (const value of Object.values(sample.holes)) totals[value]++;
    const {installed,missing,unclear}=totals;
    text('live-feedback',tr(`首帧试判 · 可能已装 ${installed} · 可能缺装 ${missing} · 待复看 ${unclear} · 多帧确认中`,
      `Live preview · ${installed} likely installed · ${missing} possibly missing · ${unclear} unclear · Confirming across frames`));
  }
  function updatePhoto() {
    if (!viewing) return;
    if (!hasWorkpiece() || sheet.piece.id !== viewing.piece || sheet.workflow.mode !== viewing.mode) {
      viewing = null;
      el('photo').removeAttribute('src'); el('evidence').hidden = true;
      el('detail').close();
      return;
    }
    const h = viewing.hole, manual = sheet.manual?.[h];
    const decision = manual ? null : sheet.machine[h], row = manual || reviewPhoto(h);
    const reset = el('recheck');
    reset.hidden = recording || state(h)!=='installed' || !['inspecting','passed'].includes(sheet.workflow.phase);
    reset.disabled = busy || !online || sheet.workflow.recording_paused;
    el('confirm-installed').hidden = !canConfirm(h);
    viewing.archive = null;
    text('hole-title',describe(h));
    const verdict = sheet.workflow.mode === 'binary_pilot' && state(h)==='unclear' ? tr('待复看','Needs recheck') : holeStatus(h);
    const reason = decision?.reason;
    text('hole-status',[verdict, reason && tr(reason,reasons.get(reason) || 'Check the evidence photo.')].filter(Boolean).join(' · '));
    el('evidence').hidden = !row?.photo;
    if (row?.photo) {
      const params = new URLSearchParams({piece:viewing.piece,hole:h,photo:row.photo});
      if (viewing.mode) params.set('mode',viewing.mode);
      const url = '/api/inspection/photo?'+params;
      const src = recording ? recording.photo(url) : url;
      const img=el('photo');
      if (img.getAttribute('src') !== src) img.src = src;
      if (canConfirm(h) && row.photo > (sheet.photo_floors?.[h] || 0) && img.complete && img.naturalWidth
          && img.currentSrc===new URL(src,location.href).href) {
        viewing.archive={hole_version:sheet.hole_versions[h], evidence:{kind:'photo',photo:row.photo}};
      }
      const score = Number.isFinite(decision?.confidence) ? tr(' · 置信度 ', ' · Confidence ')+(100*decision.confidence).toFixed(1)+'%' : '';
      const frameLabel = manual ? tr('人工确认时的参考帧 #','Reference frame at confirmation #') :
        row.photo <= (sheet.photo_floors?.[h] || 0) ? tr('上次证据原帧 #','Previous evidence frame #') :
        row === decision ? tr('机器判定原帧 #','Classification frame #') : tr('孔位照片原帧 #','Photo capture frame #');
      text('frame',frameLabel+row.frame+score);
    } else el('photo').removeAttribute('src');
    el('confirm-installed').disabled = busy || !viewing.archive;
  }
  el('photo').addEventListener('load',updatePhoto);
  function openHole(hole) {
    if (!hasWorkpiece()) return;
    viewing = {piece:sheet.piece.id,mode:sheet.workflow.mode,hole}; updatePhoto(); el('detail').showModal();
  }
  function renderTrialReset() {
    const available = !recording && sheet?.workflow.mode === 'binary_pilot' && Boolean(sheet.piece);
    el('trial-reset-tools').hidden = !available;
    el('trial-reset-open').hidden = resetTarget !== null;
    el('trial-reset-confirm').hidden = resetTarget === null;
    el('trial-reset-open').disabled = el('trial-reset-submit').disabled = !online || busy;
  }
  function render() {
    const {piece,workflow:w,catalog} = sheet;
    const active=hasWorkpiece();
    const all=[...catalog.L,...catalog.R];
    const yes=Object.fromEntries(['L','R'].map(s=>[s,active ? catalog[s].filter(h=>state(h)==='installed').length : 0]));
    counts={all,yes,photographed:active ? all.filter(h=>piece.holes[h]?.photo || sheet.machine[h]?.photo).length : 0};
    const pilot=w.mode==='binary_pilot';
    el('station-mode').hidden=!pilot && !w.trial;
    text('station-mode',pilot ? tr('试运行','Trial') : w.trial ? tr('实物验收','Validation') : '');
    el('details-empty').hidden=active;
    el('piece-details').hidden=!active;
    text('piece-name',active ? tr('工件 #','Workpiece #')+piece.id : '');
    const manualCount=Object.keys(sheet.manual || {}).length;
    text('metric-label',manualCount ? tr('已确认有螺丝 · 人工 '+manualCount,'Confirmed · '+manualCount+' by operator') :
      pilot ? tr('模型判为已装','Classified as installed') : tr('机器已确认有螺丝','Machine confirmed'));
    text('qualification',pilot ? tr('试检记录 · 左面 26 孔，右面 27 孔','Trial record · 26 left holes, 27 right holes') :
      tr('已通过逐孔实物验收 ','Holes physically validated ')+w.approved.length+'/53');
    text('total',active ? String(yes.L+yes.R) : '—');
    for (const [side,id] of [['L','left'],['R','right']]) {
      text(id+'-value',active ? yes[side]+' / '+catalog[side].length : '—');
      el(id).value=yes[side];
    }
    if (!active && el('faces').childElementCount) { el('faces').replaceChildren(); detailsKey=''; }
    paint(); renderPrompt();
    renderDetails(); updatePhoto(); renderTrialReset();
  }
  const originalPaint = paint;
  const GUIDE_HOLD_MS = 950;
  let linkGeometry, pinned = '', reviewNode = null;
  const wideLayout = matchMedia('(min-width: 1001px)');
  document.documentElement.dataset.zoomMode = 'one';

  function zoomVerdict(id) {
    return state(id) === 'missing' ? 'missing' : state(id) === 'installed' ? 'installed' : 'unclear';
  }

  function drawZoomConnection(item, anchor, held) {
    const horizontal = wideLayout.matches;
    if (!linkGeometry) {
      const station = el('station').getBoundingClientRect();
      const camera = el('camera').getBoundingClientRect();
      const lens = item.lens.getBoundingClientRect();
      const summary = el('inspection-summary').getBoundingClientRect();
      const top = Math.max(lens.top,summary.top), bottom = Math.min(lens.bottom,summary.bottom);
      if ((!horizontal && document.documentElement.dataset.stationView==='holes')
          || !camera.width || !lens.width || (horizontal && bottom<=top)) return false;
      linkGeometry = {
        left:camera.left-station.left, top:camera.top-station.top, width:camera.width, height:camera.height,
        targetX:(horizontal ? lens.left : lens.left+lens.width/2)-station.left,
        targetY:(horizontal ? (top+bottom)/2 : lens.top)-station.top,
      };
    }
    const {left,top,width,height,targetX,targetY} = linkGeometry;
    const x = left+(anchor.x+.5)*width/anchor.width;
    const y = top+(anchor.y+.5)*height/anchor.height;
    const elbowX = horizontal ? (left+width+targetX)/2 : targetX;
    const elbowY = horizontal ? targetY : (top+height+targetY)/2;
    const angle = Math.atan2(elbowY-y,elbowX-x);
    const end = horizontal ? 'H '+targetX.toFixed(1) : 'V '+targetY.toFixed(1);
    const path = `M ${(x+8*Math.cos(angle)).toFixed(1)} ${(y+8*Math.sin(angle)).toFixed(1)} L ${elbowX.toFixed(1)} ${elbowY.toFixed(1)} ${end}`;
    if (item.link.getAttribute('d')!==path) item.link.setAttribute('d',path);
    item.link.toggleAttribute('data-held',held);
    return true;
  }

  function renderReviewLink(item, hole, workflow, inView, now) {
    const side = hole[0];
    const exact = inView && picture && exactDetection(picture);
    const boundary = workflow.face?.since ?? workflow.active_from;
    const inScope = inView && picture?.stream===workflow.stream
      && (!workflow.active_side || workflow.active_side===side)
      && (!workflow.face || workflow.face.side===side)
      && Number.isFinite(boundary) && Number(picture.arrival)>=boundary
      && (!['L','R'].includes(exact?.side) || exact.side===side);
    if (!inScope) {
      item.anchor=null;
      item.pendingPoint=null;
      el('zoom-links').toggleAttribute('hidden',true);
      return;
    }
    const point = meta?.seq===picture.seq && meta.side===side ? meta.points.find(p=>p.id===hole) : null;
    if (point && item.pointSeq!==picture.seq) {
      item.pointSeq=picture.seq;
      // After a genuine loss, require two agreeing exposures before restoring
      // the pointer. Brief packet gaps keep the existing SVG path in place.
      const pending = item.pendingPoint;
      if (!item.guideLost || (pending && now-pending.at<450
          && Math.hypot(point.x-pending.x,point.y-pending.y)<18)) {
        item.anchor={x:point.x,y:point.y,width:meta.width,height:meta.height,verifiedAt:now,
          patch:references.get(hole)?.patch};
        item.guideLost=false;
        item.pendingPoint=null;
      } else {
        item.pendingPoint={x:point.x,y:point.y,at:now};
      }
    }
    const anchor=item.anchor;
    if (anchor && !point && item.checkedSeq!==picture.seq) {
      item.checkedSeq=picture.seq;
      if (sameHole(anchor.patch,samplePatch(anchor))) anchor.verifiedAt=now;
    }
    if (anchor && now-anchor.verifiedAt>GUIDE_HOLD_MS) {
      item.anchor=null;
      item.guideLost=true;
      item.pendingPoint=null;
    }
    const visible=item.loaded && item.anchor && drawZoomConnection(item,item.anchor,now-item.anchor.verifiedAt>350);
    el('zoom-links').toggleAttribute('hidden',!visible);
  }

  function disposeReviewImages(item) {
    item.request?.abort();
    if (item.url) URL.revokeObjectURL(item.url);
  }

  async function refreshReviewImage(item, task) {
    const request = new AbortController();
    item.request = request;
    const requestedAt = performance.now();
    let url;
    try {
      const path = '/api/inspection/review-image?view=pair&id='+encodeURIComponent(task.snapshot);
      const response = await fetch(path,{cache:'no-store',signal:AbortSignal.any([request.signal,AbortSignal.timeout(1600)])});
      if (!response.ok) throw Error('review image');
      const remaining = Number(response.headers.get('X-Review-Remaining-Ms'));
      const data = await response.arrayBuffer();
      const cropLength = new DataView(data).getUint32(0);
      if (!cropLength || 4+cropLength >= data.byteLength) throw Error('review image sizes');
      const crop=new Image();
      url=URL.createObjectURL(new Blob([data.slice(4,4+cropLength)],{type:'image/png'}));
      crop.src=url;
      await crop.decode();
      const current = sheet?.workflow.review;
      if (request.signal.aborted || reviewNode!==item || current?.id!==task.id ||
          (current.generation ?? 0)!==item.generation || item.generation!==(task.generation ?? 0) ||
          (item.loadedGeneration===item.generation && Number(item.fig.dataset.frame)>=task.frame)) return;
      crop.className=item.lens.className;
      item.lens.replaceWith(crop);
      if (!item.loaded) linkGeometry=null;
      item.lens=crop;
      if (item.url) URL.revokeObjectURL(item.url);
      item.url=url;
      url=null;
      item.loaded=task.snapshot;
      item.loadedGeneration=item.generation;
      item.loadedAt=performance.now();
      item.validUntil=requestedAt+Math.max(0,remaining-250);
      item.fig.dataset.frame=task.frame;
    } catch {
      if (!request.signal.aborted) item.retryAt=performance.now()+160;
    } finally {
      if (url) URL.revokeObjectURL(url);
      if (item.request===request) item.request=null;
      if (reviewNode===item) renderZoom();
    }
  }

  function renderZoom() {
    const w = sheet?.workflow;
    const task = w?.review;
    const hasTask = task && ['inspecting','passed'].includes(w.phase);
    const rail = el('bubble-rail');
    el('zoom-work').hidden = rail.hidden = !hasTask;
    if (!hasTask) {
      if (reviewNode) {
        disposeReviewImages(reviewNode);
        reviewNode.link.remove();
        rail.replaceChildren();
        reviewNode = null;
      }
      el('zoom-links').toggleAttribute('hidden',true);
      pinned = zoomSubject = '';
      return;
    }
    const id = pinned = zoomSubject = task.hole;
    if (reviewNode?.id !== task.id) {
      if (reviewNode) {
        disposeReviewImages(reviewNode);
        reviewNode.link.remove();
      }
      const fig = document.createElement('figure');
      const heading = document.createElement('figcaption');
      const image = document.createElement('div');
      const lens = document.createElement('img');
      const note = document.createElement('p');
      const confirm = document.createElement('button');
      const retake = document.createElement('button');
      const next = document.createElement('button');
      const controls = document.createElement('div');
      const link = document.createElementNS('http://www.w3.org/2000/svg','path');
      fig.className = 'zoom-bubble'; fig.dataset.hole = id;
      image.className = 'zoom-image'; lens.className = 'review-lens';
      confirm.className = 'confirm-installed'; note.className = 'review-note'; controls.className = 'review-controls';
      heading.textContent = id;
      for (const button of [confirm,retake,next]) button.type = 'button';
      image.append(lens); controls.append(retake,next);
      fig.append(image,heading,note,confirm,controls); rail.replaceChildren(fig);
      link.dataset.hole = id; el('zoom-links').append(link);
      const item = {id:task.id,fig,lens,link,note,confirm,retake,next,loaded:'',generation:task.generation ?? 0};
      confirm.onclick = () => {
        const current = sheet.workflow.review;
        if (item !== reviewNode || current?.id !== task.id || item.confirm.disabled ||
            !item.loaded || item.loadedGeneration!==(current.generation ?? 0) || performance.now()>=item.validUntil) return;
        action('confirm_installed',id,{hole_version:'review/'+item.loaded,
          evidence:{kind:'review_snapshot',task:task.id,snapshot:item.loaded}});
      };
      retake.onclick = () => action('retake_review',undefined,{task:task.id,snapshot:item.loaded});
      next.onclick = () => action('next_review',undefined,{task:task.id});
      reviewNode=item;
      linkGeometry=null;
    }
    const item = reviewNode;
    const verdict = zoomVerdict(id);
    item.fig.dataset.state = item.link.dataset.state = verdict;
    const generation = task.generation ?? 0;
    if (generation > item.generation) {
      item.generation=generation;
      item.request?.abort();
      item.request=null;
      item.retryAt=0;
    }
    const now = performance.now();
    if (generation===item.generation && task.snapshot && !item.request
        && (item.loadedGeneration!==generation || Number(item.fig.dataset.frame)<task.frame)
        && now>=(item.retryAt || 0)) {
      void refreshReviewImage(item,task);
    }
    const ready = Boolean(task.snapshot && item.loaded && generation===item.loadedGeneration &&
                          now<item.validUntil);
    const inView = online && cameraSource()===w.stream && !document.hidden && !w.recording_paused;
    const enabled = inView && w.phase==='inspecting';
    const live = inView && ready && task.live && now-item.loadedAt<650;
    item.fig.dataset.tracking = live ? 'live' : item.loaded ? 'held' : 'waiting';
    item.lens.hidden = !item.loaded;
    item.lens.alt = tr('孔口近照 ','Hole close-up ')+id;
    const note = task.installed ? tr('已确认安装','Installation confirmed') : live
      ? tr('实时跟随 '+id,'Live '+id) : item.loaded
      ? tr('保留上一张画面，对准后自动更新','Last verified view. Reposition to resume live updates.')
      : tr('请让孔口朝向镜头，避开反光','Face the hole toward the camera and avoid reflections');
    if (item.note.textContent!==note) item.note.textContent=note;
    item.confirm.hidden = task.installed;
    item.confirm.disabled = busy || !enabled || !ready;
    const label = tr('确认已安装','Confirm installed');
    if (item.confirm.textContent!==label) item.confirm.textContent=label;
    if (item.confirm.getAttribute('aria-label') !== label+' · '+id) item.confirm.setAttribute('aria-label',label+' · '+id);
    const retake = tr('重拍近照','Retake photo'), next = tr('下一孔','Next hole');
    if (item.retake.textContent !== retake) item.retake.textContent=retake;
    if (item.next.textContent !== next) item.next.textContent=next;
    item.retake.hidden = !ready || task.installed;
    item.next.hidden = !task.next;
    item.retake.disabled = item.next.disabled = busy || !enabled;
    renderReviewLink(item,id,w,inView,now);
  }

  const zoomResize = new ResizeObserver(() => {linkGeometry=null; renderZoom();});
  for (const id of ['station','camera','bubble-rail','inspection-summary']) zoomResize.observe(el(id));
  el('inspection-summary').addEventListener('scroll',() => {linkGeometry=null; renderZoom();},{passive:true});
  new MutationObserver(() => {syncCamera();}).observe(el('cam'),{attributes:true,attributeFilter:['data-seq','data-stalled']});
  document.addEventListener('visibilitychange',() => {syncCamera(); renderZoom(); renderPrompt();});
  function inspectionMarkerColor(hole, side) {
    if (hole[0]!==side) return '#ffe780';
    const status = state(hole);
    if (status === 'missing') return '#ff9c8c';
    if (status === 'installed') return '#98e9ab';
    return '#ffe780';
  }
  paint = function() {
    renderZoom();
    expireDebugFrame();
    const side=currentFrameSide();
    if (side!==promptSide) renderPrompt(side);
    const focused = pinned || focus;

    const sample=currentLiveSample();
    renderLiveFeedback(sample);
    const w=sheet?.workflow;
    // The preview renderer has already checked retained markers on this image.
    // A brief pairing gap can preserve their colors, while turn/pass still uses currentFrameSide().
    const face = w?.face;
    const trackedSide = ['inspecting','passed'].includes(w?.phase) && !w.recording_paused && face
      && cameraStream===w.stream && picture?.stream===w.stream && picture?.seq===meta?.seq
      && Number(picture.arrival)>=face.since && meta?.side===face.side
      && (!exactDetection(picture) || ['U',face.side].includes(exactDetection(picture).side))
      ? face.side : null;
    const markerSide = side || trackedSide;
    const timing = window.soarmFieldTiming;
    if (timing) {
      const stable = {};
      originalPaint(h=>{
        const color = inspectionMarkerColor(h,markerSide);
        if (side && (color==='#98e9ab' || color==='#ff9c8c')) stable[h]=state(h);
        return color;
      },focused);
      timing.draw(sheet,side,typeof picture==='undefined' ? null : picture,counts,stable);
    } else {
      originalPaint(h=>inspectionMarkerColor(h,markerSide),focused);
    }
    if (eventSource?.readyState!==1 && entryInView() && pollDue-performance.now()>150) schedulePoll(150);
  };
  const holeIdsOption = el('show-hole-ids');
  const holeIdsKey = 'soarm.inspection.showHoleIds';
  try { holeIdsOption.checked = localStorage.getItem(holeIdsKey) !== 'false'; } catch {}
  function updateHoleIds() {
    document.documentElement.dataset.holeIds = holeIdsOption.checked ? 'shown' : 'hidden';
    paint();
  }
  holeIdsOption.addEventListener('change', () => {
    try { localStorage.setItem(holeIdsKey, String(holeIdsOption.checked)); } catch {}
    updateHoleIds();
  });
  el('settings-open').onclick=()=>el('settings').showModal();
  el('settings-close').onclick=()=>el('settings').close();
  el('settings').onclose=()=>{
    resetTarget=null;
    renderTrialReset();
    el('settings-open').focus();
  };
  el('trial-reset-open').onclick=()=>{
    resetTarget=sheet.piece.id;
    showError('');
    renderTrialReset();
    el('trial-reset-cancel').focus();
  };
  el('trial-reset-cancel').onclick=()=>{
    resetTarget=null;
    showError('');
    renderTrialReset();
    el('trial-reset-open').focus();
  };
  el('trial-reset-submit').onclick=async()=>{
    if (resetTarget===null || sheet?.piece?.id!==resetTarget || sheet.workflow.mode!=='binary_pilot') {
      resetTarget=null;
      showError('本台记录已结束或已换台，请核对当前工件。');
      renderTrialReset();
      return;
    }
    el('settings').close();
    await action('trial_reset');
  };
  function switchView(view) {
    document.documentElement.dataset.stationView=view;
    for (const name of ['camera','holes']) el('view-'+name).setAttribute('aria-pressed',String(name===view));
    if (!wideLayout.matches) el('details').open=view==='holes';
    refreshZoomGeometry();
  }
  el('details').ontoggle=()=>{
    if (!wideLayout.matches) {
      const view=el('details').open ? 'holes' : 'camera';
      if (document.documentElement.dataset.stationView!==view) switchView(view);
    }
    renderDetails();
    refreshZoomGeometry();
  };
  el('view-camera').onclick=()=>switchView('camera');
  el('view-holes').onclick=()=>switchView('holes');
  const debugOption=el('settings-debug'), refreshOption=el('settings-refresh');
  const refreshIntervals=['500','1000','2000'];
  let debugEnabled=preference('debug')==='true';
  let debugInterval=refreshIntervals.includes(preference('debugInterval')) ? Number(preference('debugInterval')) : 500;
  let debugFrame=null, debugUntil=0, debugTimer, debugExpiry, debugRequest;
  function debugContext() {
    const w=sheet?.workflow;
    return online && !document.hidden && sheet?.piece && ['inspecting','passed'].includes(w.phase)
      && meta?.side && meta.side===w.active_side
      && picture?.stream===w.stream && performance.now()-lastVideoAt<CAMERA_TIMEOUT_MS
      ? [sheet.piece.id,w.stream,w.active_side,w.active_from] : null;
  }
  function currentDebugFrame() {
    if (!debugEnabled || !debugFrame || performance.now()>=debugUntil) return null;
    const context=debugContext();
    return context && debugFrame.piece===context[0] && debugFrame.stream===context[1] &&
      debugFrame.side===context[2] && debugFrame.active_from===context[3] ? debugFrame : null;
  }
  function expireDebugFrame() {
    if (debugFrame && !currentDebugFrame()) {
      debugFrame=null;
      renderDetails();
    }
  }
  async function pollDebug() {
    const controller=new AbortController();
    debugRequest=controller;
    const started=performance.now(), context=debugContext();
    try {
      if (!context) return;
      const response=await fetch('/api/inspection/debug',{cache:'no-store',
        signal:AbortSignal.any([controller.signal,AbortSignal.timeout(2200)])});
      if (!response.ok) throw Error();
      const sample=await response.json();
      if (debugRequest!==controller) return;
      debugFrame=sample.seq ? sample : null;
      debugUntil=started+2500-(sample.age_ms ?? 0);
      clearTimeout(debugExpiry);
      if (debugFrame && currentDebugFrame()) {
        debugExpiry=setTimeout(expireDebugFrame,Math.max(1,debugUntil-performance.now())+1);
      } else debugFrame=null;
      renderDetails();
    } catch {
      if (debugRequest===controller) {
        debugFrame=null;
        renderDetails();
      }
    } finally {
      if (debugRequest===controller) {
        debugRequest=null;
        debugTimer=setTimeout(pollDebug,Math.max(0,debugInterval-(performance.now()-started)));
      }
    }
  }
  function syncDebug() {
    debugOption.checked=debugEnabled;
    refreshOption.value=String(debugInterval);
    refreshOption.disabled=!debugEnabled;
    document.documentElement.dataset.debug=String(debugEnabled);
    debugRequest?.abort();
    debugRequest=null;
    clearTimeout(debugTimer);
    clearTimeout(debugExpiry);
    debugFrame=null;
    renderDetails();
    if (debugEnabled && !recording && !document.hidden) pollDebug();
  }
  debugOption.onchange=()=>{
    debugEnabled=debugOption.checked;
    if (debugEnabled) el('details').open=true;
    savePreference('debug',String(debugEnabled));
    syncDebug();
  };
  refreshOption.onchange=()=>{
    debugInterval=Number(refreshOption.value);
    savePreference('debugInterval',debugInterval);
    syncDebug();
  };
  document.addEventListener('visibilitychange',syncDebug);
  syncDebug();
  updateHoleIds();
  async function get(options) {
    const requested=performance.now();
    let data;
    if (recording) {
      data = recording.read(options);
    } else {
      const res=await fetch('/api/inspection'+(window.soarmFieldTiming && !options ? '?timing=1' : ''),{cache:'no-store',signal:AbortSignal.timeout(3600),...options});
      data=await res.json();
      if (requested < lastSheetRequest) return;
      if (!res.ok || !data.workflow) throw Error(data.error || '工位记录暂不可用');
      if (sheet?.workflow.mode === data.workflow.mode && sheet?.piece && data.piece && (data.piece.id<sheet.piece.id ||
          (data.piece.id===sheet.piece.id && data.piece.revision<sheet.piece.revision))) return;
    }
    applySheet(data,requested,options);
  }
  function applySheet(data,requested,options) {
    lastSheetRequest=requested;
    clearTimeout(statusExpiry);
    if (!recording && ['inspecting','passed'].includes(data.workflow.phase))
      statusExpiry=setTimeout(renderPrompt,Math.max(1,requested+RESULT_FRESH_MS-performance.now()+1));
    if (!online || options?.method === 'POST') showError('');
    liveUntil=requested+1500-(data.live_sample?.age_ms ?? 1500);
    sheet=data; online=true; expireDebugFrame(); render();
  }
  function showError(message) {
    errorMessage = message;
    el('error').hidden = !message;
    el('detail-error').hidden = !message;
    el('settings-error').hidden = !message;
    if (message) {
      const translated = tr(message,errors.get(message) || 'Check the station connection and try again.');
      text('error',translated); text('detail-error',translated); text('settings-error',translated);
    }
  }
  function offline(message) {
    online=false; focus=''; el('handoff').hidden=true; el('resume').hidden=true; renderZoom(); expireDebugFrame();
    renderLiveFeedback(null);
    if (viewing && sheet) updatePhoto();
    renderTrialReset();
    renderPrompt(); showError(message);
  }
  async function action(name,hole,proof={}) {
    if (busy || !online || !sheet?.piece) return;
    showError('');
    busy=true;
    render();
    try {
      await get({method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({
        action:name,piece:sheet.piece.id,mode:sheet.workflow.mode,revision:sheet.piece.revision,hole,...proof
      })});
      if (name==='recheck_hole' && el('detail').open) el('detail').close();
      return true;
    } catch(e) {
      try { await get(); showError(e.message); }
      catch { offline(e.message); }
    } finally {
      busy=false; if (sheet) render();
      if (!recording) void get().catch(() => {});
    }
  }
  el('handoff').onclick=()=>action('confirm_changeover');
  el('resume').onclick=()=>action('confirm_same_piece');
  el('confirm-installed').onclick=()=>{if (viewing?.archive && viewing.piece===sheet?.piece?.id && canConfirm(viewing.hole))
    action('confirm_installed',viewing.hole,viewing.archive);};
  el('recheck').onclick=()=>{if (viewing?.piece===sheet?.piece?.id)
    action('recheck_hole',viewing.hole,{hole_version:sheet.hole_versions?.[viewing.hole]});};
  el('close').onclick=()=>el('detail').close();
  el('detail').onclose=()=>{
    if (el('detail').open) return;
    viewing=null;
    el('photo').removeAttribute('src');
    el('evidence').hidden=true;
  };
  const cameraStrings = new Map([
    ['正在连接相机','Connecting to camera'], ['相机连接中','Connecting to camera'],
    ['右侧','Right side'], ['左侧','Left side'], ['正在核对孔位','Checking hole locations'],
    ['左面回放','Left-side replay'], ['右面回放','Right-side replay'], ['空台回放','Empty station replay'],
  ]);
  let cameraText = el('side').textContent;
  const writePreviewText = setText;
  function cameraLabel(value) {
    if (language !== 'en') return value;
    return cameraStrings.get(value) ?? value;
  }
  setText = function(id, value) {
    if (id === 'side') {
      cameraText = value;
      value = cameraLabel(value);
    }
    writePreviewText(id,value);
  };
  const languageButtons = document.querySelectorAll('[data-language]');
  function renderLanguage() {
    document.documentElement.lang = language;
    for (const {node,attribute,zh,en} of translations) {
      if (attribute === 'textContent') node.textContent = tr(zh,en);
      else node.setAttribute(attribute,tr(zh,en));
    }
    for (const button of languageButtons) button.setAttribute('aria-pressed',String(button.dataset.language === language));
    text('side',cameraLabel(cameraText));
    if (sheet) render();
    else renderPrompt();
    renderConnection();
    if (online) showError(errorMessage);
    else if (errorMessage) offline(errorMessage);

  }
  for (const button of languageButtons) button.addEventListener('click',() => {
    if (button.dataset.language === language) return;
    language = button.dataset.language;
    try { localStorage.setItem(languageKey,language); } catch {}
    renderLanguage();
  });
  renderLanguage();
  if (recording) recording.onChange = () => get();
  function entryInView() {
    const side=typeof meta!=='undefined' ? meta?.side : null;
    const w=sheet?.workflow;
    if (recording || document.hidden || !w || (side!=='L' && side!=='R')) return false;
    return w.phase==='trial_ready' || (w.mode==='binary_pilot' && w.phase==='inspecting' && w.active_side===side
      && !sheet.live_sample && !Object.entries(sheet.machine).some(([h,row])=>
        h[0]===side && (row.state==='installed' || row.state==='missing')));
  }
  function activeFaceUnfinished() {
    const w=sheet?.workflow, side=w?.active_side;
    return !document.hidden && online && w?.phase==='inspecting' && !w.recording_paused && cameraStream
      && (side==='L'||side==='R') && counts?.yes[side]<sheet.catalog[side].length;
  }
  function schedulePoll(delay) {
    clearTimeout(pollTimer);
    pollDue=performance.now()+delay;
    pollTimer=setTimeout(poll,delay);
  }
  async function poll() {
    pollDue=0;
    try {if (!busy) await get();} catch(e){offline(e.message);}
    if (!recording && eventSource?.readyState!==1) schedulePoll(entryInView() || activeFaceUnfinished() ? 150 : 550);
  }
  if (!recording && typeof EventSource !== 'undefined') {
    const source = eventSource = new EventSource('/api/inspection/events'+(window.soarmFieldTiming?'?timing=1':''));
    source.onmessage = event => {
      if (busy) return;
      const data = JSON.parse(event.data);
      if (sheet?.piece && data.piece && (data.piece.id<sheet.piece.id ||
          (data.piece.id===sheet.piece.id && data.piece.revision<sheet.piece.revision))) return;
      applySheet(data,performance.now());
    };
    source.addEventListener('heartbeat', () => {
      if (online && !busy) {
        lastSheetRequest=performance.now();
        if (['inspecting','passed'].includes(sheet.workflow.phase)) renderPrompt();
      }
    });
    source.onopen = () => {clearTimeout(pollTimer); pollDue=0;};
    source.onerror = () => {if (!pollDue) schedulePoll(100);};
  }
  poll();
})();
