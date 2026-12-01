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
    unseen: ['未拍到', 'Not captured'],
    seen: ['待机器判定', 'Awaiting classification'],
    unclear: ['看不清', 'Unclear'],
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
  const icons = {unseen:'○',seen:'●',unclear:'?',installed:'✓',missing:'×'};
  let sheet, focus = '', viewing = null, online = false, busy = false, detailsKey = '', errorMessage = '';
  let resetTarget = null;
  let pollTimer, pollDue = 0;
  let liveUntil = 0, cameraStream = null, cameraChangedAt = 0, lastSheetRequest = -1;
  let statusExpiry, counts = null, zoomSubject = '', promptSide = null;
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
    return detection && detection.side!==side ? null : side;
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
    if (emptyPhases.has(phase)) return message('ready', tr('从右侧取一台','Take an arm from the right'), tr('放到中央','Place it in the center'));
    if (w.can_resume) return message('hold', tr('请核对是不是同一台','Check that this is the same arm'), tr('确认后继续本台检查','Resume once the arm is verified'));
    if (phase === 'handoff_hold') {
      if (w.auto_handoff) return message('ready', tr('请将下一台放稳','Set the next arm in place'), tr('放在中央，自动开始检查','Inspection starts automatically in the center'));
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
    const heldOnSide = zoomSubject && zoomSubject[0]===w.active_side && zoomVerdict(zoomSubject);
    const side = frameSide || (heldOnSide ? w.active_side : null);
    if (!side) return message('align', w.active_side ? tr('正在识别检查面','Locating the side in view') :
      tr('请将任一面朝向相机','Face either side toward the camera'));
    const holes = sheet.catalog[side];
    const remaining = holes.filter(h=>state(h)!=='installed');
    const progress = yes[side]+' / '+holes.length;
    if (frameSide && !remaining.length) {
      if (!freshResult) return message('hold', tr('正在核对本面结果','Verifying this side'));
      const next = side==='L' ? 'R' : 'L';
      return message('turn', tr('请翻到'+faceName(next),'Turn to the '+faceName(next)),
        tr(faceName(side)+' '+progress+' 孔已确认', (side==='L'?'Left':'Right')+' side · '+progress+' confirmed'));
    }

    const visible = new Set(frameSide ? meta?.points?.map(p=>p.id) : []);
    const nearest = ids => ids.find(h=>visible.has(h)) || ids[0];
    const missing = remaining.filter(h=>state(h)==='missing');
    const unclear = remaining.filter(h=>needsReview(h) && (pilot || w.approved.includes(h)));
    const guidance = activeGuidance(frameSide);
    const hole = (missing.includes(zoomSubject) ? zoomSubject : nearest(missing)) ||
      (remaining.includes(zoomSubject) ? zoomSubject : '') || guidance?.hole || nearest(unclear);
    if (hole) {
      const absent = state(hole)==='missing';
      const title = hole+' '+(absent ? (pilot ? tr('可能缺螺丝','may be missing a screw') : tr('缺螺丝','is missing a screw')) : tr('看不清','needs a clearer view'));
      let note = absent ? tr('请核对，补装后自动复检','Check the hole. It will be rechecked after fitting.') : tr('请调整角度，让孔口朝向相机','Tilt the hole toward the camera');
      if (hole!==zoomSubject && visible.size && !visible.has(hole)) note=tr('请让这个孔进入画面','Bring this hole into view');
      if (!absent && guidance?.hole===hole) note=guidanceAction(guidance.reason);
      return message(absent?'missing':'review',title,note,hole);
    }
    const note = tr('本面已确认 ','Confirmed on this side · ')+progress;
    if (remaining.length===1 && !visible.has(remaining[0])) {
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
  let zoomMode = preference('zoom') === 'all' ? 'all' : 'one', pinned = '', zoomPiece = '', zoomPage = 0;
  const scaleOptions = ['1','1.5','2'];
  let zoomScale = scaleOptions.includes(preference('scale')) ? Number(preference('scale')) : 1;
  const bubbles = new Map();
  const zoomSamples = new Map();
  const ZOOM_EVIDENCE_MS = 4200, ZOOM_SETTLE_MS = 120, ZOOM_MOVEMENT_PX = 4;
  const ZOOM_DROPOUT_MS = 240;
  let zoomOrder = [], zoomHoldTimer, previewMoved = false;
  const wideLayout = matchMedia('(min-width: 1001px)');
  let linkGeometry = null, linkLayout = '';
  function zoomChoice(mode, save) {
    if (zoomMode !== mode) { zoomPage = 0; pinned = ''; }
    zoomMode = mode;
    document.documentElement.dataset.zoomMode=mode;
    el('zoom-one').setAttribute('aria-pressed', String(mode === 'one'));
    el('zoom-all').setAttribute('aria-pressed', String(mode === 'all'));
    el('settings-zoom').value = mode;
    if (save) savePreference('zoom', mode);
    renderZoom();
  }
  function zoomBubble(id) {
    if (bubbles.has(id)) return bubbles.get(id);
    const fig = document.createElement('figure'), lens = document.createElement('canvas');
    const image = document.createElement('div'), note = document.createElement('span');
    const caption = document.createElement('figcaption');
    const label = document.createElement('span'), index = document.createElement('span');
    const pin = document.createElement('span'), confirm = document.createElement('button');
    const link = document.createElementNS('http://www.w3.org/2000/svg','path');
    fig.className = 'zoom-bubble'; fig.dataset.hole = id;
    image.className = 'zoom-image'; note.className = 'zoom-track-note'; note.hidden = true;
    pin.className = 'zoom-pin'; pin.dataset.hole = id;
    index.className = 'zoom-index';
    link.dataset.hole = id;
    lens.width = 300; lens.height = 200; lens.setAttribute('aria-hidden','true');
    confirm.type = 'button'; confirm.className = 'confirm-installed';
    confirm.onclick = () => {
      const item=bubbles.get(id);
      const proof=item?.fig===fig ? zoomProof(id,item,performance.now()) : null;
      if (proof && canConfirm(id)) action('confirm_installed',id,proof);
    };
    image.append(lens,note);
    caption.append(index,label);
    fig.append(image,caption,confirm);
    el('zoom-pins').append(pin);
    el('zoom-links').append(link);
    const item = {fig,lens,note,label,index,pin,link,confirm,ctx:lens.getContext('2d')};
    bubbles.set(id,item); return item;
  }
  function drawZoomConnections(shown) {
    const layout = [zoomMode,language,...shown.map(({p,verdict})=>p.id+verdict)].join('/');
    if (layout !== linkLayout) { linkGeometry = null; linkLayout = layout; }
    const horizontal = wideLayout.matches;
    if (!shown.length || (!horizontal && document.documentElement.dataset.stationView==='holes')) return;
    if (!linkGeometry) {
      const station = el('station').getBoundingClientRect();
      const camera = el('camera').getBoundingClientRect();
      const summary = el('inspection-summary').getBoundingClientRect();
      const targets = new Map(shown.map(({p})=>{
        const lens = bubbles.get(p.id).lens.getBoundingClientRect();
        if (!horizontal) return [p.id,lens.width ? {x:lens.left+lens.width/2-station.left,y:lens.top-station.top} : null];
        const top = Math.max(lens.top, summary.top), bottom = Math.min(lens.bottom, summary.bottom);
        return [p.id,bottom > top ? {x:lens.left-station.left, y:(top+bottom)/2-station.top} : null];
      }));
      linkGeometry = {x:camera.left-station.left,y:camera.top-station.top,width:camera.width,height:camera.height,targets};
    }
    const frame = linkGeometry;
    for (const {p} of shown) {
      const {link} = bubbles.get(p.id), target = frame.targets.get(p.id);
      if (!target) { link.removeAttribute('d'); continue; }
      const x = frame.x+(p.x+.5)*frame.width/meta.width;
      const y = frame.y+(p.y+.5)*frame.height/meta.height;
      const {x:targetX,y:targetY} = target;
      const gapX = horizontal ? (frame.x+frame.width+targetX)/2 : targetX;
      const gapY = horizontal ? targetY : (frame.y+frame.height+targetY)/2;
      const angle = Math.atan2(gapY-y,gapX-x);
      const startX = x+8*Math.cos(angle), startY = y+8*Math.sin(angle);
      const end = horizontal ? 'H '+targetX.toFixed(1) : 'V '+targetY.toFixed(1);
      const d = `M ${startX.toFixed(1)} ${startY.toFixed(1)} L ${gapX.toFixed(1)} ${gapY.toFixed(1)} ${end}`;
      if (link.getAttribute('d')!==d) link.setAttribute('d',d);
    }
  }
  function removeZoomBubble(id, item) {
    item.fig.remove(); item.pin.remove(); item.link.remove(); bubbles.delete(id);
  }
  function zoomVerdict(id) {
    const status = state(id);
    if (status==='installed') return '';
    const bubble = bubbles.get(id);
    const guide = activeGuidance(sheet.workflow.active_side);
    const keepReview = bubble && (bubble.fromReview || guide) && zoomProof(id,bubble,performance.now());
    return status==='missing' ? 'missing' :
      (needsReview(id) || guide?.hole===id || keepReview) ? 'unclear' : '';
  }
  function zoomProof(id, item, now) {
    const w = sheet?.workflow, proof = item.displayed;
    if (!proof || zoomContext(w)!==zoomPiece || !cameraStream || cameraStream!==w.stream
        || proof.review!==sheet.review_versions?.[id] || now-item.lastLiveAt>=ZOOM_EVIDENCE_MS) return null;
    return {hole_version:sheet.hole_versions?.[id],evidence:proof.evidence};
  }
  function zoomContext(w) {
    return sheet?.piece && w?.phase==='inspecting' && w.active_side && w.active_from!=null && !w.recording_paused
      ? [w.mode,sheet.piece.id,w.stream,w.active_side,w.active_from].join('/') : '';
  }
  function stableZoomPoints(candidates, seq, now) {
    for (const [id,sample] of zoomSamples) {
      if (now-sample.lastSeen>ZOOM_DROPOUT_MS) zoomSamples.delete(id);
    }
    const live = new Map();
    for (const [id,p] of candidates) {
      let sample = zoomSamples.get(id);
      const reference = sample?.ready ? sample.point : sample?.origin;
      if (!reference || Math.hypot(p.x-reference.x,p.y-reference.y)>ZOOM_MOVEMENT_PX) {
        sample = {point:p,origin:p,since:now,seq,ready:false};
        zoomSamples.set(id,sample);
      } else if (sample.seq!==seq) {
        sample.seq=seq;
        sample.ready=sample.ready || now-sample.since>=ZOOM_SETTLE_MS;
      }
      sample.point=p;
      sample.lastSeen=now;
      if (sample.ready) live.set(id,p);
    }
    return live;
  }
  function renderZoom() {
    const w = sheet?.workflow, now = performance.now();
    const cameraFrame = typeof picture !== 'undefined' && picture;
    const viewing = online && !document.hidden && typeof running !== 'undefined' && running && cameraFrame
      && previousImage && cameraFrame.stream === w?.stream && w.phase === 'inspecting' && !w.recording_paused
      && !(w.mode==='binary_pilot' && !w.classifier_ready)
      && sheet.piece && now-lastVideoAt < CAMERA_TIMEOUT_MS;
    const exact = viewing ? exactDetection(cameraFrame) : null;
    const pairedSide = viewing && meta?.seq===cameraFrame.seq ? meta.side : null;
    const flipped = ['L','R'].includes(exact?.side) && exact.side!==w?.active_side;
    const changedStream = cameraFrame && w?.stream && cameraFrame.stream!==w.stream;
    const piece = flipped || changedStream ? '' : zoomContext(w);
    if (piece!==zoomPiece) {
      pinned=''; zoomPiece=piece; zoomPage=0; zoomOrder=[];
      zoomSamples.clear();
      for (const [id,item] of bubbles) removeZoomBubble(id,item);
    }
    const active = viewing && piece && pairedSide===w.active_side && exact?.side===pairedSide
      && Number(cameraFrame.arrival)>=w.active_from;
    const candidates = new Map();
    if (active) for (const p of meta.points) {
      const ref = references.get(p.id);
      if (p.id[0]!==pairedSide || !ref || ref.anchorAge==null || now-ref.at+ref.anchorAge>450
          || !Number.isFinite(p.x) || !Number.isFinite(p.y) || p.x<0 || p.y<0
          || p.x>=meta.width || p.y>=meta.height || !zoomVerdict(p.id)
          || !exact.points.some(q=>q.id===p.id && Math.hypot(q.x-p.x,q.y-p.y)<=1.51)) continue;
      candidates.set(p.id,p);
    }
    const live = stableZoomPoints(candidates,cameraFrame?.seq,now);
    const priorities = [...live.keys()].sort((a,b)=>
      Number(zoomVerdict(b)==='missing')-Number(zoomVerdict(a)==='missing') || a.localeCompare(b));
    const keepSlot = id => live.has(id) || (bubbles.has(id) && Boolean(zoomVerdict(id)));
    zoomOrder = zoomOrder.filter(keepSlot);
    for (const id of priorities) if (!zoomOrder.includes(id)) zoomOrder.push(id);
    const pageSize = wideLayout.matches ? 4 : 2;
    const pageCount = Math.max(1, Math.ceil(zoomOrder.length/pageSize));
    zoomPage = Math.max(0, Math.min(zoomPage,pageCount-1));
    const page = zoomOrder.slice(zoomPage*pageSize,(zoomPage+1)*pageSize);
    const first = priorities[0];
    const guided = active && activeGuidance(pairedSide)?.hole;
    const pinnedBubble = bubbles.get(pinned);
    const keepPinned = pinned && keepSlot(pinned) && (live.has(pinned) || !first ||
      (pinnedBubble && zoomProof(pinned,pinnedBubble,now)));
    const chosen = zoomMode==='all' ? page[0]
      : keepPinned ? pinned
      : first && zoomVerdict(first)==='missing' ? first : (guided && live.has(guided) ? guided : first);
    pinned=chosen || '';
    const shown = zoomMode==='all' ? page : chosen ? [chosen] : [];
    el('zoom-pages').hidden = zoomMode!=='all' || pageCount<2;
    el('zoom-prev').disabled = zoomPage===0;
    el('zoom-next').disabled = zoomPage===pageCount-1;
    text('zoom-page-label',`${zoomPage+1} / ${pageCount}`);
    const keep = new Set(shown);
    for (const [id,item] of bubbles) if (!keep.has(id)) removeZoomBubble(id,item);
    const rail = el('bubble-rail');
    rail.hidden = !shown.length;
    const shownLive = shown.filter(id=>live.has(id)).map(id=>({p:live.get(id),verdict:zoomVerdict(id)}));
    el('zoom-links').toggleAttribute('hidden',!shownLive.length);
    el('zoom-work').hidden=!shown.length;
    if (zoomSubject!==(chosen || '')) {
      zoomSubject=chosen || '';
      renderPrompt();
    }
    clearTimeout(zoomHoldTimer);
    let expires = Infinity;
    shown.forEach((id,i)=>{
      const bubble=zoomBubble(id), p=live.get(id), verdict=zoomVerdict(id);
      const {fig,lens,note,label,index,pin,link,confirm,ctx:g}=bubble;
      if (rail.children[i]!==fig) rail.insertBefore(fig,rail.children[i] || null);
      if (fig.dataset.state!==verdict) fig.dataset.state=verdict;
      if (pin.dataset.state!==verdict) pin.dataset.state=link.dataset.state=verdict;
      if (bubble.displayed && (previewMoved || bubble.displayed.review!==sheet.review_versions?.[id])) {
        bubble.displayed=null;
        delete fig.dataset.frame;
        g.clearRect(0,0,lens.width,lens.height);
        bubble.image=null;
      }
      const held = !p && Boolean(fig.dataset.frame);
      const tracking = p ? 'live' : held ? 'held' : 'waiting';
      if (fig.dataset.tracking!==tracking) fig.dataset.tracking=tracking;
      note.hidden=Boolean(p);
      pin.hidden=!p;
      const number = String(i+1);
      if (index.textContent!==number) index.textContent=pin.textContent=number;
      const title=zoomMode==='all' ? id+' · '+(verdict==='missing' && w.mode==='binary_pilot' ? tr('可能缺螺丝','Possible missing screw') : statusLabel(verdict)) : id;
      if (label.textContent!==title) label.textContent=title;
      const confirmText = tr('确认已安装','Confirm installed');
      if (confirm.textContent!==confirmText) {
        confirm.textContent = confirmText;
        confirm.setAttribute('aria-label',confirmText+' · '+id);
      }
      confirm.hidden = !canConfirm(id);
      if (!p) {
        link.removeAttribute('d');
        const proof = zoomProof(id,bubble,now);
        confirm.disabled = busy || !proof;
        const message = proof ? tr('上一张已核对的画面','Last verified frame')
          : tr('请重新对准孔口','Point the hole toward the camera again');
        if (note.textContent!==message) note.textContent=message;
        if (proof) expires=Math.min(expires,bubble.lastLiveAt+ZOOM_EVIDENCE_MS);
        return;
      }
      if (bubble.pinX!==p.x || bubble.pinY!==p.y || bubble.metaWidth!==meta.width || bubble.metaHeight!==meta.height) {
        pin.style.setProperty('--hole-x',((p.x+.5)*100/meta.width)+'%');
        pin.style.setProperty('--hole-y',((p.y+.5)*100/meta.height)+'%');
        Object.assign(bubble,{pinX:p.x,pinY:p.y,metaWidth:meta.width,metaHeight:meta.height});
      }
      if (fig.dataset.frame!==cameraFrame.seq) bubble.lastLiveAt=now;
      const sx=previousImage.width/meta.width, sy=previousImage.height/meta.height;
      const x=(p.x+.5)*sx, y=(p.y+.5)*sy, width=lens.width, height=lens.height;
      // A late point packet or ledger poll can paint the same camera exposure again.
      if (bubble.image!==previousImage || bubble.x!==x || bubble.y!==y || bubble.verdict!==verdict || bubble.scale!==zoomScale) {
        g.fillStyle='#242424'; g.fillRect(0,0,width,height);
        const cropWidth=48*sx/zoomScale, cropHeight=32*sy/zoomScale;
        g.drawImage(previousImage,x-cropWidth/2,y-cropHeight/2,cropWidth,cropHeight,0,0,width,height);
        g.strokeStyle=verdict==='missing'?'#ffad9d':'#ffe5ac';g.lineWidth=2;g.beginPath();
        for(const [dx,dy] of [[1,0],[-1,0],[0,1],[0,-1]]) {
          g.moveTo(width/2+dx*16,height/2+dy*16);g.lineTo(width/2+dx*26,height/2+dy*26);
        }
        g.stroke(); fig.dataset.frame=cameraFrame.seq;
        Object.assign(bubble,{image:previousImage,x,y,verdict,scale:zoomScale});
      }
      const cw=48/zoomScale,ch=32/zoomScale;
      bubble.fromReview = needsReview(id);
      bubble.displayed={review:sheet.review_versions?.[id],evidence:{kind:'frame',
        stream:cameraFrame.stream,frame:Number(fig.dataset.frame),crop:[p.x+.5-cw/2,p.y+.5-ch/2,cw,ch]}};
      confirm.disabled = busy || !zoomProof(id,bubble,now);
      if (!confirm.disabled) expires=Math.min(expires,bubble.lastLiveAt+ZOOM_EVIDENCE_MS);
    });
    if (Number.isFinite(expires)) zoomHoldTimer=setTimeout(renderZoom,Math.max(1,expires-performance.now()));
    drawZoomConnections(shownLive);
  }
  function refreshZoomGeometry() {
    linkGeometry = null;
    renderZoom();
  }
  const zoomResize = new ResizeObserver(refreshZoomGeometry);
  for (const id of ['station','camera','bubble-rail','inspection-summary']) zoomResize.observe(el(id));
  el('inspection-summary').addEventListener('scroll',refreshZoomGeometry,{passive:true});
  wideLayout.addEventListener('change',refreshZoomGeometry);
  new MutationObserver(()=>{syncCamera(); if (!el('cam').dataset.seq) { renderZoom(); expireDebugFrame(); }}).observe(el('cam'),
    {attributes:true,attributeFilter:['data-seq']});
  document.addEventListener('visibilitychange',()=>{ syncCamera(); renderZoom(); renderPrompt(); });
  el('zoom-one').onclick=()=>zoomChoice('one',true);
  el('zoom-all').onclick=()=>zoomChoice('all',true);
  el('settings-zoom').onchange=event=>zoomChoice(event.target.value,true);
  el('zoom-prev').onclick=()=>{zoomPage--;paint();};
  el('zoom-next').onclick=()=>{zoomPage++;paint();};
  el('settings-scale').value=String(zoomScale);
  el('settings-scale').onchange=event=>{
    zoomScale=Number(event.target.value);
    savePreference('scale',zoomScale);
    renderZoom();
  };
  zoomChoice(zoomMode,false);
  const originalPaint = paint;
  // Keep the matched picture and overlay together through an isolated dropout on a still scene.
  if (!recording && typeof showPreview==='function') {
    const drawPreview=showPreview;
    const probe=document.createElement('canvas');
    probe.width=48; probe.height=84;
    const pixels=probe.getContext('2d',{willReadFrequently:true});
    function smallImage(image) {
      pixels.drawImage(image,0,0,probe.width,probe.height);
      return pixels.getImageData(0,0,probe.width,probe.height).data;
    }
    let dropoutScene;
    showPreview=function(image,frame) {
      const result=exactDetection(frame), side=meta?.side;
      const count=meta?.points?.length || 0, resultCount=result?.points?.length || 0;
      const reducedOverlay = count && ['L','R'].includes(side) && resultCount<count*.8;
      const context = zoomContext(sheet?.workflow);
      const heldProof = context && !resultCount && [...bubbles.values()].some(item=>item.displayed);
      if (previousImage && picture?.stream===frame.stream && (reducedOverlay || heldProof)
          && (!result || result.side===side || result.side==='U')) {
        if (dropoutScene?.context!==context) dropoutScene={context,pixels:smallImage(previousImage)};
        const before=dropoutScene.pixels, after=smallImage(image);
        let change=0, moved=0;
        for (let i=0;i<before.length;i+=4) {
          const d=Math.abs(before[i]-after[i])+Math.abs(before[i+1]-after[i+1])+Math.abs(before[i+2]-after[i+2]);
          change+=d;
          if (d>54) moved++;
        }
        const still = change<before.length*3 && moved<before.length*.0125;
        if (still && reducedOverlay && performance.now()-lastVideoAt<180) {
          image.close();
          return;
        }
        previewMoved = !still;
      } else {
        dropoutScene=undefined;
      }
      try { drawPreview(image,frame); }
      finally { previewMoved=false; }
    };
  }
  function inspectionMarkerColor(hole, liveHoles, side) {
    if (hole[0]!==side) return '#b9c5c4';
    const status = state(hole);
    if (status === 'missing') return '#ff9c8c';
    if (status === 'installed') return '#98e9ab';
    const sample=liveHoles?.[hole];
    if (sample==='installed') return '#8fd9e2';
    if (sample==='missing' || sample==='unclear') return '#ffe780';
    return needsReview(hole) ? '#ffe780' : '#b9c5c4';
  }
  paint = function() {
    renderZoom();
    expireDebugFrame();
    const side=currentFrameSide();
    if (side!==promptSide) renderPrompt(side);
    const focused = pinned || focus;
    const card = bubbles.get(focused);
    const sample=currentLiveSample();
    renderLiveFeedback(sample);
    const w=sheet?.workflow;
    // The preview renderer has already checked retained markers on this image.
    // A brief pairing gap can preserve their colors, while turn/pass still uses currentFrameSide().
    const trackedSide = zoomContext(w) && cameraStream===w.stream && picture?.seq===meta?.seq
      && picture?.stream===w.stream && Number(picture.arrival)>=w.active_from
      && meta?.side===w.active_side && (!exactDetection(picture) || exactDetection(picture).side==='U')
      ? w.active_side : null;
    const markerSide = side || trackedSide;
    const timing = window.soarmFieldTiming;
    if (timing) {
      const stable = {};
      originalPaint(h=>{
        const color = inspectionMarkerColor(h,sample?.holes,markerSide);
        if (side && (color==='#98e9ab' || color==='#ff9c8c')) stable[h]=state(h);
        return color;
      },card && card.fig.dataset.tracking!=='live' ? '' : focused);
      timing.draw(sheet,side,typeof picture==='undefined' ? null : picture,counts,stable);
    } else {
      originalPaint(h=>inspectionMarkerColor(h,sample?.holes,markerSide),card && card.fig.dataset.tracking!=='live' ? '' : focused);
    }
    if (entryInView() && pollDue-performance.now()>150) schedulePoll(150);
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
    } finally {busy=false; if (sheet) render();}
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
    if (!recording) schedulePoll(entryInView() || activeFaceUnfinished() ? 150 : 550);
  }
  poll();
})();
