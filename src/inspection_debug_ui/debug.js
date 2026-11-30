"use strict";

const $ = (id) => document.getElementById(id);
const inspectionPage = document.body.dataset.page === "inspection";
const stages = {input: "图像输入", anchors: "锚点匹配", fit: "部件配准", rim: "孔缘搜索", result: "定位结果"};
const tiles = new Map();
let attempt = 999;
let anchor = 0;
let wanted = 0;
let busy = false;
let latest = null;
let painted = "";
let batch = null;
let nextBatch = 0;
let displayedUrls = new Set();
let enlargedUrl = null;
let rescan = null;
let scanBusy = false;
let evidence = null;
let evidenceReady = false;
let evidenceTimer;
let lastInspectionRows = [];
let trialEnabled = false;
const trialParam = new URLSearchParams(location.search).get("trial");
let trialPreference = trialParam === "1" ? true : trialParam === "0" ? false : null;
let metadata;
let faceKey = "";
const variants = {A: "A · 默认参数", B: "B · 试验参数"};
const video = new LiveVideo($("video"), (error) => {
  if (error) frameNotice(error);
  if (latest) showVideoState(latest);
});
video.onReconnect = () => usesPreview() && !busy && latest?.mode === "live";
const inspectionVideo = inspectionPage ? new LiveVideo($("inspection-video"), () => {
  if (!inspectionVideo.online && latest?.mode === "live" && !usesPreview()) {
    showInspectionRows([], null, false);
    $("rescan-inset").hidden = true;
  }
  if (latest) showVideoState(latest);
}, paintInspection) : null;
if (inspectionVideo) inspectionVideo.onReconnect = () => !usesPreview() && !busy && latest?.mode === "live";
window.soarmPreviewMetrics = () => (inspectionPage && !usesPreview() ? inspectionVideo : video).metrics();

function node(tag, text, klass) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  if (klass) element.className = klass;
  return element;
}

function notify(message, error = false) {
  if (inspectionPage) {
    frameNotice(message);
    return;
  }
  $("notice").textContent = message;
  $("notice").classList.toggle("error", error);
}

function frameNotice(message) {
  $("frame-notice").textContent = message;
  $("frame-notice").hidden = !message;
}

async function api(path, options) {
  const response = await fetch(path, {cache: "no-store", ...options});
  const data = await response.json();
  if (!response.ok) {
    const error = new Error(data.error || "请求失败");
    error.status = response.status;
    error.payload = data;
    throw error;
  }
  return data;
}

function releaseUrls(urls) {
  for (const url of urls) URL.revokeObjectURL(url);
}

function clearPipeline(message, reset = true) {
  $("pipeline").replaceChildren();
  $("pipeline").removeAttribute("data-seq");
  $("inspection-preview").removeAttribute("data-seq");
  if (inspectionPage && $("image-dialog").open) $("image-dialog").close();
  releaseUrls(displayedUrls);
  displayedUrls.clear();
  painted = "";
  $("frame-id").textContent = "";
  $("stage-placeholder").textContent = message;
  $("stage-placeholder").hidden = false;
  if (!reset) return;
  if (inspectionPage) {
    showInspectionRows([], null, false);
    return;
  }
  $("count").textContent = tiles.size ? `—/${tiles.size}` : "—";
  $("installed-count").textContent = "—";
  $("selectors").hidden = true;
  $("screw-status").textContent = "";
  if (latest) {
    $("selected").textContent = latest.hole || "";
    $("reason").textContent = message;
    setButtons([], latest.hole);
  }
}

function invalidate() {
  wanted++;
  batch?.abort();
  nextBatch = 0;
  painted = "";
}

async function control(action, fields = {}) {
  if (busy || scanBusy) return;
  scanMessage("scan-error", "");
  lastInspectionRows = [];
  busy = true;
  if (latest) showFace(latest);
  invalidate();
  if (inspectionPage && (action === "face" || action === "resume")) {
    clearPipeline("正在切换检测画面");
  }
  if (inspectionPage && ["face", "select", "resume"].includes(action)) rescan = null;
  const videoAction = action === "freeze" || action === "resume";
  if (videoAction) {
    frameNotice("");
    $("frame-action").disabled = true;
    if (action === "freeze") video.pause();
  }
  try {
    latest = await api("/api/control", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({action, ...fields}),
    });
    if (action === "defaults") writeSettings(latest.settings);
    if (action === "select" || action === "face") {
      attempt = 999;
      anchor = 0;
    }
    if (action === "scan") rescan = {hole: latest.hole, revision: latest.revision, started: performance.now(), done: false};
    showState(latest);
    clearPipeline(pipelineMessage(latest));
    notify(action === "tune" ? "试验参数已应用" : "");
  } catch (error) {
    if (videoAction) frameNotice(error.message);
    else notify(error.message, true);
  } finally {
    busy = false;
    syncVideo();
    if (latest) showState(latest);
  }
}

function writeSettings(settings) {
  for (const [key, value] of Object.entries(settings)) $(key).value = value;
}

function setButtons(rows, hole) {
  const index = new Map(rows.map((row) => [row.id, row]));
  for (const [number, button] of tiles) {
    const row = index.get(number);
    const located = String(inspectionPage ? isLocated(row) : Boolean(row?.center));
    const selected = String(number === hole);
    let reason = button.dataset.covered === "false" ? "未覆盖" : row?.reason || "等待检测";
    if (inspectionPage && button.dataset.covered !== "false") {
      const status = operatorStatus(row, number);
      const candidate = scanCandidate(row);
      const label = candidate ? "疑似已装，待确认" : operatorLabel(status);
      const accessible = number + " · " + label;
      if (button.dataset.outcome !== status) button.dataset.outcome = status;
      if (button.hasAttribute("data-candidate") !== candidate) button.toggleAttribute("data-candidate", candidate);
      if (button.getAttribute("aria-label") !== accessible) button.setAttribute("aria-label", accessible);
      reason = workpiece() ? (scanStatus(number) === "conflict" ? "结果冲突，待复核" : label)
        : formatReason(row);
    }
    if (button.dataset.located !== located) button.dataset.located = located;
    if (button.getAttribute("aria-pressed") !== selected) button.setAttribute("aria-pressed", selected);
    if (button.title !== reason) button.title = reason;
  }
}

function showFace(status) {
  if (!metadata?.faces[status.face]) return;
  const key = `${status.face}/${status.profile_version}`;
  if (faceKey !== key) {
    faceKey = key;
    const covered = new Set(status.covered);
    tiles.clear();
    $("holes").replaceChildren();
    for (const number of metadata.faces[status.face].holes) {
      const button = node("button", number);
      button.type = "button";
      button.dataset.covered = String(covered.has(number));
      button.disabled = !covered.has(number);
      button.addEventListener("click", () => control("select", {hole: number}));
      tiles.set(number, button);
      $("holes").append(button);
    }
    $("coverage").textContent = !inspectionPage || covered.size !== tiles.size
      ? `标定覆盖 ${covered.size}/${tiles.size}` : "";
  }
  for (const button of $("face-picker").children) {
    button.setAttribute("aria-pressed", String(button.dataset.face === status.face));
    button.disabled = busy || status.mode === "frozen";
  }
}

function pipelineMessage(status) {
  if (!status.profile_version) return "此面还未启用参考图，请进入参考图设置。";
  return status.mode === "frozen" || status.available ? "正在分析" : "等待相机画面";
}

function usesPreview() {
  return !inspectionPage || !$("reference-settings").hidden;
}

function syncVideo() {
  if (!latest || busy) return;
  if (inspectionPage) {
    const enabled = Boolean(latest.trial_available && latest.mode === "live" &&
      !workpiece() && (trialPreference ?? latest.trial_default));
    if (enabled !== trialEnabled) setTrial(enabled);
    const scan = workpiece();
    const streamTrial = enabled || Boolean(scan && !scan.paused && scan.status !== "passed" &&
      !latest.cumulative_trial && latest.trial_available && latest.mode === "live" && latest.scan_auto < scan.total);
    if (inspectionVideo.trial !== streamTrial) {
      inspectionVideo.pause();
      inspectionVideo.trial = streamTrial;
    }
  }
  const active = usesPreview() ? video : inspectionVideo;
  const idle = active === video ? inspectionVideo : video;
  idle?.pause();
  idle?.cancelFrozen();
  if (latest.mode === "frozen") active.showFrozen(latest.frozen_seq);
  else active.start();
}

function showVideoState(status) {
  const frozen = status.mode === "frozen";
  const raw = usesPreview();
  const active = raw ? video : inspectionVideo;
  const shown = frozen ? active.seq === status.frozen_seq : active.online;
  const caption = frozen ? (inspectionPage ? "调试台已冻结" : "已冻结")
    : shown ? "相机在线" : status.started ? "相机重连中" : "相机连接中";
  if ($("connection").textContent !== caption) $("connection").textContent = caption;
  $("connection").dataset.status = frozen ? "frozen" : shown ? "live" : "waiting";
  const action = frozen ? "恢复直播" : "冻结当前帧";
  if ($("frame-action").textContent !== action) $("frame-action").textContent = action;
  $("frame-action").hidden = inspectionPage && !frozen;
  $("frame-action").disabled = busy || (!frozen && (!shown || !status.available || !status.profile_version));
  $("video").hidden = !raw || !shown;
  $("camera-placeholder").hidden = raw && shown;
  if (!shown) $("camera-placeholder").textContent = frozen ? "正在加载冻结帧" : caption;
  $("video-frame").textContent = raw && shown ? (frozen ? "冻结帧" : "帧") + " #" + active.seq : "";
  $("inspection-preview").hidden = raw || !shown;
  if (inspectionPage && !raw) {
    $("stage-placeholder").hidden = shown;
    if (!shown) $("stage-placeholder").textContent = caption;
  }
  document.dispatchEvent(new Event("soarm:camera-state"));
}

function showState(status) {
  const frozen = status.mode === "frozen";
  $("location-label").textContent = status.partial_view ? "当前帧已定位 · 局部孔组" : "已定位";
  showFace(status);
  showVideoState(status);
  if (inspectionPage) {
    $("trial-toggle").hidden = Boolean(workpiece());
    $("trial-toggle").disabled = busy || frozen || !status.trial_available;
    showScan(status);
    showScanHole(lastInspectionRows, status.available);
    if (workpiece()) {
      $("rescan-tools").hidden = true;
      $("installed-summary").hidden = true;
      setButtons(lastInspectionRows, status.hole);
    }
    $("trial-toggle").title = status.trial_available ? "" : "当前标定没有匹配的试判样本";
  }
  $("reacquire").hidden = !frozen;
  $("reacquire").setAttribute("aria-pressed", String(status.forced));
  $("reacquire").textContent = status.forced ? "关闭强制宽搜" : "强制宽搜";
  $("tune-note").textContent = frozen ? "A 为默认值，应用后重跑 B" : "应用到下一张调试帧";
}

function screwOutcome(row) {
  if (row.screw_method === "validated_samples") {
    return {installed: "已装", missing: "未装", review: "无法确定", reserved: "设计留空"}[row.screw_status];
  }
  if (row.screw_method === "installed_reference") {
    return row.screw_status === "installed" ? "已装" : "需复核";
  }
  return {installed: "试判已装", missing: "试判空孔", review: "需复核", reserved: "设计留空"}[row.screw_status];
}

function showScrew(row) {
  const label = $("screw-status");
  label.textContent = "";
  label.title = "";
  label.removeAttribute("data-outcome");
  if (!row?.center || (inspectionPage && row.screw_method !== "installed_reference")) return;
  const requirement = {pending: "应装待确认", required: "应装", reserved: "预留"}[row.configured];
  label.textContent = inspectionPage ? screwOutcome(row) : `${screwOutcome(row)} · ${requirement}`;
  label.title = row.screw_reason;
  label.dataset.outcome = row.screw_status === "missing" && row.screw_method !== "validated_samples"
    ? "review" : row.screw_status;
}

function enlarge(image, blob) {
  if (enlargedUrl) URL.revokeObjectURL(enlargedUrl);
  enlargedUrl = URL.createObjectURL(blob);
  $("image-large").src = enlargedUrl;
  $("image-large").alt = image.title;
  $("image-caption").textContent = image.title;
  $("image-dialog").showModal();
}

function figure(image, {blob, img}) {
  const frame = node("figure", undefined, "layer");
  const button = node("button");
  button.type = "button";
  button.setAttribute("aria-label", "放大" + image.title);
  button.append(img);
  button.addEventListener("click", () => enlarge(image, blob));
  frame.append(button, node("figcaption", image.title));
  return frame;
}

function drawVariant(key, view, images) {
  const panel = node("div", undefined, `variant variant-${key}`);
  if (key !== "live") panel.append(node("h4", variants[key]));
  if (view.images.length) {
    const layers = node("div", undefined, "layers");
    layers.append(...view.images.map((image) => figure(image, images.get(image.src))));
    panel.append(layers);
  }
  const facts = node("dl", undefined, "facts");
  for (const [key, value] of view.facts) facts.append(node("dt", key), node("dd", value));
  panel.append(facts);
  if (view.samples) {
    const samples = node("div", undefined, "samples");
    samples.setAttribute("aria-label", "32 对内外采样亮度差");
    for (const [i, sample] of view.samples.entries()) {
      const s = node("div", String(sample.delta), "sample" + (sample.accepted ? " pass" : ""));
      s.title = `#${i + 1} · ${sample.outer} − ${sample.inner} · ${sample.accepted ? "通过" : "未通过"}`;
      samples.append(s);
    }
    panel.append(samples);
  }
  return panel;
}

function setOptions(select, entries, selected) {
  const signature = JSON.stringify(entries);
  if (select.dataset.entries !== signature) {
    select.replaceChildren(...entries.map(([value, label]) => {
      const option = node("option", label);
      option.value = String(value);
      return option;
    }));
    select.dataset.entries = signature;
  }
  select.value = String(selected);
}

function displayResult(data, active, panels, urls) {
  $("count").textContent = `${active.located}/${tiles.size}`;
  const selected = active.rows.find((row) => row.id === active.hole);
  $("selected").textContent = inspectionPage ? active.hole : `${active.hole} · ${active.group}`;
  $("reason").textContent = inspectionPage && selected?.center && selected.screw_method === "installed_reference"
    ? (selected.screw_status === "installed" ? "" : selected.screw_reason)
    : selected?.reason || "孔缘已核对";
  showScrew(selected);
  setButtons(active.rows, active.hole);
  $("pipeline").dataset.seq = data.seq;
  if (panels) $("pipeline").replaceChildren(...panels);
  releaseUrls(displayedUrls);
  displayedUrls = urls;
  $("stage-placeholder").hidden = true;
}

const operatorLabels = {installed: "已装", review: "无法确定", missing: "未装", reserved: "预留"};
const operatorColors = {trial_match: "#78e3b3", installed: "#12e6ac", review: "#f5b94f", missing: "#f07171", reserved: "#92a9b6"};

function setTrial(enabled) {
  trialEnabled = enabled;
  $("trial-toggle").setAttribute("aria-pressed", String(enabled));
  setText($("installed-label"), enabled ? "疑似已装 · 试判" : "已装");
  setText($("legend-installed"), enabled ? "● 疑似已装 · 试判" : "● 已装");
  $("legend-missing").hidden = enabled;
  rescan = null;
  $("rescan-inset").hidden = true;
  for (const button of tiles.values()) delete button.dataset.outcome;
  showInspectionRows([], null, false);
}

function workpiece() {
  return Object.keys(latest?.physical_ids ?? {}).length && latest?.workpiece?.id ? latest.workpiece : null;
}

function scanStatus(hole) {
  return workpiece()?.holes[latest?.physical_ids?.[hole]]?.status || "pending";
}

function canScanAutomatically(hole) {
  return latest?.scan_auto_holes?.includes(hole) ?? false;
}

function scanCandidate(row) {
  const scan = workpiece();
  return Boolean(!latest?.cumulative_trial && scan && !scan.paused && scanStatus(row?.id) === "pending" && row?.center &&
    !row.classification && row.trial?.installed && row.trial.vote === "installed");
}

function scanMessage(id, message) {
  $(id).hidden = !message;
  setText($(id), message);
}

function showScan(status) {
  const current = workpiece();
  const progress = $("scan-progress");
  progress.hidden = !Object.keys(status.physical_ids ?? {}).length;
  if (progress.hidden) return;
  const start = $("scan-start");
  setText(start, current ? "开始新工件" : "开始扫描");
  start.disabled = busy || scanBusy || status.mode !== "live" ||
    !status.recipe_ready;
  const decisions = Object.values(current?.holes ?? {});
  const automatic = decisions.filter((entry) => entry.status === "installed" && entry.source === "model").length;
  const empty = decisions.filter((entry) => entry.status === "missing").length;
  const confirmed = current && (automatic === current.installed && status.scan_auto
    ? "已自动确认 " + automatic + "/" + current.total
    : "已确认 " + current.installed + "/" + current.total + (automatic ? " · 自动 " + automatic : ""));
  setText($("scan-count"), current && status.cumulative_trial ? "正式确认 " + current.installed + "/" + current.total : confirmed || "工件扫描");
  setText($("scan-state"), status.workpiece?.error || status.orientation_hint || (current?.paused ? "参考图已更新。当前工件记录已保留，可开始新工件。"
    : current?.status === "passed" ? "检测通过 · 工件 #" + current.id
    : current ? "工件 #" + current.id + " · " + (empty ? "空孔 " + empty + " 个，待补装" : "扫描中")
    : "移动机械臂，让待扫部件入画并停稳。"));
  progress.dataset.passed = String(current?.status === "passed" && !current.paused);
  showScanCandidates(status, lastInspectionRows);
  setText($("legend-installed"), current && status.cumulative_trial ? "● 已确认　◌ 试判已装" : current ? "● 已确认已装" : trialEnabled ? "● 疑似已装 · 试判" : "● 已装");
  setText($("legend-review"), current ? "● 待扫或复核" : "● 无法确定");
  setText($("legend-missing"), current ? "● 确认空孔" : "● 未装");
  $("legend-missing").hidden = !current && trialEnabled;
}

function showScanCandidates(status, rows) {
  const current = workpiece();
  const running = current && !current.paused && current.status !== "passed" && status.mode === "live";
  if (status.cumulative_trial && running) {
    const count = Object.keys(current.trial_matches ?? {}).length;
    scanMessage("scan-auto", "自动试判已装 " + count + " 孔 · 正式自动判定覆盖 " + status.scan_auto + " 孔");
    return;
  }
  const candidates = running && status.available ? rows.filter(scanCandidate).length : 0;
  scanMessage("scan-auto", !running || !status.available ? "" :
    status.scan_auto ? "自动判定覆盖 " + status.scan_auto + "/" + current.total +
      (candidates ? " · " + candidates + " 孔试判待复核" : "")
    : candidates ? "自动初判 · " + candidates + " 孔疑似已装，待确认"
    : status.trial_available ? "自动初判 · 暂无可靠的已装候选"
    : "当前标定暂无自动识别样本");
}

function showScanHole(rows, online) {
  const current = workpiece();
  const tools = $("scan-tools");
  tools.hidden = !current || current.paused || !latest?.physical_ids?.[latest.hole];
  if (tools.hidden) return;
  const hole = latest.hole;
  const state = scanStatus(hole);
  const target = rows.find((item) => item.id === hole && item.center);
  const enabled = !scanBusy && !busy && latest.mode === "live";
  const automatic = canScanAutomatically(hole);
  const reason = target?.classification?.reason || target?.trial?.reason || "";
  const trialMatch = operatorStatus(target, hole) === "trial_match";
  const unclear = /过曝|反光|阴影|模糊|分类分数接近阈值/.test(reason);
  setText($("scan-capture"), latest.cumulative_trial ? "查看孔口" : "查看孔口并确认");
  $("scan-capture").hidden = state === "installed" || (automatic && state !== "conflict" && !unclear);
  $("scan-capture").disabled = !enabled || !online || !target;
  $("scan-next").hidden = current.status === "passed";
  $("scan-next").disabled = !enabled;
  $("scan-recheck").hidden = state === "pending";
  $("scan-recheck").disabled = !enabled;
  setText($("scan-hint"), state === "installed" ? "" : trialMatch ? "已保留连续五帧的已装匹配，本孔可跳过。"
    : !online ? "等待相机恢复，已确认结果会保留。"
    : state === "missing" ? (automatic ? "补装后将部件重新入画，停稳后自动复检。" : "补装后点「复检此孔」。")
    : state === "conflict" ? "检测与前次结果不一致，请复检此孔。"
    : !target && current.next_group ? "请将" + current.next_group.label + "的" + current.next_group.group +
      "朝向相机并停稳，可复扫 " + current.next_group.holes.length + " 个孔。"
    : !target ? "让目标孔和周围部件入画，再停稳等待定位。"
    : unclear ? reason + "。稍转机械臂，避开反光后停稳。"
    : automatic ? "保持停稳，正在自动判断。"
    : latest.cumulative_trial ? "转动机械臂，让孔口清晰入画并停稳，系统会自动试判。"
    : scanCandidate(target) ? "孔口与已装样本相似，请核对放大图。"
    : "查看孔口放大图，确认已装或空孔。");
}

async function scanAction(action, fields = {}) {
  if (scanBusy || busy || !latest) return;
  scanBusy = true;
  const piece = workpiece()?.id ?? null;
  scanMessage("scan-error", "");
  scanMessage("scan-dialog-error", "");
  $("scan-installed").disabled = $("scan-missing").disabled = true;
  showState(latest);
  try {
    const result = await api("/api/scan", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({action, piece, ...fields}),
    });
    if (result.workpiece) {
      // Drop polls started before this write so they cannot repaint older progress.
      invalidate();
      latest = {...latest, workpiece: result.workpiece, revision: result.revision ?? latest.revision};
      if (action === "confirm") $("scan-dialog").close();
      if (action === "start" || action === "recheck") {
        if (action === "recheck") latest.hole = fields.hole;
        lastInspectionRows = [];
      }
      showState(latest);
    } else if (action === "capture") {
      evidence = {...result, piece};
      evidenceReady = false;
      setText($("scan-dialog-title"), result.hole + " · 孔口确认");
      setText($("scan-warning"), result.warning ? result.warning + "。能看清时再确认。" : "看清孔口后确认。");
      $("scan-dialog").showModal();
      $("scan-evidence").src = "/api/scan-image?token=" + encodeURIComponent(result.token);
      evidenceTimer = setTimeout(() => {
        evidenceReady = false;
        $("scan-installed").disabled = $("scan-missing").disabled = true;
        scanMessage("scan-dialog-error", "孔口画面已过期，请关闭后重新查看。");
      }, 30000);
    }
  } catch (error) {
    scanMessage($("scan-dialog").open ? "scan-dialog-error" : "scan-error", error.message);
  } finally {
    scanBusy = false;
    syncVideo();
    showState(latest);
    showInspectionRows(lastInspectionRows, latest.view, latest.available);
    $("scan-installed").disabled = $("scan-missing").disabled = !evidenceReady;
  }
}

function operatorLabel(status) {
  if (workpiece()) return {trial_match: "自动试判已装", installed: "已确认已装", review: "待扫描", missing: "确认空孔"}[status];
  return trialEnabled && status === "installed" ? "疑似已装 · 试判" : operatorLabels[status];
}

function operatorStatus(row, hole = row?.id) {
  const current = workpiece();
  if (current && latest.physical_ids?.[hole]) {
    const status = scanStatus(hole);
    if (status === "pending" && latest.cumulative_trial && !current.paused &&
        Object.hasOwn(current.trial_matches ?? {}, latest.physical_ids[hole])) return "trial_match";
    return ["installed", "missing"].includes(status) ? status : "review";
  }
  if (row?.configured === "reserved") return "reserved";
  if (trialEnabled) return isLocated(row) && row.trial?.installed ? "installed" : "review";
  return isLocated(row) && row.approved && ["installed", "missing"].includes(row.status) ? row.status : "review";
}

function isLocated(row) {
  return latest?.partial_view ? Boolean(row?.center) : (row?.located ?? Boolean(row?.center));
}

function formatReason(row) {
  if (trialEnabled && isLocated(row) && !/调试参数|姿态越界/.test(row.reason)) {
    return row.trial?.reason || "等待有效分析帧";
  }
  if (operatorStatus(row) !== "review") return "";
  return row?.reason || "等待可靠定位";
}

function rescanHint(row) {
  if (!row || row.location === "motion") return "保持机械臂停稳，等待孔位对齐。";
  if (row.location === "out_of_frame") return "让目标孔和周围部件重新入画，停稳后自动复扫。";
  if (row.location === "alignment" || /姿态越界/.test(row.reason)) return "让目标部件的轮廓入画。若持续找不到，请摆回参考姿态。";
  if (row.location === "occluded") return "移开遮挡，稍转机械臂让孔口露出。";
  if (row.location === "rim_unclear") return "让孔口远离反光，或稍靠近相机，让孔缘清楚后停稳。";
  if (/调试参数/.test(row.reason)) return row.reason;
  const reason = formatReason(row);
  if (!trialEnabled && !row.approved) return "此孔待实物样本验收。复扫可核对位置，螺丝状态请人工查看。";
  if (/等待连续|等待有效/.test(reason)) return "保持停稳，正在连续确认。";
  if (/过曝|反光|特征|外观/.test(reason)) return "稍微转动机械臂避开反光，停稳后自动复扫。";
  return "稍靠近相机，让孔口和周围轮廓清晰入画，再停稳等待复扫。";
}

function setText(element, value) {
  if (element.textContent !== value) element.textContent = value;
}

function showInspectionRows(rows, analysis, online) {
  const row = rows.find((item) => item.id === latest?.hole);
  const current = workpiece();
  if (current) lastInspectionRows = rows;
  const status = operatorStatus(row, latest?.hole);
  const required = rows.filter((item) => item.configured === "required").length;
  const located = rows.filter(isLocated).length;
  const installed = rows.filter((item) => operatorStatus(item) === "installed").length;
  setText($("count"), analysis === null ? "—/" + tiles.size : located + "/" + tiles.size);
  $("installed-summary").hidden = trialEnabled ? !latest?.trial_available : !rows.some((item) => item.approved);
  setText($("installed-count"), required ? installed + "/" + required : "—");
  setText($("selected"), latest?.hole || "");
  if (current) {
    $("installed-summary").hidden = true;
    $("rescan-tools").hidden = true;
    setText($("reason"), "");
    const label = scanStatus(latest.hole) === "conflict" ? "待复核"
      : scanCandidate(row) ? "疑似已装，待确认" : operatorLabel(status);
    setText($("screw-status"), latest.hole ? label : "");
    $("screw-status").dataset.outcome = status;
    $("screw-status").title = "";
    setButtons(rows, latest.hole);
    showScanCandidates(latest, rows);
    showScanHole(rows, online);
    return;
  }
  const detail = trialEnabled ? row?.trial : row?.classification;
  const score = typeof detail?.score === "number" ? (detail.method === "reference"
    ? "样本距离比 " + detail.score.toFixed(2) : "单帧已装分数 " + detail.score.toFixed(2)) : "";
  const explanation = trialEnabled || !isLocated(row) || detail ? formatReason(row) : "";
  setText($("reason"), [explanation, score].filter(Boolean).join(" · "));
  setText($("screw-status"), latest?.hole ? operatorLabel(status) : "");
  $("screw-status").dataset.outcome = status;
  $("screw-status").title = formatReason(row);
  setButtons(rows, latest?.hole);
  const showGuide = online && latest?.mode === "live" && latest?.hole && (status === "review" || rescan);
  $("rescan-tools").hidden = !showGuide;
  if (!showGuide) return;
  if (rescan && row?.center && ["installed", "missing"].includes(status)) rescan.done = true;
  if (rescan && status === "review") rescan.done = false;
  const pendingValidation = row?.center && !trialEnabled && !row.approved;
  setText($("rescan-hint"), status !== "review" ? "复扫完成 · " + operatorLabel(status)
    : rescan?.expired && !pendingValidation ? "仍无法确定。可换角度重新复扫，或人工核查。" : rescanHint(row));
  setText($("rescan"), rescan && !rescan.done && !rescan.expired ? "重新复扫" : "复扫此孔");
  $("rescan").disabled = busy;
}

function drawRing(ctx, x, y, radius, color) {
  ctx.beginPath();
  ctx.arc(x, y, radius, 0, 2 * Math.PI);
  ctx.strokeStyle = "#081118";
  ctx.lineWidth = 6;
  ctx.stroke();
  ctx.strokeStyle = color;
  ctx.lineWidth = 2.5;
  ctx.stroke();
}

function paintInspection(bitmap, data, seq) {
  const canvas = $("inspection-video");
  canvas.dataset.seq = seq;
  const valid = data && !busy && data.revision === latest?.revision && data.face === latest.face &&
    data.version === latest.profile_version && latest.mode === "live";
  const rows = valid && !workpiece()?.paused ? data.rows : [];
  if (valid) lastInspectionRows = rows;
  if (rescan && rescan.revision !== latest?.revision) rescan = null;
  if (rescan && !rescan.done && performance.now() - rescan.started >= 12000) rescan.expired = true;
  showInspectionRows(rows, valid ? data.analysis : null, !busy && latest?.mode === "live");
  const ctx = inspectionVideo.context;
  const target = rows.find((row) => row.id === latest?.hole && row.center);
  for (const row of rows) {
    if (!row.center) continue;
    const [x, y] = [row.center[0] * bitmap.width, row.center[1] * bitmap.height];
    const radius = Math.max(4, row.radius * bitmap.width);
    const color = operatorColors[operatorStatus(row)];
    if (operatorStatus(row) === "trial_match") ctx.setLineDash([4, 2]);
    drawRing(ctx, x, y, radius, color);
    ctx.setLineDash([]);
    if (row === target) {
      drawRing(ctx, x, y, radius + 5, color);
      ctx.font = "bold 19px sans-serif";
      ctx.textBaseline = "middle";
      ctx.lineJoin = "round";
      ctx.strokeStyle = "#081118";
      ctx.fillStyle = color;
      const label = x + radius + 60 < bitmap.width ? x + radius + 10 : x - radius - 55;
      ctx.strokeText(row.id, label, y);
      ctx.fillText(row.id, label, y);
    }
  }
  $("rescan-inset").hidden = !(rescan && target);
  if (!rescan || !target) return;
  const crop = $("rescan-crop");
  const view = crop.getContext("2d");
  const size = Math.min(bitmap.width, bitmap.height, Math.max(42, target.radius * bitmap.width * 5.5));
  const left = Math.max(0, Math.min(bitmap.width - size, target.center[0] * bitmap.width - size / 2));
  const top = Math.max(0, Math.min(bitmap.height - size, target.center[1] * bitmap.height - size / 2));
  view.drawImage(bitmap, left, top, size, size, 0, 0, crop.width, crop.height);
  const scale = crop.width / size;
  drawRing(view, (target.center[0] * bitmap.width - left) * scale,
    (target.center[1] * bitmap.height - top) * scale, target.radius * bitmap.width * scale,
    operatorColors[operatorStatus(target)]);
  setText($("rescan-caption"), target.id + " · " + operatorLabel(operatorStatus(target)));
}

function displayPipeline(data, active, images, urls) {
  const entries = Object.entries(data.variants);
  const panels = Object.entries(stages).map(([name, title]) => {
    const section = node("article", undefined, `panel stage stage-${name}`);
    section.dataset.stage = name;
    const columns = node("div", undefined, data.variants.A ? "stage-variants compare" : "stage-variants");
    columns.append(...entries.map(([key, variant]) => drawVariant(key, variant.stages[name], images)));
    section.append(node("h3", title), columns);
    return section;
  });
  const timings = entries.map(([key, variant]) =>
    `${key === "live" ? "" : key + " "}${variant.elapsed_ms.toFixed(1)} ms`);
  $("frame-id").textContent = [`分析帧 #${data.seq}`, ...timings].join(" · ");
  displayResult(data, active, panels, urls);

  const anchorViews = entries.map(([, variant]) => variant.stages.anchors);
  const source = anchorViews.reduce((a, b) => a.attempts.length > b.attempts.length ? a : b);
  const maxAnchors = Math.max(...anchorViews.map((view) => view.anchor_count));
  $("selectors").hidden = !source.attempts.length && !maxAnchors;
  $("attempt-control").hidden = !source.attempts.length;
  $("anchor-control").hidden = !maxAnchors;
  if (source.attempts.length) {
    const options = [[999, "最后一次"], ...source.attempts.map((label, i) => [i, `${i + 1} · ${label}`])];
    if (!options.some(([value]) => value === attempt)) attempt = 999;
    setOptions($("attempt"), options, attempt);
  }
  if (maxAnchors) {
    anchor = Math.min(anchor, maxAnchors - 1);
    setOptions($("anchor"), Array.from({length: maxAnchors}, (_, i) => [i, `#${i + 1}`]), anchor);
  }
}

async function loadImages(pending, signal, urls) {
  const images = new Map();
  async function worker() {
    while (pending.length) {
      const image = pending.shift();
      const response = await fetch(image.src, {signal});
      if (!response.ok) {
        const error = new Error("检测图像暂不可用");
        error.status = response.status;
        throw error;
      }
      const blob = await response.blob();
      signal.throwIfAborted();
      const url = URL.createObjectURL(blob);
      urls.add(url);
      const img = new Image();
      img.alt = image.title;
      img.src = url;
      await img.decode();
      images.set(image.src, {blob, img});
    }
  }
  await Promise.all(Array.from({length: Math.min(3, pending.length)}, worker));
  return images;
}

async function refreshPipeline(status, before) {
  if (batch || performance.now() < nextBatch) return;
  const signature = `${status.view}/${attempt}/${anchor}`;
  if (signature === painted) return;
  const request = new AbortController();
  batch = request;
  nextBatch = performance.now() + (status.mode === "frozen" ? 0 : 2000);
  let timedOut = false;
  const timeout = setTimeout(() => { timedOut = true; request.abort(); }, 6500);
  const urls = new Set();
  try {
    const query = new URLSearchParams({id: status.view, stage: "pipeline", attempt, anchor});
    const data = await api(`/api/view?${query}`, {signal: request.signal});
    const active = data.variants.live || data.variants.B;
    const pending = Object.values(data.variants).flatMap((variant) =>
      Object.values(variant.stages).flatMap((view) => view.images));
    const images = await loadImages(pending, request.signal, urls);
    if (before !== wanted || busy || latest?.view == null || latest.revision !== data.revision ||
        latest.face !== data.face || latest.profile_version !== data.profile_version) return;
    displayPipeline(data, active, images, urls);
    painted = `${data.id}/${attempt}/${anchor}`;
  } catch (error) {
    if (before !== wanted) return;
    if (timedOut || error.name !== "AbortError") {
      $("stage-placeholder").textContent = error.status === 410 ? "分析帧已过期，等待下一帧"
        : timedOut ? "加载超时，正在重试" : error.message;
      $("stage-placeholder").hidden = false;
      nextBatch = performance.now() + 2000;
    }
  } finally {
    clearTimeout(timeout);
    request.abort();
    if (displayedUrls !== urls) releaseUrls(urls);
    batch = null;
  }
}

async function poll() {
  const before = wanted;
  try {
    if (busy || scanBusy) return;
    const status = await api("/api/state", {signal: AbortSignal.timeout(1500)});
    if (before !== wanted || busy || scanBusy) return;
    const changed = latest?.revision !== status.revision || latest?.mode !== status.mode ||
      latest?.face !== status.face || latest?.profile_version !== status.profile_version ||
      (status.mode === "live" && latest?.available !== status.available) ||
      (latest?.view != null && status.view === null);
    latest = status;
    if (changed) lastInspectionRows = [];
    syncVideo();
    showState(status);
    if (changed) {
      invalidate();
      clearPipeline(pipelineMessage(status));
    }
    if (inspectionPage || status.view === null || !$("reference-settings").hidden) return;
    refreshPipeline(status, wanted);
  } catch (error) {
    if (before === wanted) {
      invalidate();
      clearPipeline("检测服务连接中");
      $("connection").dataset.status = "waiting";
      $("connection").textContent = "正在重连";
    }
  } finally {
    setTimeout(poll, inspectionPage ? 400 : 220);
  }
}

async function start() {
  metadata = await api("/api/info");
  for (const [face, spec] of Object.entries(metadata.faces)) {
    const button = node("button", spec.label);
    button.type = "button";
    button.dataset.face = face;
    button.addEventListener("click", () => control("face", {face}));
    $("face-picker").append(button);
  }
  for (const [key, spec] of Object.entries(metadata.parameters)) {
    const label = node("label", undefined, "param");
    const input = node("input");
    input.type = "number";
    input.id = key;
    input.min = spec.min;
    input.max = spec.max;
    input.step = spec.step;
    input.value = spec.default;
    input.title = `默认 ${spec.default}`;
    input.required = true;
    label.append(node("span", spec.label), input);
    $("fields").append(label);
  }
  latest = await api("/api/state");
  writeSettings(latest.settings);
  showState(latest);
  clearPipeline(pipelineMessage(latest));
  syncVideo();
  poll();
}

$("parameters").addEventListener("submit", (event) => {
  event.preventDefault();
  const settings = Object.fromEntries(Object.keys(metadata.parameters).map((key) => [key, $(key).valueAsNumber]));
  control("tune", {settings});
});
$("defaults").addEventListener("click", () => control("defaults"));
$("frame-action").addEventListener("click", () => latest.mode === "frozen"
  ? control("resume") : video.online && control("freeze", {seq: video.seq}));
$("reacquire").addEventListener("click", () => control("reacquire", {enabled: !latest.forced}));
$("attempt").addEventListener("change", () => {
  attempt = Number($("attempt").value);
  anchor = 0;
  invalidate();
  clearPipeline("正在加载中间图层", false);
});
$("anchor").addEventListener("change", () => {
  anchor = Number($("anchor").value);
  invalidate();
  clearPipeline("正在加载中间图层", false);
});
$("close-image").addEventListener("click", () => $("image-dialog").close());
$("rescan").addEventListener("click", () => latest?.hole && control("scan", {hole: latest.hole}));
$("trial-toggle").addEventListener("click", () => {
  if (!inspectionPage || !latest?.trial_available || busy || latest.mode !== "live") return;
  trialPreference = !trialEnabled;
  const url = new URL(location.href);
  if (trialPreference === Boolean(latest.trial_default)) url.searchParams.delete("trial");
  else url.searchParams.set("trial", trialPreference ? "1" : "0");
  history.replaceState(history.state, "", url);
  syncVideo();
});
$("scan-start").addEventListener("click", () => {
  if (workpiece() && !window.confirm("结束当前工件并开始新的扫描？已确认结果会保留在原工件记录中。")) return;
  scanAction("start");
});
$("scan-capture").addEventListener("click", () => scanAction("capture", {hole: latest.hole}));
$("scan-next").addEventListener("click", () => {
  const pending = Object.keys(latest.physical_ids ?? {}).filter((number) =>
    !["installed", "trial_match"].includes(operatorStatus(null, number)));
  const visible = new Set(lastInspectionRows.filter((row) => row.center).map((row) => row.id));
  const suggested = new Set(lastInspectionRows.filter(scanCandidate).map((row) => row.id));
  const priority = (number) => !visible.has(number) ? 3 : canScanAutomatically(number) ? 0
    : suggested.has(number) ? 1 : 2;
  const ordered = pending.sort((a, b) => priority(a) - priority(b));
  if (!ordered.length && workpiece()?.next_group && workpiece().next_group.face !== latest.face) {
    control("face", {face: workpiece().next_group.face});
    return;
  }
  const hole = ordered.find((number) => number !== latest.hole) || ordered[0];
  if (hole) control(visible.has(hole) ? "select" : "scan", {hole});
});
$("scan-recheck").addEventListener("click", () => {
  if (window.confirm("清除 " + latest.hole + " 的本轮结果并重新扫描？"))
    scanAction("recheck", {hole: latest.hole, event: workpiece().holes[latest.physical_ids[latest.hole]]?.event});
});
$("scan-close").addEventListener("click", () => $("scan-dialog").close());
$("scan-dialog").addEventListener("close", () => {
  clearTimeout(evidenceTimer);
  evidence = null;
  evidenceReady = false;
  $("scan-evidence").removeAttribute("src");
});
$("scan-evidence").addEventListener("load", () => {
  if (!evidence) return;
  evidenceReady = true;
  $("scan-installed").disabled = $("scan-missing").disabled = scanBusy;
});
$("scan-evidence").addEventListener("error", () => {
  if (evidence) scanMessage("scan-dialog-error", "无法加载孔口画面，请关闭后重新查看。");
});
for (const status of ["installed", "missing"]) {
  $("scan-" + status).addEventListener("click", () => {
    if (evidenceReady && evidence?.piece === workpiece()?.id)
      scanAction("confirm", {hole: evidence.hole, token: evidence.token, status});
  });
}

$("image-dialog").addEventListener("close", () => {
  if (enlargedUrl) URL.revokeObjectURL(enlargedUrl);
  enlargedUrl = null;
  $("image-large").removeAttribute("src");
});
start().catch((error) => notify(error.message, true));
