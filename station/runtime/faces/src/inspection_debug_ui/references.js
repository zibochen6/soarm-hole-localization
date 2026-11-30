"use strict";

const referenceWidth = 1440;
const referenceHeight = 2560;
const settings = {
  faces: [],
  selected: null,
  detail: null,
  dirty: false,
  busy: false,
  mode: "hole",
};

function referenceUrl(face, version, thumb = false) {
  const query = new URLSearchParams({face, version});
  if (thumb) query.set("size", "thumb");
  return "/api/reference-image?" + query.toString();
}

function referenceMessage(message, error = false) {
  $("ref-message").textContent = message;
  $("ref-message").classList.toggle("error", error);
}

function referenceOptions(select, entries, value) {
  select.replaceChildren(...entries.map(([id, label]) => {
    const option = node("option", label);
    option.value = id;
    return option;
  }));
  if (entries.some(([id]) => String(id) === String(value))) select.value = value;
}

function currentReferenceGroup() {
  const id = $("ref-group").value;
  const group = settings.detail.draft.marks.find((entry) => entry.id === id);
  const spec = settings.detail.face.groups.find((entry) => entry.id === id);
  return {group, spec};
}

function updateReferenceControls() {
  if ($("reference-settings").hidden || !settings.detail) return;
  const draft = settings.detail.draft;
  const ready = latest?.mode === "live" && latest.available && video.online && video.seq !== null;
  $("ref-capture").disabled = !ready || settings.busy || settings.dirty;
  $("ref-capture").textContent = draft ? "重拍参考图" : "拍摄参考图";
  $("ref-capture").title = settings.dirty ? "请先保存或撤销当前改动"
    : latest?.mode === "frozen" ? "请恢复直播后再拍摄" : ready ? "" : "等待相机直播";
  $("ref-edit").hidden = !settings.detail.face.active || Boolean(draft);
  $("ref-edit").disabled = settings.busy;
  $("ref-save-actions").hidden = !draft;
  $("ref-save").disabled = !draft || settings.busy;
  $("ref-discard-local").disabled = !settings.dirty || settings.busy;
  $("ref-activate").disabled = !draft || settings.busy || latest?.mode !== "live";
  $("ref-activate").title = latest?.mode === "frozen" ? "请恢复直播后再启用" : "";
  $("ref-calibration").inert = settings.busy;
  for (const card of $("reference-faces").children) {
    card.disabled = settings.busy || (settings.dirty && card.dataset.face !== settings.selected);
  }
}

function renderReferenceCards() {
  const cards = settings.faces.map((face) => {
    const button = node("button", undefined, "ref-face");
    button.type = "button";
    button.dataset.face = face.id;
    button.setAttribute("aria-pressed", String(face.id === settings.selected));
    const photo = face.active ? node("img") : node("span", "—", "ref-thumb-empty");
    if (face.active) {
      photo.alt = "";
      photo.loading = "lazy";
      photo.src = referenceUrl(face.id, face.active, true);
    }
    const text = node("span");
    text.append(node("strong", face.label),
      node("small", face.active ? `覆盖 ${face.covered}/${face.total}` : "未启用"),
      ...(face.draft ? [node("small", "有待标定草稿")] : []));
    button.append(photo, text);
    button.addEventListener("click", () => {
      if (settings.selected !== face.id && !settings.dirty) openReferenceFace(face.id);
    });
    return button;
  });
  $("reference-faces").replaceChildren(...cards);
  updateReferenceControls();
}

function svgElement(tag, props, text) {
  const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(props)) element.setAttribute(name, value);
  if (text) element.textContent = text;
  return element;
}

function drawReferenceOverlay() {
  const {group} = currentReferenceGroup();
  const overlay = $("ref-overlay");
  const selectedHole = $("ref-hole").value;
  const selectedAnchor = $("ref-anchor").value;
  const elements = [];
  for (const hole of group.holes) {
    const [x, y] = hole.center;
    const selected = settings.mode === "hole" && selectedHole === hole.id;
    const klass = `mark${hole.confirmed ? "" : " suggested"}${selected ? " selected" : ""}`;
    elements.push(svgElement("ellipse", {cx: x, cy: y, rx: hole.size[0] / 2, ry: hole.size[1] / 2, class: klass}),
      svgElement("text", {x: x + hole.size[0] / 2 + 8, y: y - 8}, hole.id));
  }
  group.anchors.forEach((anchor, index) => {
    const [x, y] = anchor.center;
    const r = anchor.radius;
    const selected = settings.mode === "anchor" && selectedAnchor === String(index);
    const klass = `mark anchor${anchor.confirmed ? "" : " suggested"}${selected ? " selected" : ""}`;
    elements.push(svgElement("rect", {x: x - r, y: y - r, width: r * 2, height: r * 2, class: klass}),
      svgElement("text", {x: x + r + 7, y: y - r}, `#${index + 1}`));
  });
  overlay.replaceChildren(...elements);
}

function renderMarks() {
  const {group, spec} = currentReferenceGroup();
  const holeId = $("ref-hole").value;
  referenceOptions($("ref-hole"), spec.holes.map(({id}) => {
    const found = group.holes.find((hole) => hole.id === id);
    return [id, `${id} · ${found ? found.confirmed ? "已标定" : "预填" : "未标定"}`];
  }), holeId);
  const hole = group.holes.find(({id}) => id === $("ref-hole").value);
  $("ref-hole-label").textContent = spec.holes.find(({id}) => id === $("ref-hole").value).label;
  $("ref-width").value = hole?.size[0] ?? 28;
  $("ref-height").value = hole?.size[1] ?? 28;
  $("ref-requirement").value = hole?.state ?? "pending";
  $("ref-remove-hole").disabled = !hole;

  const oldAnchor = $("ref-anchor").value;
  const anchorOptions = [["new", "新增锚点"], ...group.anchors.map((anchor, index) =>
    [index, `#${index + 1} · ${anchor.confirmed ? "已标定" : "预填"}`])];
  referenceOptions($("ref-anchor"), anchorOptions, oldAnchor);
  const anchor = group.anchors[Number($("ref-anchor").value)];
  $("ref-radius").value = anchor?.radius ?? 17;
  $("ref-remove-anchor").disabled = !anchor;
  $("ref-confirm").hidden = ![...group.anchors, ...group.holes].some((mark) => !mark.confirmed);
  $("ref-holes").hidden = settings.mode !== "hole";
  $("ref-anchors").hidden = settings.mode !== "anchor";
  $("ref-hole-mode").setAttribute("aria-pressed", String(settings.mode === "hole"));
  $("ref-anchor-mode").setAttribute("aria-pressed", String(settings.mode === "anchor"));
  $("ref-mark-hint").textContent = settings.mode === "hole" ? "点击参考图标记当前孔心。"
    : "在固定结构上选至少三个分散锚点，避开待检螺丝。";
  const confirmed = settings.detail.draft.marks.reduce((sum, mark) =>
    sum + mark.holes.filter((item) => item.confirmed).length, 0);
  $("ref-summary").textContent = `草稿已确认 ${confirmed}/${settings.detail.face.total} 孔`;
  drawReferenceOverlay();
  updateReferenceControls();
}

function renderReferenceEditor(resetGroup = false) {
  if (!settings.detail) return;
  const {face, draft} = settings.detail;
  $("ref-face-label").textContent = face.label;
  $("ref-photo-seq").textContent = draft?.seq != null ? `拍摄帧 #${draft.seq}` : "";
  $("ref-calibration").hidden = !draft;
  if (draft) {
    const photo = $("ref-image");
    if (photo.dataset.photo !== draft.reference || !photo.naturalWidth) {
      photo.dataset.photo = draft.reference;
      photo.src = referenceUrl(face.id, draft.version);
      $("ref-zoom").value = "1";
      $("ref-picture").dataset.zoom = "1";
      $("ref-image-scroll").scrollTo(0, 0);
    }
    const selected = resetGroup ? undefined : $("ref-group").value;
    referenceOptions($("ref-group"), face.groups.map(({id, name}) => [id, name]), selected);
    if (resetGroup) settings.mode = "hole";
    renderMarks();
  }
  updateReferenceControls();
}

function useReferenceResponse(response, resetGroup) {
  settings.detail = response;
  settings.dirty = false;
  settings.faces = settings.faces.map((face) => face.id === response.face.id ? response.face : face);
  renderReferenceCards();
  renderReferenceEditor(resetGroup);
}

async function openReferenceFace(face) {
  if (settings.busy) return;
  settings.busy = true;
  updateReferenceControls();
  try {
    const detail = await api("/api/references?" + new URLSearchParams({face}).toString());
    settings.selected = face;
    useReferenceResponse(detail, true);
    referenceMessage(detail.draft ? "选择部件和孔号，在照片上确认或调整标记。"
      : detail.face.active ? "可补标当前参考图，也可拍摄新图。" : "对准这一面后拍摄参考图。");
  } catch (error) {
    referenceMessage(error.message, true);
  } finally {
    settings.busy = false;
    updateReferenceControls();
  }
}

async function toggleReferenceSettings() {
  const panel = $("reference-settings");
  const opening = panel.hidden;
  panel.hidden = !opening;
  const workbench = panel.closest(".workbench");
  workbench.classList.toggle("configuring", opening);
  workbench.querySelector(".controls").hidden = opening;
  workbench.querySelector(".steps").hidden = opening;
  $("reference-toggle").textContent = opening ? (inspectionPage ? "返回检测" : "返回调试台") : "参考图设置";
  $("reference-toggle").setAttribute("aria-expanded", String(opening));
  invalidate();
  if (inspectionPage) {
    clearPipeline(latest ? pipelineMessage(latest) : "等待相机画面");
    syncVideo();
    if (latest) showVideoState(latest);
  }
  if (!opening || settings.dirty || settings.busy) return;
  try {
    const catalog = await api("/api/references");
    if (panel.hidden) return;
    settings.faces = catalog.faces;
    await openReferenceFace(latest?.face || "R");
  } catch (error) {
    referenceMessage(error.message, true);
  }
}

async function submitReference(action, details = {}) {
  if (settings.busy || !settings.detail) return;
  const face = settings.selected;
  const draft = settings.detail.draft;
  settings.busy = true;
  updateReferenceControls();
  referenceMessage(action === "activate" ? "正在校验孔位和锚点" : "正在保存");
  try {
    const result = await api("/api/references", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({action, face, version: draft?.version ?? null, ...details}),
    });
    useReferenceResponse(result, action === "capture" || action === "edit");
    referenceMessage({capture: "已拍摄。请确认预填，或按孔号补标。", edit: "可在当前参考图继续标定。",
      save: "草稿已保存", activate: `已启用 ${result.face.covered}/${result.face.total} 孔`}[action]);
  } catch (error) {
    if (error.payload?.draft) {
      const saved = error.payload.draft;
      useReferenceResponse({face: {...settings.detail.face, draft: saved.version}, draft: saved}, false);
    }
    referenceMessage(error.message, true);
  } finally {
    settings.busy = false;
    updateReferenceControls();
  }
}

function markChanged() {
  settings.dirty = true;
  referenceMessage("有未保存改动");
  renderMarks();
}

function currentHoleFields() {
  const size = [$("ref-width").valueAsNumber, $("ref-height").valueAsNumber];
  if (size.some((axis) => !Number.isInteger(axis) || axis < 12 || axis > 120)) {
    throw new Error("孔径须为 12–120 像素");
  }
  return {size, state: $("ref-requirement").value};
}

function checkMargin(center, margin) {
  const [x, y] = center;
  if (x < margin || x >= referenceWidth - margin || y < margin || y >= referenceHeight - margin) {
    throw new Error("标记区域超出照片，请检查位置或尺寸");
  }
}

function markReference(event) {
  if (settings.busy || !settings.detail?.draft || !$("ref-image").naturalWidth) return;
  const rect = $("ref-overlay").getBoundingClientRect();
  const center = [
    Math.min(referenceWidth - 1, Math.round((event.clientX - rect.left) * referenceWidth / rect.width)),
    Math.min(referenceHeight - 1, Math.round((event.clientY - rect.top) * referenceHeight / rect.height)),
  ];
  const {group} = currentReferenceGroup();
  try {
    if (settings.mode === "anchor") {
      const radius = $("ref-radius").valueAsNumber;
      if (!Number.isInteger(radius) || radius < 12 || radius > 40) throw new Error("锚点半径须为 12–40 像素");
      checkMargin(center, radius);
      const anchor = {center, radius, confirmed: true};
      const index = Number($("ref-anchor").value);
      if (Number.isNaN(index)) {
        if (group.anchors.length >= 8) throw new Error("每组最多标记八个锚点");
        group.anchors.push(anchor);
      } else {
        group.anchors[index] = anchor;
      }
    } else {
      const id = $("ref-hole").value;
      const fields = currentHoleFields();
      checkMargin(center, Math.max(...fields.size) >> 1);
      const hole = {id, center, ...fields, confirmed: true};
      group.holes = group.holes.filter((item) => item.id !== id);
      group.holes.push(hole);
    }
    markChanged();
  } catch (error) {
    referenceMessage(error.message, true);
  }
}

$("reference-toggle").addEventListener("click", toggleReferenceSettings);
document.addEventListener("soarm:camera-state", updateReferenceControls);
$("ref-capture").addEventListener("click", () => submitReference("capture", {seq: video.seq}));
$("ref-edit").addEventListener("click", () => submitReference("edit"));
$("ref-save").addEventListener("click", () => submitReference("save", {marks: settings.detail.draft.marks}));
$("ref-activate").addEventListener("click", () => submitReference("activate", {marks: settings.detail.draft.marks}));
$("ref-discard-local").addEventListener("click", () => openReferenceFace(settings.selected));
$("ref-group").addEventListener("change", renderMarks);
$("ref-hole").addEventListener("change", renderMarks);
$("ref-anchor").addEventListener("change", renderMarks);
$("ref-hole-mode").addEventListener("click", () => {settings.mode = "hole"; renderMarks();});
$("ref-anchor-mode").addEventListener("click", () => {settings.mode = "anchor"; renderMarks();});
$("ref-zoom").addEventListener("change", () => { $("ref-picture").dataset.zoom = $("ref-zoom").value; });
$("ref-overlay").addEventListener("click", markReference);
$("ref-confirm").addEventListener("click", () => {
  const {group} = currentReferenceGroup();
  for (const mark of [...group.holes, ...group.anchors]) mark.confirmed = true;
  markChanged();
});
$("ref-remove-hole").addEventListener("click", () => {
  const {group} = currentReferenceGroup();
  group.holes = group.holes.filter(({id}) => id !== $("ref-hole").value);
  markChanged();
});
$("ref-remove-anchor").addEventListener("click", () => {
  const {group} = currentReferenceGroup();
  group.anchors.splice(Number($("ref-anchor").value), 1);
  $("ref-anchor").value = "new";
  markChanged();
});
for (const field of ["ref-width", "ref-height", "ref-requirement"]) {
  $(field).addEventListener("change", () => {
    const {group} = currentReferenceGroup();
    const hole = group.holes.find(({id}) => id === $("ref-hole").value);
    if (!hole) return;
    try {
      const fields = currentHoleFields();
      checkMargin(hole.center, Math.max(...fields.size) >> 1);
      Object.assign(hole, fields);
      markChanged();
    } catch (error) {
      referenceMessage(error.message, true);
      renderMarks();
    }
  });
}
$("ref-radius").addEventListener("change", () => {
  const {group} = currentReferenceGroup();
  const anchor = group.anchors[Number($("ref-anchor").value)];
  if (!anchor) return;
  const radius = $("ref-radius").valueAsNumber;
  try {
    if (!Number.isInteger(radius) || radius < 12 || radius > 40) throw new Error("锚点半径须为 12–40 像素");
    checkMargin(anchor.center, radius);
    anchor.radius = radius;
    markChanged();
  } catch (error) {
    referenceMessage(error.message, true);
    renderMarks();
  }
});
