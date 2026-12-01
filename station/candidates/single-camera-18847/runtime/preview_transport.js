const timingEnabled = new URLSearchParams(location.search).get('timing') === '1';
const previewDraws = [];
const delay = ms => new Promise(resolve => setTimeout(resolve, ms));

function showPreview(image, frame) {
 if (picture && picture.stream !== frame.stream) {
  references.clear(); labelOffsets.clear(); meta = null;
 }
 previousImage?.close(); previousImage = image; verificationPixels = null;
 if (stage.width !== image.width || stage.height !== image.height) {
  stage.width = image.width; stage.height = image.height;
 }
 videoCtx.drawImage(image, 0, 0);
 if (timingEnabled) {
  previewDraws.push({seq:frame.seq,t:performance.now(),arrival:frame.arrival});
  if (previewDraws.length>16000) previewDraws.splice(0,1000);
 }
 picture = frame; modelVersion = frame.model; lastVideoAt = performance.now();
 stage.dataset.seq = frame.seq; stage.dataset.arrival = frame.arrival; delete stage.dataset.stalled;
 drawConfirmedHoles(exactDetection(frame));
}

async function receiveVideo(signal) {
 const active = () => !signal.aborted;
 while (active()) {
  let queued = null, decoding = false, ended = false;
  async function drawNewest() {
   if (decoding) return;
   decoding = true;
   try {
    while (queued && active() && !ended) {
     const next = queued; queued = null;
     const bitmap = await createImageBitmap(new Blob([next.jpeg], {type:'image/jpeg'}));
     await new Promise(resolve => requestAnimationFrame(resolve));
     if (active() && !ended) showPreview(bitmap, next.frame);
     else bitmap.close();
    }
   } catch (error) {
    if (active()) console.warn('preview decode', error);
   } finally { decoding = false; }
  }
  try {
   const response = await fetch('/preview-stream', {cache:'no-store',signal});
   if (!response.ok) throw Error('preview');
   const packets = new PreviewPackets((seq,jpeg,metadata) => {
    queued = {jpeg, frame:{...JSON.parse(previewText.decode(metadata)),seq:String(seq)}};
    void drawNewest();
   }, true);
   const reader = response.body.getReader();
   try {
    while (active()) {
     const {done,value} = await reader.read();
     if (done) break;
     packets.push(value);
    }
   } finally { await reader.cancel(); }
  } catch (error) {
   if (active() && !(error instanceof TypeError)) console.warn('preview stream', error);
  } finally { ended = true; }
  if (active()) await delay(120);
 }
}

async function receivePoints(signal) {
 let after = -1;
 while (!signal.aborted) {
  try {
   const response = await fetch('/points?after='+after, {cache:'no-store',
    signal:AbortSignal.any([signal,AbortSignal.timeout(2400)])});
   if (!response.ok) throw Error('points');
   const data = await response.json();
   if (signal.aborted) return;
   after = data.version; detections.set(data.version, data);
   if (detections.size > 12) detections.delete(detections.keys().next().value);
   if (picture && exactDetection(picture) === data && performance.now()-lastVideoAt < 100) drawConfirmedHoles(data);
  } catch { if (!signal.aborted) await delay(80); }
 }
}

function start() {
 controller?.abort();
 controller = new AbortController();
 if (!running || document.hidden) return;
 receiveVideo(controller.signal);
 receivePoints(controller.signal);
}
setInterval(() => {
 if (!running || document.hidden || !picture || stage.dataset.stalled) return;
 if (performance.now()-lastVideoAt > CAMERA_TIMEOUT_MS) {
  stage.dataset.stalled = '1';
  setText('side','相机连接中');
  setText('seq','最近画面');
  paint();
 }
}, 60);
$('toggle').onclick = () => {
 running = !running; $('toggle').textContent = running ? '暂停' : '继续'; start();
 if (!running) { setText('side','已暂停'); paint(); }
};
document.addEventListener('visibilitychange',start);
start();
