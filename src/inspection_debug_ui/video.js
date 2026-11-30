"use strict";

// Header: camera sequence (u64), optional metadata length (u32), JPEG length (u32).
const previewText = new TextDecoder();
class PreviewPackets {
  constructor(publish, withMetadata = false) {
    this.publish = publish;
    this.withMetadata = withMetadata;
    this.header = new Uint8Array(withMetadata ? 16 : 12);
    this.used = 0;
    this.jpeg = null;
  }

  push(chunk) {
    let pos = 0;
    while (pos < chunk.length) {
      const target = this.jpeg || this.header;
      const count = Math.min(target.length - this.used, chunk.length - pos);
      target.set(chunk.subarray(pos, pos + count), this.used);
      pos += count;
      this.used += count;
      if (this.used < target.length) continue;
      this.used = 0;
      if (this.jpeg) {
        this.publish(this.seq, this.jpeg.subarray(this.metadataSize), this.jpeg.subarray(0, this.metadataSize));
        this.jpeg = null;
      } else {
        const header = new DataView(this.header.buffer);
        this.metadataSize = this.withMetadata ? header.getUint32(8) : 0;
        const size = header.getUint32(this.withMetadata ? 12 : 8);
        if (!size || size > 2 * 1024 * 1024 || this.metadataSize > 32768) throw new Error("直播帧格式异常");
        this.seq = Number(header.getBigUint64(0));
        this.jpeg = new Uint8Array(size + this.metadataSize);
      }
    }
  }
}

class LiveVideo {
  constructor(canvas, onState, onFrame = null) {
    this.canvas = canvas;
    this.context = canvas.getContext("2d", {alpha: false});
    this.onState = onState;
    this.onFrame = onFrame;
    this.live = null;
    this.seq = null;
    this.online = false;
    this.samples = [];
    this.received = 0;
    this.presented = 0;
  }

  paint(bitmap, seq, live, metadata) {
    if (bitmap.width !== this.canvas.width || bitmap.height !== this.canvas.height) {
      this.canvas.width = bitmap.width;
      this.canvas.height = bitmap.height;
    }
    this.context.drawImage(bitmap, 0, 0);
    this.seq = seq;
    this.onFrame?.(bitmap, metadata, seq);
    if (live) {
      this.presented++;
      this.samples.push(performance.now());
      if (this.samples.length >= 2000) this.samples.splice(0, 400);
      if (!this.online) {
        this.online = true;
        this.onState();
      }
    }
  }

  pause() {
    if (this.live) this.live.abort.abort();
    this.live = null;
    this.online = false;
  }

  start() {
    if (this.live) return;
    this.cancelFrozen();
    this.seq = null;
    const live = {abort: new AbortController(), pending: null, painting: false};
    this.live = live;
    this.onState();
    this.read(live);
  }

  async showFrozen(seq) {
    this.pause();
    if (this.seq === seq || this.frozenRequest?.seq === seq) return;
    this.cancelFrozen();
    const request = {seq, abort: new AbortController()};
    this.frozenRequest = request;
    try {
      const response = await fetch(`/api/frozen-preview?seq=${seq}`, {signal: request.abort.signal});
      if (!response.ok) throw new Error("冻结图像暂不可用");
      const bitmap = await createImageBitmap(await response.blob());
      try {
        if (this.frozenRequest === request) {
          this.paint(bitmap, seq, false);
          this.onState();
        }
      } finally {
        bitmap.close();
      }
    } catch (error) {
      if (this.frozenRequest === request) this.onState(error.message);
    } finally {
      if (this.frozenRequest === request) this.frozenRequest = null;
    }
  }

  cancelFrozen() {
    this.frozenRequest?.abort.abort();
    this.frozenRequest = null;
  }

  async read(live) {
    while (this.live === live) {
      const abort = new AbortController();
      const cancel = () => abort.abort();
      live.abort.signal.addEventListener("abort", cancel, {once: true});
      let watchdog = setTimeout(cancel, 2400);
      let reader;
      try {
        const endpoint = this.onFrame ? "/api/inspection-preview" + (this.trial ? "?trial=1" : "") : "/api/preview";
        const response = await fetch(endpoint, {cache: "no-store", signal: abort.signal});
        if (!response.ok || !response.body) throw new Error("直播连接失败");
        reader = response.body.getReader();
        const parser = new PreviewPackets((seq, jpeg, metadata) => {
          this.received++;
          live.pending = {seq, jpeg, metadata};
        }, Boolean(this.onFrame));
        while (this.live === live) {
          const {value, done} = await reader.read();
          if (done) break;
          clearTimeout(watchdog);
          watchdog = setTimeout(cancel, 2400);
          parser.push(value);
          this.draw(live);
        }
      } catch {
        // A closed stream or stalled read reconnects to the newest available frame.
      } finally {
        clearTimeout(watchdog);
        abort.abort();
        reader?.releaseLock();
        live.abort.signal.removeEventListener("abort", cancel);
      }
      if (this.live === live) {
        this.online = false;
        this.seq = null;
        this.live = null;
        this.onState();
        await new Promise((resolve) => setTimeout(resolve, 350));
        // Keep the reconnect cancellable while a freeze or another state change is pending.
        if (!live.abort.signal.aborted && !this.live && this.onReconnect()) this.start();
        return;
      }
    }
  }

  async draw(live) {
    if (live.painting || !live.pending) return;
    live.painting = true;
    try {
      while (this.live === live && live.pending) {
        const {seq, jpeg, metadata} = live.pending;
        live.pending = null;
        const bitmap = await createImageBitmap(new Blob([jpeg], {type: "image/jpeg"}));
        try {
          // The camera already paces the stream. Inactive windows can throttle rAF
          // even while the canvas remains visible alongside another app.
          if (this.live === live && (this.seq === null || seq > this.seq)) {
            const data = metadata.length ? JSON.parse(previewText.decode(metadata)) : null;
            this.paint(bitmap, seq, true, data);
          }
        } finally {
          bitmap.close();
        }
      }
    } catch {
      // A malformed frame is discarded. The next complete packet can still render.
    } finally {
      live.painting = false;
    }
  }

  metrics() {
    return {seq: this.seq, received: this.received, presented: this.presented,
      samples: this.samples.slice(), online: this.online};
  }
}
