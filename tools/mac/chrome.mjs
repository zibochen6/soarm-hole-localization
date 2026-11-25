// Sample animation frames in a dedicated Mac Chrome tab with its own profile.
import {spawn} from 'node:child_process';
import {mkdtemp, readFile, rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {setTimeout as delay} from 'node:timers/promises';

export async function withChrome(action) {
  const profile = await mkdtemp(join(tmpdir(), 'soarm-mac-render-'));
  const chrome = spawn('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', [
    '--headless=new', '--no-first-run', '--no-default-browser-check', '--disable-background-networking',
    '--remote-debugging-address=127.0.0.1', '--remote-debugging-port=0', '--window-size=1280,900',
    '--user-data-dir=' + profile, 'about:blank'
  ], {stdio:'ignore'});
  const closed = new Promise(resolve => chrome.once('exit', resolve));
  const pending = new Map();
  let ws;
  try {
    let port;
    for (let i = 0; i < 100 && !port; i++) {
      try { port = Number((await readFile(join(profile, 'DevToolsActivePort'), 'utf8')).split('\n')[0]); }
      catch { await delay(100); }
    }
    if (!port) throw Error('Chrome did not expose its isolated test tab');
    const pages = await (await fetch('http://127.0.0.1:' + port + '/json/list', {signal:AbortSignal.timeout(5000)})).json();
    const page = pages.find(p => p.type === 'page');
    ws = new WebSocket(page.webSocketDebuggerUrl);
    await new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(Error('Chrome debugging socket did not open')), 5000);
      ws.onopen = () => { clearTimeout(timer); resolve(); };
      ws.onerror = () => { clearTimeout(timer); reject(Error('Chrome debugging socket failed')); };
    });
    ws.onclose = () => {
      for (const request of pending.values()) request.reject(Error('Chrome debugging socket closed'));
      pending.clear();
    };
    ws.onmessage = event => {
      const message = JSON.parse(event.data);
      const request = pending.get(message.id);
      if (!request) return;
      pending.delete(message.id);
      if (message.error) request.reject(Error(message.error.message));
      else request.resolve(message.result);
    };
    let id = 0;
    const send = (method, params = {}) => new Promise((resolve, reject) => {
      const n = ++id;
      const timer = setTimeout(() => { pending.delete(n); reject(Error('Chrome timed out on ' + method)); }, 48000);
      pending.set(n, {
        resolve: value => { clearTimeout(timer); resolve(value); },
        reject: error => { clearTimeout(timer); reject(error); }
      });
      ws.send(JSON.stringify({id:n, method, params}));
    });
    const evaluate = async expression => {
      const result = await send('Runtime.evaluate', {expression, awaitPromise:true, returnByValue:true, timeout:43000});
      if (result.exceptionDetails) throw Error(result.exceptionDetails.exception?.description ?? 'Page evaluation failed');
      return result.result.value;
    };
    return await action({send, evaluate});
  } finally {
    ws?.close();
    chrome.kill('SIGTERM');
    await Promise.race([closed, delay(3000)]);
    if (chrome.exitCode === null && chrome.signalCode === null) { chrome.kill('SIGKILL'); await closed; }
    await rm(profile, {force:true, recursive:true, maxRetries:3, retryDelay:250});
  }
}
