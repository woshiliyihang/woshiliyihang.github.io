// 语音识别 Worker：WASM 运行时（VAD + SenseVoice 离线模型）在独立线程中运行，
// 避免识别解码阻塞界面与音频采集。
// 一个 VAD 实例派生两个流（0 = 麦克风/我，1 = 系统声音/对方），共享同一个离线识别器。

const CACHE_NAME = 'sherpa-runtime';
const SAMPLE_RATE = 16000;

let cacheHit = false;

const isCacheable = (url) => typeof url === 'string' && url.indexOf('/sherpa/') !== -1 && /\.(data|wasm)$/.test(url);
const canCache = typeof caches !== 'undefined';
const origFetch = self.fetch.bind(self);

// GitHub 限制单文件 ≤100MB，229MB 的模型 .data 拆成 /model-parts/ 下的分片；
// 命中该 URL 时按分片流式拼接并回填缓存。分片不存在（如本地开发）时回退原始 URL。
const MODEL_PARTS = {
  '/sherpa/sherpa-onnx-wasm-main-vad-asr.data': {
    total: 240193589,
    parts: [
      '/model-parts/sherpa-onnx-wasm-main-vad-asr.data.0',
      '/model-parts/sherpa-onnx-wasm-main-vad-asr.data.1',
      '/model-parts/sherpa-onnx-wasm-main-vad-asr.data.2',
      '/model-parts/sherpa-onnx-wasm-main-vad-asr.data.3',
      '/model-parts/sherpa-onnx-wasm-main-vad-asr.data.4',
    ],
  },
};

function fetchModelParts(meta) {
  return origFetch(meta.parts[0])
    .then((first) => {
      const type = first.headers.get('content-type') || '';
      // 校验第 0 片，避免把开发服务器 SPA 回退的 index.html 误当成分片；
      // 注意 Pages 会 gzip 压缩，Content-Length 不等于解压后大小，故按解压字节数校验
      if (!first.ok || first.status === 206 || /text\/html/i.test(type)) {
        if (first.body) first.body.cancel().catch(() => {});
        return null;
      }
      const stream = new ReadableStream({
        async start(controller) {
          try {
            let resp = first;
            let received = 0;
            for (let i = 0; i < meta.parts.length; i++) {
              if (i > 0) {
                resp = await origFetch(meta.parts[i]);
                if (!resp.ok) throw new Error(`模型分片下载失败：${meta.parts[i]} (HTTP ${resp.status})`);
              }
              const reader = resp.body.getReader();
              for (;;) {
                const { done, value } = await reader.read();
                if (done) break;
                received += value.length;
                controller.enqueue(value);
              }
            }
            if (received !== meta.total) throw new Error(`模型分片大小不符：${received}/${meta.total}`);
            controller.close();
          } catch (e) {
            controller.error(e);
          }
        },
      });
      return new Response(stream, {
        status: 200,
        headers: { 'Content-Type': 'application/octet-stream', 'Content-Length': String(meta.total) },
      });
    })
    .catch(() => null);
}

// 模型文件（.data/.wasm）持久缓存：命中直接返回本地副本，未命中下载后写入 Cache Storage
self.fetch = function (input, init) {
  const url = typeof input === 'string' ? input : input && input.url;
  if (canCache && isCacheable(url)) {
    return caches
      .open(CACHE_NAME)
      .then((cache) =>
        cache.match(url).then((hit) => {
          if (hit) {
            cacheHit = true;
            return hit;
          }
          cacheHit = false;
          let pathname = '';
          try {
            pathname = new URL(url, self.location.href).pathname;
          } catch (e) {
            /* 忽略 */
          }
          const meta = MODEL_PARTS[pathname];
          const pending = meta
            ? fetchModelParts(meta).then((r) => r || origFetch(input, init))
            : origFetch(input, init);
          return pending.then((resp) => {
            if (resp && resp.ok && resp.status === 200) {
              try {
                cache.put(url, resp.clone()).catch(() => {});
              } catch (e) {
                /* 忽略 */
              }
            }
            return resp;
          });
        }),
      )
      .catch(() => origFetch(input, init));
  }
  return origFetch(input, init);
};

const post = (m) => self.postMessage(m);

// 未捕获异常（如模型文件请求失败）也要上报，避免界面永久停在“引擎加载中…”
self.addEventListener('unhandledrejection', (ev) => {
  const r = ev.reason;
  post({ type: 'error', message: String((r && r.message) || r || 'unhandled error') });
});
self.addEventListener('error', (ev) => {
  post({ type: 'error', message: String(ev.message || 'worker error') });
});

let lastStatusAt = 0;
// 下载进度事件可能非常密集（每个数据块一次），节流后再上报
function emitStatus(s) {
  const now = Date.now();
  const m = /Downloading data\.\.\. \((\d+)\/(\d+)\)/.exec(s);
  if (m && Number(m[1]) < Number(m[2]) && now - lastStatusAt < 150) return;
  lastStatusAt = now;
  post({ type: 'status', status: s, cacheHit });
}

self.Module = {
  locateFile: (path) => '/sherpa/' + path,
  setStatus: (s) => emitStatus(s || ''),
  onRuntimeInitialized: () => initEngine(),
  onAbort: (err) => post({ type: 'error', message: String(err) }),
};

importScripts(
  '/sherpa/sherpa-onnx-online-stream.js',
  '/sherpa/sherpa-onnx-asr.js',
  '/sherpa/sherpa-onnx-vad.js',
  '/sherpa/sherpa-onnx-wasm-main-vad-asr.js',
);

let vad = null;
let recognizer = null;
// pipelines[0] = 麦克风（我），pipelines[1] = 系统声音（对方）
const pipelines = [null, null];
let lastBusy = false;

function initEngine() {
  try {
    post({ type: 'status', status: 'Running...', cacheHit });
    vad = createVad(self.Module, {
      sileroVad: {
        model: 'silero_vad.onnx',
        threshold: 0.5,
        minSilenceDuration: 0.5,
        minSpeechDuration: 0.25,
        windowSize: 512,
        maxSpeechDuration: 20,
      },
      tenVad: {
        model: '',
        threshold: 0.5,
        minSilenceDuration: 0.5,
        minSpeechDuration: 0.25,
        windowSize: 256,
        maxSpeechDuration: 20,
      },
      fireRedVad: { model: '' },
      sampleRate: SAMPLE_RATE,
      numThreads: 1,
      provider: 'cpu',
      debug: 0,
      bufferSizeInSeconds: 30,
    });
    recognizer = new globalThis[Symbol.for('sherpaOnnx.OfflineRecognizer')](
      {
        featConfig: { sampleRate: SAMPLE_RATE, featureDim: 80 },
        modelConfig: {
          senseVoice: { model: 'sense-voice.onnx', language: '', useInverseTextNormalization: 1 },
          tokens: 'tokens.txt',
          numThreads: 1,
          provider: 'cpu',
          debug: 0,
        },
      },
      self.Module,
    );
    for (let ch = 0; ch < 2; ch++) {
      pipelines[ch] = { stream: vad.createStream(), base: 0, fed: 0 };
    }
    post({ type: 'ready' });
  } catch (e) {
    post({ type: 'error', message: e && e.message ? e.message : String(e) });
  }
}

function decodeSegment(ch, seg) {
  const stream = recognizer.createStream();
  try {
    stream.acceptWaveform(SAMPLE_RATE, seg.samples);
    recognizer.decode(stream);
    const r = recognizer.getResult(stream);
    let text = ((r && r.text) || '').trim();
    if (!text) return;
    if (!/[，。！？、；：,.!?…]$/.test(text)) text += '。';
    const p = pipelines[ch];
    const start = (p.base + seg.start) / SAMPLE_RATE;
    const end = start + seg.samples.length / SAMPLE_RATE;
    post({ type: 'segment', speaker: ch === 0 ? 'self' : 'remote', start, end, text });
  } finally {
    stream.free();
  }
}

function drainSegments(ch) {
  const p = pipelines[ch];
  while (!vad.isEmpty(p.stream)) {
    const seg = vad.front(p.stream);
    vad.pop(p.stream);
    if (seg && seg.start >= 0 && seg.samples.length > 0) decodeSegment(ch, seg);
  }
}

function updateActivity() {
  let busy = false;
  for (const p of pipelines) {
    if (p && vad.isDetected(p.stream)) busy = true;
  }
  if (busy !== lastBusy) {
    lastBusy = busy;
    post({ type: 'activity', busy });
  }
}

function feed(ch, samples) {
  const p = pipelines[ch];
  if (!p || !samples || samples.length === 0) return;
  p.stream.acceptWaveform(SAMPLE_RATE, samples);
  p.fed += samples.length;
  while (vad.isReady(p.stream)) {
    vad.process(p.stream);
    if (!vad.isEmpty(p.stream)) drainSegments(ch);
  }
  updateActivity();
}

function resetState(resetBase) {
  for (const p of pipelines) {
    if (!p) continue;
    vad.reset(p.stream);
    p.base = resetBase ? 0 : p.base + p.fed;
    p.fed = 0;
  }
  if (lastBusy) {
    lastBusy = false;
    post({ type: 'activity', busy: false });
  }
}

// 冲刷 VAD，解码残留语音，然后重置以便下一段（暂停/结束/继续）
function flushAll(reason) {
  for (let ch = 0; ch < 2; ch++) {
    const p = pipelines[ch];
    if (!p) continue;
    vad.flush(p.stream);
    drainSegments(ch);
  }
  resetState(false);
  post({ type: 'flushed', reason });
}

self.onmessage = (ev) => {
  const m = ev.data;
  if (!m || !recognizer) return;
  try {
    switch (m.type) {
      case 'start':
        resetState(true);
        break;
      case 'feed':
        feed(m.ch, m.pcm);
        break;
      case 'pause':
      case 'stop':
        flushAll(m.type);
        break;
      case 'cancel':
        resetState(true);
        break;
    }
  } catch (e) {
    post({ type: 'error', message: e && e.message ? e.message : String(e) });
  }
};
