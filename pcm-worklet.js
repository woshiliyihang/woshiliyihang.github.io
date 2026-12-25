// PCM 采集 worklet：输入 16kHz 单声道，每约 100ms 向主线程推送一段 Float32Array
class PcmCollector extends AudioWorkletProcessor {
  constructor() {
    super();
    this.buf = [];
    this.count = 0;
    this.paused = false;
    this.port.onmessage = (e) => {
      if (e.data && e.data.cmd === 'pause') this.paused = true;
      if (e.data && e.data.cmd === 'resume') this.paused = false;
    };
  }

  process(inputs) {
    if (!this.paused) {
      const ch = inputs[0] && inputs[0][0];
      if (ch && ch.length) {
        this.buf.push(new Float32Array(ch));
        this.count += ch.length;
      }
    }
    // 16000Hz 下 1600 样本 = 100ms
    if (this.count >= 1600) {
      const out = new Float32Array(this.count);
      let o = 0;
      for (const b of this.buf) {
        out.set(b, o);
        o += b.length;
      }
      this.buf = [];
      this.count = 0;
      this.port.postMessage(out, [out.buffer]);
    }
    return true;
  }
}

registerProcessor('pcm-collector', PcmCollector);
