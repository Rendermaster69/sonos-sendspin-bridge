// Records the microphone in blocks, each tagged with the audio-context frame of its
// first sample, so the page knows exactly when every sample was recorded.
class Recorder extends AudioWorkletProcessor {
  constructor() {
    super();
    this.buf = new Float32Array(2048);
    this.n = 0;
    this.start = 0;
  }

  flush() {
    if (this.n === 0) return;
    const data = this.buf.slice(0, this.n);
    this.port.postMessage({ frame: this.start, data }, [data.buffer]);
    this.buf = new Float32Array(2048);
    this.n = 0;
  }

  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    const len = ch ? ch.length : 128;
    if (this.n > 0 && (currentFrame !== this.start + this.n || this.n + len > this.buf.length)) this.flush();
    if (this.n === 0) this.start = currentFrame;
    if (ch) this.buf.set(ch, this.n);
    this.n += len;
    if (this.n >= this.buf.length) this.flush();
    return true;
  }
}

registerProcessor("recorder", Recorder);
