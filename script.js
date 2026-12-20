// ===== settings (must match training) =====
const SR = 16000, N = 24000, RING = SR * 6;            // wake window 1.5 s, buffer 6 s
const W_NFFT = 400, W_HOP = 160, W_NB = 40, W_NF = 201, W_FR = 151;
const C_CLIP = 32000, C_NFFT = 512, C_WIN = 400, C_OFF = 56, C_HOP = 160, C_NB = 40, C_NF = 257, C_FR = 197;
const NEED = 2, TICK_MS = 200, MIN_RMS = 0.003, WAKE_COOLDOWN = 1500;
const DELAY = 0.3, CAP = 2.5, MIN_CONF = 0.6;           // wait 300 ms after wake, record 2.5 s
const $ = id => document.getElementById(id);

// ===== wake-word features (torchaudio MelSpectrogram + dB) =====
const wWin = new Float32Array(W_NFFT).map((_, i) => 0.5 - 0.5 * Math.cos(2 * Math.PI * i / W_NFFT));
const wCos = new Float32Array(W_NF * W_NFFT), wSin = new Float32Array(W_NF * W_NFFT);
for (let k = 0; k < W_NF; k++) for (let n = 0; n < W_NFFT; n++) {
  const a = 2 * Math.PI * k * n / W_NFFT; wCos[k * W_NFFT + n] = Math.cos(a); wSin[k * W_NFFT + n] = Math.sin(a);
}
const hz2mel = f => 2595 * Math.log10(1 + f / 700), mel2hz = m => 700 * (10 ** (m / 2595) - 1);
const wFb = new Float32Array(W_NB * W_NF);
{
  const fp = Array.from({length: W_NB + 2}, (_, i) => mel2hz(hz2mel(SR / 2) * i / (W_NB + 1)));
  for (let m = 0; m < W_NB; m++) for (let k = 0; k < W_NF; k++) {
    const f = k * (SR / 2) / (W_NF - 1);
    wFb[m * W_NF + k] = Math.max(0, Math.min((f - fp[m]) / (fp[m + 1] - fp[m]), (fp[m + 2] - f) / (fp[m + 2] - fp[m + 1])));
  }
}
function wakeFeatures(x) {
  const pad = new Float32Array(N + W_NFFT);
  for (let i = 0; i < pad.length; i++) { let j = i - W_NFFT / 2; if (j < 0) j = -j; if (j >= N) j = 2 * (N - 1) - j; pad[i] = x[j]; }
  const out = new Float32Array(W_NB * W_FR), fr = new Float32Array(W_NFFT), p = new Float32Array(W_NF);
  for (let t = 0; t < W_FR; t++) {
    for (let n = 0; n < W_NFFT; n++) fr[n] = pad[t * W_HOP + n] * wWin[n];
    for (let k = 0; k < W_NF; k++) {
      let re = 0, im = 0; const o = k * W_NFFT;
      for (let n = 0; n < W_NFFT; n++) { re += fr[n] * wCos[o + n]; im += fr[n] * wSin[o + n]; }
      p[k] = re * re + im * im;
    }
    for (let m = 0; m < W_NB; m++) {
      let s = 0; for (let k = 0; k < W_NF; k++) s += wFb[m * W_NF + k] * p[k];
      out[m * W_FR + t] = 10 * Math.log10(Math.max(s, 1e-10));
    }
  }
  return normalize(out, 1, 1e-6);                // unbiased std
}
function normalize(a, ddof, eps) {
  let mu = 0; for (const v of a) mu += v; mu /= a.length;
  let ss = 0; for (const v of a) ss += (v - mu) ** 2;
  const sd = Math.sqrt(ss / (a.length - ddof));
  for (let i = 0; i < a.length; i++) a[i] = (a[i] - mu) / (sd + eps);
  return a;
}

// ===== command features (matches config.json; verified against test_vector) =====
const cWin = new Float32Array(C_WIN).map((_, i) => 0.5 - 0.5 * Math.cos(2 * Math.PI * i / C_WIN));
const cCos = new Float32Array(C_NF * C_WIN), cSin = new Float32Array(C_NF * C_WIN);
for (let k = 0; k < C_NF; k++) for (let n = 0; n < C_WIN; n++) {   // window sits at offset 56 inside the 512 frame
  const a = 2 * Math.PI * k * (C_OFF + n) / C_NFFT; cCos[k * C_WIN + n] = Math.cos(a); cSin[k * C_WIN + n] = Math.sin(a);
}
let cFb = null, labels = [];
function cmdFeatures(x) {                        // x: Float32Array(32000), no center padding
  const out = new Float32Array(C_NB * C_FR), fr = new Float32Array(C_WIN), p = new Float32Array(C_NF);
  for (let t = 0; t < C_FR; t++) {
    for (let n = 0; n < C_WIN; n++) fr[n] = x[t * C_HOP + C_OFF + n] * cWin[n];
    for (let k = 0; k < C_NF; k++) {
      let re = 0, im = 0; const o = k * C_WIN;
      for (let n = 0; n < C_WIN; n++) { re += fr[n] * cCos[o + n]; im += fr[n] * cSin[o + n]; }
      p[k] = re * re + im * im;
    }
    for (let m = 0; m < C_NB; m++) {
      let s = 0; for (let k = 0; k < C_NF; k++) s += cFb[m][k] * p[k];
      out[m * C_FR + t] = Math.log(s + 1e-6);
    }
  }
  return normalize(out, 0, 1e-5);                // population std
}

// ===== models =====
let wakeSess, cmdSess;
ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.17.1/dist/';
ort.env.wasm.numThreads = 1;
const wakeProb = async f => (await wakeSess.run({mel: new ort.Tensor('float32', f, [1, 1, W_NB, W_FR])})).prob.data[0];
const cmdLogits = async f => Array.from((await cmdSess.run({mel: new ort.Tensor('float32', f, [1, 1, C_NB, C_FR])})).logits.data);
const softmax = z => { const m = Math.max(...z), e = z.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b); return e.map(v => v / s); };
(async () => {
  try {
    const o = {executionProviders: ['wasm']};
    [wakeSess, cmdSess] = await Promise.all([ort.InferenceSession.create('wakeword.onnx', o), ort.InferenceSession.create('sindhi_cmd.onnx', o)]);
    labels = (await (await fetch('config.json')).json()).labels;
    cFb = await (await fetch('mel_filterbank.json')).json();
    $('go').disabled = false; $('go').textContent = 'Start listening'; setState('Ready');
  } catch (e) { $('go').textContent = 'Load failed'; $('status').textContent = String(e); }
})();

// ===== command clip prep: VAD-centered 2 s clip, peak-normalised to 0.9 (assumed; tune if needed) =====
function prepClip(seg) {
  const fl = 320, hop = 160, rms = [];
  for (let i = 0; i + fl <= seg.length; i += hop) { let s = 0; for (let j = 0; j < fl; j++) s += seg[i + j] ** 2; rms.push(Math.sqrt(s / fl)); }
  const sorted = [...rms].sort((a, b) => a - b), noise = sorted[Math.floor(sorted.length * 0.1)], top = sorted[sorted.length - 1];
  const thr = Math.max(noise * 3, top * 0.15, 0.004);
  const idx = rms.map((v, i) => v > thr ? i : -1).filter(i => i >= 0);
  if (!idx.length) return null;
  const mid = ((idx[0] + idx[idx.length - 1]) / 2) * hop + fl / 2;       // center of speech, in samples
  const start = Math.round(mid - C_CLIP / 2), clip = new Float32Array(C_CLIP);
  for (let i = 0; i < C_CLIP; i++) { const j = start + i; if (j >= 0 && j < seg.length) clip[i] = seg[j]; }
  let pk = 0; for (const v of clip) pk = Math.max(pk, Math.abs(v));
  if (pk > 0) for (let i = 0; i < C_CLIP; i++) clip[i] *= 0.9 / pk;
  return clip;
}

// ===== audio capture =====
const ring = new Float32Array(RING);
let filled = 0, total = 0, pend = new Float32Array(0), pos = 0, ctx, stream, timer, busy = false;
let state = 'idle', hits = 0, cool = 0, t0 = 0, count = 0;
function pushSamples(a) {
  if (!a.length) return;
  if (a.length >= RING) ring.set(a.subarray(a.length - RING)); else { ring.copyWithin(0, a.length); ring.set(a, RING - a.length); }
  filled = Math.min(RING, filled + a.length); total += a.length;
}
function feed(chunk) {
  const r = ctx.sampleRate / SR, m = new Float32Array(pend.length + chunk.length);
  m.set(pend); m.set(chunk, pend.length); pend = m;
  const out = [];
  while (pos + r <= pend.length) {
    const a = pos, b = pos + r; let s = 0;
    for (let i = Math.floor(a); i < b; i++) s += pend[i] * (Math.min(b, i + 1) - Math.max(a, i));
    out.push(s / r); pos += r;
  }
  const d = Math.floor(pos); pend = pend.slice(d); pos -= d; pushSamples(Float32Array.from(out));
}
const workletSrc = "class P extends AudioWorkletProcessor{process(i){const c=i[0][0];if(c)this.port.postMessage(c.slice(0));return true}}registerProcessor('cap',P)";
async function start() {
  stream = await navigator.mediaDevices.getUserMedia({audio: {echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1}});
  ctx = new (window.AudioContext || window.webkitAudioContext)();
  await ctx.audioWorklet.addModule(URL.createObjectURL(new Blob([workletSrc], {type: 'application/javascript'})));
  const src = ctx.createMediaStreamSource(stream), node = new AudioWorkletNode(ctx, 'cap'), mute = ctx.createGain();
  mute.gain.value = 0; node.port.onmessage = e => feed(e.data); src.connect(node); node.connect(mute); mute.connect(ctx.destination);
  filled = 0; total = 0; hits = 0; state = 'idle'; pend = new Float32Array(0); pos = 0;
  timer = setInterval(tick, TICK_MS); $('go').textContent = 'Stop';
}
function stop() {
  clearInterval(timer); timer = null; stream && stream.getTracks().forEach(t => t.stop()); ctx && ctx.close();
  $('go').textContent = 'Start listening'; $('status').textContent = ''; setState('Ready'); showWake(0, false);
}

// ===== UI helpers =====
function setState(s) { $('state').textContent = s; }
function showWake(p, on) {
  $('pct').textContent = Math.round(p * 100) + '%'; $('fill').style.width = p * 100 + '%';
  $('fill').classList.toggle('on', on); $('card').classList.toggle('hit', on);
}
function showCmd(top, probs) {
  $('cmd').textContent = top;
  $('bars').innerHTML = probs.map(([l, v]) => `<div class="brow"><span>${l}</span><div class="meter"><div class="fill" style="width:${v * 100}%"></div></div><span style="width:40px;text-align:right">${Math.round(v * 100)}%</span></div>`).join('');
}

// ===== main loop: IDLE -> CAPTURE -> classify -> IDLE =====
async function tick() {
  if (busy) return; busy = true;
  try {
    if (state === 'capture') {
      const left = (t0 + (DELAY + CAP) * SR - total) / SR;
      if (left > 0) { setState('Say your command… ' + left.toFixed(1) + 's'); return; }
      state = 'think'; setState('Thinking…');
      await classify();
      state = 'idle'; hits = 0; cool = performance.now() + WAKE_COOLDOWN; setState('Listening for wake word…'); return;
    }
    if (filled < N) { $('status').textContent = 'Filling buffer…'; return; }
    const x = ring.slice(RING - N);
    let e = 0; for (let i = N - 4000; i < N; i++) e += x[i] * x[i];
    $('lvl').style.width = Math.min(100, Math.sqrt(e / 4000) * 600) + '%';
    let all = 0; for (let i = 0; i < N; i++) all += x[i] * x[i];
    if (Math.sqrt(all / N) < MIN_RMS) { hits = 0; showWake(0, false); setState('Listening for wake word… (quiet)'); return; }
    const p = await wakeProb(wakeFeatures(x));
    hits = p >= +$('th').value ? hits + 1 : 0;
    showWake(p, hits > 0); $('status').textContent = ''; setState('Listening for wake word…');
    if (hits >= NEED && performance.now() > cool) { state = 'capture'; t0 = total; navigator.vibrate && navigator.vibrate(80); }
  } catch (err) { $('status').textContent = String(err); state = 'idle'; }
  finally { busy = false; }
}
async function classify() {
  const end = RING - Math.max(0, total - (t0 + (DELAY + CAP) * SR)), seg = ring.slice(end - CAP * SR, end);
  const clip = prepClip(seg);
  if (!clip) { showCmd('No speech heard', []); return; }
  const pr = softmax(await cmdLogits(cmdFeatures(clip)));
  const rank = pr.map((v, i) => [labels[i], v]).sort((a, b) => b[1] - a[1]);
  const [best, conf] = rank[0];
  showCmd(conf >= MIN_CONF ? best : 'Not sure (' + best + '?)', rank.slice(0, 3));
  if (conf >= MIN_CONF) {
    count++; const li = document.createElement('li');
    li.textContent = new Date().toLocaleTimeString() + ' — ' + best + ' (' + Math.round(conf * 100) + '%)'; $('log').prepend(li);
  }
}

$('go').onclick = () => timer ? stop() : start().catch(e => { $('status').textContent = 'Mic error: ' + e.message; });
$('th').oninput = () => { $('thv').textContent = (+$('th').value).toFixed(2); $('thr').style.left = $('th').value * 100 + '%'; };
$('th').oninput();

// ===== self-tests =====
$('test').onclick = async () => {
  const out = $('out'); out.textContent = 'Running…';
  try {
    const wf = await (await fetch('fixture.json')).json();
    const p = await wakeProb(wakeFeatures(Float32Array.from(wf.samples)));
    const tv = await (await fetch('test_vector.json')).json();
    const t0 = performance.now(), lg = await cmdLogits(cmdFeatures(Float32Array.from(tv.samples))), ms = performance.now() - t0;
    const d = Math.max(...lg.map((v, i) => Math.abs(v - tv.expected_logits[i])));
    const okW = Math.abs(p - wf.prob) < 0.01, okC = d < 0.01;
    out.textContent = `wake:    torch ${wf.prob.toFixed(4)}  browser ${p.toFixed(4)}  ${okW ? 'PASS' : 'MISMATCH'}\n` +
      `command: max logit diff ${d.toExponential(2)}  (${ms.toFixed(0)} ms)  ${okC ? 'PASS' : 'MISMATCH'}\n` +
      `command predicted: ${labels[lg.indexOf(Math.max(...lg))]}  expected: ${tv.label}`;
  } catch (e) { out.textContent = 'Failed: ' + e.message; }
};
