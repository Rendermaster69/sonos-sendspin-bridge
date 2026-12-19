"use strict";
// Walk-around calibration on a phone.
//
// The phone records continuously. For every measurement it tells the bridge at which
// bridge-clock time the first sample was recorded (t0) and how many bridge µs one
// sample lasts (upf). Two mappings make that possible:
//   audio frame -> performance.now()  (AudioContext.getOutputTimestamp)
//   performance.now() -> bridge clock (pings over a WebSocket, fastest round trips)
// Both have an unknown constant offset (the phone's own latency). It is the same for
// every measurement of one "epoch", so it cancels when the bridge compares rooms.

const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const st = {
  ctx: null, stream: null, node: null, fs: 48000, mode: null,
  chunks: [], lastFrame: 0,
  ts: [], tsFallback: false,
  sync: [], ws: null,
  epoch: null, epochReason: null,
  status: null, busy: false, wake: null, started: false,
};

function toast(msg) {
  const t = $("#toast");
  t.textContent = msg;
  t.classList.add("show");
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => t.classList.remove("show"), 3000);
}

async function api(method, path, body, raw) {
  const opts = { method, headers: {} };
  if (raw) {
    opts.headers["Content-Type"] = "application/octet-stream";
    opts.body = raw;
  } else if (body) {
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body);
  }
  const res = await fetch(path, opts);
  if (!res.ok) throw new Error((await res.text()) || res.statusText);
  return res.json();
}

const newId = () => Math.random().toString(36).slice(2, 8);
function newEpoch(reason) {
  if (!st.started) return;
  st.epoch = newId();
  st.epochReason = reason;
  $("#room-result").innerHTML = `<p class="error">Je telefoon was even weg (${esc(reason)}). Meet eerst opnieuw in de
    referentiekamer; de kalibratietrack hoeft daarvoor niet te spelen.</p>`;
}

// ---- math ------------------------------------------------------------------------------

function fit(points) {
  const n = points.length;
  if (n < 2) return null;
  let mx = 0, my = 0;
  for (const [x, y] of points) { mx += x; my += y; }
  mx /= n; my /= n;
  let sxx = 0, sxy = 0;
  for (const [x, y] of points) { sxx += (x - mx) ** 2; sxy += (x - mx) * (y - my); }
  const b = sxx > 0 ? sxy / sxx : 0;
  return { a: my - b * mx, b };
}
const quantile = (arr, q) => {
  const s = [...arr].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.max(0, Math.floor(q * (s.length - 1))))];
};

// performance.now() (ms) -> bridge clock (µs): bridge = perf * 1000 + off(perf)
function clockModel() {
  if (st.sync.length < 10) return null;
  const limit = quantile(st.sync.map((s) => s.rtt), 0.2) + 1.0;
  const good = st.sync.filter((s) => s.rtt <= limit);
  const span = good[good.length - 1].mid - good[0].mid;
  if (good.length >= 12 && span > 20000) {
    const f = fit(good.map((s) => [s.mid, s.off]));
    return { off: (p) => f.a + f.b * p, slope: f.b, err: limit / 2 };
  }
  const med = quantile(good.map((s) => s.off), 0.5);
  return { off: () => med, slope: 0, err: limit / 2 };
}

// audio-context time (s) -> performance.now() (ms)
function audioModel() {
  if (!st.ctx) return null;
  const now = st.ctx.currentTime;
  const pts = st.ts.filter(([c]) => c > now - 30);
  if (pts.length < 5) return null;
  let f = fit(pts);
  const res = pts.map(([c, p]) => p - (f.a + f.b * c));
  const mid = quantile(res, 0.5);
  const keep = pts.filter((_, i) => Math.abs(res[i] - mid) < 3);
  if (keep.length >= 5) f = fit(keep);
  let shift = 0;
  if (st.tsFallback) {
    // currentTime moves in steps: use the lower edge, which is stable.
    shift = quantile(pts.map(([c, p]) => p - (f.a + f.b * c)), 0.05);
  }
  return { at: (c) => f.a + shift + f.b * c, slope: f.b };
}

// ---- clock sync ------------------------------------------------------------------------

function startClockSync() {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const ws = new WebSocket(`${proto}//${location.host}/api/calibration/clock`);
  st.ws = ws;
  let timer = null;
  ws.onopen = () => {
    timer = setInterval(() => ws.readyState === 1 && ws.send(JSON.stringify({ c: performance.now() })), 200);
  };
  ws.onmessage = (e) => {
    const t2 = performance.now();
    const m = JSON.parse(e.data);
    const rtt = t2 - m.c;
    if (!(rtt >= 0 && rtt < 1000)) return;
    const mid = (m.c + t2) / 2;
    st.sync.push({ mid, rtt, off: m.s - mid * 1000 });
    if (st.sync.length > 1500) st.sync.shift();
  };
  ws.onclose = () => {
    clearInterval(timer);
    if (st.ws === ws) setTimeout(startClockSync, 1000);
  };
}

// ---- audio -----------------------------------------------------------------------------

function addChunk(frame, data) {
  st.chunks.push({ frame, data });
  st.lastFrame = Math.max(st.lastFrame, frame + data.length);
  const keepFrom = st.lastFrame - st.fs * 30;
  while (st.chunks.length && st.chunks[0].frame + st.chunks[0].data.length < keepFrom) st.chunks.shift();
}

function sampleTimestamp() {
  const ctx = st.ctx;
  if (!ctx || ctx.state !== "running") return;
  const ts = ctx.getOutputTimestamp ? ctx.getOutputTimestamp() : null;
  if (ts && ts.contextTime > 0 && ts.performanceTime > 0) {
    st.ts.push([ts.contextTime, ts.performanceTime]);
    st.tsFallback = false;
  } else {
    st.ts.push([ctx.currentTime, performance.now()]);
    st.tsFallback = true;
  }
  if (st.ts.length > 900) st.ts.shift();
}

async function startAudio() {
  st.stream = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1 },
  });
  const ctx = new AudioContext({ latencyHint: "interactive" });
  st.ctx = ctx;
  st.fs = ctx.sampleRate;
  const src = ctx.createMediaStreamSource(st.stream);
  const sink = ctx.createGain();
  sink.gain.value = 0;
  sink.connect(ctx.destination);
  try {
    await ctx.audioWorklet.addModule("/static/recorder-worklet.js");
    const node = new AudioWorkletNode(ctx, "recorder", { numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [1] });
    node.port.onmessage = (e) => addChunk(e.data.frame, e.data.data);
    src.connect(node);
    node.connect(sink);
    st.node = node;
    st.mode = "worklet";
  } catch (err) {
    const size = 4096;
    const proc = ctx.createScriptProcessor(size, 1, 1);
    proc.onaudioprocess = (e) =>
      addChunk(Math.round(e.playbackTime * ctx.sampleRate) - size, new Float32Array(e.inputBuffer.getChannelData(0)));
    src.connect(proc);
    proc.connect(sink);
    st.node = proc;
    st.mode = "script";
  }
  await ctx.resume();
  ctx.onstatechange = () => ctx.state !== "running" && newEpoch("audio onderbroken");
  st.stream.getAudioTracks().forEach((t) => (t.onended = () => newEpoch("microfoon gestopt")));
  setInterval(sampleTimestamp, 100);
  setInterval(showLevel, 250);
}

function showLevel() {
  const n = Math.round(st.fs * 0.25);
  const rec = extract(st.lastFrame - n, n);
  let sum = 0;
  for (const v of rec.samples) sum += v * v;
  const db = 10 * Math.log10(sum / n + 1e-12);
  $("#level").value = Math.max(-80, db);
  $("#level-v").textContent = `${db.toFixed(0)} dBFS`;
}

function extract(startFrame, count) {
  const out = new Float32Array(count);
  let filled = 0;
  for (const { frame, data } of st.chunks) {
    const lo = Math.max(frame, startFrame);
    const hi = Math.min(frame + data.length, startFrame + count);
    if (hi > lo) {
      out.set(data.subarray(lo - frame, hi - frame), lo - startFrame);
      filled += hi - lo;
    }
  }
  return { samples: out, missing: count - filled };
}

async function requestWakeLock() {
  try {
    st.wake = await navigator.wakeLock?.request("screen");
  } catch {
    /* not supported: the user keeps the screen on */
  }
}

// ---- measuring -------------------------------------------------------------------------

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

async function measure(kind, seconds, zone) {
  const clock = clockModel();
  if (!clock) throw new Error("De klok is nog niet gelijkgezet; wacht een paar seconden.");
  const startFrame = st.lastFrame;
  const count = Math.round(seconds * st.fs);
  const btn = kind === "reference" ? $("#measure-ref") : $("#measure-room");
  const label = btn.textContent;
  for (let left = seconds; st.lastFrame < startFrame + count; ) {
    btn.textContent = `Luisteren… ${Math.max(0, Math.ceil(left))}`;
    await sleep(250);
    left -= 0.25;
    if (left < -3) throw new Error("De microfoon levert geen geluid.");
  }
  btn.textContent = "Analyseren…";
  try {
    const rec = extract(startFrame, count);
    if (rec.missing > count * 0.01) throw new Error("Opname had gaten; probeer opnieuw.");
    const audio = audioModel();
    const clk = clockModel();
    if (!audio || !clk) throw new Error("Audio- of klokgegevens ontbreken.");
    const perf0 = audio.at(startFrame / st.fs);
    const t0 = perf0 * 1000 + clk.off(perf0);
    const upf = ((1000 + clk.slope) * audio.slope) / st.fs;
    const q = new URLSearchParams({ kind, rate: st.fs, t0: t0.toFixed(1), upf: upf.toFixed(6), epoch: st.epoch });
    if (zone) q.set("zone", zone);
    return await api("POST", `/api/calibration/measure?${q}`, null, rec.samples.buffer);
  } finally {
    btn.textContent = label;
  }
}

// ---- rendering -------------------------------------------------------------------------

const zoneName = (id) => (st.status?.zones.find((z) => z.id === id) || { name: id }).name;
const ms = (v) => (v === null || v === undefined ? "–" : `${v > 0 ? "+" : ""}${v.toFixed(1)} ms`);

function describe(m) {
  const ref = m.results.reference;
  const z = m.zone ? m.results[m.zone] : null;
  const parts = [];
  if (!z) {
    parts.push(`<p class="error">Geen Sonos duidelijk gehoord. Zet het volume hoger of ga dichter bij de speaker staan.</p>`);
  } else {
    parts.push(`<p><b>${esc(zoneName(m.zone))}</b> gehoord: ${z.matched}/${z.expected} fluitjes,
      ${z.level_db?.toFixed(0)} dB boven de ruis, spreiding ${z.spread_ms?.toFixed(1)} ms.</p>`);
    if (!z.locked) {
      parts.push(`<p class="error">Van deze Sonos is de afspeelpositie nog niet gemeten. Wacht tot hij bovenaan
        "gemeten" toont en meet dan opnieuw; anders geldt de correctie maar tot de volgende herstart.</p>`);
    }
  }
  if (m.kind === "reference") {
    if (ref && ref.ok && z) {
      const d = z.offset_ms - ref.offset_ms;
      parts.push(`<p>De Sonos klinkt nu <b>${Math.abs(d).toFixed(1)} ms ${d > 0 ? "later" : "eerder"}</b> dan de
        referentiespeler (${ref.matched} tikken gehoord).</p>`);
    } else {
      parts.push(`<p class="help">Geen tikken van de referentiespeler gehoord. Speelt de kalibratietrack in Music
        Assistant op de groep met de Shield? Zonder referentie worden alleen de Sonos-kamers gelijkgezet.</p>`);
    }
  }
  const others = Object.values(m.results).filter((r) => r.ok && r.source !== m.zone && r.source !== "reference");
  if (others.length) {
    parts.push(`<p class="help">Ook zacht gehoord: ${others.map((r) => esc(zoneName(r.source))).join(", ")}.</p>`);
  }
  return parts.join("");
}

function renderStatus() {
  const s = st.status;
  if (!s) return;
  $("#track").textContent = s.track["48000"];
  $("#zones").innerHTML = s.zones
    .map((z) => {
      const cls = !z.sonos_streaming ? "bad" : z.measured ? "ok" : z.lock_unavailable ? "bad" : "warn";
      const txt = !z.sonos_streaming ? "speelt niet" : z.measured ? "gemeten" : z.lock_unavailable ? "positie niet leesbaar" : "meten…";
      return `<span class="chip ${cls}">${esc(z.name)}: ${txt}</span>`;
    })
    .join("");
  for (const sel of ["#ref-zone", "#room-zone"]) {
    const el = $(sel);
    const cur = el.value;
    el.innerHTML = `<option value="">Automatisch (luidste)</option>` +
      s.zones.map((z) => `<option value="${esc(z.id)}">${esc(z.name)}</option>`).join("");
    el.value = cur;
  }
  const running = st.started && s.active;
  $("#measure-ref").disabled = !running || st.busy;
  $("#measure-room").disabled = !running || st.busy;
  $("#restart").hidden = !s.active;
  $("#start").textContent = s.active && !st.started ? "Verder met deze kalibratie" : "Kalibratie starten";
  $("#start").hidden = st.started && s.active;

  const ms_ = s.session ? s.session.measurements : [];
  $("#history").innerHTML = ms_.length
    ? `<p class="help">Metingen: ${ms_.map((m) => `${m.kind === "reference" ? "referentie" : "kamer"} ${esc(zoneName(m.zone) || "?")}
        <button data-forget="${m.id}" title="Vergeet deze meting">×</button>`).join(" · ")}</p>`
    : "";

  const plan = s.plan;
  if (!plan || !s.session) {
    $("#plan").innerHTML = `<p class="help">${s.active ? "Nog niets gemeten." : "Er loopt geen kalibratie."}</p>`;
    $("#apply").disabled = true;
    return;
  }
  if (!plan.ok) {
    $("#plan").innerHTML = `<p class="help">${esc(plan.message)}</p>`;
    $("#apply").disabled = true;
    return;
  }
  const rows = Object.entries(plan.zones)
    .map(([, z]) => `<tr><td>${esc(z.name)}</td><td>${ms(z.current_total_ms)}</td><td>${ms(z.new_total_ms)}</td>
      <td>${ms(z.change_ms)}</td><td>${esc(z.status)}${z.locked === false ? " (positie niet gemeten)" : ""}</td></tr>`)
    .join("");
  $("#plan").innerHTML = `<p>${esc(plan.message)} Referentie: <b>${esc(zoneName(plan.reference_zone))}</b>
      ${plan.mode === "player" ? "gelijk met de referentiespeler" : "(alleen Sonos onderling)"}.</p>
    <div style="overflow-x:auto"><table class="plan"><thead><tr><th>Zone</th><th>Nu</th><th>Wordt</th><th>Verschil</th><th>Status</th></tr></thead>
    <tbody>${rows}</tbody></table></div>
    <p class="help">Totale vertraging = Sonos-correctie voor alle zones (${ms(plan.sonos_offset_ms)}) + eigen fijnafstemming per zone.</p>`;
  $("#apply").disabled = false;
}

async function refresh() {
  try {
    st.status = await api("GET", "/api/calibration");
    renderStatus();
  } catch (e) {
    $("#sync").textContent = "Geen verbinding met de bridge: " + e.message;
  }
  const clock = clockModel();
  if (st.started) {
    $("#sync").textContent = clock
      ? `Klok gelijk (±${clock.err.toFixed(1)} ms) · audio: ${st.mode === "worklet" ? "nauwkeurig" : "eenvoudig"}${st.tsFallback ? ", tijdstempels geschat" : ""}`
      : "Klok gelijkzetten…";
  }
}

// ---- actions ---------------------------------------------------------------------------

async function begin(fresh) {
  $("#start-error").textContent = "";
  try {
    if (!st.started) {
      if (!window.isSecureContext) throw new Error("Open deze pagina via https (de microfoon werkt alleen dan).");
      await startAudio();
      startClockSync();
      await requestWakeLock();
      st.started = true;
      st.epoch = newId();
    }
    if (fresh || !st.status || !st.status.active) {
      st.status = await api("POST", "/api/calibration/start", { seconds: 1800 });
    }
    renderStatus();
    toast("Gestart. De Sonos-kamers fluiten nu af en toe.");
  } catch (e) {
    $("#start-error").textContent = "Starten mislukt: " + e.message;
  }
}

async function runMeasurement(kind) {
  if (st.busy) return;
  st.busy = true;
  renderStatus();
  const target = kind === "reference" ? $("#ref-result") : $("#room-result");
  try {
    const zone = (kind === "reference" ? $("#ref-zone") : $("#room-zone")).value;
    const out = await measure(kind, kind === "reference" ? 8 : 6, zone);
    st.status = out.status;
    target.innerHTML = describe(out.measurement);
  } catch (e) {
    target.innerHTML = `<p class="error">Meten mislukt: ${esc(e.message)}</p>`;
  } finally {
    st.busy = false;
    renderStatus();
  }
}

$("#start").onclick = () => begin(false);
$("#restart").onclick = () => confirm("Alle metingen van deze kalibratie vergeten en opnieuw beginnen?") && begin(true);
$("#measure-ref").onclick = () => runMeasurement("reference");
$("#measure-room").onclick = () => runMeasurement("room");
$("#apply").onclick = async () => {
  try {
    const out = await api("POST", "/api/calibration/apply");
    st.status = out.status;
    renderStatus();
    $("#ref-result").innerHTML = $("#room-result").innerHTML = "";
    toast("Toegepast. Meet gerust een controlerondje.");
  } catch (e) {
    toast("Toepassen mislukt: " + e.message);
  }
};
$("#stop").onclick = async () => {
  st.status = await api("POST", "/api/calibration/stop");
  renderStatus();
  toast("Kalibratie gestopt; de muziek gaat weer naar de Sonos.");
};
document.addEventListener("click", async (ev) => {
  const b = ev.target.closest("button[data-forget]");
  if (!b) return;
  st.status = await api("DELETE", `/api/calibration/measurements/${b.dataset.forget}`);
  renderStatus();
});
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible" && st.started) {
    requestWakeLock();
    if (st.ctx && st.ctx.state !== "running") st.ctx.resume();
  } else if (document.visibilityState === "hidden" && st.started) {
    newEpoch("scherm uit of andere app");
  }
});

refresh();
setInterval(refresh, 2000);
