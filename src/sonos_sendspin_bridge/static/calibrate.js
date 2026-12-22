"use strict";
// Calibration on a phone, in two ways.
//
// From the couch ("bench"): the reference and one Sonos beep at the same time, each with
// its own tone, and the bridge compares them within one recording. Whatever the phone
// does wrong (latency, clock, lost audio) hits both alike.
//
// Walking around:
//
// The phone records one continuous recording. Every measurement uploads a piece of it
// plus where that piece starts (in recording seconds, from the audio sample counter).
// The bridge solos one player at a time and finds where in the calibration track the
// chirps were heard; comparing those places across players needs no clock sync, and
// the phone's own latency is the same everywhere, so it cancels.

const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const st = {
  ctx: null, stream: null, fs: 48000, mode: null,
  chunks: [], lastFrame: 0, history: [],
  recording: null, base: null, marks: [], suspect: 0, jumps: [], bench: null, clockGap: null, interruptions: 0, lastGapMs: 0, micProblem: "",
  node: null, src: null,
  players: [], status: null, busy: false, wake: null, started: false, results: {},
};

function toast(msg) {
  const t = $("#toast");
  t.textContent = msg;
  t.classList.add("show");
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => t.classList.remove("show"), 3500);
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
  const text = await res.text();
  let data = null;
  try { data = JSON.parse(text); } catch { /* not json */ }
  if (!res.ok) throw new Error((data && data.error) || text || res.statusText);
  return data;
}

const newId = () => Math.random().toString(36).slice(2, 8);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const ms = (v) => (v === null || v === undefined ? "–" : `${v > 0 ? "+" : ""}${Number(v).toFixed(1)} ms`);

// ---- recording ---------------------------------------------------------------------------

function addChunk(frame, data) {
  st.chunks.push({ frame, data });
  st.lastFrame = Math.max(st.lastFrame, frame + data.length);
  const now = performance.now() / 1000;
  const d = (frame + data.length) / st.fs - now;
  st.marks.push({ now, d });
  st.history.push({ frame: frame + data.length, d });
  if (st.history.length > 200) st.history.shift();
  const keepFrom = st.lastFrame - st.fs * 40;
  while (st.chunks.length && st.chunks[0].frame + st.chunks[0].data.length < keepFrom) st.chunks.shift();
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

// The recording timeline is the audio sample counter. If it stops while real time goes on
// (screen off, a phone call), later measurements no longer line up with earlier ones.
//
// Blocks of audio may arrive late because the page is busy; that says nothing about the
// recording. So look at the least delayed block of the last second, and only believe a
// shift that is still there a moment later.
//
// Phones also lose small pieces now and then (40 ms is common). Those are remembered in
// st.jumps and added to the time of everything recorded after them.
const GAP_S = 0.015;
const MAX_LOSS_S = 1.0;
const GAP_WINDOW_S = 1.2;

function checkContinuity() {
  if (!st.ctx || !st.started) return;
  if (st.ctx.state !== "running") st.ctx.resume().catch(() => {});
  const now = performance.now() / 1000;
  // The page's clock can stand still while the phone sleeps; the wall clock does not.
  const clockGap = Date.now() / 1000 - now;
  const slept = st.clockGap !== null && clockGap - st.clockGap > 1.5;
  st.clockGap = clockGap;
  if (slept) {
    interrupted(clockGap);
    return;
  }
  st.marks = st.marks.filter((m) => m.now > now - GAP_WINDOW_S);
  if (st.marks.length < 8 || st.marks[st.marks.length - 1].now - st.marks[0].now < 0.7 * GAP_WINDOW_S) return;
  const d = Math.max(...st.marks.map((m) => m.d));
  if (st.base === null) {
    st.base = d;
  } else if (Math.abs(st.base - d) > GAP_S) {
    st.suspect += 1;
    if (st.suspect < 3) return;
    if (Math.abs(st.base - d) > MAX_LOSS_S) {
      interrupted(st.base - d);
      return;
    }
    st.jumps.push({ frame: jumpFrame((st.base + d) / 2, d < st.base), ms: wholeBuffers((st.base - d) * 1000) });
    st.base = d;
    st.suspect = 0;
  } else {
    st.suspect = 0;
    st.base = d > st.base ? d : st.base + 0.05 * (d - st.base); // follows slow clock drift
  }
}

// Audio gets lost in whole buffers of 10 ms; our own estimate is a few ms less precise.
function wholeBuffers(v) {
  const tens = Math.round(v / 10) * 10;
  return Math.abs(v - tens) <= 4 ? tens : v;
}

// Where the recording shifted: the first block after the last one on the old side.
function jumpFrame(level, down) {
  for (let i = st.history.length - 1; i >= 0; i -= 1) {
    if (down ? st.history[i].d > level : st.history[i].d < level) return st.history[i].frame;
  }
  return st.history.length ? st.history[0].frame : st.lastFrame;
}

const lostBefore = (frame) => st.jumps.filter((j) => j.frame <= frame).reduce((sum, j) => sum + j.ms, 0);

function interrupted(seconds) {
  st.recording = newId();
  st.base = null;
  st.marks = [];
  st.history = [];
  st.jumps = [];
  st.suspect = 0;
  st.interruptions += 1;
  st.lastGapMs = Math.round(seconds * 1000);
  showNotice();
}

// Another app can take the microphone away for good; ask for it again.
async function openMic() {
  st.stream = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1 },
  });
  const track = st.stream.getAudioTracks()[0];
  track.onmute = () => {
    st.micProblem = "Een andere app gebruikt de microfoon. Sluit die app en kom hier terug.";
    showNotice();
  };
  track.onunmute = () => {
    st.micProblem = "";
    showNotice();
  };
  track.onended = () => {
    st.micProblem = "De microfoon is gestopt.";
    showNotice();
    reopenMic();
  };
}

async function reopenMic() {
  if (!st.micProblem || document.visibilityState !== "visible") return;
  if (st.stream.getAudioTracks()[0].readyState === "live") return;
  try {
    await openMic();
    st.src.disconnect();
    st.src = st.ctx.createMediaStreamSource(st.stream);
    st.src.connect(st.node);
    st.micProblem = "";
    interrupted(0);
  } catch (e) {
    st.micProblem = `De microfoon is gestopt (${e.message}). Herlaad de pagina en kies "verdergaan".`;
    showNotice();
  }
}

async function startAudio() {
  await openMic();
  const ctx = new AudioContext({ latencyHint: "playback" });
  st.ctx = ctx;
  st.fs = ctx.sampleRate;
  const src = (st.src = ctx.createMediaStreamSource(st.stream));
  const sink = ctx.createGain();
  sink.gain.value = 0;
  sink.connect(ctx.destination);
  try {
    await ctx.audioWorklet.addModule("/static/recorder-worklet.js?v=6");
    const node = new AudioWorkletNode(ctx, "recorder", { numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [1] });
    node.port.onmessage = (e) => addChunk(e.data.frame, e.data.data);
    st.node = node;
    src.connect(node);
    node.connect(sink);
    st.mode = "worklet";
  } catch {
    const size = 4096;
    const proc = ctx.createScriptProcessor(size, 1, 1);
    proc.onaudioprocess = (e) =>
      addChunk(Math.round(e.playbackTime * ctx.sampleRate) - size, new Float32Array(e.inputBuffer.getChannelData(0)));
    st.node = proc;
    src.connect(proc);
    proc.connect(sink);
    st.mode = "script";
  }
  await ctx.resume();
  setInterval(checkContinuity, 250);
  setInterval(showLevel, 250);
}

function showLevel() {
  const n = Math.round(st.fs * 0.25);
  const { samples } = extract(st.lastFrame - n, n);
  let sum = 0;
  for (const v of samples) sum += v * v;
  const db = 10 * Math.log10(sum / n + 1e-12);
  document.querySelectorAll(".level").forEach((m) => (m.value = Math.max(-80, db)));
  $("#level-v").textContent = `${db.toFixed(0)} dBFS`;
}

async function requestWakeLock() {
  try {
    st.wake = await navigator.wakeLock?.request("screen");
  } catch {
    /* not supported: the user keeps the screen on */
  }
}

// ---- measuring ---------------------------------------------------------------------------

// A Sonos that just started needs up to half a minute before its timing is measured.
// Recording earlier would catch the moment it shifts, and the beeps would not line up.
async function waitForTiming(player, btn) {
  const zoneId = st.status?.run?.players[player]?.zone_id;
  if (!zoneId) return;
  for (let t = 0; t < 60; t += 1) {
    st.status = await api("GET", "/api/calibration");
    const z = st.status.zones.find((x) => x.id === zoneId);
    if (!z || z.timing_ready) return;
    if (!z.stream_active && t > 15) {
      throw new Error("deze Sonos krijgt geen geluid van Music Assistant. Zit hij in de groep die de track speelt?");
    }
    btn.textContent = `Sonos-timing bepalen… ${t}s`;
    await sleep(1000);
  }
  throw new Error("de timing van deze Sonos werd niet stabiel. Probeer het nog eens.");
}

class Interrupted extends Error {}

// Waits until the recording has reached ``frame``.
async function recordUntil(frame, recording, show) {
  let last = st.lastFrame;
  let still = 0;
  while (st.lastFrame < frame) {
    show(Math.max(0, Math.ceil((frame - st.lastFrame) / st.fs)));
    await sleep(250);
    if (recording && recording !== st.recording) throw new Interrupted("De opname werd onderbroken; meet opnieuw.");
    still = st.lastFrame === last ? still + 1 : 0;
    last = st.lastFrame;
    if (still > 16) throw new Error(st.micProblem || "De microfoon levert geen geluid.");
  }
}

// Seconds to listen: longer only when the first part was not good enough.
const LISTEN_S = [7, 14, 21];

async function listen(player, btn) {
  const startFrame = st.lastFrame;
  const recording = st.recording;
  let found = null;
  for (const seconds of LISTEN_S) {
    const longer = seconds > LISTEN_S[0];
    const count = Math.round(seconds * st.fs);
    await recordUntil(startFrame + count, recording, (left) => {
      btn.textContent = `${longer ? "Nog even luisteren" : "Luisteren"}… ${left}`;
    });
    btn.textContent = "Analyseren…";
    // An interruption during the last second is only certain a moment later.
    await sleep(2000);
    if (recording !== st.recording) throw new Interrupted("De opname werd onderbroken; meet opnieuw.");
    const rec = extract(startFrame, count);
    if (rec.missing > count * 0.01) throw new Interrupted("Opname had gaten; probeer opnieuw.");
    // Nothing at all to hear: listening three times as long will not help.
    const final = seconds === LISTEN_S[LISTEN_S.length - 1] || (longer && found < 3);
    const q = new URLSearchParams({
      player, recording, rate: st.fs, start: (startFrame / st.fs + lostBefore(startFrame) / 1000).toFixed(6),
      lost: st.jumps.filter((j) => j.frame > startFrame && j.frame <= startFrame + count)
        .map((j) => `${((j.frame - startFrame) / st.fs).toFixed(3)}:${j.ms.toFixed(1)}`).join(","),
      final: final ? 1 : 0,
      interruptions: `${st.interruptions} (last ${st.lastGapMs} ms, ${st.mode})`,
    });
    const out = await api("POST", `/api/calibration/segment?${q}`, null, rec.samples.buffer);
    if (!out.more) return out;
    found = out.segment.found;
  }
  throw new Error("Geen uitkomst; meet nog een keer.");
}

async function measure(player, btn) {
  const label = btn.textContent;
  try {
    btn.textContent = "Andere spelers stil…";
    const solo = await api("POST", "/api/calibration/solo", { player });
    for (let left = solo.settle_ms; left > 0; left -= 250) {
      btn.textContent = `Even wachten… ${Math.ceil(left / 1000)}`;
      await sleep(250);
    }
    await waitForTiming(player, btn);
    try {
      return await listen(player, btn);
    } catch (e) {
      if (!(e instanceof Interrupted)) throw e;
      return await listen(player, btn); // once more, in the new recording
    }
  } finally {
    btn.textContent = label;
  }
}

// ---- rendering ---------------------------------------------------------------------------

function renderPlayers() {
  const box = $("#players");
  if (!st.players.length) {
    box.innerHTML = `<p class="help">Geen spelers gevonden.</p>`;
    return;
  }
  const usable = st.players.filter((p) => p.music_assistant && !p.zone_id && !p.same_sonos);
  const firstRef = (usable.find((p) => /shield/i.test(p.name)) || usable[0] || st.players[0]).id;
  box.innerHTML = `<div style="overflow-x:auto"><table class="plan"><thead><tr><th>Mee</th><th>Referentie</th><th>Speler</th><th></th></tr></thead><tbody>${
    st.players.map((p) => {
      const can = p.music_assistant && !p.same_sonos;
      const note = p.zone_id ? "Sonos via bridge (wordt gecorrigeerd)" : can ? "Music Assistant"
        : p.same_sonos ? "zelfde Sonos: gebruik de versie met (Sonos bridge)" : "niet via Music Assistant: speelt niet in sync";
      return `<tr><td><input type="checkbox" data-player="${esc(p.id)}" ${can ? "" : "disabled"} ${can && (p.zone_id || p.id === firstRef) ? "checked" : ""}></td>
        <td><input type="radio" name="ref" value="${esc(p.id)}" ${can ? "" : "disabled"} ${p.id === firstRef ? "checked" : ""}></td>
        <td>${esc(p.name)}</td><td class="help">${esc(note)}</td></tr>`;
    }).join("")}</tbody></table></div>`;
}

function describe(seg) {
  if (!seg) return "";
  return `<span class="${seg.ok ? "" : "error"}">${esc(seg.message)}</span>`;
}

// Does this player get the track? Only the bridge's own zones are certain enough to block on.
function soundInfo(run, pid) {
  const ok = run.sound?.[pid];
  if (ok === true) return { text: "✓ krijgt geluid", block: false, bad: false };
  if (ok !== false) return { text: "", block: false, bad: false };
  const zone = run.players[pid].zone_id !== null;
  if (run.age_s < 35) return { text: "wacht op geluid van Music Assistant…", block: zone, bad: false };
  return { text: "krijgt geen geluid van Music Assistant. Staat hij aan en in de groep?", block: zone, bad: true };
}

// After an interruption the earlier measurements stay valid; one player measured on both
// sides ties the two recordings together.
function recordingNotice(run) {
  if (st.micProblem) return st.micProblem;
  if (!run) return "";
  const good = run.segments.filter((x) => x.ok);
  if (!st.started || !good.length) return "";
  const loose = Object.keys(run.players).filter((p) => run.plan.players[p]?.loose);
  if (good.some((x) => x.recording === st.recording) && !loose.length) return "";
  const names = [...new Set(good.map((x) => x.player))].filter((p) => !loose.includes(p)).map((p) => run.players[p].name);
  if (!names.length) return "";
  return `De opname is onderbroken geweest. Je metingen zijn bewaard. Meet eerst één van deze opnieuw, op dezelfde plek ` +
    `als eerst: ${names.join(", ")}. Ga daarna gewoon verder.`;
}

// Only the notice: a full render would replace the button that shows the progress.
function showNotice() {
  $("#rec-warning").textContent = st.status?.mode === "bench" ? "" : recordingNotice(st.status?.run);
  $("#bench-error").textContent = st.micProblem || st.bench?.error || "";
}

function renderRun() {
  const s = st.status;
  renderBench();
  const run = s && s.mode !== "bench" ? s.run : null;
  $("#track").textContent = s ? s.track : "";
  if (run && !st.walkShown) $("#walk").open = st.walkShown = true; // after a reload: "verdergaan" is in there
  if (!run) st.walkShown = false;
  $("#state").textContent = !run ? (s?.run ? "Meten vanaf de bank" : "Geen kalibratie actief")
    : `Kalibratie loopt${run.solo ? ` · alleen ${run.players[run.solo]?.name || ""} hoorbaar` : ""}` +
      (st.started ? ` · opname ${st.mode === "worklet" ? "nauwkeurig" : "eenvoudig"}` : " · microfoon nog uit");
  $("#resume").hidden = !run || st.started;
  showNotice();
  $("#apply").textContent = "Toepassen";
  if (!run) {
    $("#rows").innerHTML = `<p class="help">Start eerst bij stap 1.</p>`;
    $("#plan").innerHTML = `<p class="help">Nog niets gemeten.</p>`;
    $("#apply").disabled = true;
    return;
  }
  const order = [run.reference, ...Object.keys(run.players).filter((p) => p !== run.reference)];
  $("#rows").innerHTML = `<div style="overflow-x:auto"><table class="plan"><tbody>${order.map((pid) => {
    const p = run.players[pid];
    const segs = run.segments.filter((x) => x.player === pid);
    const last = segs[segs.length - 1];
    const sound = soundInfo(run, pid);
    return `<tr><td style="white-space:normal"><b>${esc(p.name)}</b>${pid === run.reference ? " (referentie)" : ""}
        <span class="${sound.bad ? "error" : "help"}">${esc(sound.text)}</span><br>${describe(last)}
        ${segs.length ? `<span class="help"> · ${segs.length}× gemeten</span> <button data-forget="${last.id}" title="Laatste meting vergeten">×</button>` : ""}</td>
      <td><button class="primary" data-measure="${esc(pid)}" ${st.busy || !st.started || sound.block ? "disabled" : ""}>Meet hier</button></td></tr>`;
  }).join("")}</tbody></table></div>`;

  const plan = run.plan;
  if (!plan.ok) {
    $("#plan").innerHTML = `<p class="help">${esc(plan.message)}</p>`;
    $("#apply").disabled = true;
    return;
  }
  const rows = order.map((pid) => {
    const e = plan.players[pid];
    const change = e.new_total_ms !== undefined ? ms(e.new_total_ms - e.current_total_ms) : "–";
    return `<tr><td>${esc(e.name)}</td><td>${e.measured || e.reference ? ms(e.offset_ms) : "–"}</td>
      <td>${e.new_total_ms !== undefined ? `${ms(e.current_total_ms)} → ${ms(e.new_total_ms)}` : "–"}</td><td>${change}</td><td>${esc(e.status)}</td></tr>`;
  }).join("");
  const zones = order.filter((pid) => run.players[pid].zone_id !== null && pid !== run.reference);
  const ready = zones.filter((pid) => plan.players[pid].new_total_ms !== undefined);
  const names = (pids) => pids.map((pid) => run.players[pid].name).join(", ");
  const left = zones.filter((pid) => !ready.includes(pid));
  $("#plan").innerHTML = `<p>${esc(plan.message)}</p>
    ${ready.length ? `<p><b>Wordt aangepast:</b> ${esc(names(ready))}</p>` : ""}
    ${left.length ? `<p class="error">Nog geen bruikbare meting: ${esc(names(left))}. Toepassen maakt deze niet gelijk.</p>` : ""}
    ${plan.warnings.map((w) => `<p class="error">${esc(w)}</p>`).join("")}
    <div style="overflow-x:auto"><table class="plan"><thead><tr><th>Speler</th><th>Te laat</th><th>Vertraging</th><th>Verschil</th><th>Status</th></tr></thead>
    <tbody>${rows}</tbody></table></div>
    <p class="help">"Te laat" = hoeveel later dan de referentie je deze speler hoort, op je luisterplek.
      ${plan.drift_ppm !== null ? `Klokafwijking telefoon: ${plan.drift_ppm} ppm.` : ""}</p>`;
  $("#apply").disabled = !ready.length;
  if (ready.length) $("#apply").textContent = `Toepassen op ${ready.length} van ${zones.length} Sonos-kamers`;
}

async function refresh() {
  try {
    st.status = await api("GET", "/api/calibration");
    renderRun();
  } catch (e) {
    $("#state").textContent = "Geen verbinding met de bridge: " + e.message;
  }
}

async function loadPlayers() {
  $("#players").innerHTML = `<p class="help">Spelers zoeken…</p>`;
  try {
    const out = await api("GET", "/api/calibration/players");
    st.players = out.players;
    $("#ha-error").textContent = out.ha_error || "";
    if (out.ha_error) $("#autoplay").checked = false;
    renderPlayers();
    renderBenchChoice();
  } catch (e) {
    $("#ha-error").textContent = "Spelers ophalen mislukt: " + e.message;
  }
}

// ---- actions -----------------------------------------------------------------------------

async function micOn() {
  if (st.started) return;
  if (!window.isSecureContext) throw new Error("Open deze pagina via https (de microfoon werkt alleen dan).");
  await startAudio();
  await requestWakeLock();
  st.started = true;
  st.recording = newId();
}

// The page was reloaded (phones do that by themselves too) while a calibration was running.
async function resume() {
  $("#start-error").textContent = "";
  try {
    await micOn();
    await refresh();
    $("#measure").scrollIntoView({ behavior: "smooth" });
  } catch (e) {
    $("#start-error").textContent = "Verdergaan mislukt: " + e.message;
  }
}

// ---- from the couch ------------------------------------------------------------------------

const BENCH_S = 20;

function renderBenchChoice() {
  const refs = st.players.filter((p) => p.music_assistant && !p.zone_id && !p.same_sonos);
  const zones = st.players.filter((p) => p.zone_id);
  const options = (list, first) => list.map((p) =>
    `<option value="${esc(p.id)}" ${p === first ? "selected" : ""}>${esc(p.name)}</option>`).join("");
  $("#bench-ref").innerHTML = options(refs, refs.find((p) => /shield/i.test(p.name)) || refs[0]);
  $("#bench-zone").innerHTML = options(zones, zones.find((p) => /woonkamer|living/i.test(p.name)) || zones[0]);
  if (!refs.length) $("#bench-progress").textContent = "Geen speler gevonden om mee te vergelijken. Staat Home Assistant ingesteld?";
}

function renderBench() {
  const native = st.status?.native;
  const running = st.status?.run && st.status.mode === "bench";
  $("#bench-go").disabled = st.busy;
  $("#bench-stop").hidden = !running;
  $("#bench-stop").disabled = st.busy;
  $("#bench-ref").disabled = $("#bench-zone").disabled = st.busy;
  $("#bench-scope").textContent = !native ? ""
    : native.enabled ? "Alle Sonos spelen samen als één Sonos-groep: deze ene meting geldt voor alle kamers."
      : "De Sonos-groep staat uit: deze meting geldt alleen voor de gekozen Sonos.";
  const r = st.bench?.result;
  $("#bench-go").textContent = r ? "Opnieuw meten" : "Meten";
  if (!r) {
    $("#bench-result").innerHTML = "";
    return;
  }
  const close = Math.abs(r.offset_ms) <= 3;
  $("#bench-result").innerHTML = !r.ok ? `<p class="error">${esc(r.message)}</p>`
    : `<p class="big">${close ? "Gelijk" : ms(r.offset_ms)}</p><p>${esc(r.message)}
        ${close ? "Dat hoor je niet." : `Voorstel: vertraging van ${ms(r.total_ms)} naar ${ms(r.total_ms - r.offset_ms)}.`}</p>
      ${close ? "" : `<button class="primary" id="bench-apply" ${st.busy ? "disabled" : ""}>Toepassen en controleren</button>`}`;
}

// Both players have to beep, and the Sonos timing has to be known precisely.
async function waitForBeeps(zoneId, reference) {
  for (let t = 0; t < 90; t += 1) {
    st.status = await api("GET", "/api/calibration");
    if (!st.status.run) throw new Error("de meting is gestopt");
    const z = st.status.zones.find((x) => x.id === zoneId);
    if (z && z.stream_active && z.timing_ready && z.beeps && (z.timing_locked || t > 60)) return;
    if (t > 40 && z && !z.stream_active) throw new Error("de Sonos krijgt geen geluid van Music Assistant");
    if (t > 40 && st.status.run.sound?.[reference] === false) throw new Error("de referentie speelt niet. Staat hij aan?");
    $("#bench-progress").textContent = !z?.stream_active ? `Wachten op geluid van Music Assistant… ${t}s`
      : `Sonos-timing bepalen… ${t}s`;
    await sleep(1000);
  }
  throw new Error("de timing van de Sonos werd niet stabiel. Probeer het nog eens.");
}

async function benchMeasure() {
  const reference = $("#bench-ref").value;
  const sonos = $("#bench-zone").value;
  st.bench = {};
  st.busy = true;
  renderRun();
  try {
    if (!reference || !sonos) throw new Error("kies een referentie en een Sonos");
    await micOn();
    const run = st.status?.mode === "bench" ? st.status.run : null;
    if (!run || run.reference !== reference || !run.players[sonos]) {
      $("#bench-progress").textContent = "Piepjes starten…";
      const out = await api("POST", "/api/calibration/start", { players: [reference, sonos], reference, mode: "bench" });
      st.status = out.status;
      if (out.note) st.bench.error = out.note;
      renderRun();
    }
    await waitForBeeps(st.status.run.players[sonos].zone_id, reference);
    await sleep(3000); // the first beeps still have to come through the Sonos buffer
    const start = st.lastFrame;
    const count = Math.round(BENCH_S * st.fs);
    await recordUntil(start + count, null, (left) => {
      $("#bench-progress").textContent = `Luisteren, blijf stil zitten… ${left}`;
    });
    $("#bench-progress").textContent = "Vergelijken…";
    st.bench = { result: await api("POST", `/api/calibration/bench?rate=${st.fs}`, null, extract(start, count).samples.buffer) };
  } catch (e) {
    st.bench = { error: "Meten mislukt: " + e.message };
  } finally {
    $("#bench-progress").textContent = "";
    st.busy = false;
    renderRun();
  }
}

$("#bench-go").onclick = benchMeasure;
$("#bench-result").onclick = async (ev) => {
  if (ev.target.id !== "bench-apply" || st.busy) return;
  ev.target.disabled = true;
  try {
    const out = await api("POST", "/api/calibration/bench/apply");
    toast(`Vertraging staat nu op ${ms(out.new_ms)}. Even controleren…`);
    await benchMeasure();
  } catch (e) {
    st.bench = { error: "Toepassen mislukt: " + e.message };
    renderRun();
  }
};

async function begin() {
  $("#start-error").textContent = "";
  const players = [...document.querySelectorAll("input[data-player]:checked")].map((i) => i.dataset.player);
  const reference = document.querySelector("input[name=ref]:checked")?.value;
  try {
    if (!reference) throw new Error("Kies een referentie.");
    await micOn();
    const out = await api("POST", "/api/calibration/start", { players, reference, autoplay: $("#autoplay").checked });
    st.status = out.status;
    $("#manual").hidden = $("#autoplay").checked && !out.note;
    if (out.note) $("#start-error").textContent = out.note;
    renderRun();
    toast("Gestart. Meet nu de referentie op je luisterplek.");
    $("#measure").scrollIntoView({ behavior: "smooth" });
  } catch (e) {
    $("#start-error").textContent = "Starten mislukt: " + e.message;
  }
}

$("#start").onclick = begin;
$("#resume").onclick = resume;
$("#reload").onclick = loadPlayers;
$("#apply").onclick = async () => {
  try {
    const out = await api("POST", "/api/calibration/apply");
    st.status = out.status;
    renderRun();
    toast("Toegepast. Meet gerust een controlerondje (begin weer bij de referentie).");
  } catch (e) {
    toast("Toepassen mislukt: " + e.message);
  }
};
$("#stop").onclick = $("#bench-stop").onclick = async (ev) => {
  const btn = ev.currentTarget;
  const label = btn.textContent;
  btn.disabled = true;
  btn.textContent = "Groepen terugzetten…";
  try {
    st.status = await api("POST", "/api/calibration/stop");
    st.bench = null;
    renderRun();
    toast("Kalibratie gestopt; geluid en groepen zijn teruggezet.");
  } catch (e) {
    toast("Stoppen mislukt: " + e.message);
  } finally {
    btn.disabled = false;
    btn.textContent = label;
  }
};
document.addEventListener("click", async (ev) => {
  const m = ev.target.closest("button[data-measure]");
  if (m && !st.busy) {
    const pid = m.dataset.measure;
    st.busy = true;
    renderRun();
    try {
      const btn = document.querySelector(`button[data-measure="${CSS.escape(pid)}"]`) || m;
      const out = await measure(pid, btn);
      st.status = out.status;
      toast(out.segment.message);
    } catch (e) {
      toast("Meten mislukt: " + e.message);
    } finally {
      st.busy = false;
      renderRun();
    }
    return;
  }
  const f = ev.target.closest("button[data-forget]");
  if (f) {
    st.status = await api("DELETE", `/api/calibration/segments/${f.dataset.forget}`);
    renderRun();
  }
});
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible" && st.started) {
    requestWakeLock();
    if (st.ctx && st.ctx.state !== "running") st.ctx.resume();
    reopenMic();
  }
});

loadPlayers();
refresh();
setInterval(() => !st.busy && refresh(), 2000);
