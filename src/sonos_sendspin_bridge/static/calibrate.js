"use strict";
// Walk-around calibration on a phone.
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
  chunks: [], lastFrame: 0,
  recording: null, base: null,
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
// (screen off, app in the background), older measurements no longer line up.
function checkContinuity() {
  if (!st.ctx || !st.started) return;
  const d = st.lastFrame / st.fs - performance.now() / 1000;
  if (st.base === null) {
    st.base = d;
    return;
  }
  if (Math.abs(d - st.base) > 0.25) {
    st.recording = newId();
    st.base = d;
    $("#rec-warning").textContent = "De opname is onderbroken (scherm uit of andere app). Meet de referentie opnieuw " +
      "voordat je verder gaat.";
  } else {
    st.base = 0.98 * st.base + 0.02 * d; // follows slow clock drift
  }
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
    await ctx.audioWorklet.addModule("/static/recorder-worklet.js?v=5");
    const node = new AudioWorkletNode(ctx, "recorder", { numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [1] });
    node.port.onmessage = (e) => addChunk(e.data.frame, e.data.data);
    src.connect(node);
    node.connect(sink);
    st.mode = "worklet";
  } catch {
    const size = 4096;
    const proc = ctx.createScriptProcessor(size, 1, 1);
    proc.onaudioprocess = (e) =>
      addChunk(Math.round(e.playbackTime * ctx.sampleRate) - size, new Float32Array(e.inputBuffer.getChannelData(0)));
    src.connect(proc);
    proc.connect(sink);
    st.mode = "script";
  }
  await ctx.resume();
  setInterval(checkContinuity, 500);
  setInterval(showLevel, 250);
}

function showLevel() {
  const n = Math.round(st.fs * 0.25);
  const { samples } = extract(st.lastFrame - n, n);
  let sum = 0;
  for (const v of samples) sum += v * v;
  const db = 10 * Math.log10(sum / n + 1e-12);
  $("#level").value = Math.max(-80, db);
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
    const seconds = 7;
    const startFrame = st.lastFrame;
    const recording = st.recording;
    const count = Math.round(seconds * st.fs);
    for (let t = 0; st.lastFrame < startFrame + count; t += 0.25) {
      btn.textContent = `Luisteren… ${Math.max(0, Math.ceil(seconds - t))}`;
      await sleep(250);
      if (t > seconds + 3) throw new Error("De microfoon levert geen geluid.");
    }
    if (recording !== st.recording) throw new Error("De opname werd onderbroken; meet opnieuw.");
    btn.textContent = "Analyseren…";
    const rec = extract(startFrame, count);
    if (rec.missing > count * 0.01) throw new Error("Opname had gaten; probeer opnieuw.");
    const q = new URLSearchParams({ player, recording, rate: st.fs, start: (startFrame / st.fs).toFixed(6) });
    return await api("POST", `/api/calibration/segment?${q}`, null, rec.samples.buffer);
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

function renderRun() {
  const s = st.status;
  const run = s && s.run;
  $("#track").textContent = s ? s.track : "";
  $("#state").textContent = !run ? "Geen kalibratie actief"
    : `Kalibratie loopt${run.solo ? ` · alleen ${run.players[run.solo]?.name || ""} hoorbaar` : ""}` +
      (st.started ? ` · opname ${st.mode === "worklet" ? "nauwkeurig" : "eenvoudig"}` : " · microfoon nog uit");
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
    return `<tr><td><b>${esc(p.name)}</b>${pid === run.reference ? " (referentie)" : ""}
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
  $("#plan").innerHTML = `<p>${esc(plan.message)}</p>
    ${plan.warnings.map((w) => `<p class="error">${esc(w)}</p>`).join("")}
    <div style="overflow-x:auto"><table class="plan"><thead><tr><th>Speler</th><th>Te laat</th><th>Vertraging</th><th>Verschil</th><th>Status</th></tr></thead>
    <tbody>${rows}</tbody></table></div>
    <p class="help">"Te laat" = hoeveel later dan de referentie je deze speler hoort, op je luisterplek.
      ${plan.drift_ppm !== null ? `Klokafwijking telefoon: ${plan.drift_ppm} ppm.` : ""}</p>`;
  $("#apply").disabled = !Object.values(plan.players).some((e) => e.new_total_ms !== undefined);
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
  } catch (e) {
    $("#ha-error").textContent = "Spelers ophalen mislukt: " + e.message;
  }
}

// ---- actions -----------------------------------------------------------------------------

async function begin() {
  $("#start-error").textContent = "";
  const players = [...document.querySelectorAll("input[data-player]:checked")].map((i) => i.dataset.player);
  const reference = document.querySelector("input[name=ref]:checked")?.value;
  try {
    if (!reference) throw new Error("Kies een referentie.");
    if (!st.started) {
      if (!window.isSecureContext) throw new Error("Open deze pagina via https (de microfoon werkt alleen dan).");
      await startAudio();
      await requestWakeLock();
      st.started = true;
      st.recording = newId();
    }
    const out = await api("POST", "/api/calibration/start", { players, reference, autoplay: $("#autoplay").checked });
    st.status = out.status;
    $("#manual").hidden = $("#autoplay").checked && !out.note;
    if (out.note) $("#start-error").textContent = out.note;
    $("#rec-warning").textContent = "";
    renderRun();
    toast("Gestart. Meet nu de referentie op je luisterplek.");
    $("#measure").scrollIntoView({ behavior: "smooth" });
  } catch (e) {
    $("#start-error").textContent = "Starten mislukt: " + e.message;
  }
}

$("#start").onclick = begin;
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
$("#stop").onclick = async () => {
  const btn = $("#stop");
  const label = btn.textContent;
  btn.disabled = true;
  btn.textContent = "Groepen terugzetten…";
  try {
    st.status = await api("POST", "/api/calibration/stop");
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
  }
});

loadPlayers();
refresh();
setInterval(() => !st.busy && refresh(), 2000);
