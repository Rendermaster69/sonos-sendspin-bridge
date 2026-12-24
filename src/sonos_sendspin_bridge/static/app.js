"use strict";

const $ = (sel, root = document) => root.querySelector(sel);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
let status = null;
let speakers = [];
const editing = new Set(); // zones whose settings panel is open: do not re-render those

function toast(msg) {
  const t = $("#toast");
  t.textContent = msg;
  t.classList.add("show");
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => t.classList.remove("show"), 2500);
}

async function api(method, path, body) {
  const res = await fetch(path, {
    method,
    headers: body ? { "Content-Type": "application/json" } : {},
    body: body ? JSON.stringify(body) : undefined,
  });
  if (!res.ok) throw new Error((await res.text()) || res.statusText);
  return res.json();
}

const ZONE_FIELDS = [
  ["speaker", "Sonos (kamer of IP)", "text"],
  ["name", "Naam in Music Assistant", "text"],
  ["members", "Extra Sonos-kamers in groep (komma's)", "list"],
  ["prefill_ms", "Sonos-buffer (ms) — lager = minder vertraging", "number"],
  ["startup_latency_ms", "Startschatting Sonos-latency (ms)", "number"],
  ["lead_margin_ms", "Extra marge naar Music Assistant (ms)", "number"],
  ["volume_mode", "Volume", ["sonos", "software", "fixed"]],
  ["max_volume", "Maximaal Sonos-volume (%)", "number"],
  ["idle_timeout_s", "Stoppen na stilte (s, 0 = nooit)", "number"],
  ["sample_rate", "Samplerate", [44100, 48000]],
  ["codec", "Codec naar Sonos", ["wav", "flac"]],
  ["listen_port", "Sendspin-poort (0 = automatisch)", "number"],
  ["auto_measure", "Automatisch meten", "bool"],
  ["keep_alive", "Stream tussen nummers openhouden", "bool"],
  ["takeover", "Sonos automatisch overnemen", "bool"],
  ["enabled", "Ingeschakeld", "bool"],
];

const GLOBAL_FIELDS = [
  ["connection_mode", "Verbinding met Music Assistant", ["listen", "connect"]],
  ["ma_sendspin_url", "Sendspin-URL (alleen bij 'connect')", "text"],
  ["ma_url", "Music Assistant web-URL", "text"],
  ["advertise_ip", "IP van deze container (leeg = auto)", "text"],
  ["sonos_ips", "Sonos-IP's (komma's, optioneel)", "list"],
  ["base_port", "Eerste Sendspin-poort", "number"],
  ["http_port", "Webpoort", "number"],
  ["https_port", "HTTPS-poort (kalibratie, 0 = uit)", "number"],
  ["ha_url", "Home Assistant URL", "text"],
  ["ha_token", "Home Assistant token", "password"],
  ["ui_password", "Wachtwoord web-UI (gebruiker: admin)", "password"],
  ["unpaired_access", "Music Assistant zonder koppelcode toelaten", "bool"],
  ["log_level", "Logniveau", ["DEBUG", "INFO", "WARNING", "ERROR"]],
  ["sonos_offset_ms", "Sonos-correctie als elke Sonos apart speelt (ms, via kalibratie)", "number"],
];

function field([key, label, type], value) {
  if (type === "bool") {
    return `<label class="check"><input type="checkbox" data-key="${key}" ${value ? "checked" : ""}> ${esc(label)}</label>`;
  }
  let input;
  if (Array.isArray(type)) {
    input = `<select data-key="${key}" data-type="${typeof type[0] === "number" ? "number" : "text"}">${type
      .map((o) => `<option ${String(o) === String(value) ? "selected" : ""}>${o}</option>`)
      .join("")}</select>`;
  } else {
    const v = type === "list" ? (value || []).join(", ") : value ?? "";
    input = `<input data-key="${key}" data-type="${type}" type="${type === "number" ? "number" : type === "password" ? "password" : "text"}" value="${esc(v)}">`;
  }
  return `<label>${esc(label)}${input}</label>`;
}

function readForm(root) {
  const out = {};
  root.querySelectorAll("[data-key]").forEach((el) => {
    const key = el.dataset.key;
    if (el.type === "checkbox") out[key] = el.checked;
    else if (el.dataset.type === "number") out[key] = Number(el.value);
    else if (el.dataset.type === "list") out[key] = el.value.split(",").map((s) => s.trim()).filter(Boolean);
    else out[key] = el.value;
  });
  return out;
}

const chip = (cls, text) => `<span class="chip ${cls}">${esc(text)}</span>`;
const fmt = (v, unit = "") => (v === null || v === undefined ? "–" : `${v}${unit}`);

function zoneCard(z) {
  if (!z.sendspin) {
    return `<div class="zone" data-zone="${z.id}"><div class="zone-head"><h3>${esc(z.name)}</h3>
      <div class="chips">${chip("", z.enabled ? "start niet" : "uitgeschakeld")}</div></div>
      <div class="row"><button data-act="enable">Inschakelen</button><button class="danger" data-act="delete">Verwijderen</button></div></div>`;
  }
  const s = z.sendspin;
  const chips = [
    s.connected ? chip("ok", `MA verbonden${s.server ? ": " + s.server : ""}`) : chip("warn", "wacht op Music Assistant"),
    s.connected ? (s.time_synced ? chip("ok", "tijd gesynchroniseerd") : chip("warn", "tijd synchroniseren…")) : "",
    z.stream_active ? chip("ok", "speelt") : chip("", "stil"),
    z.follows ? chip("ok", `speelt mee met ${z.follows}`) : "",
    z.sonos_streaming ? chip("ok", "Sonos verbonden") : chip("", "Sonos niet actief"),
    z.sonos_streaming ? (z.measured ? chip("ok", "gemeten") : chip("warn", "meten…")) : "",
    z.lock && z.lock.unavailable ? chip("bad", "positie niet leesbaar") : "",
    z.calibration_muted ? chip("warn", "stil voor kalibratie") : "",
  ].join("");
  const pair = s.pairing_code ? `<p>Koppelcode voor Music Assistant: <span class="pair">${esc(s.pairing_code)}</span></p>` : "";
  const err = [z.error, s.error].filter(Boolean).map((e) => `<div class="error">${esc(e)}</div>`).join("");
  const open = editing.has(z.id) ? "open" : "";
  return `<div class="zone" data-zone="${z.id}">
    <div class="zone-head"><h3>${esc(z.name)}</h3><div class="chips">${chips}</div></div>
    ${pair}${err}
    <div class="stats">
      <div class="stat"><div class="k">Sonos</div><div class="v">${esc(z.speaker)} ${z.speaker_ip ? "(" + esc(z.speaker_ip) + ")" : ""}</div></div>
      <div class="stat"><div class="k">Voorsprong gevraagd aan MA</div><div class="v">${fmt(s.lead_time_ms, " ms")}</div></div>
      <div class="stat"><div class="k">Sonos-startlatency</div><div class="v">${fmt(z.sonos_latency_ms, " ms")}</div></div>
      <div class="stat"><div class="k">Meetonzekerheid</div><div class="v">${fmt(z.lock && z.lock.uncertainty_ms, " ms")}</div></div>
      <div class="stat"><div class="k">Klokdrift</div><div class="v">${fmt(z.drift_ppm, " ppm")}</div></div>
      <div class="stat"><div class="k">Totale vertraging</div><div class="v">${fmt(z.total_delay_ms, " ms")}</div></div>
      <div class="stat"><div class="k">MA output-delay</div><div class="v">${fmt(s.output_delay_ms, " ms")}</div></div>
      <div class="stat"><div class="k">Volume</div><div class="v">${z.muted ? "gedempt" : fmt(z.volume, "%")}</div></div>
      <div class="stat"><div class="k">Correcties</div><div class="v">${z.cursor.slips} slips · ${z.cursor.jumps} sprongen · ${z.stats.underruns} tekorten</div></div>
      <div class="stat"><div class="k">Sendspin-poort</div><div class="v">${z.listen_port}</div></div>
    </div>
    ${status.native.enabled ? "" : `<div class="row delay">
      <span>Extra vertraging</span>
      <button data-act="adj" data-ms="-10">−10</button>
      <input type="range" min="-1000" max="1000" step="1" value="${z.extra_delay_ms}" data-act="slider">
      <button data-act="adj" data-ms="10">+10</button>
      <input type="number" step="1" value="${z.extra_delay_ms}" data-act="delay-num"> ms
    </div>`}
    <div class="row">
      <button data-act="start">Sonos starten</button>
      <button data-act="stop">Sonos stoppen</button>
      <button data-act="tone">Testtoon</button>
      <button data-act="relock">Opnieuw meten</button>
    </div>
    <details ${open} data-act="details"><summary>Instellingen</summary>
      <div class="form">${ZONE_FIELDS.map((f) => field(f, z.config[f[0]])).join("")}</div>
      <div class="row"><button class="primary" data-act="save">Opslaan</button><button class="danger" data-act="delete">Zone verwijderen</button></div>
    </details>
  </div>`;
}

function render() {
  if (!status) return;
  const cal = status.https_port ? `https://${status.ip}:${status.https_port}/calibrate` : null;
  $("#meta").innerHTML = `v${esc(status.version)} · ${esc(status.ip)} · modus ${esc(status.connection_mode)}${
    status.ma_url ? ` · <a href="${esc(status.ma_url)}" target="_blank">Music Assistant</a>` : ""
  }`;
  renderNative(status.native);
  const container = $("#zones");
  if (!status.zones.length) {
    container.innerHTML = `<div class="zone help">Nog geen zones. Voeg hieronder je eerste Sonos toe.</div>`;
  }
  const seen = new Set();
  status.zones.forEach((z) => {
    seen.add(z.id);
    let el = container.querySelector(`[data-zone="${z.id}"]`);
    if (el && (editing.has(z.id) || el.contains(document.activeElement))) {
      // Keep the user's inputs; only refresh the chips and stats.
      const tmp = document.createElement("div");
      tmp.innerHTML = zoneCard(z);
      el.querySelector(".chips").replaceWith(tmp.querySelector(".chips"));
      el.querySelector(".stats").replaceWith(tmp.querySelector(".stats"));
      return;
    }
    const tmp = document.createElement("div");
    tmp.innerHTML = zoneCard(z);
    if (el) el.replaceWith(tmp.firstElementChild);
    else container.appendChild(tmp.firstElementChild);
  });
  container.querySelectorAll("[data-zone]").forEach((el) => {
    if (!seen.has(el.dataset.zone)) el.remove();
  });
  $("#cal-help").innerHTML = cal
    ? `Open op je telefoon <a href="${cal}">${cal}</a> (accepteer de certificaatwaarschuwing),
       ga zitten waar je luistert en druk op Meten. Je Shield en één Sonos piepen 20 seconden tegelijk, en je telefoon
       hoort het verschil. Per kamer rondlopen kan ook nog, als tweede manier.`
    : "Zet een HTTPS-poort aan om met je telefoon te kalibreren.";
}

function renderNative(n) {
  $("#native-chips").innerHTML = [
    n.suspended ? chip("warn", "tijdelijk uit tijdens de rondloopmeting") : "",
    n.apart ? chip("warn", "speelt nu per kamer: de Sonos-groep haperde") : "",
    ...n.groups.map((g) => chip("ok", `${[g.leader, ...g.followers].join(" + ")}`)),
    n.enabled && !n.measured ? chip("warn", "vertraging nog niet gemeten") : "",
  ].join("");
  $("#native-delay").hidden = !n.enabled;
  $("#native-delay").style.display = n.enabled ? "" : "none";
  if (document.activeElement !== $("#native-on")) $("#native-on").checked = n.enabled;
  if (!renderNative.busy && ![$("#native-slider"), $("#native-num")].includes(document.activeElement)) {
    $("#native-slider").value = $("#native-num").value = Math.round(n.delay_ms * 10) / 10;
  }
}

async function setNative(body) {
  try {
    status.native = await api("POST", "/api/native", body);
    renderNative.busy = false;
    $("#native-slider").value = $("#native-num").value = Math.round(status.native.delay_ms * 10) / 10;
    render();
  } catch (e) {
    renderNative.busy = false;
    toast("Fout: " + e.message);
  }
}

$("#native-on").onchange = (ev) => {
  toast(ev.target.checked ? "Sonos synchroniseren elkaar" : "Elke Sonos speelt weer apart");
  setNative({ enabled: ev.target.checked });
};
$("#native-delay").onclick = (ev) => {
  const step = ev.target.dataset.native;
  if (step) setNative({ adjust_ms: Number(step) });
};
$("#native-delay").oninput = (ev) => {
  renderNative.busy = true;
  clearTimeout(renderNative.timer);
  const value = ev.target.value;
  $("#native-slider").value = value;
  if (ev.target.id === "native-slider") $("#native-num").value = value;
  renderNative.timer = setTimeout(() => (value === "" ? (renderNative.busy = false) : setNative({ delay_ms: Number(value) })), 250);
};

async function refresh() {
  try {
    status = await api("GET", "/api/status");
    render();
  } catch (e) {
    $("#meta").textContent = "Geen verbinding met de bridge: " + e.message;
  }
}

async function loadSpeakers(force) {
  if (force) toast("Sonos zoeken…");
  try {
    speakers = await api("GET", "/api/sonos");
  } catch (e) {
    toast("Zoeken mislukt: " + e.message);
    return;
  }
  const opts = speakers.map((s) => `<option value="${esc(s.name)}">${esc(s.name)} (${esc(s.ip)}, ${esc(s.model)})</option>`).join("");
  $("#new-speaker").innerHTML = `<option value="">Kies een Sonos…</option>${opts}`;
  $("#li-source").innerHTML = opts;
  $("#li-targets").innerHTML = speakers
    .map((s) => `<label class="check"><input type="checkbox" value="${esc(s.name)}"> ${esc(s.name)}</label>`)
    .join(" ");
  if (force) toast(`${speakers.length} Sonos gevonden`);
}

async function loadGlobal() {
  const cfg = await api("GET", "/api/config");
  $("#global-form").innerHTML = GLOBAL_FIELDS.map((f) => field(f, cfg[f[0]])).join("");
}

let delayTimer;
function sendDelay(zoneId, value, el) {
  clearTimeout(delayTimer);
  delayTimer = setTimeout(async () => {
    const r = await api("POST", `/api/zones/${zoneId}/delay`, { extra_delay_ms: Number(value) });
    el.querySelectorAll("[data-act=slider],[data-act=delay-num]").forEach((i) => (i.value = r.extra_delay_ms));
  }, 120);
}

document.addEventListener("click", async (ev) => {
  const btn = ev.target.closest("button[data-act]");
  if (!btn) return;
  const card = btn.closest("[data-zone]");
  const id = card && card.dataset.zone;
  try {
    switch (btn.dataset.act) {
      case "adj": {
        const r = await api("POST", `/api/zones/${id}/delay`, { adjust_ms: Number(btn.dataset.ms) });
        card.querySelectorAll("[data-act=slider],[data-act=delay-num]").forEach((i) => (i.value = r.extra_delay_ms));
        break;
      }
      case "start": await api("POST", `/api/zones/${id}/sonos/start`); toast("Sonos gestart"); break;
      case "stop": await api("POST", `/api/zones/${id}/sonos/stop`); toast("Sonos gestopt"); break;
      case "tone": await api("POST", `/api/zones/${id}/tone`); toast("Testtoon (3 s)"); break;
      case "relock": await api("POST", `/api/zones/${id}/relock`); toast("Meting opnieuw gestart"); break;
      case "enable": await api("PUT", `/api/zones/${id}`, { enabled: true }); break;
      case "save": {
        const r = await api("PUT", `/api/zones/${id}`, readForm(card.querySelector(".form")));
        editing.delete(id);
        if (r.id !== id) card.remove();
        toast("Opgeslagen");
        break;
      }
      case "delete":
        if (!confirm("Zone verwijderen? De speler verdwijnt uit Music Assistant.")) return;
        await api("DELETE", `/api/zones/${id}`);
        editing.delete(id);
        toast("Verwijderd");
        break;
    }
    refresh();
  } catch (e) {
    toast("Fout: " + e.message);
  }
});

document.addEventListener("input", (ev) => {
  const el = ev.target;
  const card = el.closest("[data-zone]");
  if (!card) return;
  if (el.dataset.act === "slider" || el.dataset.act === "delay-num") {
    card.querySelectorAll("[data-act=slider],[data-act=delay-num]").forEach((i) => i !== el && (i.value = el.value));
    sendDelay(card.dataset.zone, el.value, card);
  }
});

document.addEventListener("toggle", (ev) => {
  const d = ev.target;
  if (d.dataset && d.dataset.act === "details") {
    const id = d.closest("[data-zone]").dataset.zone;
    d.open ? editing.add(id) : editing.delete(id);
  }
}, true);

$("#refresh").onclick = refresh;
$("#scan").onclick = () => loadSpeakers(true);
$("#li-level").oninput = (e) => ($("#li-level-v").textContent = e.target.value);
$("#add-zone").onclick = async () => {
  const speaker = $("#new-speaker-manual").value.trim() || $("#new-speaker").value;
  if (!speaker) return toast("Kies of typ eerst een Sonos");
  try {
    await api("POST", "/api/zones", { speaker, name: $("#new-name").value.trim() });
    toast("Zone toegevoegd — zoek de speler in Music Assistant");
    $("#new-name").value = $("#new-speaker-manual").value = "";
    refresh();
  } catch (e) {
    toast("Fout: " + e.message);
  }
};
$("#li-play").onclick = async () => {
  const targets = [...document.querySelectorAll("#li-targets input:checked")].map((i) => i.value);
  try {
    const r = await api("POST", "/api/linein", { source: $("#li-source").value, targets, level: Number($("#li-level").value) });
    toast("Line-in speelt op " + r.playing_on.join(", "));
  } catch (e) {
    toast("Fout: " + e.message);
  }
};
$("#li-stop").onclick = async () => {
  const targets = [...document.querySelectorAll("#li-targets input:checked")].map((i) => i.value);
  for (const t of targets.length ? targets : [$("#li-source").value]) {
    await api("POST", "/api/linein/stop", { target: t }).catch(() => {});
  }
  toast("Gestopt");
};
$("#save-global").onclick = async () => {
  try {
    const r = await api("PUT", "/api/config", readForm($("#global-form")));
    $("#global-note").textContent = r.note;
    toast(r.restarted ? "Opgeslagen, zones herstart" : "Opgeslagen");
    refresh();
  } catch (e) {
    toast("Fout: " + e.message);
  }
};

// ---- group guard ---------------------------------------------------------------------------

async function loadGroups() {
  const box = $("#groups");
  let data;
  try {
    data = await api("GET", "/api/groups");
  } catch (e) {
    box.innerHTML = `<p class="error">Groepen ophalen mislukt: ${esc(e.message)}</p>`;
    return;
  }
  if (data.error) {
    box.innerHTML = `<p class="error">${esc(data.error)}</p>`;
    return;
  }
  const names = Object.fromEntries(data.players.map((p) => [p.id, p.name]));
  box.innerHTML = data.groups.map((g) => {
    const guarded = Boolean(g.wanted);
    const picked = g.wanted || g.members;
    const missing = picked.filter((m) => !g.members.includes(m));
    const chip = !guarded ? `<span class="chip">niet bewaakt</span>`
      : missing.length ? `<span class="chip warn">mist ${esc(missing.map((m) => names[m] || m).join(", "))}</span>`
        : `<span class="chip ok">compleet</span>`;
    return `<div data-group="${esc(g.id)}"><div class="zone-head"><h3>${esc(g.name)}</h3><div class="chips">
        <span class="chip">${g.members.length} speler(s) nu</span>${chip}</div></div>
      <div class="row">${data.players.map((p) => `<label class="check"><input type="checkbox" value="${esc(p.id)}"
        ${picked.includes(p.id) ? "checked" : ""}> ${esc(p.name)}</label>`).join(" ")}</div>
      <div class="row"><button class="primary" data-guard="on">${guarded ? "Opslaan" : "Bewaken"}</button>
        ${guarded ? `<button data-guard="off">Niet meer bewaken</button>` : ""}</div></div>`;
  }).join("") || `<p class="help">Geen groepen gevonden in Music Assistant.</p>`;
}

$("#groups-refresh").onclick = loadGroups;
$("#groups").onclick = async (ev) => {
  const btn = ev.target.closest("button[data-guard]");
  if (!btn) return;
  const row = btn.closest("[data-group]");
  const path = `/api/groups/${encodeURIComponent(row.dataset.group)}`;
  btn.disabled = true;
  try {
    if (btn.dataset.guard === "on") {
      const members = [...row.querySelectorAll("input:checked")].map((i) => i.value);
      const r = await api("PUT", path, { members });
      toast(r.restored.length ? `Bewaakt; ${r.restored.length} speler(s) teruggezet` : "Groep wordt bewaakt");
      if (r.restored.length) await new Promise((done) => setTimeout(done, 2000));
    } else {
      await api("DELETE", path);
      toast("Groep wordt niet meer bewaakt");
    }
  } catch (e) {
    let msg = e.message;
    try { msg = JSON.parse(msg).error || msg; } catch { /* plain text */ }
    toast("Fout: " + msg);
  }
  loadGroups();
};

refresh();
loadGroups();
loadGlobal();
loadSpeakers(false);
setInterval(refresh, 2000);
