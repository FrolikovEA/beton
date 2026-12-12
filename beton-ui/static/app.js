"use strict";

const $ = (id) => document.getElementById(id);
const messages = [];          // chat history for the model
let profiles = [];
let status = { state: "offline" };
let aborter = null;           // a model answer is in progress
let pending = false;          // a start or unload is in progress

const STATES = {
  stopped: "Model is not running",
  starting: "Loading…",
  loading: "Loading…",
  ready: "Model is running",
  unloaded: "Model unloaded",
  stopping: "Unloading…",
  error: "Startup error",
  port_busy: "Port is busy",
  offline: "Interface is not responding",
};

async function api(path, body) {
  const options = body && { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const r = await fetch(path, options);
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw Object.assign(new Error(data.error?.message || data.error || `HTTP ${r.status}`), { data });
  return data;
}

function say(text, isError) {
  $("message").textContent = text || "";
  $("message").classList.toggle("error", !!isError);
}

// ---------------------------------------------------------------- model state

function render() {
  const s = status.state;
  $("status").dataset.state = s;
  $("stateText").textContent = STATES[s] || s;
  const sub = {
    starting: `${status.elapsed ?? 0} s elapsed`,
    loading: `${status.elapsed ?? 0} s elapsed`,
    ready: status.busy ? `generating${status.tps ? ` · ${status.tps} tok/s` : ""}` : "waiting for requests",
    unloaded: "server running, memory is free",
    error: status.error || "",
    port_busy: `port ${status.port} is occupied by another program`,
  }[s] || "";
  $("stateSub").textContent = s === "ready" && !status.owned ? `${sub} · started elsewhere` : sub;

  const canStart = ["stopped", "unloaded", "error"].includes(s);
  const canStop = s === "ready" || (status.owned && ["starting", "loading", "unloaded"].includes(s));
  $("start").disabled = pending || !canStart;
  $("stop").disabled = pending || !canStop;
  $("stop").textContent = s === "starting" ? "Cancel loading" : "Unload";
  $("profile").disabled = status.owned || pending;
  if (status.owned) $("profile").value = status.profile;

  $("send").disabled = !aborter && !["ready", "unloaded"].includes(s);

  $("empty").textContent = ["ready", "unloaded"].includes(s)
    ? "Write a message." : "Start the model and write a message.";

  const link = $("strataLink");
  link.hidden = !["ready", "unloaded", "loading"].includes(s);
  if (status.port) link.href = `http://127.0.0.1:${status.port}/`;
}

function renderInfo() {
  const p = profiles.find((x) => x.id === $("profile").value);
  const info = $("info");
  info.replaceChildren();
  if (!p) return;
  const rows = [["Model", p.model], ["Context", p.context], ["KV", p.kv], ["Weights", p.weights], ["Port", p.port]];
  if (p.missing.length) rows.push(["Missing files", p.missing.join(", ")]);
  for (const [name, value] of rows) {
    if (!value) continue;
    const dt = document.createElement("dt");
    const dd = document.createElement("dd");
    dt.textContent = name;
    dd.textContent = value;
    info.append(dt, dd);
  }
}

async function refresh() {
  const profile = encodeURIComponent($("profile").value);
  const before = status.state;
  try {
    status = await api(`/api/status?profile=${profile}`);
  } catch {
    status = { state: "offline" };
  }
  // the "Starting the model" message is outdated after loading
  if (status.state === "ready" && ["starting", "loading"].includes(before)) say("");
  render();
  if ($("logsBox").open && status.state !== "offline") {
    const logs = await api(`/api/logs?profile=${profile}`).catch(() => null);
    if (logs) {
      const box = $("logs");
      const atEnd = box.scrollHeight - box.scrollTop - box.clientHeight < 30;
      box.textContent = [logs.server && `— server —\n${logs.server}`, logs.engine && `— engine —\n${logs.engine}`]
        .filter(Boolean).join("\n\n") || "Empty so far.";
      if (atEnd) box.scrollTop = box.scrollHeight;
    }
  }
}

async function poll() {
  await refresh();
  setTimeout(poll, 1500);
}

async function control(path, body) {
  pending = true;
  say("");
  if (path === "/api/stop") status = { ...status, state: "stopping" };
  render();
  try {
    say((await api(path, body)).message);
  } catch (e) {
    if (e.data?.can_force && confirm("The model is currently responding. Interrupt the response and unload?")) {
      await control(path, { ...body, force: true });
      return;
    }
    say(e.message, true);
  }
  pending = false;
  await refresh();
}

$("start").onclick = () => control("/api/start", { profile: $("profile").value });
$("stop").onclick = () => control("/api/stop", { profile: $("profile").value });
$("profile").onchange = () => { say(""); renderInfo(); refresh(); };

// ---------------------------------------------------------------- chat

// ``` turns into a code block; everything is inserted as plain text only
function fill(node, text) {
  node.replaceChildren(...text.split("```").map((part, i) => {
    if (i % 2 === 0) return document.createTextNode(part);
    const pre = document.createElement("pre");
    pre.textContent = part.replace(/^[\w+#.-]*\n/, "");
    return pre;
  }));
}

function bubble(role) {
  $("empty").hidden = true;
  const node = document.createElement("article");
  node.className = role;
  const think = document.createElement("details");
  think.className = "think";
  think.hidden = true;
  const summary = document.createElement("summary");
  summary.textContent = "Reasoning";
  const thought = document.createElement("div");
  think.append(summary, thought);
  const body = document.createElement("div");
  const meta = document.createElement("div");
  meta.className = "muted";
  node.append(think, body, meta);
  $("chat").append(node);
  return { node, think, thought, body, meta };
}

async function answer() {
  const view = bubble("assistant");
  view.meta.textContent = "Reading request…";
  let text = "", thought = "", first = 0, tokens = 0;
  aborter = new AbortController();
  $("send").textContent = "Stop";
  $("send").disabled = false;

  const show = () => {
    const chat = $("chat");
    const atEnd = chat.scrollHeight - chat.scrollTop - chat.clientHeight < 80;
    view.think.hidden = !thought;
    view.thought.textContent = thought;
    fill(view.body, text);
    if (atEnd) chat.scrollTop = chat.scrollHeight;
  };

  const take = (line) => {
    if (!line.startsWith("data:")) return;
    const raw = line.slice(5).trim();
    if (raw === "[DONE]") return;
    const event = JSON.parse(raw);
    if (event.error) throw new Error(event.error.message || "Model error");
    if (event.usage) tokens = event.usage.completion_tokens;
    const delta = event.choices?.[0]?.delta;
    if (!delta?.content && !delta?.reasoning_content) return;
    if (!first) {
      first = performance.now();
      view.meta.textContent = "";
      view.think.open = !!delta.reasoning_content;
    }
    if (delta.content && !text) view.think.open = false;
    thought += delta.reasoning_content || "";
    text += delta.content || "";
  };

  try {
    const r = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ profile: $("profile").value, messages, think: $("think").checked }),
      signal: aborter.signal,
    });
    if (!r.ok) {
      const data = await r.json().catch(() => ({}));
      throw new Error(data.error?.message || data.error || `HTTP ${r.status}`);
    }
    const reader = r.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += value;
      const lines = buffer.split("\n");
      buffer = lines.pop();
      lines.forEach(take);
      show();
    }
    const seconds = (performance.now() - first) / 1000;
    view.meta.textContent = first && tokens && seconds > 0.2
      ? `${tokens} tok. · ${(tokens / seconds).toFixed(1)} tok/s` : "";
  } catch (e) {
    view.meta.textContent = e.name === "AbortError" ? "Stopped" : e.message;
    view.meta.classList.toggle("error", e.name !== "AbortError");
  }

  if (text) messages.push({ role: "assistant", content: text });
  else messages.pop();          // without an answer the question does not go into history
  aborter = null;
  $("send").textContent = "Send";
  render();
}

$("composer").onsubmit = (event) => {
  event.preventDefault();
  if (aborter) {
    aborter.abort();
    return;
  }
  const content = $("input").value.trim();
  if (!content || $("send").disabled) return;
  $("input").value = "";
  messages.push({ role: "user", content });
  fill(bubble("user").body, content);
  $("chat").scrollTop = $("chat").scrollHeight;
  answer();
};

$("input").onkeydown = (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (!aborter) $("composer").requestSubmit();
  }
};

$("clear").onclick = () => {
  aborter?.abort();
  // after the abort, answer() removes the unfinished question itself; clean up after it
  setTimeout(() => {
    messages.length = 0;
    $("chat").replaceChildren($("empty"));
    $("empty").hidden = false;
  });
};

// ---------------------------------------------------------------- monitoring

const WINDOW = 120;          // seconds of history on the charts
const PHASES = { reading: "reading request", thinking: "thinking", answering: "answering" };
const gb = (bytes) => (bytes == null ? null : bytes / 2 ** 30);
const num = (v, digits = 0) => (v == null ? "—" : v.toFixed(digits));
const join = (...parts) => parts.filter(Boolean).join(" · ");
let system = {};

// max: top of the chart scale; without it the scale adapts to the history
const TILES = [
  {
    label: "Speed", unit: "tok/s",
    read: () => (status.busy ? status.tps : status.state === "ready" ? 0 : null),
    sub: () => join(status.busy ? PHASES[status.phase] || "generating" : "idle",
                    status.queued && `queued ${status.queued}`),
  },
  {
    label: "GPU", unit: "%", max: () => 100,
    read: (s) => s.gpu,
    sub: (s) => join(s.temp != null && `${num(s.temp)} °C`, s.power != null && `${num(s.power)} W`,
                     s.temp >= 85 && "⚠ hot"),
  },
  {
    label: "VRAM", unit: "GB", digits: 1, max: (s) => gb(s.vram_total),
    read: (s) => gb(s.vram_used),
    sub: (s) => (s.vram_total ? `of ${num(gb(s.vram_total), 1)} GB` : ""),
  },
  {
    label: "CPU", unit: "%", max: () => 100,
    read: (s) => s.cpu,
    sub: (s) => (s.threads ? `threads: ${s.threads}` : ""),
  },
  {
    label: "RAM", unit: "GB", digits: 1, max: (s) => gb(s.ram_total),
    read: (s) => gb(s.ram_used),
    sub: (s) => (s.ram_total ? join(`of ${num(gb(s.ram_total))} GB`,
                                    s.model_ram && `model ${num(gb(s.model_ram))}`,
                                    s.ram_used / s.ram_total > 0.93 && "⚠ almost full") : ""),
  },
  {
    label: "Disk read", unit: "MB/s",
    read: (s) => s.disk_read,
    sub: (s) => (s.disk_write != null ? `write ${num(s.disk_write)} MB/s` : ""),
  },
];

function buildTiles() {
  for (const tile of TILES) {
    const node = document.createElement("div");
    node.className = "tile";
    node.innerHTML = '<div class="label"></div><div class="value"><b></b> <small></small></div>'
      + '<div class="sub"></div><svg viewBox="0 0 119 32" preserveAspectRatio="none" role="img">'
      + '<path class="area"/><path class="line"/><line class="cross" y1="0" y2="32"/></svg>';
    node.querySelector(".label").textContent = tile.label;
    node.querySelector("small").textContent = tile.unit;
    const svg = node.querySelector("svg");
    svg.onpointermove = (e) => {
      const r = svg.getBoundingClientRect();
      tile.hover = Math.round(((e.clientX - r.left) / r.width) * (WINDOW - 1));
      drawTile(tile);
    };
    svg.onpointerleave = () => { tile.hover = null; drawTile(tile); };
    Object.assign(tile, { node, history: [], hover: null });
    $("tiles").append(node);
  }
}

function drawTile(tile) {
  const { node, history, digits = 0 } = tile;
  const known = history.filter((v) => v != null);
  const top = tile.max?.(system) || Math.max(10, ...known) * 1.1;
  const first = WINDOW - history.length;       // fresh values are pinned to the right edge
  let line = "", area = "", run = [];
  const flush = () => {
    if (run.length) {
      const d = run.map(([x, y], i) => `${i ? "L" : "M"}${x} ${y}`).join("");
      line += d + (run.length === 1 ? "h0.5" : "");
      area += `${d}L${run.at(-1)[0]} 32L${run[0][0]} 32Z`;
    }
    run = [];
  };
  history.forEach((v, i) => {
    if (v == null) flush();
    else run.push([first + i, (31 - Math.min(v / top, 1) * 30).toFixed(1)]);
  });
  flush();
  node.querySelector(".line").setAttribute("d", line);
  node.querySelector(".area").setAttribute("d", area);

  const now = history.at(-1);
  node.querySelector("b").textContent = num(now, digits);
  const at = tile.hover == null ? null : history[tile.hover - first];
  node.querySelector(".sub").textContent = at == null
    ? tile.sub(system)
    : `${WINDOW - 1 - tile.hover} s ago: ${num(at, digits)} ${tile.unit}`;
  const cross = node.querySelector(".cross");
  cross.style.display = at == null ? "none" : "";
  cross.setAttribute("x1", tile.hover ?? 0);
  cross.setAttribute("x2", tile.hover ?? 0);
  node.querySelector("svg").setAttribute("aria-label", known.length
    ? `${tile.label}: now ${num(now, digits)} ${tile.unit}, over two minutes from ${num(Math.min(...known), digits)} to ${num(Math.max(...known), digits)}`
    : `${tile.label}: no data`);
}

async function pollSystem() {
  if ($("monitorBox").open) {
    system = await api("/api/system").catch(() => ({}));
    $("gpuName").textContent = system.gpu_name || "";
    for (const tile of TILES) {
      tile.history.push(tile.read(system) ?? null);
      if (tile.history.length > WINDOW) tile.history.shift();
      drawTile(tile);
    }
  }
  setTimeout(pollSystem, 1000);
}

$("monitorBox").open = localStorage.getItem("monitor") !== "closed";
$("monitorBox").ontoggle = () => localStorage.setItem("monitor", $("monitorBox").open ? "open" : "closed");

// ---------------------------------------------------------------- start

(async () => {
  try {
    profiles = (await api("/api/profiles")).profiles;
  } catch (e) {
    say(e.message, true);
  }
  $("profile").replaceChildren(...profiles.map((p) => new Option(p.id.replace(/\.json$/, ""), p.id)));
  renderInfo();
  buildTiles();
  pollSystem();
  await poll();
  renderInfo();
})();
