"use strict";

const $ = (id) => document.getElementById(id);
const messages = [];          // история чата для модели
let profiles = [];
let status = { state: "offline" };
let aborter = null;           // идёт ответ модели
let pending = false;          // идёт запуск или выгрузка

const STATES = {
  stopped: "Модель не запущена",
  starting: "Загружается…",
  loading: "Загружается…",
  ready: "Модель работает",
  unloaded: "Модель выгружена",
  stopping: "Выгружается…",
  error: "Ошибка запуска",
  port_busy: "Порт занят",
  offline: "Интерфейс не отвечает",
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

// ---------------------------------------------------------------- состояние модели

function render() {
  const s = status.state;
  $("status").dataset.state = s;
  $("stateText").textContent = STATES[s] || s;
  const sub = {
    starting: `прошло ${status.elapsed ?? 0} с`,
    loading: `прошло ${status.elapsed ?? 0} с`,
    ready: status.busy ? `отвечает${status.tps ? ` · ${status.tps} ток/с` : ""}` : "ждёт запросов",
    unloaded: "сервер работает, память свободна",
    error: status.error || "",
    port_busy: `порт ${status.port} занят другой программой`,
  }[s] || "";
  $("stateSub").textContent = s === "ready" && !status.owned ? `${sub} · запущена не отсюда` : sub;

  const canStart = ["stopped", "unloaded", "error"].includes(s);
  const canStop = s === "ready" || (status.owned && ["starting", "loading", "unloaded"].includes(s));
  $("start").disabled = pending || !canStart;
  $("stop").disabled = pending || !canStop;
  $("stop").textContent = s === "starting" ? "Отменить загрузку" : "Выгрузить";
  $("profile").disabled = status.owned || pending;
  if (status.owned) $("profile").value = status.profile;

  $("send").disabled = !aborter && !["ready", "unloaded"].includes(s);

  $("empty").textContent = ["ready", "unloaded"].includes(s)
    ? "Напишите сообщение." : "Запустите модель и напишите сообщение.";

  const link = $("strataLink");
  link.hidden = !["ready", "unloaded", "loading"].includes(s);
  if (status.port) link.href = `http://127.0.0.1:${status.port}/`;
}

function renderInfo() {
  const p = profiles.find((x) => x.id === $("profile").value);
  const info = $("info");
  info.replaceChildren();
  if (!p) return;
  const rows = [["Модель", p.model], ["Контекст", p.context], ["KV", p.kv], ["Веса", p.weights], ["Порт", p.port]];
  if (p.missing.length) rows.push(["Нет файлов", p.missing.join(", ")]);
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
  // «Запускаю модель» после загрузки уже неверно
  if (status.state === "ready" && ["starting", "loading"].includes(before)) say("");
  render();
  if ($("logsBox").open && status.state !== "offline") {
    const logs = await api(`/api/logs?profile=${profile}`).catch(() => null);
    if (logs) {
      const box = $("logs");
      const atEnd = box.scrollHeight - box.scrollTop - box.clientHeight < 30;
      box.textContent = [logs.server && `— сервер —\n${logs.server}`, logs.engine && `— движок —\n${logs.engine}`]
        .filter(Boolean).join("\n\n") || "Пока пусто.";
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
    if (e.data?.can_force && confirm("Модель сейчас отвечает. Прервать ответ и выгрузить?")) {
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

// ---------------------------------------------------------------- чат

// ``` превращается в блок кода; всё вставляется только как текст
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
  summary.textContent = "Рассуждения";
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
  view.meta.textContent = "Читаю запрос…";
  let text = "", thought = "", first = 0, tokens = 0;
  aborter = new AbortController();
  $("send").textContent = "Стоп";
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
    if (event.error) throw new Error(event.error.message || "Ошибка модели");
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
      ? `${tokens} ток. · ${(tokens / seconds).toFixed(1)} ток/с` : "";
  } catch (e) {
    view.meta.textContent = e.name === "AbortError" ? "Остановлено" : e.message;
    view.meta.classList.toggle("error", e.name !== "AbortError");
  }

  if (text) messages.push({ role: "assistant", content: text });
  else messages.pop();          // без ответа вопрос в историю не идёт
  aborter = null;
  $("send").textContent = "Отправить";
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
  // после обрыва answer() сам уберёт незавершённый вопрос; чистим следом
  setTimeout(() => {
    messages.length = 0;
    $("chat").replaceChildren($("empty"));
    $("empty").hidden = false;
  });
};

// ---------------------------------------------------------------- мониторинг

const WINDOW = 120;          // сколько секунд истории на графиках
const PHASES = { reading: "читает запрос", thinking: "рассуждает", answering: "отвечает" };
const gb = (bytes) => (bytes == null ? null : bytes / 2 ** 30);
const num = (v, digits = 0) => (v == null ? "—" : v.toFixed(digits));
const join = (...parts) => parts.filter(Boolean).join(" · ");
let system = {};

// max: верх шкалы графика; без него шкала подстраивается под историю
const TILES = [
  {
    label: "Скорость", unit: "ток/с",
    read: () => (status.busy ? status.tps : status.state === "ready" ? 0 : null),
    sub: () => join(status.busy ? PHASES[status.phase] || "отвечает" : "простой",
                    status.queued && `в очереди ${status.queued}`),
  },
  {
    label: "Видеокарта", unit: "%", max: () => 100,
    read: (s) => s.gpu,
    sub: (s) => join(s.temp != null && `${num(s.temp)} °C`, s.power != null && `${num(s.power)} Вт`,
                     s.temp >= 85 && "⚠ горячо"),
  },
  {
    label: "Видеопамять", unit: "ГБ", digits: 1, max: (s) => gb(s.vram_total),
    read: (s) => gb(s.vram_used),
    sub: (s) => (s.vram_total ? `из ${num(gb(s.vram_total), 1)} ГБ` : ""),
  },
  {
    label: "Процессор", unit: "%", max: () => 100,
    read: (s) => s.cpu,
    sub: (s) => (s.threads ? `потоков: ${s.threads}` : ""),
  },
  {
    label: "Память", unit: "ГБ", digits: 1, max: (s) => gb(s.ram_total),
    read: (s) => gb(s.ram_used),
    sub: (s) => (s.ram_total ? join(`из ${num(gb(s.ram_total))} ГБ`,
                                    s.model_ram && `модель ${num(gb(s.model_ram))}`,
                                    s.ram_used / s.ram_total > 0.93 && "⚠ почти полна") : ""),
  },
  {
    label: "Диск, чтение", unit: "МБ/с",
    read: (s) => s.disk_read,
    sub: (s) => (s.disk_write != null ? `запись ${num(s.disk_write)} МБ/с` : ""),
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
  const first = WINDOW - history.length;       // свежие значения прижаты к правому краю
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
    : `${WINDOW - 1 - tile.hover} с назад: ${num(at, digits)} ${tile.unit}`;
  const cross = node.querySelector(".cross");
  cross.style.display = at == null ? "none" : "";
  cross.setAttribute("x1", tile.hover ?? 0);
  cross.setAttribute("x2", tile.hover ?? 0);
  node.querySelector("svg").setAttribute("aria-label", known.length
    ? `${tile.label}: сейчас ${num(now, digits)} ${tile.unit}, за две минуты от ${num(Math.min(...known), digits)} до ${num(Math.max(...known), digits)}`
    : `${tile.label}: нет данных`);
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

// ---------------------------------------------------------------- старт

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
