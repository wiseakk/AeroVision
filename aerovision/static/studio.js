"use strict";

const $ = id => document.getElementById(id);
const clone = value => structuredClone(value);
const number = (value, digits = 1) => value == null ? "—" : value.toLocaleString("ru-RU", {
  minimumFractionDigits: digits, maximumFractionDigits: digits,
});
const percent = value => value == null ? "—" : number(value * 100, 1) + " %";
const deviceName = name => ({cpu: "CPU", cuda: "CUDA", mixed: "CPU + CUDA"}[name] || "—");
const modeName = name => name === "baseline" ? "Базовый" : "Enhance";
let defaults, settings, monitoring, latestFrame, labRequest, labTimer, benchmarkTimer, currentReport;

async function request(path, options = {}) {
  const response = await fetch(path, options);
  if (!response.ok) {
    const body = await response.text();
    let message = body;
    try {
      const detail = JSON.parse(body).detail;
      message = Array.isArray(detail) ?
        detail.map(item => item.loc.slice(1).join(".") + " · " + item.msg).join(" / ") : detail || body;
    } catch { /* Ответ может быть обычным текстом. */ }
    throw new Error(message || "Сервер отклонил запрос.");
  }
  return response;
}

function post(body, signal) {
  return {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body), signal};
}

function status(id, message, error = false) {
  const element = $(id);
  element.textContent = message;
  element.classList.toggle("error", error);
}

let developerMode = false;
let copyValues = [];

function setDeveloperMode(enabled, persist = true) {
  developerMode = enabled;
  document.querySelector(".shell").hidden = !enabled;
  $("workspace").hidden = enabled;
  $("skip-navigation").href = enabled ? "#main-content" : "#stage";
  if (!enabled) monitoring?.abort();
  window.dispatchEvent(new Event("modechange"));
  document.body.dataset.studioMode = enabled ? "developer" : "simple";
  $("developer-toggle").setAttribute("aria-pressed", String(enabled));
  if (persist) {
    try { localStorage.setItem("aerovision.ui.developer", enabled ? "1" : "0"); } catch { /* Optional preference. */ }
  }
  showSection();
}
const detailedStatus = (normal, details) => developerMode && details ? normal + " " + details : normal;

function showSection() {
  const requested = location.hash.slice(1);
  const links = [...document.querySelectorAll("[data-section]")];
  const active = links.find(link => link.dataset.section === requested &&
    (developerMode || !link.classList.contains("developer-only"))) ||
    links.find(link => link.dataset.section === "monitoring");
  for (const link of links) {
    const selected = link === active;
    $(link.dataset.section).hidden = !selected;
    if (selected) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  $("section-label").textContent = active.lastChild.textContent.trim();
  if (active.dataset.section !== "monitoring") monitoring?.abort();
  if (active.dataset.section === "research" && defaults) refreshResearch();
  if (active.dataset.section === "laboratory") {
    if (defaults && !$("lab-clean").firstChild) refreshLab();
  } else {
    clearTimeout(labTimer);
    labRequest?.abort();
  }
}

async function screen(id, url, rows = [], frame = {}) {
  const target = $(id);
  if (!url) {
    target.replaceChildren();
    return;
  }
  const image = new Image();
  image.src = url;
  await image.decode();
  const canvas = target.firstElementChild || document.createElement("canvas");
  canvas.width = image.naturalWidth;
  canvas.height = image.naturalHeight;
  canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label", target.parentElement.querySelector("h2").textContent);
  const context = canvas.getContext("2d");
  context.drawImage(image, 0, 0);
  const sx = canvas.width / frame.width;
  const sy = canvas.height / frame.height;
  for (const row of rows) {
    const [left, top, right, bottom] = row.box;
    const label = row.text ? (row.display_text || row.text) : "Не прочитано";
    context.strokeStyle = row.text ? "#8de2b5" : "#f0bf74";
    context.lineWidth = Math.max(1.3, canvas.width / 350);
    context.strokeRect(left * sx, top * sy, (right-left) * sx, (bottom-top) * sy);
    context.font = "600 " + Math.max(11, canvas.width / 43) + "px monospace";
    const textWidth = context.measureText(label).width + 8;
    const x = Math.min(left * sx, canvas.width - textWidth);
    const y = Math.max(top * sy, 19);
    context.fillStyle = "#14191e";
    context.fillRect(x, y-18, textWidth, 17);
    context.fillStyle = context.strokeStyle;
    context.fillText(label, x + 4, y - 5);
  }
  if (!canvas.parentElement) target.append(canvas);
}

function makeRows(id, rows, empty, columns) {
  const body = $(id);
  body.replaceChildren();
  if (!rows.length) {
    const cell = body.insertRow().insertCell();
    cell.colSpan = columns;
    cell.textContent = empty;
    return;
  }
  for (const cells of rows) {
    const row = body.insertRow();
    for (const value of cells) {
      const cell = row.insertCell();
      if (typeof value === "object") {
        cell.textContent = value.text;
        if (value.className) cell.className = value.className;
        if (value.title) cell.title = value.title;
      } else cell.textContent = value;
    }
  }
}

const rejectionName = {
  geometry: "Геометрия",
  no_text: "Нет текста",
  format: "Формат",
  low_confidence: "Низкая оценка CTC",
  conflict: "Расхождение OCR",
  unconfirmed_detection: "Область не подтверждена YOLOX",
};
const perspectiveName = {
  disabled: "Коррекция перспективы отключена",
  no_corners: "Контур для коррекции перспективы отсутствует",
  invalid_corners: "Контур непригоден для коррекции перспективы",
  rectified: "Перспектива скорректирована",
};

function rejectionMessage(result) {
  if (!result.reason) return "—";
  return [rejectionName[result.reason], result.detail].filter(Boolean).join(" · ");
}

function diagnosticTrials(title, reading) {
  const block = document.createElement("section");
  const heading = document.createElement("h2");
  heading.textContent = title;
  block.append(heading);
  if (!reading) return block;
  const note = document.createElement("p");
  note.className = "notice";
  note.textContent = reading.text ?? rejectionMessage(reading);
  block.append(note);
  for (const trial of reading.trials) {
    const summary = document.createElement("p");
    summary.className = "muted";
    summary.textContent = (trial.layout === "projection" ? "Основное разделение" : "Альтернативное разделение") +
      " · " + (trial.text ?? rejectionMessage(trial));
    block.append(summary);
    if (!trial.fields.length) continue;
    const container = document.createElement("div");
    container.className = "table-wrap";
    const table = document.createElement("table");
    const header = table.createTHead().insertRow();
    for (const label of ["Поле", "Исходный вывод", "Оценки CTC по символам"]) {
      const cell = document.createElement("th");
      cell.scope = "col";
      cell.textContent = label;
      header.append(cell);
    }
    const body = table.createTBody();
    for (const field of trial.fields) {
      const row = body.insertRow();
      row.insertCell().textContent = ({main: "Основная часть", region: "Регион", top: "Верхняя строка", bottom: "Нижняя строка", letters: "Буквы нижней строки"})[field.name] || field.name;
      row.insertCell().textContent = field.raw ? "«" + field.raw + "»" : "—";
      const scores = row.insertCell();
      scores.className = "ocr-characters";
      scores.textContent = field.characters.map(item => (item.symbol === " " ? "␣" : item.symbol) +
        " " + percent(item.score)).join(" · ") || "—";
    }
    container.append(table);
    block.append(container);
  }
  return block;
}

function showDiagnostics(frame) {
  $("diagnostic-panel").hidden = !frame.diagnostic_mode;
  const target = $("diagnostic-areas");
  target.replaceChildren();
  if (!frame.diagnostic_mode) return;
  if (!frame.observations.length) {
    const empty = document.createElement("p");
    empty.className = "muted";
    empty.textContent = "Для диагностики нужны найденные области.";
    target.append(empty);
  }
  for (const [index, row] of frame.observations.entries()) {
    const area = document.createElement("details");
    area.className = "diagnostic-area";
    area.open = index === 0;
    const heading = document.createElement("summary");
    heading.textContent = "Область " + (index + 1) + " · " + row.detector + " · " +
      (row.display_text ?? rejectionMessage(row));
    area.append(heading);
    const diagnostics = row.diagnostics;
    if (diagnostics) {
      const crops = document.createElement("div");
      crops.className = "views";
      for (const [caption, source] of [
        ["Исходная область", diagnostics.crop_original],
        ["После выравнивания перспективы", diagnostics.crop_rectified],
        ["Область на входе OCR после Enhance", diagnostics.crop_processed],
      ]) {
        if (!source) continue;
        const figure = document.createElement("figure");
        const image = new Image();
        image.src = source;
        image.alt = caption;
        const text = document.createElement("figcaption");
        text.textContent = caption;
        figure.append(image, text);
        crops.append(figure);
      }
      const note = document.createElement("p");
      note.className = "muted";
      note.textContent = perspectiveName[diagnostics.perspective];
      area.append(crops, note, diagnosticTrials("OCR исходной области", diagnostics.original));
      if (diagnostics.rectified) area.append(diagnosticTrials("OCR после выравнивания", diagnostics.rectified));
      if ($("enhance-status").textContent === "Включён") {
        area.append(diagnosticTrials("OCR после Enhance", diagnostics.processed));
      }
    }
    target.append(area);
  }
}

function showSimpleResult(rows, pendingMessage = null) {
  copyValues = [...new Set(rows.filter(row => row.text).map(row => row.display_text || row.text))];
  const kind = copyValues.length ? "Распознано" : rows.length ? "Не удалось уверенно прочитать" : "Номер не найден";
  const summary = pendingMessage || kind;
  if ($("result-summary").textContent !== summary) $("result-summary").textContent = summary;
  $("copy-result").disabled = !copyValues.length;
  $("copy-status").textContent = "";
  $("result-numbers").replaceChildren(...copyValues.map(text => {
    const item = document.createElement("li");
    item.textContent = text;
    return item;
  }));
}

async function copyResult() {
  const values = copyValues.join("\n");
  if (!values) return;
  try {
    await navigator.clipboard.writeText(values);
    $("copy-status").textContent = "Скопировано.";
  } catch {
    $("copy-status").textContent = "Буфер обмена недоступен. Выделите текст результата и скопируйте вручную.";
  }
}

async function showFrame(frame, overlayOnly = false) {
  if (!overlayOnly) {
    latestFrame = frame;
    showSimpleResult(frame.observations);
    $("runtime-top").textContent = deviceName(frame.device) + " · ONNX Runtime";
    $("metric-device").textContent = deviceName(frame.device);
    $("metric-mode").textContent = frame.notes.length ? "Переключение на CPU" : "ONNX Runtime";
    $("metric-fps").textContent = number(frame.fps);
    $("metric-source-fps").textContent = frame.source_fps ? "Источник " + number(frame.source_fps) + " FPS" : "FPS";
    $("metric-latency").textContent = number(frame.latency_ms);
    $("metric-dimensions").textContent = frame.width + " × " + frame.height;
    $("frame-label").textContent = "Кадр " + (frame.index + 1) +
      (frame.pts_ms == null ? "" : " · " + number(frame.pts_ms / 1000, 2) + " с");
    makeRows("monitor-readings", frame.observations.map(row => [
      {text: row.display_text || "Отказ", className: row.text ? "plate good" : "muted"},
      row.detector + " · " + (row.confirmed_detection ? percent(row.detection_score) : "кандидат"),
      percent(row.confidence), {text: rejectionMessage(row), className: "reason"}, percent(row.quality),
      row.fusion ? {
        text: (row.fusion.display_text || "Нет консенсуса") + " · " + row.fusion.support + "/" + row.fusion.observations,
        title: "Трек " + row.track + " · согласие " + percent(row.fusion.agreement),
        className: row.fusion.text ? "good" : "muted",
      } : "—",
    ]), "Области регистрационных знаков не найдены", 6);
    showDiagnostics(frame);
  }
  const rows = $("show-overlay").checked ? frame.observations : [];
  await Promise.all([
    screen("monitor-original", frame.original, rows, frame),
    screen("monitor-enhanced", frame.enhanced, rows, frame),
  ]);
}

async function refreshDevices() {
  const select = $("camera-device");
  const previous = select.value;
  select.replaceChildren(new Option("Поиск…", ""));
  $("scan-devices").disabled = true;
  try {
    const devices = await (await request("/api/devices")).json();
    const usable = devices.filter(item => item.streamable && !item.error);
    select.replaceChildren(...usable.map(item => new Option(
      item.label + (item.usb_id ? " · " + item.usb_id : ""), item.path
    )));
    if (!usable.length) select.append(new Option("Камеры не найдены", ""));
    if (usable.some(item => item.path === previous)) select.value = previous;
  } catch (error) {
    status("monitor-status", error.message, true);
    select.replaceChildren(new Option("Ошибка обнаружения", ""));
  } finally {
    $("scan-devices").disabled = false;
  }
}

function updateSource() {
  const kind = $("source-kind").value;
  $("diagnostic-field").hidden = kind !== "image" && kind !== "sample";
  $("file-field").hidden = kind !== "image" && kind !== "video";
  $("source-file").accept = kind === "image" ? "image/*" : "video/*,.avi,.mkv";
  $("camera-field").hidden = $("scan-devices").hidden = kind !== "camera";
  $("start-source").textContent = (kind === "video" || kind === "camera") ? "Начать распознавание" : "Распознать";
  if (kind === "camera") refreshDevices();
}

async function readStream(response, signal) {
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  let frames = 0;
  let notes = [];
  try {
    while (!signal.aborted) {
      const {done, value} = await reader.read();
      if (done) break;
      buffer += value;
      let boundary;
      while ((boundary = buffer.indexOf("\n")) >= 0 && !signal.aborted) {
        const line = buffer.slice(0, boundary);
        buffer = buffer.slice(boundary + 1);
        const item = JSON.parse(line);
        if (item.type === "error") throw new Error(item.message);
        if (item.type === "end") {
          status("monitor-status", detailedStatus("Видео обработано.", "Кадров: " + frames + ". " + notes.join(" ")));
          return;
        }
        await showFrame(item);
        frames += 1;
        notes = item.notes;
        status("monitor-status", detailedStatus("Видео обрабатывается…", notes.join(" ")));
      }
    }
    if (!signal.aborted) throw new Error("Поток прервался до окончания обработки.");
  } finally {
    await reader.cancel().catch(() => {});
  }
}

function clearCameraPreview(message) {
  latestFrame = null;
  $("monitor-original").replaceChildren();
  $("monitor-enhanced").replaceChildren();
  makeRows("monitor-readings", [], "Нет текущего кадра", 6);
  showDiagnostics({observations: []});
  showSimpleResult([], message);
}

async function readCamera(path, signal) {
  let id;
  let version = -1;
  let index = 0;
  let generation = null;
  let stopped = true;
  // Do not abort this short POST: if Stop is clicked during startup, read
  // the session ID and close it explicitly instead of leaving it to expire.
  const camera = {...settings.camera};
  const backend = defaults.capabilities.capture_backend;
  if (backend !== "v4l2") camera.fourcc = "AUTO";
  try {
    const reply = await request("/api/fpv/device", post({path, camera, processing: settings.processing}));
    ({id} = await reply.json());
    while (!signal.aborted) {
      const query = new URLSearchParams({after: version, frame_after: Number.MAX_SAFE_INTEGER, recognition_after: index});
      const packet = await (await request("/api/fpv/session/" + id + "?" + query, {signal, cache: "no-store"})).json();
      if (signal.aborted) break;
      version = packet.version;
      if (packet.recognition_error) throw new Error(packet.recognition_error);
      if (packet.state === "ended" || packet.state === "error") throw new Error(packet.message);
      if (generation !== packet.generation || packet.state === "waiting") {
        generation = packet.generation;
        clearCameraPreview(packet.state === "waiting" ? "Нет сигнала с камеры." : "Ожидаю кадры с камеры…");
      }
      if (packet.recognition) {
        index = packet.recognition.index;
        packet.recognition.source_fps = packet.metrics.fps;
        await showFrame(packet.recognition);
      }
      status("monitor-status", packet.state === "streaming" ? "Камера работает." : packet.message);
    }
  } catch (error) {
    if (!signal.aborted) throw error;
  } finally {
    if (id) {
      try {
        const response = await request("/api/fpv/session/" + id, {method: "DELETE", keepalive: true});
        stopped = (await response.json()).stopped;
      } catch {
        stopped = false;
      }
    }
  }
  return stopped;
}

async function startSource(event) {
  event?.preventDefault();
  if (monitoring || !defaults) return;
  const kind = $("source-kind").value;
  const file = $("source-file").files[0];
  const camera = $("camera-device").value;
  if (kind === "camera" && !camera) return status("monitor-status", "Выберите интерфейс захвата.", true);
  if (!file && (kind === "image" || kind === "video")) {
    return status("monitor-status", "Выберите локальный файл.", true);
  }
  if (file && (kind === "image" || kind === "video") && file.size > defaults.max_upload_mib * 1024 ** 2) {
    return status("monitor-status", "Файл превышает лимит " + defaults.max_upload_mib + " МиБ.", true);
  }
  monitoring = new AbortController();
  const signal = monitoring.signal;
  $("start-source").disabled = $("source-kind").disabled = true;
  $("stop-source").disabled = false;
  $("enhance-status").textContent = settings.processing.enhance.enabled ? "Включён" : "Отключён";
  latestFrame = null;
  $("monitor-original").replaceChildren();
  $("monitor-enhanced").replaceChildren();
  showSimpleResult([], "Обработка…");
  status("monitor-status", "Обработка…");
  let cameraStopped = true;
  try {
    if (kind === "sample") {
      const query = "?diagnostics=" + (developerMode && $("diagnostic-mode").checked);
      const frame = await (await request("/api/sample" + query, post(settings.processing, signal))).json();
      if (signal.aborted) return;
      await showFrame(frame);
      status("monitor-status", detailedStatus("Учебный кадр обработан.", "Эталон: " + frame.truth + ". " + frame.notes.join(" ")));
    } else if (kind === "camera") {
      cameraStopped = await readCamera(camera, signal);
    } else {
      const suffix = file.name.lastIndexOf(".") >= 0 ? file.name.slice(file.name.lastIndexOf(".")) : "";
      const query = new URLSearchParams({suffix, options: JSON.stringify(settings.processing),
        diagnostics: kind === "image" && developerMode && $("diagnostic-mode").checked});
      const response = await request("/api/process/" + kind + "?" + query, {
        method: "POST", headers: {"Content-Type": "application/octet-stream"}, body: file, signal,
      });
      if (kind === "video") await readStream(response, signal);
      else {
        const frame = await response.json();
        if (signal.aborted) return;
        await showFrame(frame);
        status("monitor-status", detailedStatus("Изображение обработано.", frame.notes.join(" ")));
      }
    }
  } catch (error) {
    if (!signal.aborted) {
      status("monitor-status", error.message, true);
      if (kind === "camera") clearCameraPreview("Не удалось обработать источник.");
      else showSimpleResult([], "Не удалось обработать источник.");
    }
  } finally {
    if (signal.aborted) {
      const stopped = cameraStopped ? "Обработка остановлена." : "Закрываю захват камеры. Подождите перед новым запуском.";
      status("monitor-status", stopped);
      if (kind === "camera") clearCameraPreview(stopped);
      if ($("result-summary").textContent === "Обработка…") showSimpleResult([], "Обработка остановлена.");
    }
    monitoring = null;
    $("start-source").disabled = $("source-kind").disabled = false;
    $("stop-source").disabled = true;
  }
}

const sliderLabels = {
  level: "Уровень искажений", downsample: "Потеря разрешения", noise: "Аналоговый шум",
  stripes: "Горизонтальные полосы", motion: "Смаз движения", defocus: "Расфокусировка",
  perspective: "Перспектива", lighting: "Изменение света", drop: "Потеря кадров",
  blackout: "Пропадание сигнала",
};

function showSliders(simulator) {
  $("sim-seed").value = simulator.seed;
  $("sim-frames").value = simulator.frames;
  $("sliders").replaceChildren();
  for (const [key, title] of Object.entries(sliderLabels)) {
    const input = Object.assign(document.createElement("input"), {
      type: "range", id: "sim-" + key, min: 0, max: 1, step: 0.01, value: simulator[key],
    });
    const output = document.createElement("output");
    output.textContent = percent(simulator[key]);
    input.addEventListener("input", () => { output.textContent = percent(Number(input.value)); });
    const meta = document.createElement("span");
    meta.className = "slider-meta";
    meta.append(title, output);
    const label = document.createElement("label");
    label.append(meta, input);
    $("sliders").append(label);
  }
}

function simulationOptions() {
  const values = {seed: $("sim-seed").valueAsNumber, frames: $("sim-frames").valueAsNumber};
  for (const name of Object.keys(sliderLabels)) values[name] = $("sim-" + name).valueAsNumber;
  return values;
}

function labCaption(frame) {
  if (!frame) return "OCR —";
  const values = frame.observations.filter(item => item.text).map(item => item.display_text + " · " + percent(item.confidence));
  return values.length ? values.join(" / ") : "OCR · отказ";
}

async function refreshLab(event) {
  event?.preventDefault();
  if (!$("lab-form").checkValidity() || !defaults) return;
  labRequest?.abort();
  const controller = new AbortController();
  labRequest = controller;
  status("lab-status", "Генерация и сравнение…");
  try {
    const result = await (await request("/api/lab/preview", post({
      simulation: simulationOptions(), processing: settings.processing,
    }, controller.signal))).json();
    if (controller.signal.aborted) return;
    $("lab-truth").textContent = "Эталон · " + (result.truth || "—");
    $("lab-baseline-result").textContent = labCaption(result.baseline);
    $("lab-enhance-result").textContent = labCaption(result.enhance);
    $("ocr-original-panel").hidden = !result.baseline?.crop_original;
    $("ocr-enhanced-panel").hidden = !result.enhance?.crop_enhanced;
    await Promise.all([
      screen("ocr-original", result.baseline?.crop_original),
      screen("ocr-enhanced", result.enhance?.crop_enhanced),
      screen("lab-clean", result.clean),
      screen("lab-original", result.baseline?.original, result.baseline?.observations, result.baseline),
      screen("lab-enhanced", result.enhance?.enhanced, result.enhance?.observations, result.enhance),
    ]);
    if (controller.signal.aborted) return;
    const messages = {visible: "Сравнение готово.", dropped: "Кадр потерян при симуляции.", blackout: "Кратковременное пропадание сигнала."};
    status("lab-status", messages[result.state] + " " + (result.enhance?.notes.join(" ") || ""));
  } catch (error) {
    if (!controller.signal.aborted) status("lab-status", error.message, true);
  }
}

async function downloadFixture(kind) {
  if (!$("lab-form").reportValidity()) return;
  const button = $("export-" + kind);
  button.disabled = true;
  status("lab-status", "Подготовка архива…");
  try {
    const response = await request("/api/lab/export/" + kind, post(simulationOptions()));
    const url = URL.createObjectURL(await response.blob());
    const link = document.createElement("a");
    link.href = url;
    link.download = "pioneer-fpv-" + $("sim-seed").value + "-" + kind + ".zip";
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 4000);
    status("lab-status", "Архив с эталонной разметкой готов.");
  } catch (error) {
    status("lab-status", error.message, true);
  } finally {
    button.disabled = false;
  }
}

const columns = [
  ["Уровень", "level", percent], ["Режим", "mode", modeName],
  ["Обработка", "device", deviceName], ["Кадры с эталоном", "visible", value => value],
  ["Precision", "precision", percent], ["Recall", "recall", percent],
  ["Совпадение", "exact_match", percent], ["CER", "cer", percent],
  ["Ошибки OCR", "wrong", value => value], ["Отказы", "rejected", value => value],
  ["Ложные номера", "false_reads", value => value], ["Fusion", "fusion_exact", percent],
  ["FPS", "fps", number], ["p50, мс", "latency_p50_ms", number], ["p95, мс", "latency_p95_ms", number],
];

function drawChart() {
  if (!currentReport || $("research").hidden) return;
  const canvas = $("accuracy-plot");
  const rect = canvas.getBoundingClientRect();
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(rect.width * ratio);
  canvas.height = Math.round(rect.height * ratio);
  const context = canvas.getContext("2d");
  context.scale(ratio, ratio);
  const {width, height} = rect;
  const metric = $("plot-mode").value;
  const palette = getComputedStyle(canvas);
  const left = 57, right = width - 25, top = 41, bottom = height - 33;
  const upper = Math.max(1, Math.ceil(Math.max(0, ...currentReport.rows.map(row => row[metric] ?? 0)) * 4) / 4);
  const x = level => left + (right-left) * level;
  const y = value => bottom - (bottom-top) * value / upper;
  context.font = "11px system-ui";
  context.lineWidth = 1;
  for (let tick = 0; tick <= 4; tick++) {
    const value = upper * tick / 4;
    context.strokeStyle = palette.getPropertyValue("--border");
    context.fillStyle = palette.getPropertyValue("--muted");
    context.beginPath();
    context.moveTo(left, y(value));
    context.lineTo(right, y(value));
    context.stroke();
    context.fillText(Math.round(value * 100) + " %", 13, y(value) + 4);
  }
  for (let tick = 0; tick <= 4; tick++) {
    const value = tick / 4;
    context.textAlign = "center";
    context.fillText(Math.round(value * 100) + " %", x(value), bottom + 19);
  }
  context.textAlign = "left";
  const series = [["baseline", palette.getPropertyValue("--accent")], ["enhance", palette.getPropertyValue("--warn")]];
  for (const [index, [mode, color]] of series.entries()) {
    context.fillStyle = color;
    context.fillRect(left + index*91, 13, 9, 9);
    context.fillText(modeName(mode), left + index*91 + 14, 21);
    const points = currentReport.rows.filter(row => row.mode === mode).sort((a, b) => a.level - b.level);
    context.strokeStyle = color;
    context.lineWidth = 2;
    context.beginPath();
    let connected = false;
    for (const row of points) {
      if (row[metric] == null) {
        connected = false;
        continue;
      }
      if (connected) context.lineTo(x(row.level), y(row[metric]));
      else context.moveTo(x(row.level), y(row[metric]));
      connected = true;
    }
    context.stroke();
    for (const row of points.filter(row => row[metric] != null)) {
      context.beginPath();
      context.arc(x(row.level), y(row[metric]), 4, 0, Math.PI * 2);
      context.fill();
    }
  }
}

async function showReport(id) {
  const report = await (await request("/api/benchmark/" + id)).json();
  currentReport = report;
  $("history").value = String(id);
  $("experiment-results").hidden = false;
  $("run-information").textContent = "Прогон " + id + " · seed " + report.settings.seed + " · " +
    number(report.duration_sec) + " с" + (report.notes.length ? " · " + report.notes.join(" ") : "");
  $("memory-info").textContent = "Пик RAM " + number(report.peak_ram_mib) + " МиБ · VRAM " +
    (report.peak_vram_mib == null ? "недоступно" : number(report.peak_vram_mib) + " МиБ");
  $("download-csv").href = "/api/benchmark/" + id + "/export/csv";
  $("download-json").href = "/api/benchmark/" + id + "/export/json";
  makeRows("benchmark-rows", report.rows.map(row => columns.map(([, key, format]) => format(row[key]))), "", columns.length);
  drawChart();
}

async function refreshHistory() {
  const history = await (await request("/api/benchmark/history")).json();
  $("history").replaceChildren(new Option("Выберите прогон", ""), ...history.map(run => new Option(
    "#" + run.id + " · " + new Date(run.created_at).toLocaleString("ru-RU"), run.id,
  )));
  if (currentReport) $("history").value = currentReport.id;
  return history;
}

async function refreshResearch() {
  try {
    const history = await refreshHistory();
    if (history.length && !currentReport) await showReport(history[0].id);
    drawChart();
    if (!benchmarkTimer) await pollBenchmark();
  } catch (error) {
    status("benchmark-status", error.message, true);
  }
}

async function pollBenchmark() {
  clearTimeout(benchmarkTimer);
  benchmarkTimer = null;
  try {
    const job = await (await request("/api/benchmark/status")).json();
    const active = job.state === "running";
    $("start-benchmark").disabled = active;
    $("benchmark-progress").hidden = !active;
    if (active) {
      $("benchmark-progress").max = job.total;
      $("benchmark-progress").value = job.done;
      status("benchmark-status", "Обработано клипов " + job.done + " из " + job.total + ".");
      benchmarkTimer = setTimeout(pollBenchmark, 750);
    } else if (job.state === "finished") {
      status("benchmark-status", "Эксперимент завершён · прогон #" + job.run_id + ".");
      if (currentReport?.id !== job.run_id && !$("research").hidden) {
        await refreshHistory();
        await showReport(job.run_id);
      }
    } else if (job.state === "error") {
      status("benchmark-status", job.error, true);
    }
  } catch (error) {
    $("start-benchmark").disabled = false;
    status("benchmark-status", error.message, true);
  }
}

async function startBenchmark(event) {
  event.preventDefault();
  $("start-benchmark").disabled = true;
  try {
    const levels = $("benchmark-levels").value.trim().split(/\s+/).filter(Boolean).map(value => Number(value.replace(",", ".")));
    await request("/api/benchmark", post({
      seed: $("benchmark-seed").valueAsNumber, clips: $("benchmark-clips").valueAsNumber,
      frames: $("benchmark-frames").valueAsNumber, levels,
      processing: settings.processing,
      simulation: simulationOptions(),
    }));
    await pollBenchmark();
  } catch (error) {
    $("start-benchmark").disabled = false;
    status("benchmark-status", error.message, true);
  }
}

function fillSettings() {
  const {processing, camera} = settings;
  $("device").value = processing.device;
  $("cadence").value = processing.cadence || "balanced";
  $("detector").value = processing.detector;
  $("detection-threshold").value = processing.detection_threshold;
  $("recognition-threshold").value = processing.recognition_threshold;
  $("fusion").checked = processing.fusion;
  for (const [key, value] of Object.entries(processing.enhance)) $("enhance-" + key).checked = value;
  for (const [key, value] of Object.entries(camera)) $("camera-" + key).value = value;
}

function persistSettings() {
  try { localStorage.setItem("aerovision.settings.01", JSON.stringify(settings)); }
  catch { status("settings-status", "Браузер ограничил хранение. Настройки действуют в текущей вкладке.", true); }
}

function saveSettings(event) {
  event.preventDefault();
  const camera = {};
  const enhance = {};
  for (const key of Object.keys(defaults.camera)) {
    const input = $("camera-" + key);
    camera[key] = input.type === "number" ? input.valueAsNumber : input.value;
  }
  for (const key of Object.keys(defaults.processing.enhance)) enhance[key] = $("enhance-" + key).checked;
  settings = {camera, processing: {
    enhance, cadence: $("cadence").value, device: $("device").value, detector: $("detector").value, fusion: $("fusion").checked,
    detection_threshold: $("detection-threshold").valueAsNumber,
    recognition_threshold: $("recognition-threshold").valueAsNumber,
  }};
  status("settings-status", "Настройки применятся при следующем запуске обработки.");
  persistSettings();
}

function showModels(info, announce = false) {
  $("models").replaceChildren(...info.models.map(model => {
    const li = document.createElement("li");
    const state = document.createElement("span");
    state.className = model.present ? "good" : "error";
    state.textContent = model.present ? "На диске" : "Отсутствует";
    li.title = model.file;
    li.append(model.name, state);
    return li;
  }));
  const filesPresent = info.models.every(model => model.present);
  if (announce || !latestFrame) {
    $("runtime-top").textContent = filesPresent ? "ONNX Runtime" : "Требуются модели";
  }
  if (announce || !filesPresent) {
    status("settings-status", filesPresent ?
      "Файлы найдены. Провайдер " + (info.cuda_provider ? "CUDA доступен для проверки при запуске." : "CUDA недоступен.") :
      "Получите веса командой ./scripts/fetch_models.sh.", !filesPresent);
  }
}

function bindEvents() {
  window.addEventListener("hashchange", showSection);
  window.addEventListener("pagehide", () => { monitoring?.abort(); labRequest?.abort(); });
  window.addEventListener("resize", drawChart);
  window.addEventListener("themechange", drawChart);
  $("developer-toggle").addEventListener("click", () => setDeveloperMode(!developerMode));
  $("copy-result").addEventListener("click", copyResult);
  $("source-kind").addEventListener("change", () => {
    $("source-file").value = "";
    updateSource();
  });
  $("source-form").addEventListener("submit", startSource);
  $("scan-devices").addEventListener("click", refreshDevices);
  $("stop-source").addEventListener("click", () => monitoring?.abort());
  $("show-overlay").addEventListener("change", () => { if (latestFrame) showFrame(latestFrame, true); });
  $("lab-form").addEventListener("submit", refreshLab);
  $("lab-form").addEventListener("input", () => {
    clearTimeout(labTimer);
    labTimer = setTimeout(refreshLab, 350);
  });
  $("reset-sim").addEventListener("click", () => { showSliders(defaults.simulator); refreshLab(); });
  $("export-image").addEventListener("click", () => downloadFixture("image"));
  $("export-video").addEventListener("click", () => downloadFixture("video"));
  $("benchmark-form").addEventListener("submit", startBenchmark);
  $("plot-mode").addEventListener("change", drawChart);
  $("history").addEventListener("change", () => {
    if ($("history").value) showReport($("history").value).catch(error => status("benchmark-status", error.message, true));
    else {
      currentReport = null;
      $("experiment-results").hidden = true;
    }
  });
  $("settings-form").addEventListener("submit", saveSettings);
  $("restore-settings").addEventListener("click", () => {
    settings = {camera: clone(defaults.camera), processing: clone(defaults.processing)};
    fillSettings();
    status("settings-status", "Загружены параметры config.toml.");
    persistSettings();
  });
  $("check-models").addEventListener("click", async () => {
    try { showModels(await (await request("/api/settings")).json(), true); }
    catch (error) { status("settings-status", error.message, true); }
  });
}

async function init() {
  try { developerMode = localStorage.getItem("aerovision.ui.developer") === "1"; } catch { /* Optional preference. */ }
  setDeveloperMode(developerMode, false);
  try {
    defaults = await (await request("/api/settings")).json();
    const backend = defaults.capture_backend;
    if (backend !== "v4l2" && !defaults.capabilities?.live_recognition) {
      $("source-kind").querySelector('[value="camera"]')?.remove();
      $("camera-fps").closest("article").hidden = true;
    }
    const usb = $("fpv-input").querySelector('[value="device"]');
    if (backend === "files-only" || defaults.capabilities?.live_preview === false) {
      usb?.remove();
      $("fpv-input").value = "replay";
      $("fpv-input").dispatchEvent(new Event("change"));
    } else if (backend === "dshow" && usb) {
      usb.textContent = "Камера / USB-приёмник";
    }
    $("source-kind").value = "image";
    updateSource();
    $("sidebar-version").textContent = defaults.version;
    settings = {camera: clone(defaults.camera), processing: clone(defaults.processing)};
    try {
      const saved = JSON.parse(localStorage.getItem("aerovision.settings.01"));
      if (saved?.processing?.enhance && saved?.camera) settings = saved;
    } catch { /* Используются параметры сервера. */ }
    fillSettings();
    showSliders(defaults.simulator);
    showModels(defaults);
    const benchmark = defaults.benchmark;
    $("benchmark-seed").value = benchmark.seed;
    $("benchmark-clips").value = benchmark.clips;
    $("benchmark-frames").value = benchmark.frames;
    $("benchmark-levels").value = benchmark.levels.join(" ");
    const row = document.createElement("tr");
    for (const [title] of columns) {
      const header = document.createElement("th");
      header.textContent = title;
      row.append(header);
    }
    $("benchmark-columns").append(row);
    bindEvents();
    window.setupWorkspace();
    showSection();
    status("monitor-status", "Выберите файл для обработки.");
  } catch (error) {
    $("media-error").hidden = false;
    $("media-error").textContent = "Не удалось запустить приложение. Обновите страницу или перезапустите AeroVision.";
    $("startup-error").hidden = false;
    status("startup-error", "Studio не получил настройки. " + error.message, true);
  }
}

init();
