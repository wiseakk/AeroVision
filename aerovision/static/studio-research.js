"use strict";

(() => {
  const value = (id, text) => { $(id).textContent = text; };
  const names = {capture: "видеозахват", multiplanar: "многоплоскостный", metadata: "метаданные",
    inaccessible: "недоступен", other: "другой тип"};
  let deviceList = [], decoders = [], active, comparison, previousTab, libraryRequest;

  async function library(force = false) {
    if (!libraryRequest || force) {
      libraryRequest = request("/api/research/library").then(response => response.json())
        .catch(error => { libraryRequest = null; throw error; });
    }
    return libraryRequest;
  }

  async function overview() {
    try {
      const [info, source] = await Promise.all([
        library(true), request("/api/fpv/devices?details=false").then(response => response.json()),
      ]);
      const cameras = source.devices.filter(item => item.streamable && !item.error);
      const issues = source.devices.filter(item => item.error);
      if (cameras.length) {
        value("overview-hardware", cameras.map(item => item.label + (item.usb_id ? " · " + item.usb_id : "")).join(", "));
      } else {
        value("overview-hardware", issues[0]?.error || "Интерфейсы видеозахвата отсутствуют.");
      }
      value("overview-fpv-status", "Физический FPV · " + info.physical_fpv);
      $("overview-models").replaceChildren(...info.models.map(item => {
        const row = document.createElement("li"), tag = document.createElement("span");
        tag.textContent = item.present ? "на диске" : "отсутствует";
        tag.className = item.present ? "good" : "error";
        row.append(item.name + (item.experimental ? " · эксперимент" : ""), tag);
        return row;
      }));
      value("overview-research", "Доступно материалов: " + info.artifacts.filter(item => item.present).length
        + " из " + info.artifacts.length + ".");
    } catch (error) {
      status("overview-hardware", error.message, true);
    }
  }

  const usbMode = () => $("fpv-input").value === "device";
  const selectedDevice = () => deviceList.find(item => item.path === $("fpv-device").value);
  const numberText = (values, digits = 0) => values.map(item => number(item, digits)).join(" / ");
  function showSourceOptions() {
    for (const element of document.querySelectorAll(".fpv-usb, .fpv-replay")) {
      element.hidden = element.classList.contains("fpv-usb") !== usbMode();
    }
    $("fpv-start").disabled = !!active || (usbMode() ? !$("fpv-format").value : !$("fpv-file").files.length);
    $("fpv-stop").disabled = !active || active.stopping;
  }

  function updateModes() {
    const item = selectedDevice(), select = $("fpv-format"), previous = select.value || "YUYV";
    const choices = !item ? [] : item.formats.length ?
      item.formats.filter(format => format.supported).map(format => format.format) : decoders;
    select.replaceChildren(...choices.map(format => new Option(format, format)));
    if (choices.includes(previous)) select.value = previous;
    updateSizeOptions(true);
    showSourceOptions();
  }

  function updateSizeOptions(reset = false) {
    const modes = selectedDevice()?.formats.find(format => format.format === $("fpv-format").value)?.sizes || [];
    const discrete = modes.filter(item => item.width != null);
    const set = (id, entries) => $(id).replaceChildren(...[...new Set(entries)].map(entry => new Option(entry, entry)));
    set("fpv-widths", discrete.map(mode => mode.width));
    set("fpv-heights", discrete.map(mode => mode.height));
    let mode = discrete.find(item => item.width === +$("fpv-width").value && item.height === +$("fpv-height").value);
    if (!mode && reset && discrete.length) {
      mode = discrete.find(item => item.width === 480 && item.height === 320) || discrete[0];
      $("fpv-width").value = mode.width;
      $("fpv-height").value = mode.height;
    }
    const rates = mode?.rates.map(rate => rate.fps) || [];
    set("fpv-rates", rates);
    if (reset && rates.length && !rates.includes(+$("fpv-rate").value)) $("fpv-rate").value = rates[0];
  }

  function describeFormat(format) {
    const sizes = format.sizes.map(mode => {
      if (mode.width_range) return mode.width_range.slice(0, 2).join("–") + " × " + mode.height_range.slice(0, 2).join("–");
      const rates = mode.rates.map(rate => number(rate.fps, Number.isInteger(rate.fps) ? 0 : 2));
      if (mode.fps_range) rates.push(mode.fps_range.map(fps => number(fps, 1)).join("–"));
      return mode.width && mode.height && mode.width + " × " + mode.height + (rates.length ? " · " + rates.join(", ") + " FPS" : "");
    });
    return format.format + (format.description ? " " + format.description : "") + (sizes.length ? " · " + sizes.join("; ") : "")
      + (format.supported ? "" : " · предпросмотр недоступен");
  }

  async function scan() {
    $("fpv-scan").disabled = true;
    if (!active && usbMode()) status("fpv-status", "Ищу видеоустройства…");
    try {
      const info = await (await request("/api/fpv/devices")).json();
      deviceList = info.devices;
      decoders = info.decoders;
      const usable = deviceList.filter(item => item.streamable && !item.error);
      const previous = $("fpv-device").value;
      $("fpv-device").replaceChildren(...usable.map(item => new Option((item.usb_id || item.path) + " · " + item.label, item.path)));
      if (usable.some(item => item.path === previous)) $("fpv-device").value = previous;
      const listed = deviceList.map(item => {
        const row = document.createElement("li");
        row.textContent = [item.backend || item.path, item.label, item.usb_id, names[item.kind], item.error].filter(Boolean).join(" · ");
        if (item.formats.length) {
          const formats = document.createElement("ul");
          for (const format of item.formats) {
            const line = document.createElement("li");
            line.textContent = describeFormat(format);
            formats.append(line);
          }
          row.append(formats);
        }
        return row;
      });
      if (!listed.length) {
        const row = document.createElement("li");
        row.textContent = "Видеоустройства отсутствуют.";
        listed.push(row);
      }
      $("fpv-inventory").replaceChildren(...listed);
      updateModes();
      if (!active && usbMode()) {
        const error = deviceList.find(item => item.error)?.error;
        status("fpv-status", usable.length ? (info.backend !== "v4l2"
          ? "Начните с режима AUTO. Ручные параметры зависят от драйвера." : "Выберите режим захвата.") :
          error || "Приёмник отсутствует. Для проверки выберите учебный видеофайл.", !!error);
      }
    } catch (error) {
      status("fpv-status", error.message, true);
    } finally { $("fpv-scan").disabled = false; }
  }

  function fpvReset() {
    $("fpv-screen").replaceChildren();
    for (const id of ["received-fps", "displayed-fps", "pipeline", "jitter", "packets", "gaps", "invalid",
      "client-loss", "period", "light", "sharpness", "stripes", "freeze", "blackout"]) value("fpv-" + id, "—");
    value("fpv-actual", "Режим —");
  }

  async function stopFPV() {
    const session = active;
    if (!session) { fpvReset(); return; }
    if (session.stopping) return;
    session.stopping = true;
    fpvReset();
    session.abort.abort();
    $("fpv-stop").disabled = true;
    status("fpv-status", "Останавливаю захват…");
    try {
      // The server might already hold the capture slot while the POST reply is in flight.
      session.id = await session.opening;
      if (session.id) {
        const response = await (await request("/api/fpv/session/" + session.id, {method: "DELETE", keepalive: true})).json();
        if (!response.stopped) throw new Error("Источник завершает чтение. Повторите запуск позже.");
      }
      status("fpv-status", "Захват остановлен.");
    } catch (error) { status("fpv-status", error.message, true); }
    finally { active = null; showSourceOptions(); }
  }

  async function showFPV(packet, session) {
    const progress = packet.metrics, frame = packet.frame;
    const mode = packet.settings;
    const isReplay = packet.kind === "replay";
    status("fpv-status", (isReplay ? "Учебное воспроизведение · " : "") + packet.message,
      packet.state === "error" || packet.state === "waiting");
    value("fpv-actual", mode ? [mode.path, mode.format, mode.width && mode.height && mode.width + " × " + mode.height,
      mode.output_width && "кадр " + mode.output_width + " × " + mode.output_height, mode.fps != null && number(mode.fps, Number.isInteger(mode.fps) ? 0 : 2) + " FPS"].filter(Boolean).join(" · ") : "Режим —");
    for (const [id, data, digits] of [["received-fps", progress.fps, 1], ["jitter", progress.interval_std_ms, 2],
      ["packets", progress.received, 0], ["gaps", progress.sequence_gaps, 0], ["invalid", progress.invalid, 0],
      ["period", progress.interval_mean_ms, 2]]) value("fpv-" + id, number(data, digits));
    if (packet.state === "waiting") {
      $("fpv-screen").replaceChildren();
      session.rafTimes = [];
      value("fpv-displayed-fps", "—");
    }
    if (!frame) return;
    session.skipped += frame.index - session.index - 1;
    session.index = frame.index;
    value("fpv-client-loss", number(session.skipped, 0));
    const q = frame.quality;
    value("fpv-pipeline", number(frame.pipeline_ms, 2));
    value("fpv-light", numberText([q.brightness, q.contrast], 1));
    value("fpv-sharpness", number(q.sharpness, 1));
    value("fpv-stripes", number(q.horizontal_score, 2));
    value("fpv-freeze", number(q.freeze_ms / 1000, 1) + " с · эпизодов " + progress.freeze_events);
    value("fpv-blackout", number(q.black_ms / 1000, 1) + " с · эпизодов " + progress.black_events);
    if (document.hidden) return;
    const picture = new Image();
    picture.alt = "Исходный кадр";
    picture.src = frame.image;
    await picture.decode();
    if (session !== active || session.stopping) return;
    const tick = await new Promise(resolve => {
      const pending = requestAnimationFrame(timestamp => { clearTimeout(timeout); resolve(timestamp); });
      const timeout = setTimeout(() => { cancelAnimationFrame(pending); resolve(null); }, 160);
    });
    if (tick == null || session !== active || session.stopping) return;
    $("fpv-screen").replaceChildren(picture);
    const times = session.rafTimes;
    times.push(tick);
    while (times.length > 32 || (times.length && times[0] < tick - 2200)) times.shift();
    const fps = times.length > 1 ? (times.length - 1) * 1000 / (tick - times[0]) : null;
    value("fpv-displayed-fps", number(fps, 1));
  }

  async function startFPV(event) {
    event.preventDefault();
    if (active) return;
    const session = {abort: new AbortController(), index: 0, skipped: 0, rafTimes: []};
    const signal = session.abort.signal;
    active = session;
    fpvReset();
    showSourceOptions();
    status("fpv-status", "Открываю источник…");
    try {
      let response;
      if (usbMode()) {
        const camera = {width: +$("fpv-width").value, height: +$("fpv-height").value,
          fps: +$("fpv-rate").value, fourcc: $("fpv-format").value};
        response = request("/api/fpv/device", post({path: $("fpv-device").value, camera}));
      } else {
        const file = $("fpv-file").files[0];
        const query = new URLSearchParams({suffix: "." + file.name.split(".").at(-1),
          scenario: $("fpv-scenario").value, loop: $("fpv-loop").checked});
        response = request("/api/fpv/replay?" + query, {method: "POST", body: file});
      }
      session.opening = response.then(reply => reply.json()).then(data => data.id);
      session.id = await session.opening;
      if (session.stopping) return;
      let version = -1;
      while (active === session && !session.stopping) {
        const query = new URLSearchParams({after: version, frame_after: session.index});
        const data = await (await request("/api/fpv/session/" + session.id + "?" + query, {signal})).json();
        if (session.stopping) return;
        version = data.version;
        await showFPV(data, session);
        if (["ended", "error"].includes(data.state)) break;
      }
    } catch (error) {
      if (error.name !== "AbortError") {
        status("fpv-status", error.message, true);
        if (session.id) fetch("/api/fpv/session/" + session.id, {method: "DELETE"}).catch(() => {});
      }
    } finally {
      if (session === active && !session.stopping) { active = null; showSourceOptions(); }
    }
  }

  async function compare(event) {
    event.preventDefault();
    comparison = null;
    $("comparison-export").disabled = true;
    $("comparison-start").disabled = true;
    $("comparison-table").hidden = true;
    $("comparison-preview").replaceChildren();
    status("comparison-status", "Выполняется инференс двух моделей…");
    try {
      const query = new URLSearchParams({device: $("comparison-device").value, reference: $("comparison-truth").value});
      comparison = await (await request("/api/model-lab?" + query,
        {method: "POST", body: $("comparison-file").files[0]})).json();
      const picture = new Image();
      picture.alt = "Вырезка, переданная обеим моделям";
      picture.src = comparison.image;
      $("comparison-preview").replaceChildren(picture);
      const refusal = {geometry: "Геометрия", no_text: "Текст отсутствует", format: "Формат", low_confidence: "Низкая оценка",
        conflict: "Конфликт вариантов"};
      $("comparison-rows").replaceChildren(...comparison.models.map(model => {
        const row = document.createElement("tr");
        const values = [model.name, model.raw || "—", model.accepted || "—", model.error || refusal[model.reason] || model.reason || "—",
          percent(model.score), percent(model.score_calibrated), model.exact == null ? "—" : (model.exact ? "Да" : "Нет"),
          model.latency_ms == null ? "—" : number(model.latency_ms, 2) + " мс · " + deviceName(model.device)];
        for (const text of values) { const cell = document.createElement("td"); cell.textContent = text; row.append(cell); }
        return row;
      }));
      $("comparison-table").hidden = false;
      $("comparison-export").disabled = false;
      const agreement = comparison.agreement == null ? "Сравнение двух чтений недоступно." :
        comparison.agreement ? "Ответы совпали." : "Ответы моделей различаются.";
      status("comparison-status", (comparison.reference ? "Эталон " + comparison.reference + ". " : "") + agreement);
    } catch (error) { status("comparison-status", error.message, true); }
    finally { $("comparison-start").disabled = false; }
  }

  function exportComparison() {
    if (!comparison) return;
    const {image, ...report} = comparison;
    const url = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2)], {type: "application/json"}));
    const link = document.createElement("a");
    link.href = url;
    link.download = "aerovision-ocr-comparison.json";
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 500);
  }

  async function archive() {
    if ($("research-figures").childElementCount) return;
    try {
      const info = await library();
      const figures = new Set(["training", "models", "calibration", "stability-plot"]);
      const links = [], images = [];
      for (const artifact of info.artifacts.filter(item => item.present)) {
        const link = document.createElement("a");
        link.href = artifact.url;
        link.className = "secondary compact";
        if (figures.has(artifact.id)) {
          const figure = document.createElement("figure");
          const picture = new Image(), caption = document.createElement("figcaption");
          picture.loading = "lazy";
          picture.src = artifact.url;
          picture.alt = artifact.label;
          caption.textContent = artifact.label;
          link.append(picture);
          figure.append(link, caption);
          images.push(figure);
        } else if (artifact.id.endsWith("metrics") || artifact.id === "calibration-pdf") {
          link.textContent = artifact.label;
          links.push(link);
        }
      }
      $("research-links").replaceChildren(...links);
      $("research-figures").replaceChildren(...images);
    } catch (error) { value("research-links", error.message); }
  }

  async function physical() {
    try {
      const [info, local] = await Promise.all([library(), request("/physical-tool/api/session").then(response => response.json())]);
      value("physical-fpv-badge", "FPV · " + info.physical_fpv);
      value("physical-count", local.count ? "Размечено фотографий: " + local.count + "."
        : "Фотографии отсутствуют. Испытания макетов · NOT RUN.");
    } catch (error) { status("physical-count", error.message, true); }
  }

  function tabChanged() {
    const tab = developerMode ? location.hash.slice(1) || "monitoring" : "";
    if (previousTab === "fpv" && tab !== "fpv") stopFPV();
    if (tab === "overview") overview();
    if (tab === "fpv") scan();
    if (tab === "research") archive();
    if (tab === "physical") physical();
    previousTab = tab;
  }

  $("overview-refresh").addEventListener("click", overview);
  $("fpv-form").addEventListener("submit", startFPV);
  $("fpv-stop").addEventListener("click", stopFPV);
  $("fpv-scan").addEventListener("click", scan);
  $("fpv-input").addEventListener("change", () => {
    showSourceOptions();
    if (!active) {
      if (usbMode()) scan();
      else status("fpv-status", "Выберите учебный ролик.");
    }
  });
  $("fpv-file").addEventListener("change", showSourceOptions);
  $("fpv-device").addEventListener("change", updateModes);
  $("fpv-format").addEventListener("change", () => updateSizeOptions(true));
  for (const dimension of ["width", "height"]) $("fpv-" + dimension).addEventListener("input", () => updateSizeOptions());
  $("comparison-form").addEventListener("submit", compare);
  $("comparison-export").addEventListener("click", exportComparison);
  window.addEventListener("hashchange", tabChanged);
  window.addEventListener("modechange", tabChanged);
  window.addEventListener("pagehide", stopFPV);
  tabChanged();
})();
