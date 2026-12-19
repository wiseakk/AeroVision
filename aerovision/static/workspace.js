"use strict";

// Local SVG symbols keep the desktop interface usable without external assets.
const symbols = {
  photo: "M5 3h14a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2ZM3 17l5-5 4 4 5-6 4 4M9 8a1 1 0 1 1-2 0 1 1 0 1 1 2 0",
  film: "M4 3h16q1 0 1 1v16q0 1-1 1H4q-1 0-1-1V4q0-1 1-1M7 3v18M17 3v18M3 8h4m10 0h4M3 16h4m10 0h4M7 12h10",
  camera: "M4 5h10q2 0 2 2v10q0 2-2 2H4q-2 0-2-2V7q0-2 2-2M16 10l6-4v12l-6-4",
  moon: "M20.7 14a9 9 0 0 1-10.9-11 9.1 9.1 0 1 0 10.9 11Z",
  sun: "M17 12a5 5 0 1 1-10 0 5 5 0 0 1 10 0M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1 1m12 12 1 1M5 19l1-1M18 6l1-1",
  flask: "M9 3h6m-5 0v7L4 19q-1 2 1 2h14q2 0 1-2l-6-9V3M8 14h8",
  scan: "M3 9V5q0-2 2-2h4m6 0h4q2 0 2 2v4M3 15v4q0 2 2 2h4m6 0h4q2 0 2-2v-4M7 12h10",
  folder: "M2 17V6q0-2 2-2h5l3 3h7q2 0 2 2M2 18l3-7h17l-3 8q-.3 1-2 1H4q-2 0-2-2Z",
  paste: "M8 5H6q-2 0-2 2v12q0 2 2 2h12q2 0 2-2V7q0-2-2-2h-2M8 3h8v4H8zM9 12h6m-6 4h4",
  arrow: "M5 12h14m-6-6 6 6-6 6", refresh: "M20 5v6h-6M4 19v-6h6M4 9a8.5 8.5 0 0 1 16 1m0 5a8.5 8.5 0 0 1-16-1",
  shield: "M12 2l8 3v6q0 7-8 11-8-4-8-11V5zM8 12l3 3 5-6",
  keyboard: "M4 5h16q2 0 2 2v10q0 2-2 2H4q-2 0-2-2V7q0-2 2-2M6 9h.1m3.9 0h.1m3.9 0h.1m3.9 0h.1M6 12h.1m3.9 0h.1m3.9 0h.1m3.9 0h.1M9 15h6",
  close: "M6 6l12 12M18 6 6 18", minus: "M5 12h14", plus: "M5 12h14M12 5v14",
  fit: "M3 9V3h6m6 0h6v6M3 15v6h6m6 0h6v-6",
  copy: "M9 9h11v12H9zM5 15H3V3h11v2",
  play: "M6 4v16l13-8z", pause: "M8 5v14M16 5v14", stop: "M5 5h14v14H5z",
};

function icon(parent, name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const path = document.createElementNS(svg.namespaceURI, "path");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("aria-hidden", "true");
  path.setAttribute("d", symbols[name]);
  svg.append(path);
  parent.replaceChildren(svg);
}

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  window.dispatchEvent(new Event("themechange"));
  const dark = theme === "dark";
  document.querySelectorAll("[data-theme-button]").forEach(button => {
    icon(button, dark ? "sun" : "moon");
    button.title = dark ? "Светлая тема" : "Тёмная тема";
    button.setAttribute("aria-label", button.title);
    button.onclick = () => applyTheme(dark ? "light" : "dark");
  });
  document.querySelector('meta[name="theme-color"]').content = dark ? "#161b1f" : "#ffffff";
  try { localStorage.setItem("aerovision.theme", theme); } catch { /* Optional. */ }
}
document.querySelectorAll("[data-icon]").forEach(i => icon(i, i.dataset.icon));
let initialTheme = matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
try { initialTheme = localStorage.getItem("aerovision.theme") || initialTheme; } catch { /* Optional. */ }
applyTheme(initialTheme);

window.setupWorkspace = function setupWorkspace() {
  const editor = $("editor"), view = $("viewport"), plane = $("media-plane"), picture = $("picture");
  const mac = navigator.platform.startsWith("Mac");
  if (mac) document.querySelectorAll("kbd").forEach(k => { k.textContent = k.textContent.replace("Ctrl", "⌘"); });
  let mode = "photo", task, sourceUrl, videoState = {}, generation = 0, decoding = 0, toastTimer;
  // Laboratory-only detectors and experimental thresholds must not leak into file results.
  const processing = () => ({...defaults.processing, device: settings.processing.device});
  let scale = 1, x = 0, y = 0, drag, aspect = 1;
  const player = createPlayer({onFrame: renderFrame, onState: updateTransport, onError: fail, onNotice: toast});

  function toast(message) {
    clearTimeout(toastTimer);
    $("toast").textContent = message;
    $("toast").hidden = false;
    toastTimer = setTimeout(() => { $("toast").hidden = true; }, 2500);
  }

  function busy(message) {
    $("busy").textContent = message;
    $("busy").hidden = !message;
  }

  function clearImage() {
    decoding++;
    $("plates").replaceChildren();
    $("boxes").replaceChildren();
    $("result-hint").textContent = "";
    $("copy-all").hidden = true;
    picture.removeAttribute("src");
    plane.hidden = true;
  }

  function clear() {
    generation++;
    task?.abort();
    task = null;
    if (sourceUrl) URL.revokeObjectURL(sourceUrl);
    sourceUrl = null;
    player.close();
    clearImage();
    busy("");
    editor.hidden = true;
    $("welcome").hidden = false;
    $("media-error").hidden = true;
    $("media-file").value = "";
    $("toast").hidden = true;
    resetZoom();
  }

  function fail(message) {
    clear();
    $("media-error").textContent = message;
    $("media-error").hidden = false;
  }

  function chooseMode(next) {
    clear();
    mode = next;
    const photo = mode === "photo", camera = mode === "camera";
    document.querySelectorAll("[data-mode]").forEach(button =>
      button.setAttribute("aria-pressed", String(button.dataset.mode === mode)));
    $("welcome-title").textContent = photo ? "Распознавание номеров" : camera ? "Распознавание с камеры" : "Распознавание на видео";
    $("welcome-sub").textContent = photo ? "Перетащите фото сюда или вставьте его из буфера обмена" :
      camera ? "Выберите камеру и покажите ей учебный номер" : "Перетащите видео сюда или выберите его на компьютере";
    $("media-file").accept = photo ? "image/jpeg,image/png,image/webp,image/bmp" : "video/*,.avi,.mkv";
    $("camera-tools").hidden = !camera;
    $("paste").hidden = $("example").hidden = !photo;
    $("browse").parentElement.hidden = camera;
    $("browse").lastElementChild.textContent = photo ? "Выбрать фото" : "Выбрать видео";
    $("replace").lastElementChild.textContent = photo ? "Другое фото" : "Другое видео";
    $("replace").hidden = camera;
    $("clear").title = camera ? "Остановить камеру" : "Закрыть";
    $("clear").setAttribute("aria-label", $("clear").title);
    icon($("file-icon"), photo ? "photo" : camera ? "camera" : "film");
    icon(document.querySelector(".print i"), photo ? "scan" : camera ? "camera" : "play");
    if (camera) listCameras();
  }

  function showEditor(name) {
    task = new AbortController();
    $("filename").textContent = name;
    $("welcome").hidden = true;
    editor.hidden = false;
    $("transport").hidden = mode !== "video";
    busy(mode === "photo" ? "Ищем номера…" : mode === "video" ? "Открываем видео…" : "Подключаем камеру…");
  }

  async function load(file) {
    if (!file) return;
    const video = file.type.startsWith("video/") || /\.(avi|mp4|mkv|mov|webm|m4v|mpg|mpeg)$/i.test(file.name);
    if (!video && !/\.(jpe?g|png|bmp|webp)$/i.test(file.name) && !/^image\/(jpeg|png|bmp|webp)$/.test(file.type)) {
      return fail("Откройте изображение JPG, PNG, BMP, WebP или видео, например MP4 или AVI.");
    }
    chooseMode(video ? "video" : "photo");
    if (file.size > defaults.max_upload_mib * 1024 ** 2) return fail("Размер файла превышает " + defaults.max_upload_mib + " МБ.");
    showEditor(file.name);
    if (video) return player.open(file, processing());
    const current = generation, {signal} = task;
    // Keep the original pixels for zoom. Fall back to the server preview for unsupported codecs.
    try {
      const query = new URLSearchParams({options: JSON.stringify(processing())});
      const frame = await (await request("/api/process/image?" + query, {method: "POST", body: file, signal})).json();
      if (current !== generation) return;
      sourceUrl = URL.createObjectURL(file);
      await renderFrame(frame, sourceUrl);
    } catch (error) {
      if (!signal.aborted) fail(error instanceof TypeError ? "Связь с приложением прервалась. Перезапустите AeroVision." :
        /декодировать|OpenCV/.test(error.message) ? "Не удалось открыть фото. Выберите другой файл." : error.message);
    }
  }

  function layout() {
    if (editor.hidden || !view.clientWidth) return;
    const w = Math.min(view.clientWidth - 36, (view.clientHeight - 36) * aspect) * scale;
    const h = w / aspect;
    const limit = (p, max) => Math.min(Math.max(0, max), Math.max(Math.min(0, -max), p));
    x = limit(x, (w - view.clientWidth) / 2);
    y = limit(y, (h - view.clientHeight) / 2);
    plane.style.width = w + "px";
    plane.style.height = h + "px";
    plane.style.transform = "translate(calc(-50% + " + x + "px), calc(-50% + " + y + "px))";
    $("zoom-level").textContent = Math.round(scale * 100) + "%";
    $("zoom-out").disabled = scale <= 1;
    $("zoom-in").disabled = scale >= 12;
    view.classList.toggle("pannable", scale > 1);
  }
  function resetZoom() { scale = 1; x = y = 0; layout(); }
  function zoom(factor) {
    const next = Math.max(1, Math.min(12, scale * factor));
    x *= next / scale; y *= next / scale; scale = next;
    layout();
  }
  function focusBox([l,t,r,b], frame) {
    scale = 1; layout();
    scale = Math.min(12, Math.max(1, .63 * frame.width / (r - l)));
    x = (.5 - (l + r) / (2 * frame.width)) * plane.offsetWidth * scale;
    y = (.5 - (t + b) / (2 * frame.height)) * plane.offsetHeight * scale;
    layout();
  }

  async function copy(text) {
    try { await navigator.clipboard.writeText(text); toast("Скопировано"); }
    catch { toast("Выделите номер и скопируйте вручную"); }
  }

  function showResults(frame) {
    const boxes = $("boxes"), list = $("plates"), texts = [];
    boxes.replaceChildren(); list.replaceChildren();
    for (const [i, row] of frame.observations.entries()) {
      // A suggestion, a tentative track or an unconfirmed detection is never a plate value.
      const accepted = row.confirmed_detection && row.text;
      const text = accepted ? (row.display_text || row.text) : "";
      if (text) texts.push(text);
      const [l,t,r,b] = row.box;
      const box = document.createElement("button");
      box.className = "outline-box" + (text ? "" : " uncertain");
      box.dataset.number = i + 1;
      box.setAttribute("aria-label", "Увеличить область " + (i + 1));
      Object.assign(box.style, {left: l/frame.width*100+"%", top: t/frame.height*100+"%",
        width: (r-l)/frame.width*100+"%", height: (b-t)/frame.height*100+"%"});
      box.onclick = () => focusBox(row.box, frame);
      boxes.append(box);
      const item = document.createElement("div");
      item.className = "reading" + (text ? "" : " uncertain");
      const crop = document.createElement("button");
      crop.className = "crop-button";
      crop.title = "Увеличить область";
      crop.setAttribute("aria-label", box.getAttribute("aria-label"));
      const sample = document.createElement("canvas");
      sample.width = 480;
      sample.height = Math.min(320, Math.round(480 * (b-t) / (r-l)));
      sample.getContext("2d").drawImage(picture, l/frame.width*picture.naturalWidth, t/frame.height*picture.naturalHeight,
        (r-l)/frame.width*picture.naturalWidth, (b-t)/frame.height*picture.naturalHeight, 0, 0, sample.width, sample.height);
      crop.append(sample);
      crop.onclick = box.onclick;
      const line = document.createElement("div"), value = document.createElement("strong"), index = document.createElement("span");
      index.textContent = i + 1;
      value.textContent = text || "Не удалось прочитать";
      line.append(index, value);
      if (text) {
        const button = document.createElement("button");
        button.title = "Скопировать номер";
        button.setAttribute("aria-label", "Скопировать " + text);
        button.className = "icon copy-one";
        icon(button, "copy");
        button.onclick = () => copy(text);
        line.append(button);
      }
      item.append(line, crop);
      list.append(item);
    }
    $("copy-all").hidden = texts.length < 2;
    $("copy-all").onclick = () => copy(texts.join("\n"));
    $("result-hint").textContent = !frame.observations.length ? "Номера не найдены" :
      texts.length ? "" : "Номер виден нечётко. Попробуйте выбрать более резкий кадр.";
  }

  async function renderFrame(frame, original) {
    const serial = ++decoding;
    const image = new Image();
    image.src = original || frame.original;
    try { await image.decode(); }
    catch { image.src = frame.original; await image.decode(); }
    if (serial !== decoding) return;
    picture.src = image.src;
    await picture.decode().catch(() => {});
    if (serial !== decoding) return;
    aspect = frame.width / frame.height;
    plane.hidden = false;
    busy("");
    layout();
    showResults(frame);
  }

  function time(seconds) {
    return Math.floor(seconds/60) + ":" + String(Math.floor(seconds%60)).padStart(2, "0");
  }
  function updateTransport(state) {
    videoState = state;
    $("scrub").max = state.duration || 1;
    if (!state.loading) $("scrub").value = state.time;
    $("elapsed").textContent = time(state.time);
    $("duration").textContent = time(state.duration);
    const label = state.playing ? "Пауза" : state.ended ? "Повторить" : "Воспроизвести";
    const button = $("play");
    if (button.title !== label) icon(button, state.playing ? "pause" : state.ended ? "refresh" : "play");
    button.title = label;
    button.setAttribute("aria-label", label);
    button.disabled = $("stop").disabled = !state.duration;
    $("scrub").disabled = !state.duration || !!state.variable;
    if (state.duration) busy(state.loading ? "Переходим к кадру…" : "");
  }

  let scan = 0;
  async function listCameras() {
    const current = generation, requestId = ++scan;
    $("media-error").hidden = true;
    $("connect").disabled = true;
    const select = $("device-list");
    select.replaceChildren(new Option("Поиск камер…",""));
    try {
      const rows = await (await request("/api/devices")).json();
      if (current !== generation || requestId !== scan) return;
      select.replaceChildren(...rows.filter(d => d.streamable && !d.error).map(d => new Option(d.label, d.path)));
      if (!select.length) select.append(new Option("Камеры не найдены", ""));
      $("connect").disabled = !select.value;
    } catch {
      if (current === generation && requestId === scan)
        select.replaceChildren(new Option("Не удалось получить список", ""));
    }
  }

  async function startCamera(previousSession) {
    const camera = {...settings.camera};
    if (defaults.capture_backend !== "v4l2") camera.fourcc = "AUTO";
    const select = $("device-list");
    if (!select.value) return;
    showEditor(select.selectedOptions[0].textContent);
    const {signal} = task;
    let url, version = -1, index = 0, previous;
    try {
      // Общий слот освобождается только после DELETE, даже если POST ещё в пути.
      await previousSession;
      if (signal.aborted) return;
      const data = await (await request("/api/fpv/device", post({path: select.value, camera,
        processing: {...processing(), cadence: $("speed").value}}))).json();
      url = "/api/fpv/session/" + data.id;
      while (!signal.aborted) {
        const query = new URLSearchParams({after: version, frame_after: Number.MAX_SAFE_INTEGER, recognition_after: index});
        const packet = await (await request(url + "?" + query, {signal, cache: "no-store"})).json();
        if (signal.aborted) break;
        version = packet.version;
        if (packet.recognition_error || ["ended","error"].includes(packet.state)) throw Error(packet.recognition_error || packet.message);
        if (previous !== packet.generation || packet.state === "waiting") {
          previous = packet.generation;
          clearImage();
          busy(packet.state === "waiting" ? packet.message : "Ждём первый кадр…");
        }
        if (packet.recognition) {
          index = packet.recognition.index;
          await renderFrame(packet.recognition);
        }
      }
    } catch (error) { if (!signal.aborted) fail(error.message); }
    finally {
      if (url) {
        try {
          const result = await (await request(url, {method: "DELETE", keepalive: true})).json();
          if (!result.stopped) toast("Камера завершает работу. Подождите перед повторным запуском.");
        } catch { toast("Не удалось подтвердить остановку камеры"); }
      }
    }
  }

  const pick = () => $("media-file").click();
  $("browse").onclick = $("replace").onclick = pick;
  $("media-file").onchange = e => load(e.target.files[0]);
  $("clear").onclick = clear;
  let cameraSession;
  $("connect").onclick = () => { cameraSession = startCamera(cameraSession); };
  $("rescan").onclick = listCameras;
  $("speed").value = settings.processing.cadence || "balanced";
  document.querySelector('[data-mode="camera"]').hidden = !defaults.capabilities.live_recognition;
  document.querySelectorAll("[data-mode]").forEach(button => {
    button.onclick = () => { if (mode !== button.dataset.mode) chooseMode(button.dataset.mode); };
  });
  $("example").onclick = async () => {
    const current = generation;
    const image = new Image();
    image.src = "/static/road.svg";
    try {
      await image.decode();
      const canvas = document.createElement("canvas");
      canvas.width = image.naturalWidth; canvas.height = image.naturalHeight;
      canvas.getContext("2d").drawImage(image, 0, 0);
      canvas.toBlob(blob => { if (generation === current && blob) load(new File([blob], "Учебный пример.png", {type:"image/png"})); });
    } catch { fail("Не удалось открыть учебный пример."); }
  };
  $("paste").onclick = async () => {
    const current = generation;
    try {
      for (const entry of await navigator.clipboard.read()) {
        const type = entry.types.find(type => type.startsWith("image/"));
        if (type) {
          const blob = await entry.getType(type);
          if (current === generation) load(new File([blob], "Из буфера." + type.split("/")[1], {type}));
          return;
        }
      }
      toast("В буфере обмена нет фотографии");
    } catch { toast("Вставьте фотографию клавишами " + (mac ? "⌘ V" : "Ctrl V")); }
  };
  window.addEventListener("paste", e => {
    if (!developerMode && e.clipboardData.files.length) { e.preventDefault(); load(e.clipboardData.files[0]); }
  });
  window.addEventListener("dragover", e => {
    if (!developerMode && e.dataTransfer.types.includes("Files")) {
      e.preventDefault(); $("drop-hint").hidden = false;
    }
  });
  window.addEventListener("dragleave", e => { if (!e.relatedTarget) $("drop-hint").hidden = true; });
  window.addEventListener("drop", e => {
    if (!developerMode) {
      e.preventDefault(); $("drop-hint").hidden = true;
      load(e.dataTransfer.files[0]);
    }
  });
  $("play").onclick = () => videoState.playing ? player.pause() : player.play();
  $("stop").onclick = () => player.stop();
  $("scrub").oninput = e => player.seek(e.target.valueAsNumber);
  $("zoom-in").onclick = () => zoom(1.4);
  $("zoom-out").onclick = () => zoom(1/1.4);
  $("fit").onclick = $("zoom-level").onclick = resetZoom;
  new ResizeObserver(layout).observe(view);
  view.onwheel = e => { if (!e.ctrlKey) { e.preventDefault(); zoom(e.deltaY < 0 ? 1.15 : 1/1.15); } };
  view.onpointerdown = e => {
    if (scale === 1 || e.target.closest("button")) return;
    view.setPointerCapture(e.pointerId);
    drag = [e.clientX-x,e.clientY-y];
  };
  view.onpointermove = e => {
    if (!drag) return;
    x = e.clientX-drag[0]; y = e.clientY-drag[1]; layout();
  };
  view.onlostpointercapture = () => { drag = null; };
  $("show-keys").onclick = () => $("keys").showModal();
  window.addEventListener("keydown", e => {
    if (developerMode || $("keys").open) return;
    if ((e.ctrlKey || e.metaKey) && e.code === "KeyO") { e.preventDefault(); pick(); return; }
    if (editor.hidden || e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.key === "Escape") clear();
    if (e.key === "+" || e.key === "=") zoom(1.4);
    if (e.key === "-") zoom(1/1.4);
    if (e.key === "0") resetZoom();
    if (e.code === "Space" && mode === "video" && !e.target.closest("button, input, select")) {
      e.preventDefault(); $("play").click();
    }
  });
  $("open-lab").onclick = () => {
    history.replaceState(null, "", "#laboratory");
    setDeveloperMode(true);
    $("developer-toggle").focus();
  };
  window.addEventListener("modechange", () => {
    if (developerMode) clear();
    else {
      history.replaceState(null, "", location.pathname);
      $("open-lab").focus();
      $("speed").value = settings.processing.cadence || "balanced";
    }
  });
  window.addEventListener("pagehide", clear);
  chooseMode("photo");
};
