"use strict";

window.createPlayer = function createPlayer({onFrame, onState, onError, onNotice}) {
  let session = null;
  let timer, heartbeat;

  function report() {
    const {index, count, fps, playing, loading} = session ||
      {index: 0, count: 0, fps: 1, playing: false, loading: false};
    const ended = count > 0 && index === count - 1;
    const time = session?.timestamp ?? index / fps;
    const duration = Math.max(time, session?.duration || count / fps);
    onState({duration, time: ended ? duration : time, playing, loading, ended, variable: session?.variable});
  }

  async function post(url, signal, body) {
    const response = await fetch(url, {method: "POST", signal, body});
    if (!response.ok) {
      const error = await response.json().catch(() => ({}));
      const failure = new Error(typeof error.detail === "string" ? error.detail : "Не удалось обработать видео.");
      failure.status = response.status;
      throw failure;
    }
    if (response.status !== 204) return response.json();
  }

  function close() {
    if (!session) return;
    clearTimeout(timer);
    clearInterval(heartbeat);
    session.controller.abort();
    if (session.url) {
      // Если вкладка уже закрывается, сервер сам удалит файл по тайм-ауту.
      fetch(session.url, {method: "DELETE", keepalive: true}).catch(() => {});
    }
    session = null;
    report();
  }

  function fail(current, error) {
    if (session !== current) return;
    close();
    onError(error instanceof TypeError ? "Нет связи с локальным сервером Studio." : error.message);
  }

  async function open(file, processing) {
    close();
    const current = session = {
      controller: new AbortController(), count: 0, index: 0, fps: 1,
      playing: false, loading: true, busy: false, target: null, pending: null,
    };
    report();
    const suffix = file.name.match(/\.[a-z0-9]{1,6}$/i)?.[0] || "";
    const query = new URLSearchParams({suffix, options: JSON.stringify(processing || {})});
    // Закрытие во время загрузки отменяет и уже созданный на сервере сеанс.
    if (crypto.randomUUID) {
      const id = crypto.randomUUID().replaceAll("-", "");
      query.set("session_id", id);
      current.url = "/api/player/" + id;
    }
    const {signal} = current.controller;
    try {
      const data = await post("/api/player?" + query, signal, file);
      if (session !== current) {
        fetch("/api/player/" + data.id, {method: "DELETE", keepalive: true}).catch(() => {});
        return false;
      }
      current.url = "/api/player/" + data.id;
      await onFrame(data.frame);
      if (session !== current) return false;
      Object.assign(current, {fps: data.fps, count: data.count, loading: false});
      heartbeat = setInterval(() => {
        if (!current.playing) post(current.url + "/keepalive", signal).catch(error => fail(current, error));
      }, 30000);
      report();
      return true;
    } catch (error) {
      fail(current, error);
      return false;
    }
  }

  // Пока выполняется распознавание, запоминаем только последнее положение ползунка.
  // Следующий кадр запрашиваем после отрисовки, без очереди и пропуска кадров.
  async function advance(current) {
    if (session !== current || current.busy) return;
    const seek = current.target !== null;
    if (!seek && !current.playing) return;
    const index = seek ? current.target : current.index + 1;
    current.target = null;
    current.busy = true;
    const started = performance.now();
    try {
      const frame = current.pending ||
        await post(current.url + "/frame/" + index + "?seek=" + seek, current.controller.signal);
      current.pending = null;
      if (session !== current) return;
      if (frame.type === "end" && current.target === null) {
        current.count = frame.count;
        current.duration = (current.timestamp ?? current.index / current.fps) + 1 / current.fps;
        current.playing = current.busy = current.loading = false;
        report();
        onNotice("Доступные кадры закончились раньше указанной длительности.");
        return;
      }
      if (current.target === null && !seek && !current.playing) {
        // Пауза во время запроса. При возобновлении сохраняем историю Fusion.
        current.pending = frame;
      } else if (current.target === null) {
        await onFrame(frame);
        if (session !== current) return;
        current.index = index;
        current.timestamp = frame.pts_ms / 1000;
        if (frame.variable_rate && !current.variable) {
          current.variable = true;
          onNotice("Частота кадров меняется. Перемотка недоступна.");
        }
        if (current.target === null) {
          current.loading = false;
          if (index === current.count - 1) current.playing = false;
          report();
        }
      }
      current.busy = false;
      if (current.target !== null) {
        advance(current);
      } else if (current.playing) {
        const remaining = 1000 / current.fps - (performance.now() - started);
        timer = setTimeout(() => advance(current), Math.max(0, remaining));
      }
    } catch (error) {
      if (session === current && seek && index && error.status === 422) {
        current.busy = current.playing = false;
        current.variable = true;
        onNotice("Перемотка недоступна. Возвращаемся к началу видео.");
        current.target = 0;
        return advance(current);
      }
      fail(current, error);
    }
  }

  function seek(seconds) {
    if (!session?.count || !Number.isFinite(seconds)) return;
    clearTimeout(timer);
    session.pending = null;
    session.target = Math.max(0, Math.min(session.count - 1, Math.floor(seconds * session.fps + 1e-6)));
    session.loading = true;
    report();
    return advance(session);
  }

  function play() {
    if (!session?.count || session.playing) return;
    session.playing = true;
    if (session.index === session.count - 1 && !session.loading) return seek(0);
    report();
    return advance(session);
  }

  function pause() {
    if (!session) return;
    clearTimeout(timer);
    session.playing = false;
    report();
  }

  function stop() {
    if (!session?.count) return close();
    session.playing = false;
    return seek(0);
  }

  window.addEventListener("pagehide", close);
  return {open, play, pause, seek, stop, close};
};
