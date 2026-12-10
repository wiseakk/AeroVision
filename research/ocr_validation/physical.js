"use strict";
const $ = id => document.getElementById(id);
const form = $("annotation"), stage = $("stage"), image = $("image"), rectangle = $("rectangle");
const coords = ["x1", "y1", "x2", "y2"].map($);
const presetNames = {C1: "Контроль", C2: "Дальше", C3: "Боковой свет и наклон", C4: "Слабый свет", C5: "Движение"};
let presets = [], token = null, start = null, pointer = null, ready = false;
function message(status = "", error = "") { $("status").textContent = status; $("error").textContent = error; }
async function request(path, options) {
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Проверьте значения полей.");
  return data;
}
function applyPreset() {
  const plan = presets.find(item => item.id === $("preset").value);
  if (!plan) return;
  $("distance").value = plan.distance_cm;
  $("lighting").value = plan.lighting;
  $("angle").value = plan.angle_deg;
  $("movement").value = plan.movement;
}
async function initialize() {
  try {
    const session = await request("./api/session");
    presets = session.capture_plan;
    for (const item of session.samples) $("sample").add(new Option(item.id + " · " + (item.text ?? "отрицательная"), item.id));
    for (const item of presets) $("preset").add(new Option(item.id + " · " + presetNames[item.id], item.id));
    $("count").value = session.count;
    applyPreset();
  } catch (error) { message("", error.message); }
}
$("preset").addEventListener("change", applyPreset);
function resetImage() {
  if (token) fetch("./api/photo/" + token, {method: "DELETE", keepalive: true}).catch(() => {});
  token = null;
  ready = false;
  start = null;
  pointer = null;
  stage.hidden = true;
  stage.classList.remove("ready");
  image.removeAttribute("src");
  rectangle.hidden = true;
  $("submit").disabled = true;
  for (const field of coords) field.value = "";
}
$("file").addEventListener("change", async () => {
  const file = $("file").files[0];
  resetImage();
  if (!file) return;
  $("file").disabled = true;
  message("Импорт фотографии…");
  try {
    const saved = await request("./api/photo", {method: "POST", body: file,
      headers: {"Content-Type": "application/octet-stream"}});
    token = saved.token;
    image.src = "./api/photo/" + token;
    await image.decode();
    ready = true;
    stage.hidden = false;
    stage.classList.add("ready");
    $("submit").disabled = false;
    message("Обведите карточку или введите координаты вручную.");
  } catch (error) {
    resetImage();
    message("", error.message);
  } finally { $("file").disabled = false; }
});
function updateRectangle() {
  if (!ready || coords.some(field => field.value === "")) { rectangle.hidden = true; return; }
  const [x1, y1, x2, y2] = coords.map(field => Number(field.value));
  if (x2 < x1 || y2 < y1) { rectangle.hidden = true; return; }
  const scaleX = image.clientWidth / image.naturalWidth, scaleY = image.clientHeight / image.naturalHeight;
  rectangle.style.left = x1 * scaleX + "px";
  rectangle.style.top = y1 * scaleY + "px";
  rectangle.style.width = (x2 - x1) * scaleX + "px";
  rectangle.style.height = (y2 - y1) * scaleY + "px";
  rectangle.hidden = false;
}
for (const field of coords) field.addEventListener("input", updateRectangle);
new ResizeObserver(updateRectangle).observe(image);
function point(event) {
  const rect = image.getBoundingClientRect();
  const x = Math.round((event.clientX - rect.left) * image.naturalWidth / rect.width);
  const y = Math.round((event.clientY - rect.top) * image.naturalHeight / rect.height);
  return [Math.max(0, Math.min(image.naturalWidth, x)), Math.max(0, Math.min(image.naturalHeight, y))];
}
function mark(event) {
  if (!start || pointer !== event.pointerId) return;
  const [x, y] = point(event);
  const [left, top] = start;
  const box = [Math.min(left, x), Math.min(top, y), Math.max(left, x), Math.max(top, y)];
  coords.forEach((field, index) => { field.value = box[index]; });
  updateRectangle();
}
stage.addEventListener("pointerdown", event => {
  if (!ready || pointer !== null || event.button !== 0) return;
  start = point(event);
  pointer = event.pointerId;
  stage.setPointerCapture(pointer);
  mark(event);
});
stage.addEventListener("pointermove", mark);
stage.addEventListener("pointerup", event => {
  mark(event);
  if (pointer === event.pointerId) { start = null; pointer = null; }
});
stage.addEventListener("lostpointercapture", event => {
  if (pointer === event.pointerId) { start = null; pointer = null; }
});
form.addEventListener("submit", async event => {
  event.preventDefault();
  if (!ready) return;
  const body = {token, sample_id: $("sample").value, preset_id: $("preset").value,
    box: coords.map(field => Number(field.value)), conditions: {distance_cm: Number($("distance").value),
      angle_deg: Number($("angle").value), lighting: $("lighting").value, movement: $("movement").value}};
  $("submit").disabled = true;
  $("file").disabled = true;
  try {
    const saved = await request("./api/annotation", {method: "POST", body: JSON.stringify(body), keepalive: true,
      headers: {"Content-Type": "application/json"}});
    $("count").value = saved.count;
    $("file").value = "";
    token = null;
    resetImage();
    message("Вырезка сохранена. Можно импортировать следующий кадр.");
  } catch (error) { $("submit").disabled = false; message("", error.message); }
  finally { $("file").disabled = false; }
});
window.addEventListener("pagehide", () => {
  if (token && !$("submit").disabled) fetch("./api/photo/" + token, {method: "DELETE", keepalive: true}).catch(() => {});
});
initialize();
