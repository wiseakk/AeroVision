"use strict";

// Запуск через python -m scripts.alpha3_browser с временным сервером и учебными файлами.
const assert = require("node:assert/strict");
const {readFileSync} = require("node:fs");
const path = require("node:path");
const {chromium} = require("playwright");

const [origin, root, first, second] = process.argv.slice(2);
const file = name => path.join(root, name);
const photo = readFileSync(file("single.png")).toString("base64");
const imageApi = "**/api/process/image?*";

async function choose(page, name) {
  const chooser = page.waitForEvent("filechooser");
  await page.locator("#browse").click();
  await (await chooser).setFiles(file(name));
}

async function rendered(page) {
  await page.locator("#media-plane:visible, #media-error:visible").first().waitFor();
  assert.equal(await page.locator("#media-error").isVisible(), false, await page.locator("#media-error").innerText());
  assert.equal(await page.locator("#busy").isVisible(), false);
  assert.ok(await page.locator("#picture").evaluate(img => img.complete && img.naturalWidth > 0));
}

async function layout(page, selectors) {
  const problems = await page.evaluate(selectors => {
    const issues = [];
    if (document.documentElement.scrollWidth > innerWidth + 1) issues.push("Горизонтальная прокрутка");
    for (const selector of selectors) {
      const rect = document.querySelector(selector).getBoundingClientRect();
      if (!rect.width || !rect.height || rect.left < -1 || rect.right > innerWidth + 1 ||
          rect.top < -1 || rect.bottom > innerHeight + 1) {
        issues.push([selector, rect.toJSON()]);
      }
    }
    return issues;
  }, selectors);
  assert.deepEqual(problems, [], JSON.stringify({size: page.viewportSize(), problems}));
}

async function screenshot(page, name) {
  const folder = process.env.AEROVISION_SCREENSHOTS;
  if (folder) await page.screenshot({path: path.join(folder, name + ".png"), animations: "disabled"});
}

async function themes(page) {
  const {width, height} = page.viewportSize();
  const colors = new Set();
  for (const theme of ["light", "dark"]) {
    if (theme === "dark") await page.locator("#workspace [data-theme-button]").click();
    assert.equal(await page.locator("html").getAttribute("data-theme"), theme);
    colors.add(await page.locator("#welcome-title").evaluate(title => getComputedStyle(title).color));
    await layout(page, ["#browse", "#paste", "#example", "#open-lab"]);
    if (theme === "light") await screenshot(page, "start-" + width);
    await choose(page, "single.png");
    await rendered(page);
    assert.deepEqual(await page.locator("#plates strong").allTextContents(), [first]);
    await layout(page, ["#picture", "#zoom-in", "#clear", ".copy-one", ".crop-button"]);
    if (theme === "light") await screenshot(page, "photo-" + width);
    await page.locator("#clear").click();
    console.log("OK", width + "×" + height, theme, "фото");
  }
  assert.equal(colors.size, 2, "Смена темы должна менять цвет заголовка");
}

async function copied(page, selector, expected) {
  await page.locator(selector).click();
  await page.waitForFunction(text => navigator.clipboard.readText().then(value => value === text), expected);
}

async function photos(page) {
  await page.locator("#example").click();
  await rendered(page);
  assert.equal(await page.locator("#filename").innerText(), "Учебный пример.png");
  await page.keyboard.press("Escape");

  const dataTransfer = await page.evaluateHandle(data => {
    const transfer = new DataTransfer();
    const bytes = Uint8Array.from(atob(data), c => c.charCodeAt(0));
    transfer.items.add(new File([bytes], "drop.png", {type: "image/png"}));
    return transfer;
  }, photo);
  await page.dispatchEvent("#stage", "dragover", {dataTransfer});
  assert.ok(await page.locator("#drop-hint").isVisible());
  await page.dispatchEvent("#stage", "drop", {dataTransfer});
  await dataTransfer.dispose();
  await rendered(page);
  assert.equal(await page.locator("#drop-hint").isVisible(), false);
  assert.equal(await page.locator("#filename").innerText(), "drop.png");
  const width = async () => (await page.locator("#picture").boundingBox()).width;
  const initial = await width();
  for (const selector of ["#zoom-in", ".outline-box", ".crop-button"]) {
    await page.locator(selector).click();
    assert.ok(await width() > initial, selector);
    await page.locator("#fit").click();
    assert.equal(await width(), initial);
  }
  await copied(page, ".copy-one", first);
  await page.locator("#clear").click();

  await page.evaluate(async data => {
    const bytes = Uint8Array.from(atob(data), c => c.charCodeAt(0));
    const blob = new Blob([bytes], {type: "image/png"});
    await navigator.clipboard.write([new ClipboardItem({"image/png": blob})]);
  }, photo);
  for (const paste of [() => page.locator("#paste").click(), () => page.keyboard.press("ControlOrMeta+v")]) {
    await paste();
    await rendered(page);
    assert.deepEqual(await page.locator("#plates strong").allTextContents(), [first]);
    await page.locator("#clear").click();
  }

  await choose(page, "multi.png");
  await rendered(page);
  const rows = await page.locator("#plates strong").allTextContents();
  assert.deepEqual([...rows].sort(), [first, second].sort());
  assert.equal(await page.locator(".outline-box").count(), 2);
  await copied(page, "#copy-all", rows.join("\n"));
  await page.locator("#clear").click();

  // Контракт UI при непустом OCR и неподтверждённой области.
  await page.route(imageApi, async route => {
    const response = await route.fetch();
    const json = await response.json();
    json.observations[0].confirmed_detection = false;
    await route.fulfill({response, json});
  }, {times: 1});
  await choose(page, "single.png");
  await rendered(page);
  assert.equal(await page.locator("#plates strong").innerText(), "Не удалось прочитать");
  assert.equal(await page.locator(".copy-one, #copy-all:visible").count(), 0);
  assert.ok(await page.locator(".outline-box.uncertain").isVisible());
  await page.locator("#clear").click();
  await choose(page, "empty.png");
  await rendered(page);
  assert.equal(await page.locator("#result-hint").innerText(), "Номера не найдены");
  assert.equal(await page.locator(".outline-box, .reading").count(), 0);
  await page.locator("#clear").click();
  console.log("OK пример, перетаскивание, масштаб, буфер обмена, два номера, неподтверждённый и пустой результаты");
}

async function cancel(page) {
  // Удерживаем запрос, пока Escape не вызовет AbortController.abort().
  let intercepted;
  await page.route(imageApi, route => { intercepted = route; }, {times: 1});
  const requested = page.waitForRequest(imageApi);
  await choose(page, "single.png");
  const pending = await requested;
  const aborted = page.waitForEvent("requestfailed", request => request === pending);
  assert.ok(await page.locator("#busy").isVisible());
  await page.keyboard.press("Escape");
  await aborted;
  await intercepted.abort();
  assert.ok(await page.locator("#welcome").isVisible());
  assert.equal(await page.locator("#picture").getAttribute("src"), null);
  console.log("OK отмена обработки");
}

async function video(page) {
  await page.locator('[data-mode="video"]').click();
  await choose(page, "sample.avi");
  await rendered(page);
  const play = page.locator("#play");
  const scrub = page.locator("#scrub");
  const src = () => page.locator("#picture").getAttribute("src");
  const start = await src();
  assert.equal(await page.locator("#duration").innerText(), "0:04");
  await layout(page, ["#play", "#stop", "#scrub", "#picture"]);
  await play.click();
  await page.waitForFunction(() => document.querySelector("#scrub").valueAsNumber > 0);
  assert.equal(await play.getAttribute("aria-label"), "Пауза");
  await play.click();
  assert.equal(await play.getAttribute("aria-label"), "Воспроизвести");
  assert.ok(await src() !== start, "После запуска кадр должен смениться");
  // Запросы второй и третьей позиции приходят до ответа на первую.
  await scrub.evaluate(bar => {
    for (const value of [3, 1, 2]) {
      bar.value = value;
      bar.dispatchEvent(new Event("input"));
    }
  });
  await page.locator("#busy").waitFor({state: "hidden"});
  assert.equal(await page.locator("#elapsed").innerText(), "0:02");
  await screenshot(page, "video-" + page.viewportSize().width);
  await page.locator("#stop").click();
  await page.locator("#busy").waitFor({state: "hidden"});
  assert.equal(await scrub.inputValue(), "0");
  assert.ok(await src() === start, "После остановки нужен первый кадр");
  await scrub.press("End");
  await page.locator('#play[aria-label="Повторить"]').waitFor();
  await play.click();
  await page.waitForFunction(() => {
    const bar = document.querySelector("#scrub");
    return bar.valueAsNumber > 0 && bar.valueAsNumber < 4;
  });
  const closed = page.waitForResponse(r => r.url().includes("/api/player/") && r.request().method() === "DELETE");
  await page.locator("#clear").click();
  assert.equal((await closed).status(), 204);
  console.log("OK AVI, пауза, перемотка, остановка, повтор, закрытие");
}

async function rapidSwitch(page) {
  // Декодер уже открыт, но ответ с идентификатором ещё не попал в Studio.
  let notify, release;
  const opened = new Promise(resolve => { notify = resolve; });
  const held = new Promise(resolve => { release = resolve; });
  await page.route("**/api/player?*", async route => {
    const response = await route.fetch();
    notify((await response.json()).id);
    await held;
    await route.fulfill({response});
  }, {times: 1});
  await choose(page, "sample.avi");
  const id = await opened;
  const closed = page.waitForResponse(r => r.url().endsWith("/api/player/" + id) && r.request().method() === "DELETE");
  await page.locator('[data-mode="photo"]').click();
  release();
  assert.equal((await closed).status(), 204);
  await choose(page, "single.png");
  await rendered(page);
  assert.deepEqual(await page.locator("#plates strong").allTextContents(), [first]);
  const check = await page.request.post(origin + "/api/player/" + id + "/keepalive");
  assert.equal(check.status(), 410);
  const chooser = page.waitForEvent("filechooser");
  await page.locator("#replace").click();
  await (await chooser).setFiles(file("empty.png"));
  await page.locator("#result-hint").getByText("Номера не найдены").waitFor();
  assert.equal(await page.locator("#plates strong, .outline-box").count(), 0);
  await page.locator("#clear").click();

  // Слот захвата занят учебным AVI до получения DELETE от первой камеры.
  await page.route("**/api/devices", route => route.fulfill({json: [
    {label: "Учебная камера", path: "test", streamable: true},
  ]}));
  let ready, resume, starts = 0;
  const started = new Promise(resolve => { ready = resolve; });
  const waiting = new Promise(resolve => { resume = resolve; });
  await page.route("**/api/fpv/device", async route => {
    starts++;
    const response = await page.request.post(origin + "/api/fpv/replay?loop=true", {
      data: readFileSync(file("sample.avi")),
    });
    if (starts === 1) {
      ready((await response.json()).id);
      await waiting;
    }
    await route.fulfill({response});
  });
  const camera = page.locator('[data-mode="camera"]');
  let delayed;
  await page.route("**/api/devices", route => { delayed = route; }, {times: 1});
  const scan = page.waitForRequest("**/api/devices");
  await camera.click();
  await scan;
  await page.locator("#rescan").click();
  await page.locator("#connect:enabled").waitFor();
  await delayed.fulfill({json: []});
  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  assert.equal(await page.locator("#device-list").inputValue(), "test");
  await page.locator("#connect").click();
  const old = await started;
  await page.locator('[data-mode="video"]').click();
  await camera.click();
  await page.locator("#connect").click();
  const deleted = page.waitForResponse(r => r.url().endsWith("/api/fpv/session/" + old) && r.request().method() === "DELETE");
  const restarted = page.waitForRequest("**/api/fpv/device");
  assert.equal(starts, 1);
  resume();
  assert.equal((await (await deleted).json()).stopped, true);
  const next = await (await restarted).response();
  assert.equal(next.status(), 200);
  const nextId = (await next.json()).id;
  const stopped = page.waitForResponse(r => r.url().endsWith("/api/fpv/session/" + nextId) && r.request().method() === "DELETE");
  await page.locator('[data-mode="photo"]').click();
  assert.equal((await (await stopped).json()).stopped, true);
  await page.unroute("**/api/devices");
  await page.unroute("**/api/fpv/device");
  console.log("OK отмена открытия видео, переход к фото, повторный запуск камеры через AVI");
}

async function replay(page) {
  await page.locator("#open-lab").click();
  await page.locator("#lab-clean canvas").waitFor();
  await page.locator('[data-section="fpv"]').click();
  await page.locator("#fpv-input").selectOption("replay");
  await page.locator("#fpv-file").setInputFiles(file("sample.avi"));
  const screen = page.locator("#fpv-screen > *");
  await page.locator("#fpv-loop").check();
  await page.locator("#fpv-start").click();
  await page.locator("#fpv-screen img").waitFor();
  await page.locator("#fpv-stop").click();
  await page.locator("#fpv-status").getByText("Захват остановлен.").waitFor();
  assert.equal(await screen.count(), 0);
  assert.equal(await page.locator("#fpv-packets").innerText(), "—");

  // Server has reserved the slot, but the client has not received its session ID yet.
  let release, opened;
  const ready = new Promise(resolve => { opened = resolve; });
  const held = new Promise(resolve => { release = resolve; });
  await page.route("**/api/fpv/replay?*", async route => {
    const response = await route.fetch();
    opened((await response.json()).id);
    await held;
    await route.fulfill({response});
  }, {times: 1});
  await page.locator("#fpv-start").click();
  const id = await ready;
  await page.locator("#fpv-stop").click();
  assert.ok(await page.locator("#fpv-start").isDisabled());
  const deleted = page.waitForResponse(r => r.url().endsWith("/api/fpv/session/" + id) && r.request().method() === "DELETE");
  release();
  assert.equal((await (await deleted).json()).stopped, true);
  await page.locator("#fpv-start:enabled").waitFor();
  assert.equal(await screen.count(), 0);

  // После конца файла активного сеанса уже нет. При выходе всё равно нужен сброс.
  await page.locator("#fpv-loop").uncheck();
  await page.locator("#fpv-start").click();
  await page.locator("#fpv-screen img").waitFor();
  await page.locator("#fpv-status").getByText("Источник завершён.").waitFor();
  await page.locator("#fpv-stop:disabled").waitFor();
  await page.locator("#developer-toggle").click();
  await page.locator("#welcome").waitFor();
  assert.equal(await screen.count(), 0);
  assert.equal(await page.locator("#fpv-packets").innerText(), "—");
  console.log("OK лаборатория, FPV replay, очистка экрана и повторный запуск");
}

async function main() {
  const browser = await chromium.launch({executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH});
  const errors = [];
  try {
    for (const [width, height] of [[1366, 768], [1024, 640], [390, 844]]) {
      const page = await browser.newPage({viewport: {width, height}, isMobile: width < 600, hasTouch: width < 600,
        permissions: ["clipboard-read", "clipboard-write"], colorScheme: "light", serviceWorkers: "block"});
      page.setDefaultTimeout(15000);
      page.on("pageerror", error => errors.push(error.message));
      page.on("response", r => { if (r.status() >= 400) errors.push([r.status(), r.url()]); });
      await page.route("**/*", route => {
        if (new URL(route.request().url()).origin === origin) return route.continue();
        errors.push(route.request().url());
        return route.abort();
      });
      await page.goto(origin);
      await page.waitForFunction(() => !!document.querySelector("#browse").onclick);
      await themes(page);
      if (width === 1366) {
        await photos(page);
        await cancel(page);
      }
      await video(page);
      if (width === 1366) {
        await rapidSwitch(page);
        await replay(page);
      }
      await page.close();
      assert.deepEqual(errors, []);
    }
  } finally {
    await browser.close();
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
