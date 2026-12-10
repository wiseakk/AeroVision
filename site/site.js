"use strict";

const root = document.body.dataset.root;
const english = document.documentElement.lang === "en";
const $ = id => document.getElementById(id);
const translation = (ru, en) => english ? en : ru;
const locale = english ? "en" : "ru";
const groups = {
  final_combined: translation("Общий Final 0.3 · 4 модели", "Common 0.3 Final · four models"),
  final03: translation("0.3 · зафиксированный Final", "0.3 · Frozen Final"),
  test: translation("0.4 · новый закрытый тест", "0.4 · Held-out test"),
  unseen: translation("0.4 · неизвестные шрифты", "0.4 · Unseen fonts"),
  historical_final: translation("0.4 · повтор Final 0.3", "0.4 · 0.3 Final replay"),
};
const metrics = {
  raw_cer: translation("CER до валидации", "CER before validation"),
  accepted_cer: translation("CER после валидации", "CER after validation"),
  exact: translation("Точные принятые", "Exact accepted"),
  wrong: translation("Неверные принятые", "Incorrect accepted"),
  refused: translation("Отказы", "Refusals"),
  false_read: translation("Ложные чтения", "False reads"),
};
const models = {ppocr:"PP-OCRv5", cct:"CCT-XS", tesseract:"Tesseract 5", custom:"CNN + BiGRU"};
const enHistory = ["Simulator and OCR", "Crop diagnostics", "Comparison of existing OCR models", "Compact OCR training",
  "Confidence calibration", "FPV monitor", "Stability audit", "Studio research integration"];
const percentage = new Intl.NumberFormat(locale,{style:"percent",maximumFractionDigits:2});

async function load() {
  const response = await fetch(root + "assets/research.json");
  if (!response.ok) throw new Error();
  const report = await response.json();
  $("dataset").replaceChildren(...report.groups.map(item => new Option(groups[item.id], item.id)));
  $("metric").replaceChildren(...Object.entries(metrics).map(([key,title]) => new Option(title,key)));
  $("dataset").disabled = $("metric").disabled = false;
  function show() {
    const group = report.groups.find(item => item.id === $("dataset").value);
    const metric = $("metric").value;
    const rows = group.rows.filter(item => item.device === "cpu");
    $("bars").replaceChildren(...rows.map(item => {
      const row = document.createElement("div");
      row.className = "metric-row";
      const title = document.createElement("span"), meter = document.createElement("meter"), number = document.createElement("data");
      const denominator = metric === "false_read" ? item.negative : item.positive;
      const ratio = metric.endsWith("cer") ? item[metric] : item[metric]/denominator;
      title.textContent = models[item.model] + (item.revision ? " · " + item.revision : "");
      meter.value = ratio;
      meter.max = 1;
      meter.setAttribute("aria-label", title.textContent + " · " + metrics[metric]);
      number.textContent = percentage.format(ratio);
      row.append(title, meter, number);
      return row;
    }));
    $("research-message").textContent = groups[group.id] + " · CPU";
    const source = document.createElement("a");
    source.href = "https://github.com/wiseakk/AeroVision/blob/main/" + group.source;
    source.textContent = translation("Методика и ограничения выборки", "Dataset method and limitations");
    $("source").replaceChildren(source);
  }
  $("dataset").addEventListener("change",show);
  $("metric").addEventListener("change",show);
  $("timeline").replaceChildren(...report.history.map((item,index) => {
    const line = document.createElement("li"), link = document.createElement("a");
    link.href = "https://github.com/wiseakk/AeroVision/blob/main/" + item.source;
    link.textContent = item.version + " · " + (english ? enHistory[index] : item.title);
    line.append(link);
    return line;
  }));
  show();
}

load().catch(() => {
  $("research-message").textContent = translation("Не удалось загрузить результаты. Доступны выгрузки CSV и JSON.",
    "Results failed to load. CSV and JSON downloads are available.");
  $("timeline").replaceChildren();
});
