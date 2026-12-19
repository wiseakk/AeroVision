"use strict";

(() => {
  const format = (value, digits = 1) => value == null ? "—" : number(value, digits);
  const modelNames = {ppocr: "PP-OCRv5 eslav", cct: "CCT-XS", tesseract: "Tesseract 5", custom: "CNN + BiGRU"};
  let archiveData;

  function stabilityLabel(row) {
    const packets = row.counts?.source_packets_sampled ?? row.packets;
    const recoveries = row.counts?.cycles_with_recovery ?? row.reconnect_attempts;
    const latency = row.monitor?.pipeline_ms?.p50 ?? row.sampled_pipeline_p50_ms;
    const parts = [row.revision, format(row.seconds, 1) + " с программного прогона"];
    if (packets != null) parts.push(format(packets, 0) + " входных пакетов по отсчётам");
    if (recoveries != null) parts.push(format(recoveries, 0) + " восстановлений");
    if (latency != null) parts.push("p50 JPEG " + format(latency, 2) + " мс");
    parts.push("физический FPV " + row.physical_fpv);
    return parts.join(" · ");
  }

  function showScores() {
    const dataset = archiveData.groups.find(group => group.id === $("research-dataset").value);
    const device = $("research-device");
    const chosen = device.value;
    device.replaceChildren(...[...new Set(dataset.rows.map(row => row.device))]
      .map(value => new Option(deviceName(value), value)));
    if ([...device.options].some(option => option.value === chosen)) device.value = chosen;
    device.disabled = device.options.length < 2;
    const visible = dataset.rows.filter(row => row.device === device.value);
    const counts = (n, denominator) => n == null ? "—" : n + "/" + denominator;
    const body = visible.map(row => {
      const weights = archiveData.model_artifacts[row.model];
      const rowNode = document.createElement("tr");
      const label = modelNames[row.model] + (row.revision ? " · " + row.revision : "");
      const values = [label, percent(row.raw_cer) + " / " + percent(row.accepted_cer),
        counts(row.exact, row.positive), counts(row.wrong, row.positive), counts(row.refused, row.positive),
        counts(row.false_read, row.negative), format(row.latency_p50_ms, 2) + " / " + format(row.latency_p95_ms, 2),
        format(weights?.bytes / 1024 ** 2, 2) + " МиБ", format(weights?.parameters, 0)];
      for (const [index, value] of values.entries()) {
        const cell = document.createElement(index === 0 ? "th" : "td");
        if (index === 0) cell.scope = "row";
        cell.textContent = value;
        rowNode.append(cell);
      }
      return rowNode;
    });
    $("research-score-rows").replaceChildren(...body);
    status("research-center-status", dataset.description + " · " + dataset.source.split("/").at(-1));
    const baseline = visible.find(item => item.model === "ppocr");
    const custom = visible.find(item => item.model === "custom");
    $("research-limitations").textContent = dataset.id === "unseen" && baseline && custom ?
      "На незнакомых шрифтах принято неверных строк: " + custom.wrong + " у CNN + BiGRU и " + baseline.wrong +
      " у PP-OCRv5. Физические испытания · " + archiveData.physical + "." : "Физические испытания · " + archiveData.physical + ".";
  }

  async function loadCenter() {
    if (location.hash !== "#research" || archiveData) return;
    try {
      archiveData = await (await request("/research-artifacts/research-data")).json();
      $("research-dataset").replaceChildren(...archiveData.groups.map(group => new Option(group.description, group.id)));
      $("research-dataset").disabled = false;
      for (const [id, labels] of Object.entries({
        "research-timeline": archiveData.history.map(row => row.version + " · " + row.title),
        "research-stability": archiveData.stability.map(stabilityLabel),
      })) {
        $(id).replaceChildren(...labels.map(label => {
          const line = document.createElement("li"); line.textContent = label; return line;
        }));
      }
      showScores();
    } catch (error) {
      archiveData = null;
      status("research-center-status", error.message, true);
    }
  }

  $("skip-navigation").addEventListener("click", event => { event.preventDefault(); $(developerMode ? "main-content" : "stage").focus(); });
  $("research-dataset").addEventListener("change", showScores);
  $("research-device").addEventListener("change", showScores);
  window.addEventListener("hashchange", loadCenter);
  loadCenter();
})();
