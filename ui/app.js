(function () {
  var ORDER = ["base", "full", "lora", "altlora"];
  var MODEL_LABEL = {
    "HuggingFaceTB/SmolLM2-135M-Instruct": "SmolLM2-135M",
    "Qwen/Qwen2.5-0.5B-Instruct": "Qwen2.5-0.5B"
  };
  var DATASET_LABEL = {
    alpaca: "Alpaca",
    dolly: "Dolly",
    gsm8k: "GSM8K",
    samsum: "SAMSum"
  };

  var modelSelect = document.getElementById("model");
  var datasetSelect = document.getElementById("dataset");
  var charts = document.getElementById("charts");
  var rows = document.getElementById("rows");
  var tally = document.getElementById("tally");
  var errorNote = document.getElementById("error-note");

  function unique(key) {
    var seen = [];
    BENCHMARK.forEach(function (row) {
      if (seen.indexOf(row[key]) === -1) seen.push(row[key]);
    });
    return seen;
  }

  function addOption(select, value, label) {
    var option = document.createElement("option");
    option.value = value;
    option.textContent = label;
    select.appendChild(option);
  }

  function selectedRows() {
    return ORDER.map(function (method) {
      return BENCHMARK.filter(function (row) {
        return row.model === modelSelect.value &&
          row.dataset === datasetSelect.value &&
          row.method === method;
      })[0];
    }).filter(Boolean);
  }

  function text(tag, className, value) {
    var node = document.createElement(tag);
    if (className) node.className = className;
    if (value != null) node.textContent = value;
    return node;
  }

  function format(value, digits) {
    if (value == null || value === "") return "—";
    return Number(value).toFixed(digits);
  }

  function formatCount(value) {
    if (value == null || value === "") return "—";
    return Number(value).toLocaleString("en-US");
  }

  function bars(title, note, data, pick, digits) {
    var block = text("div", "chart");
    block.appendChild(text("h3", null, title));
    block.appendChild(text("p", "chart-note", note));
    var values = data.map(pick).filter(function (value) { return value != null && value !== ""; });
    var max = values.length ? Math.max.apply(null, values) : 1;
    data.forEach(function (row) {
      var line = text("div", "bar-row");
      line.appendChild(text("span", "bar-name", row.method));
      var track = text("div", "bar-track");
      var value = pick(row);
      if (value == null || value === "") {
        track.appendChild(text("span", "bar-missing", "no result"));
      } else {
        var fill = text("span", "bar-fill " + row.method);
        fill.style.width = Math.max(2, (Number(value) / max) * 100) + "%";
        track.appendChild(fill);
      }
      line.appendChild(track);
      line.appendChild(text("span", "bar-value", format(value, digits)));
      block.appendChild(line);
    });
    return block;
  }

  function render() {
    var data = selectedRows();
    charts.replaceChildren();
    charts.appendChild(bars(
      "Test loss",
      "Lower is better. The base row is the pretrained model.",
      data,
      function (row) { return row.test_loss; },
      3
    ));
    charts.appendChild(bars(
      "Summed peak memory",
      "GiB allocated across both GPUs. Lower means less memory.",
      data,
      function (row) { return row.summed_peak_allocated_gib; },
      2
    ));
    if (datasetSelect.value === "gsm8k") {
      charts.appendChild(bars(
        "Numeric exact match",
        "Percent of GSM8K answers with the right final number. Higher is better.",
        data,
        function (row) { return row.generation_numeric_exact_percent; },
        2
      ));
    }

    rows.replaceChildren();
    var failures = [];
    data.forEach(function (row) {
      var tr = document.createElement("tr");
      if (row.status !== "success") tr.className = "failed";
      [
        row.method,
        row.status,
        format(row.test_loss, 3),
        format(row.test_perplexity, 2),
        format(row.generation_token_f1, 3),
        format(row.generation_rouge_l_f1, 3),
        format(row.generation_numeric_exact_percent, 2),
        format(row.summed_peak_allocated_gib, 2),
        format(row.training_minutes, 1),
        formatCount(row.trainable_parameters)
      ].forEach(function (value) {
        tr.appendChild(text("td", null, value));
      });
      rows.appendChild(tr);
      if (row.error) failures.push(row.method + ": " + row.error);
    });
    errorNote.hidden = failures.length === 0;
    errorNote.textContent = failures.join(" ");
  }

  unique("model").forEach(function (model) {
    addOption(modelSelect, model, MODEL_LABEL[model] || model);
  });
  unique("dataset").forEach(function (dataset) {
    addOption(datasetSelect, dataset, DATASET_LABEL[dataset] || dataset);
  });

  var finished = BENCHMARK.filter(function (row) { return row.status === "success"; }).length;
  tally.textContent = finished + " of " + BENCHMARK.length + " jobs finished.";

  modelSelect.addEventListener("change", render);
  datasetSelect.addEventListener("change", render);
  render();
})();
