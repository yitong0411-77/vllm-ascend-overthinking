(function () {
  "use strict";

  var data = window.REPORT_DATA;
  var style = getComputedStyle(document.documentElement);
  var accent = style.getPropertyValue("--accent").trim();
  var accent2 = style.getPropertyValue("--accent2").trim();
  var accent3 = style.getPropertyValue("--accent3").trim();
  var ink = style.getPropertyValue("--ink").trim();
  var muted = style.getPropertyValue("--muted").trim();
  var rule = style.getPropertyValue("--rule").trim();
  var bg2 = style.getPropertyValue("--bg2").trim();
  var accentSoft = style.getPropertyValue("--accent-soft").trim();
  var good = style.getPropertyValue("--good").trim();
  var bad = style.getPropertyValue("--bad").trim();

  var charts = [];
  var number = new Intl.NumberFormat("zh-CN", { maximumFractionDigits: 1 });

  function fmt(value) {
    return number.format(value);
  }

  function signed(value) {
    return (value > 0 ? "+" : "") + fmt(value);
  }

  function init(id, option) {
    var el = document.getElementById(id);
    if (!el) return null;
    var chart = echarts.init(el, null, { renderer: "svg" });
    option.animation = false;
    option.textStyle = { fontFamily: style.getPropertyValue("--body-font").trim(), color: ink };
    option.color = option.color || [accent, accent2, accent3, muted];
    chart.setOption(option);
    charts.push(chart);
    window.addEventListener("resize", function () { chart.resize(); });
    return chart;
  }

  function commonTooltip() {
    return {
      trigger: "axis",
      appendToBody: true,
      backgroundColor: bg2,
      borderColor: rule,
      textStyle: { color: ink }
    };
  }

  function axisBase() {
    return {
      axisLine: { lineStyle: { color: rule } },
      axisTick: { lineStyle: { color: rule } },
      axisLabel: { color: muted },
      splitLine: { lineStyle: { color: rule } }
    };
  }

  function legendBase() {
    return { textStyle: { color: muted }, top: 0 };
  }

  function gridBase(bottom) {
    return { left: 60, right: 34, top: 55, bottom: bottom || 64, containLabel: true };
  }

  function deltaColor(params) {
    return params.value <= 0 ? good : bad;
  }

  var datasetRows = [
    { name: "AIME25", delta: -601.9444444444445, percent: -8.58259969994566 },
    { name: "AIME26", delta: -1108, percent: -11.567962358880605 },
    { name: "GPQA", delta: 119.28451178451178, percent: 1.7424571806302602 }
  ];
  init("chart-dataset-summary", {
    tooltip: {
      trigger: "item",
      appendToBody: true,
      formatter: function (p) {
        var row = datasetRows[p.dataIndex];
        return "<strong>" + row.name + "</strong><br>平均差：" + signed(row.delta) +
          " tokens<br>相对变化：" + signed(row.percent) + "%";
      }
    },
    grid: gridBase(44),
    xAxis: { type: "category", data: datasetRows.map(function (d) { return d.name; }), ...axisBase() },
    yAxis: { type: "value", name: "α=5 − W4A8（tokens）", nameTextStyle: { color: muted }, ...axisBase() },
    series: [{
      name: "平均 token 差",
      type: "bar",
      data: datasetRows.map(function (d) { return d.delta; }),
      itemStyle: { color: deltaColor },
      label: {
        show: true,
        position: "top",
        color: ink,
        formatter: function (p) { return signed(p.value); }
      },
      markLine: { symbol: "none", lineStyle: { color: muted }, data: [{ yAxis: 0 }] }
    }]
  });

  var probeRows = [
    { label: "Pair 0 · 题 1", valid: 2542, repeat: 11313 },
    { label: "Pair 1 · 题 9", valid: 4798, repeat: 15164 },
    { label: "Pair 2 · 题 11", valid: 2768, repeat: 5189 },
    { label: "Pair 3 · 题 27", valid: 7763, repeat: 18469 }
  ];
  init("chart-probe-lengths", {
    tooltip: {
      trigger: "axis",
      appendToBody: true,
      backgroundColor: bg2,
      borderColor: rule,
      textStyle: { color: ink },
      formatter: function (params) {
        var row = probeRows[params[0].dataIndex];
        return "<strong>" + row.label + "</strong>" +
          "<br>Valid：" + fmt(row.valid) +
          "<br>Repeat：" + fmt(row.repeat) +
          "<br>Token 比：" + fmt(row.repeat / row.valid) + "×";
      }
    },
    legend: legendBase(),
    grid: gridBase(54),
    xAxis: { type: "category", data: probeRows.map(function (row) { return row.label; }), ...axisBase() },
    yAxis: { type: "value", name: "回放 tokens", nameTextStyle: { color: muted }, ...axisBase() },
    series: [
      {
        name: "Valid",
        type: "bar",
        data: probeRows.map(function (row) { return row.valid; }),
        itemStyle: { color: accent3 },
        label: { show: true, position: "top", color: ink, formatter: function (p) { return fmt(p.value); } }
      },
      {
        name: "Repeat",
        type: "bar",
        data: probeRows.map(function (row) { return row.repeat; }),
        itemStyle: { color: accent2 },
        label: { show: true, position: "top", color: ink, formatter: function (p) { return fmt(p.value); } }
      }
    ]
  });

  function datasetPairs(key) {
    if (key === "gpqa") {
      return data.gpqa.questions.flatMap(function (row) {
        return row.seeds.map(function (seed) {
          return { before: seed.w4a8, after: seed.alpha5 };
        });
      });
    }
    return data[key].questions.flatMap(function (row) {
      var alphaBySeed = {};
      row.alpha5.seeds.forEach(function (seed) { alphaBySeed[seed.seed] = seed.tokens; });
      return row.w4a8.seeds.map(function (seed) {
        return { before: seed.tokens, after: alphaBySeed[seed.seed] };
      });
    });
  }

  function percentile(values, ratio) {
    var sorted = values.slice().sort(function (a, b) { return a - b; });
    var position = (sorted.length - 1) * ratio;
    var lower = Math.floor(position);
    var upper = Math.ceil(position);
    if (lower === upper) return sorted[lower];
    return sorted[lower] * (upper - position) + sorted[upper] * (position - lower);
  }

  function relativeChange(rows) {
    var before = rows.reduce(function (sum, row) { return sum + row.before; }, 0);
    var after = rows.reduce(function (sum, row) { return sum + row.after; }, 0);
    return (after - before) / before * 100;
  }

  var longDatasetKeys = ["aime25", "aime26", "gpqa"];
  var longDatasetLabels = ["AIME25", "AIME26", "GPQA"];
  var strata = [
    { label: "全体", ratio: null },
    { label: "基线最长 25%", ratio: 0.75 },
    { label: "基线最长 10%", ratio: 0.90 },
    { label: "基线最长 5%", ratio: 0.95 }
  ];
  var longStats = longDatasetKeys.map(function (key, datasetIndex) {
    var pairs = datasetPairs(key);
    var before = pairs.map(function (row) { return row.before; });
    return {
      key: key,
      label: longDatasetLabels[datasetIndex],
      pairs: pairs,
      strata: strata.map(function (item) {
        var rows = item.ratio === null
          ? pairs
          : pairs.filter(function (row) { return row.before >= percentile(before, item.ratio); });
        return { change: relativeChange(rows), count: rows.length };
      }),
      p95Before: percentile(before, 0.95),
      p95After: percentile(pairs.map(function (row) { return row.after; }), 0.95),
      maxBefore: Math.max.apply(null, before),
      maxAfter: Math.max.apply(null, pairs.map(function (row) { return row.after; }))
    };
  });

  init("chart-long-strata", {
    tooltip: {
      trigger: "axis",
      appendToBody: true,
      backgroundColor: bg2,
      borderColor: rule,
      textStyle: { color: ink },
      formatter: function (params) {
        return "<strong>" + params[0].axisValue + "</strong><br>" +
          params.map(function (item) {
            var row = longStats[item.seriesIndex].strata[item.dataIndex];
            return item.marker + item.seriesName + "：" + signed(item.value) + "%（n=" + row.count + "）";
          }).join("<br>");
      }
    },
    legend: legendBase(),
    grid: gridBase(58),
    xAxis: { type: "category", data: strata.map(function (item) { return item.label; }), ...axisBase() },
    yAxis: { type: "value", name: "α=5 相对变化（%）", nameTextStyle: { color: muted }, ...axisBase() },
    series: longStats.map(function (dataset, index) {
      return {
        name: dataset.label,
        type: "bar",
        data: dataset.strata.map(function (item) { return item.change; }),
        itemStyle: { color: [accent3, accent, accent2][index] },
        label: {
          show: true,
          position: "top",
          color: ink,
          formatter: function (params) { return signed(params.value) + "%"; }
        }
      };
    })
  });

  var tailRows = longStats.map(function (dataset) {
    return {
      label: dataset.label,
      p95: (dataset.p95After - dataset.p95Before) / dataset.p95Before * 100,
      max: (dataset.maxAfter - dataset.maxBefore) / dataset.maxBefore * 100,
      p95Before: dataset.p95Before,
      p95After: dataset.p95After,
      maxBefore: dataset.maxBefore,
      maxAfter: dataset.maxAfter
    };
  });
  init("chart-tail-risk", {
    tooltip: {
      trigger: "axis",
      appendToBody: true,
      backgroundColor: bg2,
      borderColor: rule,
      textStyle: { color: ink },
      formatter: function (params) {
        var row = tailRows[params[0].dataIndex];
        return "<strong>" + row.label + "</strong>" +
          "<br>P95：" + fmt(row.p95Before) + " → " + fmt(row.p95After) + "（" + signed(row.p95) + "%）" +
          "<br>最大值：" + fmt(row.maxBefore) + " → " + fmt(row.maxAfter) + "（" + signed(row.max) + "%）";
      }
    },
    legend: legendBase(),
    grid: gridBase(48),
    xAxis: { type: "category", data: tailRows.map(function (row) { return row.label; }), ...axisBase() },
    yAxis: { type: "value", name: "相对变化（%）", nameTextStyle: { color: muted }, ...axisBase() },
    series: [
      {
        name: "P95",
        type: "bar",
        data: tailRows.map(function (row) { return row.p95; }),
        itemStyle: { color: accent },
        label: { show: true, position: "top", color: ink, formatter: function (p) { return signed(p.value) + "%"; } }
      },
      {
        name: "最大值",
        type: "bar",
        data: tailRows.map(function (row) { return row.max; }),
        itemStyle: { color: accent2 },
        label: { show: true, position: "top", color: ink, formatter: function (p) { return signed(p.value) + "%"; } }
      }
    ]
  });

  init("chart-stage1", {
    tooltip: commonTooltip(),
    legend: legendBase(),
    grid: gridBase(46),
    xAxis: { type: "category", data: ["训练探针（16）", "留出集（26）"], ...axisBase() },
    yAxis: { type: "value", name: "平均 completion tokens", nameTextStyle: { color: muted }, ...axisBase() },
    series: [
      {
        name: "未编辑 W4A8",
        type: "bar",
        data: [data.stage1.probe.before, data.stage1.heldout.before],
        itemStyle: { color: accent3 },
        label: { show: true, position: "top", color: ink, formatter: function (p) { return fmt(p.value); } }
      },
      {
        name: "旧配置 α=6",
        type: "bar",
        data: [data.stage1.probe.after, data.stage1.heldout.after],
        itemStyle: { color: accent2 },
        label: { show: true, position: "top", color: ink, formatter: function (p) { return fmt(p.value); } }
      }
    ]
  });

  var sweepOrder = ["alpha3", "alpha4", "alpha5", "alpha6", "native", "w4a8"];
  var sweepLabels = ["α=3", "α=4", "α=5", "α=6", "原生 FP8", "W4A8"];
  var sweepRows = sweepOrder.map(function (key, index) {
    return { key: key, label: sweepLabels[index], value: data.aime25.groups[key] };
  });
  init("chart-alpha-sweep", {
    tooltip: commonTooltip(),
    legend: legendBase(),
    grid: { left: 64, right: 64, top: 55, bottom: 56, containLabel: true },
    xAxis: { type: "category", data: sweepLabels, ...axisBase() },
    yAxis: [
      { type: "value", name: "Tokens", min: 5000, nameTextStyle: { color: muted }, ...axisBase() },
      { type: "value", name: "正确率", min: 97, max: 100.5, axisLabel: { color: muted, formatter: "{value}%" }, axisLine: { lineStyle: { color: rule } }, splitLine: { show: false } }
    ],
    series: [
      {
        name: "平均 tokens",
        type: "bar",
        data: sweepRows.map(function (r) { return r.value.mean; }),
        itemStyle: { color: function (p) { return p.dataIndex === 2 ? accent : accent3; } },
        label: { show: true, position: "top", color: ink, formatter: function (p) { return fmt(p.value); } }
      },
      {
        name: "P95",
        type: "line",
        data: sweepRows.map(function (r) { return r.value.p95; }),
        lineStyle: { color: accent2, width: 2 },
        itemStyle: { color: accent2 },
        symbolSize: 8
      },
      {
        name: "正确率",
        type: "line",
        yAxisIndex: 1,
        data: sweepRows.map(function (r) { return r.value.accuracy * 100; }),
        lineStyle: { color: accent, width: 2, type: "dashed" },
        itemStyle: { color: accent },
        symbolSize: 8
      }
    ]
  });

  function makePerSeedQuestionChart(id, rows, labels, readPair) {
    var seeds = [7001, 7002, 7003];
    var allValues = [];
    seeds.forEach(function (seed) {
      rows.forEach(function (row) {
        var pair = readPair(row, seed);
        allValues.push(pair.w4a8, pair.alpha5);
      });
    });
    var yMax = Math.ceil(Math.max.apply(null, allValues) / 5000) * 5000;
    var tops = [11, 40, 69];
    var grids = tops.map(function (top) {
      return { left: 70, right: 28, top: top + "%", height: "20%", containLabel: true };
    });
    var xAxes = seeds.map(function (seed, index) {
      return {
        type: "category",
        gridIndex: index,
        data: labels,
        axisLabel: {
          color: muted,
          interval: labels.length > 50 ? 11 : 0,
          rotate: labels.length > 50 ? 45 : 0,
          formatter: labels.length > 50 ? function (value) { return String(value).slice(0, 8); } : undefined
        },
        axisLine: { lineStyle: { color: rule } },
        axisTick: { show: false }
      };
    });
    var yAxes = seeds.map(function (seed, index) {
      return {
        type: "value",
        gridIndex: index,
        min: 0,
        max: yMax,
        name: "seed " + seed,
        nameTextStyle: { color: muted, fontWeight: 700 },
        ...axisBase()
      };
    });
    var series = [];
    seeds.forEach(function (seed, index) {
      series.push({
        name: "W4A8",
        type: "line",
        xAxisIndex: index,
        yAxisIndex: index,
        data: rows.map(function (row) { return readPair(row, seed).w4a8; }),
        showSymbol: labels.length <= 30,
        symbolSize: 5,
        lineStyle: { color: accent3, width: 1.6 },
        itemStyle: { color: accent3 }
      });
      series.push({
        name: "α=5",
        type: "line",
        xAxisIndex: index,
        yAxisIndex: index,
        data: rows.map(function (row) { return readPair(row, seed).alpha5; }),
        showSymbol: labels.length <= 30,
        symbolSize: 5,
        lineStyle: { color: accent, width: 1.6 },
        itemStyle: { color: accent }
      });
    });
    init(id, {
      tooltip: {
        ...commonTooltip(),
        formatter: function (params) {
          var index = params[0].dataIndex;
          var axisIndex = params[0].axisIndex;
          var seed = seeds[axisIndex];
          var pair = readPair(rows[index], seed);
          return "<strong>" + labels[index] + " · seed " + seed + "</strong>" +
            "<br>W4A8：" + fmt(pair.w4a8) +
            "<br>α=5：" + fmt(pair.alpha5) +
            "<br>差值：" + signed(pair.alpha5 - pair.w4a8);
        }
      },
      legend: { ...legendBase(), top: 50, data: ["W4A8", "α=5"] },
      grid: grids,
      xAxis: xAxes,
      yAxis: yAxes,
      dataZoom: [
        { type: "inside", xAxisIndex: [0, 1, 2], start: 0, end: 100 },
        { type: "slider", xAxisIndex: [0, 1, 2], start: 0, end: 100, bottom: 10, borderColor: rule, fillerColor: accentSoft, textStyle: { color: muted } }
      ],
      series: series
    });
  }

  function aimePair(row, seed) {
    var w = row.w4a8.seeds.find(function (item) { return item.seed === seed; });
    var a = row.alpha5.seeds.find(function (item) { return item.seed === seed; });
    return { w4a8: w.tokens, alpha5: a.tokens };
  }

  makePerSeedQuestionChart(
    "chart-aime25-questions",
    data.aime25.questions,
    data.aime25.questions.map(function (row) { return row.question; }),
    aimePair
  );
  makePerSeedQuestionChart(
    "chart-aime26-questions",
    data.aime26.questions,
    data.aime26.questions.map(function (row) { return row.question; }),
    aimePair
  );

  var gpqaRows = data.gpqa.questions;
  makePerSeedQuestionChart(
    "chart-gpqa-questions",
    gpqaRows,
    gpqaRows.map(function (row) { return row.record_id; }),
    function (row, seed) {
      var pair = row.seeds.find(function (item) { return item.seed === seed; });
      return { w4a8: pair.w4a8, alpha5: pair.alpha5 };
    }
  );

  var gpqaSorted = gpqaRows.slice().sort(function (a, b) { return a.delta - b.delta; });
  init("chart-gpqa-delta", {
    tooltip: {
      trigger: "item",
      appendToBody: true,
      backgroundColor: bg2,
      borderColor: rule,
      textStyle: { color: ink },
      formatter: function (p) {
        var row = gpqaSorted[p.dataIndex];
        return "<strong>" + row.record_id + "</strong><br>" + row.domain +
          "<br>α=5 − W4A8：" + signed(row.delta) + " tokens";
      }
    },
    grid: { left: 64, right: 34, top: 36, bottom: 82, containLabel: true },
    xAxis: { type: "category", data: gpqaSorted.map(function (_, i) { return i + 1; }), axisLabel: { color: muted, interval: 19 }, axisLine: { lineStyle: { color: rule } }, axisTick: { show: false } },
    yAxis: { type: "value", name: "α=5 − W4A8", nameTextStyle: { color: muted }, ...axisBase() },
    dataZoom: [{ type: "inside", start: 0, end: 100 }, { type: "slider", start: 0, end: 100, bottom: 12, borderColor: rule, fillerColor: accentSoft, textStyle: { color: muted } }],
    series: [{
      name: "每题平均 token 差",
      type: "bar",
      large: true,
      data: gpqaSorted.map(function (r) { return r.delta; }),
      itemStyle: { color: deltaColor },
      markLine: { symbol: "none", lineStyle: { color: muted }, data: [{ yAxis: 0 }] }
    }]
  });

  function td(value, className) {
    return "<td" + (className ? ' class="' + className + '"' : "") + ">" + value + "</td>";
  }

  function deltaClass(value) {
    return value <= 0 ? "negative" : "positive";
  }

  function fillSweepTable() {
    var body = document.getElementById("table-alpha-sweep");
    if (!body) return;
    body.innerHTML = sweepRows.map(function (row) {
      var v = row.value;
      return "<tr>" + td(row.label, "text") + td(v.correct + " / " + v.samples) +
        td(fmt(v.mean)) + td(fmt(v.p50)) + td(fmt(v.p90)) + td(fmt(v.p95)) +
        td(v.length_finish) + "</tr>";
    }).join("");
  }

  function fillAimeSeedTable(id, rows) {
    var body = document.getElementById(id);
    if (!body) return;
    body.innerHTML = rows.map(function (row) {
      var w = {};
      row.w4a8.seeds.forEach(function (item) { w[item.seed] = item; });
      return row.alpha5.seeds.map(function (a) {
        var before = w[a.seed];
        var delta = a.tokens - before.tokens;
        return "<tr>" + td(row.question) + td(a.seed) + td(fmt(before.tokens)) + td(fmt(a.tokens)) +
          td(signed(delta), deltaClass(delta)) + td(before.correct ? "正确" : "错误") +
          td(a.correct ? "正确" : "错误") + "</tr>";
      }).join("");
    }).join("");
  }

  function fillGpqaTable() {
    var body = document.getElementById("table-gpqa");
    if (!body) return;
    body.innerHTML = gpqaRows.map(function (row) {
      return row.seeds.map(function (s) {
        return "<tr>" + td(row.record_id, "text") + td(row.domain, "text") + td(s.seed) +
          td(fmt(s.w4a8)) + td(fmt(s.alpha5)) + td(signed(s.delta), deltaClass(s.delta)) +
          td(s.w4a8_correct ? "正确" : "错误") + td(s.alpha5_correct ? "正确" : "错误") + "</tr>";
      }).join("");
    }).join("");
  }

  fillSweepTable();
  fillAimeSeedTable("table-aime25", data.aime25.questions);
  fillAimeSeedTable("table-aime26", data.aime26.questions);
  fillGpqaTable();
})();
