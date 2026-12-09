/* Referral-lead dashboard. Plain JS + SVG, no external libraries, so the page
 * works offline and can be e-mailed as a single file. All numbers come from
 * the JSON block embedded by referral_finder.analytics (aggregates only). */
(function () {
  "use strict";

  var D = JSON.parse(document.getElementById("dashboard-data").textContent);
  var SVGNS = "http://www.w3.org/2000/svg";
  var NF = new Intl.NumberFormat("ru-RU");
  var NF1 = new Intl.NumberFormat("ru-RU", { maximumFractionDigits: 1 });

  var CAT = {
    referral_request: "Просят реферальную ссылку (лид)",
    referral_inquiry: "Спрашивают о реф. программе",
    job_interest: "Ищут работу",
    recruitment_offer: "Вакансии и наборы",
    referral_offer: "Раздают свои рефки",
    company_contact_search: "Ищут сотрудника компании",
    payout_status_inquiry: "Спрашивают о выплате бонуса",
    irrelevant: "Не по теме",
    uncertain: "Неясно"
  };
  var CAT_SHORT = {
    referral_request: "Лид", referral_inquiry: "Вопрос о рефке", job_interest: "Работа",
    recruitment_offer: "Вакансия", referral_offer: "Раздаёт рефку", company_contact_search: "Сотрудник",
    payout_status_inquiry: "Выплата", irrelevant: "Не по теме", uncertain: "Неясно"
  };
  var RULE = {
    "prefilter.referral": "Слова «реферал», «рефка», «инвайт»",
    "prefilter.referral_code_request": "Код или ссылка + регистрация",
    "prefilter.courier": "Слово «курьер»",
    "prefilter.delivery": "Слово «доставка»",
    "prefilter.job_kind": "Пеший, вело, самокат, водитель",
    "prefilter.company_person": "Ищут человека из компании",
    "prefilter.company_work": "Компания + работа",
    "prefilter.generic_job": "Поиск работы, вакансии",
    "prefilter.company_alias_person": "Каталог компаний + человек"
  };
  var WEEKDAYS = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"];

  // ---------------------------------------------------------------- utils
  function $(id) { return document.getElementById(id); }
  function el(tag, attrs, parent, text) {
    var node = document.createElement(tag);
    if (attrs) Object.keys(attrs).forEach(function (k) { node.setAttribute(k, attrs[k]); });
    if (text !== undefined && text !== null) node.textContent = text;
    if (parent) parent.appendChild(node);
    return node;
  }
  function svgEl(tag, attrs, parent, text) {
    var node = document.createElementNS(SVGNS, tag);
    if (attrs) Object.keys(attrs).forEach(function (k) { node.setAttribute(k, attrs[k]); });
    if (text !== undefined && text !== null) node.textContent = text;
    if (parent) parent.appendChild(node);
    return node;
  }
  function clear(node) { while (node.firstChild) node.removeChild(node.firstChild); }
  function num(x) { return x === null || x === undefined || isNaN(x) ? "—" : NF.format(Math.round(x)); }
  function pct(x, digits) {
    if (x === null || x === undefined || !isFinite(x)) return "—";
    return new Intl.NumberFormat("ru-RU", { maximumFractionDigits: digits === undefined ? 1 : digits }).format(x * 100) + "%";
  }
  function compact(x) {
    if (Math.abs(x) >= 1e6) return NF1.format(x / 1e6) + " млн";
    if (Math.abs(x) >= 1e4) return NF1.format(x / 1e3) + " тыс.";
    return NF.format(x);
  }
  function duration(s) {
    if (s === null || s === undefined || !isFinite(s)) return "—";
    if (s < 90) return NF.format(Math.round(s)) + " с";
    if (s < 5400) return NF1.format(s / 60) + " мин";
    if (s < 172800) return NF1.format(s / 3600) + " ч";
    return NF1.format(s / 86400) + " дн";
  }
  function dayLabel(day) { return day.slice(8, 10) + "." + day.slice(5, 7); }
  function dayLong(day) { return day.slice(8, 10) + "." + day.slice(5, 7) + "." + day.slice(0, 4); }
  function addDays(day, n) {
    var d = new Date(day + "T00:00:00Z");
    d.setUTCDate(d.getUTCDate() + n);
    return d.toISOString().slice(0, 10);
  }
  function weekday(day) { return (new Date(day + "T00:00:00Z").getUTCDay() + 6) % 7; }
  function quantile(sorted, q) {
    if (!sorted.length) return null;
    var pos = (sorted.length - 1) * q, lo = Math.floor(pos), hi = Math.ceil(pos);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
  }
  function sum(rows, key) { return rows.reduce(function (acc, r) { return acc + (Number(r[key]) || 0); }, 0); }
  // Round axis: a 1/2/2.5/5 x 10^k step and a top that is a whole number of steps.
  function niceScale(maxValue, tickCount) {
    tickCount = tickCount || 4;
    if (!(maxValue > 0)) return { max: tickCount, step: 1 };
    var raw = maxValue / tickCount, p = Math.pow(10, Math.floor(Math.log10(raw))), n = raw / p;
    var step = (n <= 1 ? 1 : n <= 2 ? 2 : n <= 2.5 ? 2.5 : n <= 5 ? 5 : 10) * p;
    if (step < 1 && maxValue >= 1) step = 1;
    return { max: Math.ceil(maxValue / step) * step, step: step };
  }
  function width(node) { return Math.max(280, Math.floor(node.getBoundingClientRect().width)); }

  // -------------------------------------------------------------- tooltip
  var tip = el("div", { "class": "tooltip", role: "status" }, document.body);
  function showTip(evt, title, rows) {
    clear(tip);
    el("div", { "class": "tt-title" }, tip, title);
    rows.forEach(function (r) {
      var line = el("div", { "class": "tt-row" }, tip);
      if (r.color) { var key = el("span", { "class": "key" }, line); key.style.background = r.color; }
      el("strong", null, line, r.value);
      el("span", { "class": "subtle" }, line, r.label);
    });
    tip.style.display = "block";
    var x = evt.clientX, y = evt.clientY;
    if (x === undefined) { var b = evt.target.getBoundingClientRect(); x = b.left + b.width / 2; y = b.top; }
    var w = tip.offsetWidth, h = tip.offsetHeight;
    var left = x + 14; if (left + w > window.innerWidth - 8) left = x - w - 14;
    var top = y - h - 10; if (top < 8) top = y + 16;
    tip.style.left = left + "px"; tip.style.top = top + "px";
  }
  function hideTip() { tip.style.display = "none"; }
  function cssVar(name) { return getComputedStyle(document.body).getPropertyValue(name).trim(); }

  // --------------------------------------------------------------- period
  var dailyDays = D.daily.map(function (r) { return r.day; }).sort();
  var lastDay = dailyDays.length ? dailyDays[dailyDays.length - 1] : null;
  var firstDay = dailyDays.length ? dailyDays[0] : null;
  var state = { days: 30 };

  function range() {
    if (!lastDay) return null;
    var span = state.days === 0 ? null : state.days;
    var start = span ? addDays(lastDay, -(span - 1)) : firstDay;
    if (start < firstDay) start = firstDay;
    var len = Math.round((Date.parse(lastDay) - Date.parse(start)) / 864e5) + 1;
    return { start: start, end: lastDay, len: len,
             prevStart: addDays(start, -len), prevEnd: addDays(start, -1),
             hasPrev: span !== null && addDays(start, -len) >= firstDay };
  }
  function inR(r, day) { return day >= r.start && day <= r.end; }
  function inPrev(r, day) { return day >= r.prevStart && day <= r.prevEnd; }
  function daysOf(r) { var out = [], d = r.start; while (d <= r.end) { out.push(d); d = addDays(d, 1); } return out; }
  function byDay(rows, keyName) { var m = {}; rows.forEach(function (row) { m[row.day] = row; }); return m; }

  // ------------------------------------------------------- table toggles
  function attachTable(card, buildRows) {
    var host = card.querySelector(".table-host");
    var btn = card.querySelector(".linkbtn[data-table]");
    if (!btn || !host) return;
    btn.onclick = function () {
      var open = btn.getAttribute("aria-expanded") === "true";
      btn.setAttribute("aria-expanded", String(!open));
      btn.textContent = open ? "Таблица" : "Скрыть таблицу";
      host.hidden = open;
    };
    clear(host);
    var spec = buildRows();
    var wrap = el("div", { "class": "table-wrap" }, host);
    var table = el("table", { "class": "data" }, wrap);
    var tr = el("tr", null, el("thead", null, table));
    spec.columns.forEach(function (c) { el("th", c.num ? { "class": "num" } : null, tr, c.label); });
    var body = el("tbody", null, table);
    spec.rows.forEach(function (row) {
      var r = el("tr", null, body);
      spec.columns.forEach(function (c, i) { el("td", c.num ? { "class": "num" } : null, r, row[i]); });
    });
  }

  // ------------------------------------------------------------- charts
  function timeSeries(host, days, series, opts) {
    clear(host);
    opts = opts || {};
    var W = width(host), H = opts.height || 200, m = { t: 12, r: 12, b: 26, l: 48 };
    var iw = W - m.l - m.r, ih = H - m.t - m.b;
    var svg = svgEl("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": opts.label || "" }, host);
    var maxV = 0;
    series.forEach(function (s) { s.values.forEach(function (v) { if (v !== null && v > maxV) maxV = v; }); });
    if (opts.refLine) maxV = Math.max(maxV, opts.refLine.value);
    var scale = niceScale(maxV), ymax = scale.max;
    var n = days.length, band = iw / Math.max(n, 1);
    function x(i) { return m.l + band * (i + 0.5); }
    function y(v) { return m.t + ih - (v / ymax) * ih; }
    for (var gv = 0; gv <= ymax + 1e-9; gv += scale.step) {
      var gy = y(gv);
      svgEl("line", { x1: m.l, x2: W - m.r, y1: gy, y2: gy, "class": gv === 0 ? "axis-line" : "grid-line" }, svg);
      svgEl("text", { x: m.l - 6, y: gy + 4, "text-anchor": "end" }, svg, compact(gv));
    }
    var ticks = Math.min(n, Math.max(2, Math.floor(iw / 70)));
    for (var t = 0; t < ticks; t++) {
      var idx = Math.round(t * (n - 1) / Math.max(ticks - 1, 1));
      svgEl("text", { x: x(idx), y: H - 8, "text-anchor": "middle" }, svg, dayLabel(days[idx]));
    }
    if (opts.refLine) {
      var ry = y(opts.refLine.value);
      svgEl("line", { x1: m.l, x2: W - m.r, y1: ry, y2: ry, stroke: cssVar("--critical"), "stroke-width": 1 }, svg);
      svgEl("text", { x: W - m.r, y: ry - 5, "text-anchor": "end" }, svg, opts.refLine.label);
    }
    series.forEach(function (s) {
      var color = cssVar(s.color);
      if (s.kind === "columns") {
        var bw = Math.min(24, Math.max(2, band - 2));
        s.values.forEach(function (v, i) {
          if (!v) return;
          var top = y(v), h = m.t + ih - top, r = Math.min(4, bw / 2, h);
          var x0 = x(i) - bw / 2, x1 = x0 + bw, yb = m.t + ih;
          svgEl("path", { d: "M" + x0 + "," + yb + "V" + (top + r) + "Q" + x0 + "," + top + " " + (x0 + r) + "," + top +
            "H" + (x1 - r) + "Q" + x1 + "," + top + " " + x1 + "," + (top + r) + "V" + yb + "Z", fill: color }, svg);
        });
      } else {
        var pts = [];
        s.values.forEach(function (v, i) { if (v !== null) pts.push([x(i), y(v)]); });
        if (!pts.length) return;
        if (s.area) {
          var a = "M" + pts[0][0] + "," + (m.t + ih) + pts.map(function (p) { return "L" + p[0] + "," + p[1]; }).join("") +
            "L" + pts[pts.length - 1][0] + "," + (m.t + ih) + "Z";
          svgEl("path", { d: a, fill: color, "fill-opacity": 0.10 }, svg);
        }
        svgEl("path", { d: "M" + pts.map(function (p) { return p.join(","); }).join("L"), fill: "none", stroke: color,
          "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }, svg);
        var last = pts[pts.length - 1];
        svgEl("circle", { cx: last[0], cy: last[1], r: 4, fill: color, stroke: cssVar("--surface-1"), "stroke-width": 2 }, svg);
      }
    });
    // crosshair layer
    var cross = svgEl("line", { y1: m.t, y2: m.t + ih, stroke: cssVar("--axis"), "stroke-width": 1, visibility: "hidden" }, svg);
    var overlay = svgEl("rect", { x: m.l, y: m.t, width: iw, height: ih, "class": "hit", tabindex: 0,
      "aria-label": (opts.label || "") + ": стрелки влево/вправо — значения по дням" }, svg);
    var focusIdx = n - 1;
    function show(i, evt) {
      focusIdx = Math.max(0, Math.min(n - 1, i));
      cross.setAttribute("x1", x(focusIdx)); cross.setAttribute("x2", x(focusIdx)); cross.setAttribute("visibility", "visible");
      showTip(evt, dayLong(days[focusIdx]) + ", " + WEEKDAYS[weekday(days[focusIdx])], series.map(function (s) {
        var v = s.values[focusIdx];
        return { value: s.fmt ? s.fmt(v) : num(v), label: s.name, color: cssVar(s.color) };
      }));
    }
    overlay.addEventListener("pointermove", function (evt) {
      var b = svg.getBoundingClientRect(), sx = (evt.clientX - b.left) * (W / b.width);
      show(Math.floor((sx - m.l) / band), evt);
    });
    overlay.addEventListener("pointerleave", function () { cross.setAttribute("visibility", "hidden"); hideTip(); });
    overlay.addEventListener("blur", function () { cross.setAttribute("visibility", "hidden"); hideTip(); });
    overlay.addEventListener("keydown", function (evt) {
      if (evt.key === "ArrowLeft" || evt.key === "ArrowRight") {
        evt.preventDefault();
        show(focusIdx + (evt.key === "ArrowLeft" ? -1 : 1), { target: overlay });
      }
    });
  }

  function hbars(host, rows, opts) {
    clear(host);
    opts = opts || {};
    if (!rows.length) { el("div", { "class": "empty" }, host, opts.empty || "Нет данных за период"); return; }
    var W = width(host), rowH = 30, labelW = Math.min(opts.labelWidth || 240, Math.floor(W * 0.45));
    var valueW = 70, H = rows.length * rowH + 4;
    var svg = svgEl("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": opts.label || "" }, host);
    var maxV = opts.max || Math.max.apply(null, rows.map(function (r) { return r.value; })) || 1;
    var bw = W - labelW - valueW - 8;
    rows.forEach(function (r, i) {
      var y0 = i * rowH + 4, bh = 18, len = Math.max(r.value > 0 ? 2 : 0, (r.value / maxV) * bw);
      var labelNode = svgEl("text", { x: 0, y: y0 + 13, "class": "row-label" }, svg, r.label);
      labelNode.style.fill = cssVar("--text-primary");
      fitText(labelNode, r.label, labelW - 10);
      var color = cssVar(r.color || opts.color || "--series-1");
      if (len > 0) {
        var x0 = labelW, x1 = labelW + len, rr = Math.min(4, len);
        svgEl("path", { d: "M" + x0 + "," + y0 + "H" + (x1 - rr) + "Q" + x1 + "," + y0 + " " + x1 + "," + (y0 + rr) +
          "V" + (y0 + bh - rr) + "Q" + x1 + "," + (y0 + bh) + " " + (x1 - rr) + "," + (y0 + bh) + "H" + x0 + "Z",
          fill: color, "class": "mark" }, svg);
      }
      svgEl("text", { x: labelW + len + 6, y: y0 + 13, "class": "value-label" }, svg, r.display || num(r.value));
      var hit = svgEl("rect", { x: 0, y: y0 - 4, width: W, height: rowH, "class": "hit", tabindex: 0,
        "aria-label": r.label + ": " + (r.display || num(r.value)) }, svg);
      function on(evt) { showTip(evt, r.label, (r.tip || [{ value: r.display || num(r.value), label: "" }])); }
      hit.addEventListener("pointermove", on); hit.addEventListener("focus", on);
      hit.addEventListener("pointerleave", hideTip); hit.addEventListener("blur", hideTip);
    });
  }

  // White or near-black label, whichever reads better on the given fill.
  function inkOn(hex) {
    var m = /^#?([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})$/i.exec(hex || "");
    if (!m) return cssVar("--text-primary");
    var lum = [m[1], m[2], m[3]].map(function (h) {
      var c = parseInt(h, 16) / 255;
      return c <= 0.03928 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
    });
    var L = 0.2126 * lum[0] + 0.7152 * lum[1] + 0.0722 * lum[2];
    return (1.05 / (L + 0.05)) >= ((L + 0.05) / 0.05) ? "#ffffff" : "#0b0b0b";
  }

  // Shorten an SVG label with "…" until it fits; the full text stays in the
  // tooltip, the aria-label and the table view.
  function fitText(node, full, maxWidth) {
    if (!node.getComputedTextLength || node.getComputedTextLength() <= maxWidth) return;
    var text = full;
    while (text.length > 3 && node.getComputedTextLength() > maxWidth) {
      text = text.slice(0, -1);
      node.textContent = text.replace(/[\s,.]+$/, "") + "…";
    }
  }

  function seqColor(t) {
    var steps = ["--seq-0", "--seq-1", "--seq-2", "--seq-3", "--seq-4", "--seq-5", "--seq-6", "--seq-7"];
    return cssVar(steps[Math.max(0, Math.min(steps.length - 1, Math.round(t * (steps.length - 1))))]);
  }

  function heatmap(host, rowLabels, colLabels, values, opts) {
    clear(host);
    opts = opts || {};
    var W = width(host), l = opts.left || 36, top = opts.rotateCols ? 74 : 18, cols = colLabels.length, rows = rowLabels.length;
    var cw = (W - l - 4) / cols, ch = opts.cellHeight || 22, H = top + rows * ch + 4;
    var svg = svgEl("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": opts.label || "" }, host);
    var maxV = 0; values.forEach(function (r) { r.forEach(function (v) { if (v > maxV) maxV = v; }); });
    colLabels.forEach(function (c, j) {
      if (opts.everyCol && j % opts.everyCol) return;
      if (opts.rotateCols) {
        var cx = l + cw * (j + 0.5), cy = top - 6;
        svgEl("text", { x: cx, y: cy, "text-anchor": "start", transform: "rotate(-40 " + cx + " " + cy + ")" }, svg, c);
      } else {
        svgEl("text", { x: l + cw * (j + 0.5), y: 12, "text-anchor": "middle" }, svg, c);
      }
    });
    rowLabels.forEach(function (rl, i) {
      svgEl("text", { x: l - 6, y: top + ch * i + ch / 2 + 4, "text-anchor": "end" }, svg, rl);
      colLabels.forEach(function (c, j) {
        var v = values[i][j], t = maxV ? v / maxV : 0;
        var cell = svgEl("rect", { x: l + cw * j + 1, y: top + ch * i + 1, width: Math.max(1, cw - 2), height: ch - 2, rx: 3,
          fill: v ? seqColor(0.15 + 0.85 * t) : cssVar("--seq-0"), tabindex: 0,
          "aria-label": rl + ", " + c + ": " + (opts.fmt ? opts.fmt(v, i, j) : num(v)) }, svg);
        if (opts.showValues && v) {
          var txt = svgEl("text", { x: l + cw * (j + 0.5), y: top + ch * i + ch / 2 + 4, "text-anchor": "middle" }, svg,
            opts.showValues(v, i, j));
          txt.style.fill = inkOn(cell.getAttribute("fill"));
          txt.style.pointerEvents = "none";
        }
        function on(evt) { showTip(evt, rl + ", " + c, opts.tip ? opts.tip(v, i, j) : [{ value: num(v), label: "" }]); }
        cell.addEventListener("pointermove", on); cell.addEventListener("focus", on);
        cell.addEventListener("pointerleave", hideTip); cell.addEventListener("blur", hideTip);
      });
    });
  }

  function intervals(host, rows, opts) {
    clear(host);
    if (!rows.length) { el("div", { "class": "empty" }, host, "Нет данных"); return; }
    var W = width(host), l = 220, r = 16, rowH = 30, top = 18, H = top + rows.length * rowH + 8;
    var svg = svgEl("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": opts.label || "" }, host);
    var iw = W - l - r;
    function x(v) { return l + v * iw; }
    [0, 0.25, 0.5, 0.75, 1].forEach(function (v) {
      svgEl("line", { x1: x(v), x2: x(v), y1: top - 4, y2: H - 4, "class": v === 0 ? "axis-line" : "grid-line" }, svg);
      svgEl("text", { x: x(v), y: 10, "text-anchor": "middle" }, svg, pct(v, 0));
    });
    rows.forEach(function (row, i) {
      var cy = top + rowH * i + rowH / 2;
      svgEl("text", { x: 0, y: cy + 4 }, svg, row.label).style.fill = cssVar("--text-primary");
      if (row.value === null) { svgEl("text", { x: l + 4, y: cy + 4 }, svg, "нет примеров"); return; }
      var color = cssVar(row.color || "--series-1");
      svgEl("line", { x1: x(row.low), x2: x(row.high), y1: cy, y2: cy, stroke: color, "stroke-width": 2, "stroke-linecap": "round" }, svg);
      svgEl("circle", { cx: x(row.value), cy: cy, r: 5, fill: color, stroke: cssVar("--surface-1"), "stroke-width": 2 }, svg);
      var hit = svgEl("rect", { x: 0, y: cy - rowH / 2, width: W, height: rowH, "class": "hit", tabindex: 0,
        "aria-label": row.label + ": " + pct(row.value) + " (95% ДИ " + pct(row.low) + "–" + pct(row.high) + ")" }, svg);
      function on(evt) {
        showTip(evt, row.label, [{ value: pct(row.value), label: row.k + " из " + row.n },
          { value: pct(row.low) + " – " + pct(row.high), label: "95% интервал Уилсона" }]);
      }
      hit.addEventListener("pointermove", on); hit.addEventListener("focus", on);
      hit.addEventListener("pointerleave", hideTip); hit.addEventListener("blur", hideTip);
    });
  }

  function sparkline(host, values) {
    var W = 160, H = 36, svg = svgEl("svg", { viewBox: "0 0 " + W + " " + H, width: W, height: H, "aria-hidden": "true" }, host);
    var maxV = Math.max.apply(null, values.concat([1])), n = values.length;
    var pts = values.map(function (v, i) { return [i * (W - 6) / Math.max(n - 1, 1) + 3, H - 4 - (v / maxV) * (H - 8)]; });
    svgEl("path", { d: "M" + pts.map(function (p) { return p.join(","); }).join("L"), fill: "none", stroke: cssVar("--muted"), "stroke-width": 2 }, svg);
    var last = pts[pts.length - 1];
    if (last) svgEl("circle", { cx: last[0], cy: last[1], r: 4, fill: cssVar("--series-2"), stroke: cssVar("--surface-1"), "stroke-width": 2 }, svg);
  }

  // ------------------------------------------------------------ sections
  function tile(host, spec) {
    var t = el("div", { "class": "card tile" + (spec.hero ? " hero" : "") }, host);
    el("div", { "class": "label" }, t, spec.label);
    el("div", { "class": "value" }, t, spec.value);
    if (spec.delta !== undefined && spec.delta !== null) {
      var d = spec.delta, cls = Math.abs(d) < 0.005 ? "flat" : (d > 0) === (spec.upIsGood !== false) ? "up" : "down";
      el("div", { "class": "delta " + cls }, t, (d > 0 ? "▲ +" : d < 0 ? "▼ " : "■ ") + pct(d, 0) + " к предыдущему периоду");
    }
    if (spec.spark) sparkline(t, spec.spark);
    if (spec.note) el("div", { "class": "note" }, t, spec.note);
  }

  function change(cur, prev) { return prev > 0 ? (cur - prev) / prev : null; }

  function render() {
    hideTip();
    var r = range();
    if (!r) {
      ["kpis", "health"].forEach(function (id) { clear($(id)); });
      el("div", { "class": "empty" }, $("kpis"), "В базе пока нет сообщений. Дашборд заполнится после первого дня сбора.");
      return;
    }
    var excluded = D.overview.excluded_test_chats || 0;
    $("period-caption").textContent = "Период: " + dayLong(r.start) + " — " + dayLong(r.end) + " (" + r.len + " дн., МСК)" +
      (excluded ? " · тестовые чаты исключены: " + excluded : "");
    var days = daysOf(r), dmap = byDay(D.daily);
    var cur = D.daily.filter(function (x) { return inR(r, x.day); });
    var prev = r.hasPrev ? D.daily.filter(function (x) { return inPrev(r, x.day); }) : [];
    var T = {}; ["messages", "prefilter_checked", "prefilter_passed", "sent_to_ai", "ai_ok", "ai_failed", "relevant", "leads",
      "digest_items", "alerts_sent", "alerts_failed", "alerts_pending", "alerts_suppressed"].forEach(function (k) { T[k] = sum(cur, k); });
    var P = { leads: sum(prev, "leads"), messages: sum(prev, "messages") };

    var api = D.api.filter(function (x) { return inR(r, x.day); });
    var apiUsed = sum(api, "used");
    var alerts = D.alerts.filter(function (x) { return inR(r, x.day); });
    var live = alerts.filter(function (a) { return a.status === "sent" && !a.is_bootstrap && a.processing_s !== null; });
    var proc = live.map(function (a) { return a.processing_s; }).sort(function (a, b) { return a - b; });
    var react = live.map(function (a) { return a.reaction_s; }).sort(function (a, b) { return a - b; });

    var authorsSeen = {}, repeat = 0, unique = {}, leadsWithAuthor = 0;
    D.lead_authors.forEach(function (row) {
      var a = row.author;
      if (a === null) return;
      if (inR(r, row.day)) {
        leadsWithAuthor++;
        unique[a] = true;
        if (authorsSeen[a]) repeat++;
      }
      authorsSeen[a] = true;
    });
    var uniqueCount = Object.keys(unique).length;

    // KPI tiles
    var k = $("kpis"); clear(k);
    tile(k, { hero: true, label: "Лиды: просят реферальную ссылку", value: num(T.leads),
      delta: r.hasPrev ? change(T.leads, P.leads) : null,
      spark: days.map(function (d) { return dmap[d] ? dmap[d].leads : 0; }),
      note: "≈ " + NF1.format(T.leads / r.len) + " в день · " + NF1.format(T.messages ? T.leads / T.messages * 1000 : 0) + " на 1000 сообщений" });
    tile(k, { label: "Сообщений собрано", value: compact(T.messages), delta: r.hasPrev ? change(T.messages, P.messages) : null,
      note: "≈ " + num(T.messages / r.len) + " в день" });
    tile(k, { label: "Прошли префильтр", value: pct(T.prefilter_checked ? T.prefilter_passed / T.prefilter_checked : null),
      note: num(T.prefilter_passed) + " из " + num(T.prefilter_checked) + " проверенных" });
    tile(k, { label: "Запросов к ИИ на один лид", value: T.leads ? NF1.format((apiUsed || T.sent_to_ai) / T.leads) : "—",
      note: apiUsed ? num(apiUsed) + " HTTP-запросов за период" : "по числу отправленных в ИИ сообщений" });
    // 'suppressed' only exists for leads from the short time when repeat
    // authors were merged (Dec 2026); they were never meant to be sent.
    var alertable = T.leads - T.alerts_suppressed;
    tile(k, { label: "Алертов доставлено", value: pct(alertable > 0 ? T.alerts_sent / alertable : null),
      note: num(T.alerts_sent) + " отправлено · " + num(T.alerts_failed) + " с ошибкой · " + num(T.alerts_pending) +
        " в очереди" + (T.alerts_suppressed ? " · " + num(T.alerts_suppressed) + " не отправлено (старая склейка по автору)" : "") });
    tile(k, { label: "Задержка алерта (медиана)", value: duration(quantile(proc, 0.5)),
      note: "90% быстрее " + duration(quantile(proc, 0.9)) + " · от сообщения: " + duration(quantile(react, 0.5)) });
    tile(k, { label: "Уникальных авторов лидов", value: num(uniqueCount),
      note: leadsWithAuthor ? pct(repeat / leadsWithAuthor, 0) + " лидов — повторные обращения" : "нет данных" });
    tile(k, { label: "Ответы ИИ с ошибкой", value: pct(T.sent_to_ai ? T.ai_failed / T.sent_to_ai : null),
      note: num(T.ai_failed) + " из " + num(T.sent_to_ai) + " (повторяются автоматически)" });

    renderHealth(r, cur, T);
    renderInsights(r, T, apiUsed, proc, repeat, leadsWithAuthor);

    // Trend charts
    var msgVals = days.map(function (d) { return dmap[d] ? dmap[d].messages : 0; });
    var leadVals = days.map(function (d) { return dmap[d] ? dmap[d].leads : 0; });
    var avg = leadVals.map(function (v, i) {
      if (i < 6) return null;
      var s = 0; for (var j = i - 6; j <= i; j++) s += leadVals[j]; return s / 7;
    });
    timeSeries($("chart-messages"), days, [{ name: "сообщений", values: msgVals, color: "--series-1", area: true }],
      { label: "Сообщений в день" });
    timeSeries($("chart-leads"), days, [
      { name: "лидов", values: leadVals, color: "--series-2", kind: "columns" },
      { name: "среднее за 7 дней", values: avg, color: "--text-primary", fmt: function (v) { return v === null ? "—" : NF1.format(v); } }
    ], { label: "Лидов в день" });
    attachTable($("card-trend"), function () {
      return { columns: [{ label: "День" }, { label: "Сообщений", num: true }, { label: "Прошли префильтр", num: true },
        { label: "Отправлено в ИИ", num: true }, { label: "Лидов", num: true }, { label: "Алертов", num: true }],
        rows: days.slice().reverse().map(function (d) { var x = dmap[d] || {};
          return [dayLong(d), num(x.messages || 0), num(x.prefilter_passed || 0), num(x.sent_to_ai || 0), num(x.leads || 0), num(x.alerts_sent || 0)]; }) };
    });

    // Funnel
    var steps = [
      { label: "Собрано сообщений", value: T.messages },
      { label: "Отправлено в ИИ", value: T.sent_to_ai },
      { label: "Релевантные по мнению ИИ", value: T.relevant },
      { label: "Лиды: просят ссылку", value: T.leads },
      { label: "Алерт доставлен", value: T.alerts_sent }
    ];
    hbars($("chart-funnel"), steps.map(function (s, i) {
      var conv = i ? (steps[i - 1].value ? s.value / steps[i - 1].value : null) : null;
      return { label: s.label, value: s.value, color: "--ramp-" + (i + 1),
        display: num(s.value) + (i ? " · " + pct(conv) : ""),
        tip: [{ value: num(s.value), label: "сообщений" }].concat(i ? [{ value: pct(conv), label: "от предыдущего шага" },
          { value: pct(T.messages ? s.value / T.messages : null, 2), label: "от всех сообщений" }] : []) };
    }), { label: "Воронка", labelWidth: 210 });
    attachTable($("card-funnel"), function () {
      return { columns: [{ label: "Шаг" }, { label: "Сообщений", num: true }, { label: "От предыдущего", num: true }, { label: "От всех", num: true }],
        rows: steps.map(function (s, i) { return [s.label, num(s.value), i ? pct(steps[i - 1].value ? s.value / steps[i - 1].value : null) : "—",
          pct(T.messages ? s.value / T.messages : null, 2)]; }) };
    });

    // When: heatmap of messages + leads by hour
    var hm = [0, 1, 2, 3, 4, 5, 6].map(function () { return new Array(24).fill(0); });
    var leadsByHour = new Array(24).fill(0), msgsByHour = new Array(24).fill(0);
    var wdCount = new Array(7).fill(0);
    days.forEach(function (d) { wdCount[weekday(d)]++; });
    D.hourly.forEach(function (h) {
      if (!inR(r, h.day)) return;
      hm[weekday(h.day)][h.hour] += h.messages;
      leadsByHour[h.hour] += h.leads; msgsByHour[h.hour] += h.messages;
    });
    var hours = []; for (var hh = 0; hh < 24; hh++) hours.push(String(hh));
    var hmAvg = hm.map(function (row, i) { return row.map(function (v) { return wdCount[i] ? v / wdCount[i] : 0; }); });
    heatmap($("chart-heatmap"), WEEKDAYS, hours, hmAvg, { label: "Сообщений в среднем по дням недели и часам", everyCol: 3,
      tip: function (v) { return [{ value: NF1.format(v), label: "сообщений в среднем за час" }]; },
      fmt: function (v) { return NF1.format(v) + " сообщений"; } });
    hourColumns($("chart-hours"), leadsByHour, msgsByHour);
    attachTable($("card-when"), function () {
      return { columns: [{ label: "Час (МСК)" }, { label: "Сообщений", num: true }, { label: "Лидов", num: true }, { label: "Лидов на 1000", num: true }],
        rows: hours.map(function (h, i) { return [h + ":00–" + h + ":59", num(msgsByHour[i]), num(leadsByHour[i]),
          msgsByHour[i] ? NF1.format(leadsByHour[i] / msgsByHour[i] * 1000) : "—"]; }) };
    });

    // Categories
    var cats = {};
    D.categories.forEach(function (c) { if (inR(r, c.day)) cats[c.category] = (cats[c.category] || 0) + c.n; });
    var catTotal = Object.keys(cats).reduce(function (a, key) { return a + cats[key]; }, 0);
    var catRows = Object.keys(cats).sort(function (a, b) { return cats[b] - cats[a]; }).map(function (key) {
      return { label: CAT[key] || key, value: cats[key], display: num(cats[key]) + " · " + pct(catTotal ? cats[key] / catTotal : null, 0),
        color: key === "referral_request" ? "--series-2" : "--series-1" };
    });
    hbars($("chart-categories"), catRows, { label: "Категории", labelWidth: 230 });
    attachTable($("card-categories"), function () {
      return { columns: [{ label: "Категория" }, { label: "Сообщений", num: true }, { label: "Доля", num: true }],
        rows: catRows.map(function (x) { return [x.label, num(x.value), pct(catTotal ? x.value / catTotal : null)]; }) };
    });

    renderChats(r);
    renderRules(r, T);
    renderAgreement(r);
    renderQuality();

    // API usage
    var apiMap = byDay(D.api);
    var apiVals = days.map(function (d) { return apiMap[d] ? apiMap[d].used : 0; });
    // The limit is shared with test-chat requests, so compare it with the raw total.
    var apiTotals = days.map(function (d) {
      var x = apiMap[d]; return x ? (x.used_total == null ? x.used : x.used_total) : 0;
    });
    var limit = D.meta.api_daily_limit;
    var apiPeak = Math.max.apply(null, apiTotals.concat([0]));
    var showLimit = limit && apiPeak > limit * 0.3;
    timeSeries($("chart-api"), days, [{ name: "запросов к ИИ", values: apiVals, color: "--series-1", kind: "columns" }],
      { label: "Запросов к API в день", refLine: showLimit ? { value: limit, label: "дневной лимит " + num(limit) } : null });
    $("api-caption").textContent = limit ? (showLimit ? "Красная линия — дневной лимит." : "Пик " + num(apiPeak) + " в день — " + pct(apiPeak / limit, 0) + " от дневного лимита " + num(limit) + ".") : "";
    attachTable($("card-api"), function () {
      return { columns: [{ label: "День (UTC)" }, { label: "HTTP-запросов", num: true }],
        rows: days.slice().reverse().map(function (d) { return [dayLong(d), num(apiMap[d] ? apiMap[d].used : 0)]; }) };
    });
  }

  function hourColumns(host, leads, msgs) {
    var days = []; for (var h = 0; h < 24; h++) days.push(h);
    clear(host);
    var W = width(host), H = 180, m = { t: 12, r: 8, b: 26, l: 40 }, iw = W - m.l - m.r, ih = H - m.t - m.b;
    var svg = svgEl("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": "Лиды по часам" }, host);
    var scale = niceScale(Math.max.apply(null, leads.concat([1]))), maxV = scale.max, band = iw / 24, bw = Math.min(24, band - 2);
    for (var gv = 0; gv <= maxV + 1e-9; gv += scale.step) {
      var gy = m.t + ih - ih * gv / maxV;
      svgEl("line", { x1: m.l, x2: W - m.r, y1: gy, y2: gy, "class": gv ? "grid-line" : "axis-line" }, svg);
      svgEl("text", { x: m.l - 6, y: gy + 4, "text-anchor": "end" }, svg, compact(gv));
    }
    var color = cssVar("--series-2");
    leads.forEach(function (v, i) {
      var cx = m.l + band * (i + 0.5);
      var every = band * 3 >= 44 ? 3 : 6;
      if (i % every === 0) svgEl("text", { x: cx, y: H - 8, "text-anchor": "middle" }, svg, i + ":00");
      if (v > 0) {
        var top = m.t + ih - (v / maxV) * ih, x0 = cx - bw / 2, x1 = cx + bw / 2, yb = m.t + ih, rr = Math.min(4, bw / 2, yb - top);
        svgEl("path", { d: "M" + x0 + "," + yb + "V" + (top + rr) + "Q" + x0 + "," + top + " " + (x0 + rr) + "," + top +
          "H" + (x1 - rr) + "Q" + x1 + "," + top + " " + x1 + "," + (top + rr) + "V" + yb + "Z", fill: color }, svg);
      }
      var hit = svgEl("rect", { x: m.l + band * i, y: m.t, width: band, height: ih, "class": "hit", tabindex: 0,
        "aria-label": i + ":00 — лидов " + v }, svg);
      function on(evt) {
        showTip(evt, i + ":00–" + i + ":59 МСК", [{ value: num(v), label: "лидов", color: color },
          { value: msgs[i] ? NF1.format(v / msgs[i] * 1000) : "—", label: "на 1000 сообщений" }]);
      }
      hit.addEventListener("pointermove", on); hit.addEventListener("focus", on);
      hit.addEventListener("pointerleave", hideTip); hit.addEventListener("blur", hideTip);
    });
  }

  function renderChats(r) {
    var host = $("chats-table"); clear(host);
    var agg = {};
    D.chats.forEach(function (c) {
      if (!inR(r, c.day)) return;
      var a = agg[c.chat] || (agg[c.chat] = { chat: c.chat, messages: 0, passed: 0, ai: 0, relevant: 0, leads: 0 });
      a.messages += c.messages; a.passed += c.prefilter_passed; a.ai += c.ai_ok; a.relevant += c.relevant; a.leads += c.leads;
    });
    var rows = Object.keys(agg).map(function (key) { return agg[key]; });
    if (!rows.length) { el("div", { "class": "empty" }, host, "Нет данных за период"); return; }
    rows.sort(function (a, b) { return b.leads - a.leads || b.messages - a.messages; });
    var totalLeads = rows.reduce(function (s, x) { return s + x.leads; }, 0);
    var maxRate = Math.max.apply(null, rows.map(function (x) { return x.messages ? x.leads / x.messages : 0; }).concat([1e-9]));
    var wrap = el("div", { "class": "table-wrap" }, host);
    var table = el("table", { "class": "data" }, wrap);
    var tr = el("tr", null, el("thead", null, table));
    [["Чат", 0], ["Сообщений", 1], ["Лидов", 1], ["Доля лидов", 1], ["Лидов на 1000 сообщений", 0]].forEach(function (h) {
      el("th", h[1] ? { "class": "num" } : null, tr, h[0]);
    });
    var body = el("tbody", null, table);
    rows.forEach(function (x) {
      var row = el("tr", null, body), rate = x.messages ? x.leads / x.messages : 0;
      el("td", null, row, x.chat);
      el("td", { "class": "num" }, row, num(x.messages));
      el("td", { "class": "num" }, row, num(x.leads));
      el("td", { "class": "num" }, row, pct(totalLeads ? x.leads / totalLeads : null, 0));
      var cell = el("td", null, row), line = el("div", null, cell);
      line.style.display = "flex"; line.style.gap = "8px"; line.style.alignItems = "center";
      var meter = el("div", { "class": "meter", role: "img", "aria-label": NF1.format(rate * 1000) + " на 1000" }, line);
      meter.style.flex = "1";
      el("span", null, meter).style.width = (rate / maxRate * 100) + "%";
      el("span", { "class": "small" }, line, NF1.format(rate * 1000));
    });
  }

  function renderRules(r, T) {
    var agg = {};
    D.rules.forEach(function (x) {
      if (!inR(r, x.day)) return;
      var a = agg[x.rule_id] || (agg[x.rule_id] = { rule: x.rule_id, passed: 0, ai: 0, relevant: 0, leads: 0 });
      a.passed += x.passed; a.ai += x.ai_ok; a.relevant += x.relevant; a.leads += x.leads;
    });
    var rows = Object.keys(agg).map(function (k) { return agg[k]; }).sort(function (a, b) { return b.passed - a.passed; });
    var saved = T.prefilter_checked - T.prefilter_passed;
    $("rules-caption").textContent = T.prefilter_checked
      ? "Префильтр не пропустил в ИИ " + num(saved) + " сообщений (" + pct(saved / T.prefilter_checked, 0) + " проверенных). Справа — доля пропущенных правилом сообщений, которые ИИ признал релевантными."
      : "Префильтр ещё не применялся к сообщениям за этот период.";
    hbars($("chart-rules"), rows.map(function (x) {
      var share = x.ai ? x.relevant / x.ai : 0;
      return { label: RULE[x.rule] || x.rule, value: share, display: pct(share, 0) + " · " + compact(x.passed),
        tip: [{ value: num(x.passed), label: "сообщений пропущено правилом" }, { value: pct(share), label: "релевантны по ИИ" },
          { value: num(x.leads), label: "лидов" }] };
    }), { max: 1, label: "Правила префильтра", labelWidth: 250, empty: "Нет решений префильтра за период" });
    attachTable($("card-rules"), function () {
      return { columns: [{ label: "Правило" }, { label: "Пропущено", num: true }, { label: "Оценено ИИ", num: true },
        { label: "Релевантных", num: true }, { label: "Доля релевантных", num: true }, { label: "Лидов", num: true }],
        rows: rows.map(function (x) { return [RULE[x.rule] || x.rule, num(x.passed), num(x.ai), num(x.relevant), pct(x.ai ? x.relevant / x.ai : null), num(x.leads)]; }) };
    });
  }

  function renderAgreement(r) {
    var host = $("chart-agreement");
    var cells = {}, ruleCats = {}, aiCats = {}, total = 0, same = 0;
    D.agreement.forEach(function (x) {
      if (!inR(r, x.day)) return;
      var key = x.rule_category + "|" + x.ai_category;
      cells[key] = (cells[key] || 0) + x.n; ruleCats[x.rule_category] = true; aiCats[x.ai_category] = true;
      total += x.n; if (x.rule_category === x.ai_category) same += x.n;
    });
    if (!total) {
      clear(host);
      el("div", { "class": "empty" }, host, "Нет результатов правил. Включите CLASSIFY_ON_INGEST=true или выполните python -m referral_finder.classify.");
      $("agreement-caption").textContent = "";
      return;
    }
    var order = Object.keys(CAT);
    var rowsK = order.filter(function (c) { return ruleCats[c]; });
    var colsK = order.filter(function (c) { return aiCats[c]; });
    var rowTotals = rowsK.map(function (rc) { return colsK.reduce(function (s, ac) { return s + (cells[rc + "|" + ac] || 0); }, 0); });
    var values = rowsK.map(function (rc, i) { return colsK.map(function (ac) { return rowTotals[i] ? (cells[rc + "|" + ac] || 0) / rowTotals[i] : 0; }); });
    var tpLead = cells["referral_request|referral_request"] || 0;
    var aiLeads = rowsK.reduce(function (s, rc) { return s + (cells[rc + "|referral_request"] || 0); }, 0);
    var ruleLeads = colsK.reduce(function (s, ac) { return s + (cells["referral_request|" + ac] || 0); }, 0);
    $("agreement-caption").textContent = "Совпадение с ИИ: " + pct(same / total, 0) + " из " + num(total) +
      " сообщений. Лиды по правилам: найдено " + pct(aiLeads ? tpLead / aiLeads : null, 0) + " лидов ИИ, точность " +
      pct(ruleLeads ? tpLead / ruleLeads : null, 0) + ". Строки — правила, столбцы — ИИ, цвет — доля строки.";
    heatmap(host, rowsK.map(function (c) { return CAT_SHORT[c]; }), colsK.map(function (c) { return CAT_SHORT[c]; }), values, {
      left: 104, cellHeight: 28, rotateCols: true, label: "Правила против ИИ",
      showValues: function (v) { return v >= 0.005 ? pct(v, 0) : ""; },
      tip: function (v, i, j) { return [{ value: num(cells[rowsK[i] + "|" + colsK[j]] || 0), label: "сообщений" }, { value: pct(v), label: "от строки" }]; },
      fmt: function (v) { return pct(v); }
    });
  }

  function renderQuality() {
    var q = D.quality, host = $("chart-quality");
    if (!q) {
      clear(host);
      el("div", { "class": "empty" }, host, "Ручная разметка не подключена. Запустите генератор с --labels evaluation/labels.csv (формат evaluation/README.md).");
      $("quality-caption").textContent = "";
      return;
    }
    $("quality-caption").textContent = "Размечено примеров: " + num(q.total) + ". Точность по категориям: " + pct(q.accuracy.value, 0) +
      " (95% ДИ " + pct(q.accuracy.low, 0) + "–" + pct(q.accuracy.high, 0) + "). Линия — 95% интервал Уилсона: при малой выборке он широкий.";
    var rows = [];
    q.classes.forEach(function (c) {
      if (c.support === 0 && c.precision.n === 0) return;
      rows.push({ label: (CAT_SHORT[c.category] || c.category) + " — полнота", value: c.recall.value, low: c.recall.low, high: c.recall.high,
        k: c.recall.k, n: c.recall.n, color: c.category === "referral_request" ? "--series-2" : "--series-1" });
      rows.push({ label: (CAT_SHORT[c.category] || c.category) + " — точность", value: c.precision.value, low: c.precision.low, high: c.precision.high,
        k: c.precision.k, n: c.precision.n, color: c.category === "referral_request" ? "--series-2" : "--series-1" });
    });
    intervals(host, rows, { label: "Качество на разметке" });
  }

  function renderHealth(r, cur, T) {
    var host = $("health"); clear(host);
    var now = D.meta.generated_at_utc, o = D.overview;
    function item(level, title, text) {
      var s = el("div", { "class": "status" }, host);
      var icon = { good: "✓", warning: "!", serious: "!", critical: "×" }[level];
      el("span", { "class": "dot " + level, "aria-hidden": "true" }, s, icon);
      var body = el("div", null, s);
      el("b", null, body, title);
      el("span", { "class": "subtle small" }, body, text);
    }
    var age = o.last_received_utc ? now - o.last_received_utc : null;
    item(age === null ? "critical" : age < 7200 ? "good" : age < 86400 ? "warning" : "critical",
      age === null ? "Сбор: данных нет" : age < 7200 ? "Сбор работает" : age < 86400 ? "Сбор отстаёт" : "Сбор остановлен",
      age === null ? "В базе нет сообщений" : "Последнее сообщение получено " + duration(age) + " назад");
    var aiAge = o.last_analyzed_utc ? now - o.last_analyzed_utc : null;
    item(aiAge === null ? "warning" : aiAge < 86400 ? "good" : "warning",
      aiAge === null ? "ИИ-анализ не запускался" : aiAge < 86400 ? "ИИ-анализ работает" : "ИИ-анализ давно не запускался",
      aiAge === null ? "LLM_ENABLED=false или нет ключа" : "Последний анализ " + duration(aiAge) + " назад");
    var vols = cur.map(function (x) { return x.messages; }).sort(function (a, b) { return a - b; });
    var med = quantile(vols, 0.5) || 0;
    var low = cur.filter(function (x) { return x.messages < med * 0.5; });
    var missing = daysOf(r).length - cur.length;
    var gapDays = low.length + missing;
    item(gapDays === 0 ? "good" : gapDays <= 2 ? "warning" : "serious",
      gapDays === 0 ? "Провалов в сборе нет" : "Провалы в сборе: " + gapDays + " дн.",
      gapDays === 0 ? "Каждый день не меньше половины медианы" : "Меньше половины обычного объёма: " +
        low.concat([]).map(function (x) { return dayLabel(x.day); }).slice(0, 4).join(", ") + (missing ? "; пустых дней: " + missing : ""));
    var failShare = T.sent_to_ai ? T.ai_failed / T.sent_to_ai : 0;
    item(failShare < 0.02 ? "good" : failShare < 0.1 ? "warning" : "critical",
      "Ошибки ИИ: " + pct(failShare), num(T.ai_failed) + " сообщений без успешного ответа");
    item(T.alerts_failed === 0 ? "good" : T.alerts_failed < 5 ? "warning" : "critical",
      "Недоставленных алертов: " + num(T.alerts_failed), "Повторяются автоматически до 3 попыток");
  }

  function renderInsights(r, T, apiUsed, proc, repeat, withAuthor) {
    var host = $("insights"); clear(host);
    var list = el("ul", { "class": "insights" }, host);
    function add(text) { el("li", null, list, text); }
    var steadyStart = null;
    D.daily.forEach(function (x) { if (!steadyStart && x.prefilter_checked > 0) steadyStart = x.day; });
    if (steadyStart && r.start < steadyStart) {
      add("До " + dayLong(steadyStart) + " ИИ разбирал только стартовый снимок истории (последние сообщения каждого чата), " +
        "поэтому лидов за эти дни показано меньше, чем было. Для трендов сравнивайте дни начиная с " + dayLong(steadyStart) + ".");
    }
    var byHour = new Array(24).fill(0), total = 0;
    D.hourly.forEach(function (h) { if (inR(r, h.day)) { byHour[h.hour] += h.leads; total += h.leads; } });
    if (total >= 10) {
      var best = 0, bestStart = 0;
      for (var s = 0; s < 24; s++) { var w = byHour[s] + byHour[(s + 1) % 24] + byHour[(s + 2) % 24]; if (w > best) { best = w; bestStart = s; } }
      add("Пик лидов — с " + bestStart + ":00 до " + ((bestStart + 3) % 24) + ":00 МСК: " + pct(best / total, 0) +
        " всех запросов ссылки за период. В это время важнее всего быстро отвечать.");
    }
    var agg = {};
    D.chats.forEach(function (c) { if (inR(r, c.day)) { var a = agg[c.chat] || (agg[c.chat] = { m: 0, l: 0 }); a.m += c.messages; a.l += c.leads; } });
    var chats = Object.keys(agg).filter(function (k) { return agg[k].m >= 300; });
    if (chats.length >= 2 && T.messages) {
      chats.sort(function (a, b) { return agg[b].l / agg[b].m - agg[a].l / agg[a].m; });
      var top = chats[0], worst = chats[chats.length - 1];
      add("Самый «лидогенерирующий» чат — " + top + ": " + NF1.format(agg[top].l / agg[top].m * 1000) +
        " лида на 1000 сообщений при среднем " + NF1.format(T.leads / T.messages * 1000) + ". Наименее полезный — " + worst +
        " (" + NF1.format(agg[worst].l / agg[worst].m * 1000) + ").");
    }
    if (T.prefilter_checked) {
      add("Префильтр отсеял " + pct(1 - T.prefilter_passed / T.prefilter_checked, 0) + " сообщений: без него запросов к ИИ было бы примерно в " +
        NF1.format(T.prefilter_checked / Math.max(T.prefilter_passed, 1)) + " раза больше.");
    }
    if (T.leads && (apiUsed || T.sent_to_ai)) {
      add("На один найденный лид уходит " + NF1.format((apiUsed || T.sent_to_ai) / T.leads) + " запроса к ИИ.");
    }
    if (withAuthor >= 10) add(pct(repeat / withAuthor, 0) + " лидов — от авторов, которые уже просили ссылку раньше.");
    if (proc.length >= 5) add("Половина алертов приходит быстрее чем за " + duration(quantile(proc, 0.5)) + " после получения сообщения.");
    if (!list.children.length) add("Данных за период пока мало для выводов.");
  }

  // --------------------------------------------------------------- wiring
  document.querySelectorAll(".seg button[data-days]").forEach(function (b) {
    b.addEventListener("click", function () {
      state.days = Number(b.getAttribute("data-days"));
      document.querySelectorAll(".seg button[data-days]").forEach(function (o) { o.setAttribute("aria-pressed", String(o === b)); });
      render();
    });
  });
  var themeBtn = $("theme-toggle");
  if (themeBtn) themeBtn.addEventListener("click", function () {
    var root = document.documentElement;
    var dark = root.getAttribute("data-theme") === "dark" ||
      (!root.getAttribute("data-theme") && window.matchMedia("(prefers-color-scheme: dark)").matches);
    root.setAttribute("data-theme", dark ? "light" : "dark");
    render();
  });
  var timer = null;
  window.addEventListener("resize", function () { clearTimeout(timer); timer = setTimeout(render, 150); });
  render();
})();
