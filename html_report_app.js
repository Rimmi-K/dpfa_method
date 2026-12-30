"use strict";

const data = JSON.parse(document.getElementById("report-data").textContent);
const element = id => document.getElementById(id);
const plots = ["panel-a", "panel-b", "panel-c"].map(element);
const buttons = ["save-png", "save-pdf"].map(element);
const status = element("status");
const safe = value => String(value).replace(/[&<>"']/g, ch =>
  ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"})[ch]);
const exact = n => n == null ? "—" : Number(n.toPrecision(10)).toString();
const short = n => (Math.abs(n) < .005 ? 0 : n).toFixed(2);
const config = {displayModeBar: false, displaylogo: false, scrollZoom: false};
const font = {family: "Arial, sans-serif", size: 14, color: "#172430"};
const pathwayMargin = 322;
const barTop = 56;
const barBottom = 101;
const scale = [[0, "#3b4cc0"], [.25, "#8db0fe"], [.5, "#c9ced3"], [.75, "#f4987a"], [1, "#b40426"]];

document.title = `DPFA · ${data.contrast}`;
element("heading").textContent = document.title;
const defaults = {...data.defaults, minimum: data.min_linking_pathways, strict: true, shared: true, nested: false};
function resetSettings() {
  for (const [key, value] of Object.entries(defaults)) {
    if (typeof value === "boolean") element(key).checked = value;
    else element(key).value = value;
  }
}
resetSettings();

function state() {
  const values = {};
  for (const key of ["y", "scc", "fglob"]) {
    const input = element(key);
    const valid = input.value !== "" && !input.validity.rangeUnderflow && !input.validity.rangeOverflow;
    values[key] = valid ? input.valueAsNumber : data.defaults[key];
  }
  for (const key of ["linking", "strict", "nested", "shared"]) values[key] = element(key).checked;
  const minimum = element("minimum");
  values.minimum = minimum.validity.valid && minimum.value ? minimum.valueAsNumber : defaults.minimum;
  const custom = Object.keys(defaults).some(key => values[key] !== defaults[key]);
  element("custom").hidden = element("reset").hidden = !custom;
  return values;
}

function visiblePaths(options) {
  const selected = data.pathways.filter(path => path.ydev >= options.y);
  const supports = selected.map(path => new Set(path.reactions.filter(r => r.contribution > 0).map(r => r.id)));
  return selected.map((path, i) => {
    const covered = selected.slice(0, i).find((higher, j) =>
      higher.ydev > path.ydev && [...supports[i]].every(id => supports[j].has(id)));
    return {...path, covered: covered?.name};
  }).filter(path => !options.nested || !path.covered);
}

function heatmapData(paths, options) {
  const byMetabolite = new Map();
  const names = new Set(paths.map(path => path.name));
  for (const pair of data.pairs) {
    if (!names.has(pair.path)) continue;
    const pass = Math.abs(pair.scc) >= options.scc && pair.fglob !== null && pair.fglob >= options.fglob;
    if (!byMetabolite.has(pair.id)) byMetabolite.set(pair.id, new Map());
    const byPath = byMetabolite.get(pair.id);
    const previous = byPath.get(pair.path);
    if (!previous || (pass !== previous.pass ? pass : Math.abs(pair.scc) > Math.abs(previous.scc))) {
      byPath.set(pair.path, {...pair, pass});
    }
  }

  const allSupport = new Map();
  if (!options.strict) {
    for (const {id, path, support} of data.membership) {
      if (!names.has(path)) continue;
      if (!allSupport.has(id)) allSupport.set(id, new Map());
      allSupport.get(id).set(path, support);
    }
  }
  const candidates = [];
  for (const byPath of byMetabolite.values()) {
    const passing = [...byPath.values()].filter(pair => pair.pass);
    if (!passing.length) continue;
    const supportCounts = new Map();
    const evidence = new Map(passing.map(pair => [pair.path, pair.support]));
    if (!options.strict) {
      for (const pair of byPath.values()) evidence.set(pair.path, pair.support);
      for (const [path, ids] of allSupport.get(passing[0].id) || []) evidence.set(path, ids);
    }
    for (const ids of evidence.values()) {
      if (!ids.length) continue;
      const key = ids.join(";");
      supportCounts.set(key, 1 + (supportCounts.get(key) || 0));
    }
    const supportedPaths = [...supportCounts.values()].reduce((sum, count) => sum + count, 0);
    const linking = (options.shared ? supportCounts.size : supportedPaths) >= options.minimum;
    if (options.linking && !linking) continue;
    for (const pair of passing) pair.shared = (supportCounts.get(pair.support.join(";")) || 0) > 1;
    const cells = paths.map(path => byPath.get(path.name));
    const dominant = passing.reduce((a, b) => Math.abs(a.scc) >= Math.abs(b.scc) ? a : b);
    candidates.push({name: passing[0].name, id: passing[0].id, linking, cells,
                     sign: dominant.scc < 0 ? 1 : 0, first: cells.findIndex(pair => pair?.pass),
                     strength: Math.abs(dominant.scc)});
  }

  candidates.sort((a, b) => Number(b.linking) - Number(a.linking) || a.sign - b.sign ||
    a.first - b.first || b.strength - a.strength || a.name.localeCompare(b.name) || a.id.localeCompare(b.id));
  const groups = new Map();
  const nameCount = new Map();
  for (const candidate of candidates) nameCount.set(candidate.name, 1 + (nameCount.get(candidate.name) || 0));
  for (const candidate of candidates) {
    const id = JSON.stringify([candidate.linking, ...candidate.cells.map(pair => pair ? short(pair.scc) : null)]);
    if (!groups.has(id)) groups.set(id, {linking: candidate.linking, members: []});
    groups.get(id).members.push(candidate);
  }
  const columns = [...groups.values()].map(group => ({
    ...group,
    label: group.members.map(m => nameCount.get(m.name) > 1 ? `${m.name} [${m.id}]` : m.name),
  }));
  const rows = paths.map((path, i) => ({path, i}))
    .filter(({i}) => columns.some(col => col.members[0].cells[i]));
  return {columns, rows, linkingCount: candidates.filter(m => m.linking).length, candidates: candidates.length};
}

function reactionHover(path, rows) {
  const flow = n => n == null ? "—" : short(n);
  return `<b>${safe(path.name)}</b><br>` + rows.map(reaction =>
    `<b>${safe(reaction.id)}</b> · Control flux = ${flow(reaction.control)}` +
    ` · Experimental flux = ${flow(reaction.experimental)}` +
    ` · C<sub>r</sub><sup>adj</sup> = ${exact(reaction.adjusted)}`).join("<br>");
}

function wrap(text, length) {
  const words = text.split(/\s+/);
  const lines = [""];
  for (const word of words) {
    if (lines.at(-1) && lines.at(-1).length + word.length + 1 > length) lines.push("");
    lines[lines.length - 1] += (lines.at(-1) ? " " : "") + word;
  }
  return lines.map(safe).join("<br>");
}

function baseLayout(title, width, height, margin) {
  return {width, height, margin,
          title: {text: title, x: .5, xref: "container", xanchor: "center", font: {size: 18}},
          paper_bgcolor: "#fff", plot_bgcolor: "#fff", font, hoverlabel: {align: "left"}};
}

function yAxis(paths, showLabels) {
  return {type: "category", categoryorder: "array", categoryarray: paths.map(p => p.name),
          autorange: "reversed", fixedrange: true, showticklabels: showLabels,
          tickmode: "array", tickvals: paths.map(p => p.name),
          ticktext: paths.map(p => wrap(p.name + (p.covered ? " *" : ""), 43)), tickfont: {size: 13}};
}

function barPlots(paths, widthA, widthB, height, cutoff) {
  const tracesA = [], tracesB = [];
  for (const [category, color] of Object.entries(data.palette)) {
    const rows = paths.map(path => path.reactions.filter(r => r.category === category));
    if (rows.every(list => !list.length)) continue;
    const common = {type: "bar", orientation: "h", y: paths.map(path => path.name),
                    marker: {color, line: {color: "#fff", width: .5}},
                    name: category, legendgroup: category, hovertemplate: "%{customdata}<extra></extra>"};
    const contributions = rows.map(list => list.reduce((sum, r) => sum + r.contribution, 0));
    if (contributions.some(n => n > 0)) {
      tracesA.push({...common, x: contributions, showlegend: false,
        customdata: paths.map((path, i) => reactionHover(path, rows[i].filter(r => r.contribution > 0)) +
          `<br>Y<sub>P</sub><sup>dev</sup> contribution = ${exact(contributions[i])}`)});
    }
    tracesB.push({...common, x: rows.map(list => list.length), showlegend: true,
      customdata: paths.map((path, i) => reactionHover(path, rows[i]) +
        `<br>ΔF = ${exact(path.flux)}`)});
  }
  const maxY = Math.max(1, ...paths.map(p => p.ydev));
  const maxCount = Math.max(1, ...paths.map(p => p.reactions.length));
  const axis = {fixedrange: true, gridcolor: "#e5e9ec", zeroline: false, rangemode: "tozero"};
  const a = {...baseLayout("r-DPFA: Pathway redistribution profile", widthA, height,
                          {l: pathwayMargin, r: 12, t: barTop, b: barBottom}),
             barmode: "stack", bargap: .24, yaxis: yAxis(paths, true),
             xaxis: {...axis, title: {text: "Y<sub>P</sub><sup>dev</sup>"}, range: [0, maxY * 1.16]},
             annotations: paths.map(p => ({
               x: p.ydev, y: p.name, xanchor: "left", xshift: 5, showarrow: false,
               text: short(p.ydev), font: {size: 13, color: "#172430"},
             })),
             shapes: [{type: "line", x0: cutoff, x1: cutoff, y0: 0, y1: 1, yref: "paper",
                       line: {dash: "dot", color: "#53616b", width: 1}}]};
  const b = {...baseLayout("r-DPFA: Pathway state profile", widthB, height,
                          {l: 12, r: 175, t: barTop, b: barBottom}),
             barmode: "stack", bargap: .24, yaxis: yAxis(paths, false),
             xaxis: {...axis, title: {text: "Number of reactions · labels ΔF<sub>P</sub>"}, range: [0, maxCount * 1.23]},
             legend: {x: 1.02, y: 1, font: {size: 12}, itemclick: false, itemdoubleclick: false},
             annotations: paths.filter(p => p.flux !== null).map(p => ({
               x: p.reactions.length, y: p.name, xanchor: "left", xshift: 5, showarrow: false,
               text: (p.flux > 0 ? "+" : "") + short(p.flux),
               font: {size: 13, color: p.flux < 0 ? "#17388e" : "#8a2424"},
             }))};
  if (paths.some(path => path.covered)) {
    a.annotations.push({xref: "paper", yref: "paper", x: 0, y: -87 / (height - barTop - barBottom),
      xanchor: "left", showarrow: false, text: "* Informative DRFs covered by a higher-ranked pathway",
      font: {size: 12}});
  }
  if (!paths.length) {
    for (const layout of [a, b]) layout.annotations = [{xref: "paper", yref: "paper", x: .5, y: .5,
      showarrow: false, text: "No pathways meet the current filters"}];
  }
  return [[tracesA, a], [tracesB, b]];
}

function fill(value) {
  const normalized = (Math.max(-1, Math.min(1, value)) + 1) / 2;
  const j = Math.min(scale.length - 2, Math.floor(normalized * (scale.length - 1)));
  const fraction = normalized * (scale.length - 1) - j;
  const colors = [scale[j][1], scale[j + 1][1]].map(hex => hex.slice(1).match(/../g).map(s => parseInt(s, 16)));
  return `rgb(${colors[0].map((c, i) => Math.round(c + fraction * (colors[1][i] - c))).join(",")})`;
}

function cellHover(path, column, pairs) {
  const detail = pairs.map(pair =>
    `<b>${safe(pair.name)} [${safe(pair.id)}]</b> · ${column.linking ? "Linking" : "Candidate only"}` +
    `<br><i>C</i><sub><i>m</i>,<i>P</i></sub><sup>adj</sup> = ${exact(pair.scc)} · f<sub>glob</sub> = ${exact(pair.fglob)}` +
    `<br>T<sub>exp</sub> = ${exact(pair.exp)} · T<sub>ctrl</sub> = ${exact(pair.ctrl)}` +
    `<br>${pair.pass ? "Both thresholds pass" : "Context score"}` +
    (pair.shared ? ` · <b>Shared DRF</b> · ${safe(pair.support.join(", "))}` : "") +
    "<br><b>Turnover reactions by DRF</b>" +
    (Object.keys(pair.turnover_drfs).length ? Object.entries(pair.turnover_drfs).map(([category, reactions]) =>
      `<br>${safe(category)}: ${safe(reactions.join(", "))}`).join("") : " —") +
    (pair.original === path.name ? "" : `<br>Pathway member: ${safe(pair.original)}`));
  return `<b>${safe(path.name)}</b><br>` + detail.join("<br><br>");
}

function heatPlot(map, width, options) {
  const {columns, rows} = map;
  const title = "mc-DPFA: " +
    (options.linking ? "Linking-metabolite" : "Candidate-metabolite") + " redistribution map";
  if (!columns.length) return [[], {...baseLayout(title, width, 155, {l: 12, r: 12, t: 58, b: 12}),
    xaxis: {visible: false}, yaxis: {visible: false},
    annotations: [{xref: "paper", yref: "paper", x: .5, y: .5, text: "No metabolite scores meet the current filters", showarrow: false}]}];

  const x = [], y = [], hover = [], shapes = [], annotations = [];
  const gridLine = {color: "#fff", width: 1.5};
  for (let col = 1; col < columns.length; col++) {
    shapes.push({type: "line", x0: col - .5, x1: col - .5, y0: 0, y1: 1, yref: "paper",
                 line: gridLine, layer: "below"});
  }
  for (let row = 1; row < rows.length; row++) {
    shapes.push({type: "line", x0: 0, x1: 1, xref: "paper", y0: row - .5, y1: row - .5,
                 line: gridLine, layer: "below"});
  }
  const top = 76;
  const right = 110;
  const plotHeight = Math.max(39, rows.length * 33);
  const cellWidth = (width - pathwayMargin - right) / columns.length;
  const cellHeight = plotHeight / rows.length;
  const valueSize = Math.min(18, Math.floor(cellWidth / 3.2), Math.floor(cellHeight * .54));
  const metaboliteSize = Math.min(17, Math.floor(cellWidth / 3));
  const measure = element("png-canvas").getContext("2d");
  measure.font = `100px ${font.family}`;
  const fitValue = text => Math.min(valueSize, Math.floor(100 * (cellWidth - 8) / measure.measureText(text).width));
  const labels = columns.map(col => wrap(col.label.join(", "), 31));
  const longestLabel = Math.max(...labels.map(label => label.split("<br>").length));
  const bottom = Math.ceil(Math.max(226, 209 + 18 * (longestLabel - 1)) * metaboliteSize / 13);
  const height = top + plotHeight + bottom;
  const layout = {...baseLayout(title, width, height, {l: pathwayMargin, r: right, t: top, b: bottom}),
    xaxis: {fixedrange: true, range: [-.5, columns.length - .5], tickmode: "array",
            tickvals: columns.map((_, i) => i), ticktext: labels, tickangle: -55,
            tickfont: {size: metaboliteSize}, showgrid: false, zeroline: false},
    yaxis: {fixedrange: true, range: [rows.length - .5, -.5], tickmode: "array",
            tickvals: rows.map((_, i) => i), ticktext: rows.map(({path}) => wrap(path.name, 43)),
            tickfont: {size: 13}, showgrid: false, zeroline: false},
    plot_bgcolor: "#f5f7f8", shapes, annotations, hoverdistance: 65};
  const notes = new Set();
  for (const [row, {path, i}] of rows.entries()) {
    for (const [col, group] of columns.entries()) {
      if (!group.members[0].cells[i]) continue;
      const pairs = group.members.map(member => member.cells[i]);
      const value = pairs[0].scc;
      const passCount = pairs.filter(p => p.pass).length;
      const shared = pairs.some(p => p.shared);
      shapes.push({type: "rect", x0: col - .5, x1: col + .5, y0: row - .5, y1: row + .5,
                   fillcolor: fill(value), line: gridLine, layer: "below"});
      if (passCount) {
        const border = {type: "rect", x0: col - .45, x1: col + .45, y0: row - .42, y1: row + .42,
                        line: {color: "#fff", width: 2.4}, layer: "below"};
        shapes.push(border, {...border, line: {color: "#1d2730", width: 1,
                                             dash: passCount === pairs.length ? "solid" : "dot"}});
        if (passCount !== pairs.length) notes.add("† Some pass");
      }
      if (shared) notes.add("‡ Shared DRF support");
      const text = short(value) + (passCount && passCount < pairs.length ? "†" : "") + (shared ? "‡" : "");
      annotations.push({x: col, y: row, showarrow: false, captureevents: false, text,
        font: {size: fitValue(text), color: Math.abs(value) > .67 ? "#fff" : "#172430"}});
      x.push(col); y.push(row); hover.push(cellHover(path, group, pairs));
    }
  }

  const linkingColumns = columns.filter(col => col.linking).length;
  function block(start, end, text) {
    if (end > start) annotations.push({x: (start + end - 1) / 2, y: 1.03, yref: "paper",
      showarrow: false, text: `<b>${text}</b>`, yanchor: "bottom", font: {size: 13}});
  }
  if (!options.linking) {
    block(0, linkingColumns, "Linking");
    block(linkingColumns, columns.length, "Other candidates");
  }
  if (linkingColumns && linkingColumns < columns.length) {
    shapes.push({type: "line", x0: linkingColumns - .5, x1: linkingColumns - .5, y0: 0, y1: 1,
                 yref: "paper", line: {color: "#172430", width: 1.4, dash: "dash"}});
  }
  annotations.push({xref: "paper", yref: "paper", x: .5, y: -(bottom - 13) / plotHeight,
    text: ["Outline marks cells passing both thresholds", ...notes].join(" · "), showarrow: false,
    font: {size: 12}});
  // SVG rectangles, labels and scatter markers keep the heatmap vector in browser PDF.
  const traces = [
    {type: "scatter", mode: "markers", x, y, customdata: hover,
     marker: {color: "rgba(255,255,255,0.001)", size: 23}, showlegend: false,
     hovertemplate: "%{customdata}<extra></extra>"},
    {type: "scatter", mode: "markers", x: [-2, -2], y: [0, 0], hoverinfo: "skip", showlegend: false,
     marker: {size: 1, color: [-1, 1], colorscale: scale, cmin: -1, cmax: 1, showscale: true,
              colorbar: {title: {text: "<i>C</i><sub><i>m</i>,<i>P</i></sub><sup>adj</sup>"}, thickness: 13, len: 1, y: .5}}},
  ];
  return [traces, layout];
}

let renderQueue = Promise.resolve();
let requested = 0;
async function draw(plotly, options) {
  const paths = visiblePaths(options);
  const map = heatmapData(paths, options);
  const width = Math.max(1400, 432 + 35 * map.columns.length);
  const height = barTop + barBottom + Math.max(195, 33 * paths.length);
  const widthA = Math.round(width * .53);
  const graphs = [...barPlots(paths, widthA, width - widthA - 12, height, options.y), heatPlot(map, width, options)];
  await Promise.all(graphs.map(([traces, layout], i) => plotly.react(plots[i], traces, layout, config)));
  const totalHeight = height + 8 + graphs[2][1].height;
  element("figure").style.setProperty("--print-zoom", Math.min(1, 1030 / width, 725 / totalHeight));
  const median = data.median_cr == null ? "—" : data.median_cr.toFixed(4);
  status.textContent = `r-DPFA pathways: ${paths.length} · mc-DPFA pathways: ${map.rows.length} · Linking: ${map.linkingCount} · Metabolites shown: ${map.candidates} · Median Cᵣ (background): ${median}`;
  if (paths.some(path => path.covered)) status.textContent += " · * Nested pathway";
  element("figure").dataset.rendered = "true";
}

function requestRender() {
  const revision = ++requested;
  buttons.forEach(button => button.disabled = true);
  renderQueue = renderQueue.catch(() => {}).then(async () => {
    if (revision !== requested) return;
    try {
      await draw(await plotlyReady, state());
      if (revision === requested) buttons.forEach(button => button.disabled = false);
    } catch (error) {
      status.textContent = error.message;
      console.error(error);
    }
  });
}

function pngWithDpi(bytes, dpi) {
  // Canvas exports normally advertise 96 dpi. Replace its pHYs chunk with physical 300 dpi.
  const source = new Uint8Array(bytes);
  const view = new DataView(bytes);
  const chunk = new Uint8Array(21);
  const output = new DataView(chunk.buffer);
  output.setUint32(0, 9);
  chunk.set([112, 72, 89, 115], 4); // pHYs
  const pixelsPerMetre = Math.round(dpi / .0254);
  output.setUint32(8, pixelsPerMetre);
  output.setUint32(12, pixelsPerMetre);
  chunk[16] = 1;
  let crc = 0xffffffff;
  for (const b of chunk.subarray(4, 17)) {
    crc ^= b;
    for (let bit = 0; bit < 8; bit++) crc = (crc >>> 1) ^ ((crc & 1) ? 0xedb88320 : 0);
  }
  output.setUint32(17, crc ^ 0xffffffff);
  const parts = [source.subarray(0, 8)];
  for (let offset = 8; offset < source.length;) {
    const end = offset + 12 + view.getUint32(offset);
    const kind = String.fromCharCode(...source.subarray(offset + 4, offset + 8));
    if (kind !== "pHYs") parts.push(source.subarray(offset, end));
    if (kind === "IHDR") parts.push(chunk);
    offset = end;
  }
  return new Blob(parts, {type: "image/png"});
}

async function exportPNG() {
  await renderQueue;
  const plotly = await plotlyReady;
  const images = await Promise.all(plots.map(async plot => {
    const {width, height} = plot.layout;
    const url = await plotly.toImage(plot, {format: "png", width, height, scale: 3});
    return createImageBitmap(await (await fetch(url)).blob());
  }));
  const [a, b, c] = images;
  const canvas = element("png-canvas");
  canvas.width = c.width;
  canvas.height = Math.max(a.height, b.height) + 24 + c.height;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(a, 0, 0);
  ctx.drawImage(b, a.width + 36, 0);
  ctx.drawImage(c, 0, Math.max(a.height, b.height) + 24);
  images.forEach(image => image.close());
  const png = await new Promise(resolve => canvas.toBlob(resolve, "image/png"));
  if (!png) throw new Error("Could not export PNG");
  const url = URL.createObjectURL(pngWithDpi(await png.arrayBuffer(), 300));
  const link = document.createElement("a");
  link.download = `dpfa-${data.contrast.replace(/[^\p{L}\p{N}]+/gu, "-")}.png`;
  link.href = url;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 30000);
}

element("reset").addEventListener("click", () => { resetSettings(); requestRender(); });
element("controls").addEventListener("input", requestRender);
element("save-pdf").addEventListener("click", async () => { await renderQueue; window.print(); });
element("save-png").addEventListener("click", async () => {
  const button = element("save-png");
  button.disabled = true;
  try { await exportPNG(); }
  catch (error) { status.textContent = error.message; console.error(error); }
  finally { button.disabled = false; }
});
requestRender();
