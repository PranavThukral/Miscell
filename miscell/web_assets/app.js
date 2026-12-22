"use strict";
// All workbook-derived text goes through textContent, never innerHTML.

const $ = (id) => document.getElementById(id);
const make = (tag, text, className) => {
  const el = document.createElement(tag);
  if (text !== undefined && text !== null) el.textContent = String(text);
  if (className) el.className = className;
  return el;
};
let downloadUrl = null;
let latest = 0;
let selected = null;
let book = null; // {sheets, styles, notes}

const letters = (n) => (n > 26 ? letters(Math.floor((n - 1) / 26)) : "") + String.fromCharCode(65 + (n - 1) % 26);
const position = (address) => {
  const [, col, row] = /^([A-Z]+)(\d+)$/.exec(address);
  return [Number(row), [...col].reduce((n, c) => n * 26 + c.charCodeAt(0) - 64, 0)];
};

// --- plain words for the evidence -----------------------------------------------------------

const DOES = {"+": ["Adds", "add"], "-": ["Subtracts", "subtract"], "*": ["Multiplies", "multiply"], "/": ["Divides", "divide"]};

function explain(f) {
  const text = f.evidence.join("\n");
  let m = /sign '(.)' became '(.)'/.exec(text);
  if (m && DOES[m[1]] && DOES[m[2]]) return `${DOES[m[2]][0]} where its neighbors ${DOES[m[1]][1]}`;
  if (/^number .* instead of formula/m.test(text)) return "A typed number where a formula should be";
  m = /stops before ([A-Z]+\d+), next to the total/.exec(text);
  if (m) return `The total stops before ${m[1]}`;
  m = /\b([A-Z]+\d+) instead of ([A-Z]+\d+)/.exec(text);
  if (m) return `Uses ${m[1]} where the pattern says ${m[2]}`;
  if (/^expected /m.test(text)) return "Doesn't match the formulas around it";
  if (/^fixed number/m.test(text)) return "This number looks like it should be calculated";
  return "Something about this cell looks off";
}

/** The neighbors' formula, only when it is what triggered the flag. */
const pattern = (f) => (/^expected |^number .* instead of formula/m.test(f.evidence.join("\n")) ? f.neighbor_formula : null);

// --- status ---------------------------------------------------------------------------------

function clearResult() {
  latest++;
  $("results").hidden = true;
  $("start").hidden = false;
  document.body.classList.remove("busy");
  for (const id of ["again", "download"]) $(id).hidden = true;
  $("title").textContent = "";
  $("findings").replaceChildren();
  $("unsupported").replaceChildren();
  $("download").removeAttribute("href");
  if (downloadUrl) URL.revokeObjectURL(downloadUrl);
  downloadUrl = null;
  book = null;
}

function show(message, isError) {
  $("status").textContent = message;
  $("status").className = isError ? "error" : "";
}

// --- the sheet ------------------------------------------------------------------------------

function drawSheet(index) {
  const sheet = book.sheets[index];
  book.current = index;
  const marks = new Map(book.notes.filter((n) => n.sheet === sheet.name).map((n) => [n.address, n]));
  const grid = $("grid"), box = $("scroll");
  // Empty columns and rows out to the edge, so it still reads as a sheet.
  const widths = [...sheet.widths];
  for (let room = box.clientWidth - 44 - widths.reduce((a, b) => a + b, 0); room > 0; room -= 84) widths.push(84);
  const rows = [...sheet.rows], end = rows.length ? rows.at(-1)[0] : 0;
  for (let i = rows.length; i * 29 < box.clientHeight; i++) rows.push([end + i - sheet.rows.length + 1, []]);
  grid.replaceChildren();
  const cols = make("colgroup");
  const add = (w) => { const c = make("col"); c.style.width = w + "px"; cols.append(c); };
  add(44);
  widths.forEach(add);
  grid.style.width = 44 + widths.reduce((a, b) => a + b, 0) + "px";
  const head = make("thead"), top = make("tr");
  top.append(make("th"));
  widths.forEach((_, i) => top.append(make("th", letters(i + 1))));
  head.append(top);
  const body = make("tbody");
  let previous = 0;
  for (const [r, cells] of rows) {
    if (r > previous + 1) {
      const gap = make("tr", null, "gap"), td = make("td", `${r - previous - 1} rows not shown`);
      gap.append(make("th"), td);
      td.colSpan = widths.length;
      body.append(gap);
    }
    previous = r;
    const row = make("tr"), found = new Map(cells.map((c) => [c[0], c]));
    row.append(make("th", r));
    for (let c = 1; c <= widths.length; c++) {
      const [, text, formula, style] = found.get(c) ?? [c, "", null, null];
      const td = make("td", text), look = book.styles[style] ?? {}, address = letters(c) + r;
      td.dataset.cell = address;
      td.dataset.formula = formula ?? text;
      if (look.fill) td.style.backgroundColor = look.fill;
      if (look.color) td.style.color = look.color;
      if (look.bold) td.style.fontWeight = 700;
      if (look.italic) td.style.fontStyle = "italic";
      if (look.large) td.style.fontSize = "24px";
      if (look.align) td.style.textAlign = look.align;
      if (found.get(c + 1)?.[1]) td.className = "clip"; // long text spills only into empty cells
      if (marks.has(address)) td.classList.add("flag");
      row.append(td);
    }
    body.append(row);
  }
  grid.append(cols, head, body);
  $("ring").removeAttribute("d");
  for (const tab of $("tabs").children) tab.setAttribute("aria-selected", tab.dataset.index === String(index));
}

/** A pen loop that overshoots its start. The address seeds the wobble, so a cell keeps its ring. */
function loop(x, y, rx, ry, seed) {
  let n = seed;
  const rand = () => ((n = (n * 16807) % 2147483647) / 2147483647 - 0.5);
  const points = [];
  for (let i = 0; i <= 27; i++) {
    const a = -2.4 + (i / 24) * 2 * Math.PI, k = 1 + 0.004 * i + 0.05 * Math.sin(i * 0.8 + seed);
    points.push([x + rx * k * Math.cos(a) + rand() * 2.4, y + ry * k * Math.sin(a) + rand() * 2.4]);
  }
  let d = `M${points[0].map((v) => v.toFixed(1))}`;
  for (let i = 1; i < points.length - 1; i++) {
    const [p, q] = [points[i], points[i + 1]];
    d += `Q${p.map((v) => v.toFixed(1))} ${((p[0] + q[0]) / 2).toFixed(1)},${((p[1] + q[1]) / 2).toFixed(1)}`;
  }
  return d;
}

function select(address, note) {
  for (const el of document.querySelectorAll("#grid .on")) el.classList.remove("on");
  const td = $("grid").querySelector(`[data-cell="${address}"]`);
  $("where").textContent = address;
  $("formula").textContent = td?.dataset.formula ?? note?.observed ?? "";
  const ring = $("ring");
  ring.removeAttribute("d");
  ring.classList.remove("draw");
  if (!td) return;
  const [r, c] = position(address);
  td.classList.add("on");
  td.parentElement.firstChild.classList.add("on");
  $("grid").tHead.rows[0].cells[c].classList.add("on");
  if (!note) return;
  const box = $("scroll");
  const left = td.offsetLeft, topEdge = td.offsetTop;
  box.scrollTo({
    left: Math.max(0, left + td.offsetWidth + 60 - box.clientWidth),
    top: Math.max(0, topEdge - box.clientHeight * 0.45),
  });
  $("ink").setAttribute("width", $("grid").offsetWidth);
  $("ink").setAttribute("height", $("grid").offsetHeight);
  ring.setAttribute("d", loop(
    left + td.offsetWidth / 2, topEdge + td.offsetHeight / 2, td.offsetWidth / 2 + 11, td.offsetHeight / 2 + 9, r * 131 + c * 17 + 5,
  ));
  void ring.getBoundingClientRect(); // restart the stroke
  ring.classList.add("draw");
}

// --- margin notes ---------------------------------------------------------------------------

function open(note) {
  const index = book.sheets.findIndex((s) => s.name === note.sheet);
  if (index >= 0 && index !== book.current) drawSheet(index);
  for (const other of book.notes) {
    const on = other === note;
    other.item.classList.toggle("on", on);
    other.item.firstChild.setAttribute("aria-expanded", on);
    other.item.lastChild.hidden = !on;
  }
  select(note.address, note);
  note.item.scrollIntoView({block: "nearest"});
}

function noteItem(note) {
  const li = make("li"), button = make("button", null, "note");
  li.dataset.source = note.source;
  button.type = "button";
  button.append(make("strong", note.headline), make("span", `${note.sheet}!${note.address}`));
  button.addEventListener("click", () => open(note));
  const more = make("div", null, "more"), list = make("dl");
  const pair = (name, value) => value !== null && value !== undefined && list.append(make("dt", name), make("dd", value));
  pair("Now", note.observed);
  pair(note.source === "operator" ? "Suggested" : "Neighbors", note.suggestion);
  if (list.children.length) more.append(list);
  const why = make("details"), lines = make("ul");
  why.append(make("summary", "Why it was flagged"));
  for (const line of note.evidence) lines.append(make("li", line));
  lines.append(make("li", note.scoring));
  if (note.dependents) lines.append(make("li", `${note.dependents} other ${note.dependents === 1 ? "cell depends" : "cells depend"} on it`));
  why.append(lines);
  more.append(why);
  more.hidden = true;
  li.append(button, more);
  note.item = li;
  return li;
}

function notesFrom(result) {
  const notes = result.findings.map((f) => ({
    ...f,
    source: "cell",
    headline: explain(f),
    suggestion: pattern(f),
    evidence: f.evidence.length ? f.evidence : ["No single rule explains it. The combination of clues is unusual."],
    scoring: `Score ${f.score.toFixed(3)}, cutoff of ${result.threshold.toFixed(4)}`,
  }));
  for (const f of result.operator?.findings ?? []) {
    notes.push({
      ...f,
      source: "operator",
      headline: `Should this ${DOES[f.proposed_operator]?.[1] ?? `use ${f.proposed_operator}`}?`,
      suggestion: f.proposed_formula,
      evidence: [f.reason],
      scoring: `Sign score ${f.score.toFixed(3)}, cutoff of ${result.operator.threshold.toFixed(4)}`,
    });
  }
  const order = new Map(result.view.sheets.map((s, i) => [s.name, i]));
  return notes.sort((a, b) => {
    const [r, c] = position(a.address), [u, v] = position(b.address);
    return order.get(a.sheet) - order.get(b.sheet) || r - u || c - v;
  });
}

function render(name, result) {
  const notes = notesFrom(result);
  const flagged = new Set(notes.map((n) => `${n.sheet}!${n.address}`));
  book = {...result.view, notes, current: -1};
  $("title").textContent = name;
  $("count").textContent = flagged.size === 0 ? "Nothing looks wrong" : `${flagged.size} ${flagged.size === 1 ? "cell" : "cells"} to check`;
  $("summary").textContent = flagged.size === 0
    ? `Checked ${result.scored} cells. A mistake copied down a whole column can still slip through.`
    : `Out of ${result.scored} checked. A circle is a reason to look, not proof.`;
  $("findings").replaceChildren(...notes.map(noteItem));

  const tabs = $("tabs");
  tabs.replaceChildren(...book.sheets.map((s, i) => {
    const tab = make("button", s.name), n = [...flagged].filter((k) => k.startsWith(s.name + "!")).length;
    tab.type = "button";
    tab.role = "tab";
    tab.dataset.index = i;
    if (s.tab) tab.style.setProperty("--tab", s.tab);
    if (n) tab.append(make("b", n));
    tab.addEventListener("click", () => {
      const first = notes.find((note) => note.sheet === s.name);
      if (first) open(first);
      else { drawSheet(i); select("A1"); }
    });
    return tab;
  }));

  const operator = result.operator;
  $("operator-summary").hidden = !operator;
  if (operator) {
    const {runs, cells} = operator.coverage;
    $("operator-summary").textContent = runs
      ? `Checked ${cells} cells in ${runs} copied ${runs === 1 ? "run" : "runs"} for a wrong sign.`
      : "No formula is copied three or more times here, so signs weren't checked.";
  }
  $("skipped").hidden = result.unsupported.length === 0;
  $("skipped").firstElementChild.textContent = `${result.unsupported.length} ${result.unsupported.length === 1 ? "cell" : "cells"} couldn't be checked`;
  $("unsupported").replaceChildren(...result.unsupported.map((u) => make("li", `${u.sheet}!${u.address}: ${u.reason.join("; ")}`)));

  const bytes = Uint8Array.from(atob(result.review), (c) => c.charCodeAt(0));
  downloadUrl = URL.createObjectURL(new Blob([bytes], {
    type: "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
  }));
  $("download").href = downloadUrl;
  $("download").download = name.replace(/\.xlsx$/i, "") + ".review.xlsx";
  for (const id of ["again", "download"]) $(id).hidden = false;
  document.body.classList.add("busy");
  $("start").hidden = true;
  $("results").hidden = false;
  if (notes.length) open(notes[0]);
  else { drawSheet(0); select("A1"); }
}

$("grid").addEventListener("click", (e) => {
  const td = e.target.closest("[data-cell]");
  if (!td) return;
  const note = book.notes.find((n) => n.sheet === book.sheets[book.current].name && n.address === td.dataset.cell);
  if (note) open(note);
  else select(td.dataset.cell);
});

// --- running a check ------------------------------------------------------------------------

async function run(name, url, file) {
  selected = {name, url, file};
  clearResult();
  const id = latest;
  const headers = {};
  if (!$("profiles").hidden) headers["X-Miscell-Profile"] = $("profile").value;
  if (file) headers["Content-Type"] = "application/octet-stream";
  show(`Checking ${name}…`, false);
  try {
    const response = await fetch(url, {method: "POST", headers, body: file});
    const data = await response.json();
    if (id !== latest) return;
    if (!response.ok) throw new Error(data.error || `Request failed (${response.status})`);
    show("", false);
    render(name, data);
  } catch (e) {
    if (id === latest) show(e.message, true);
  }
}

function upload(file) {
  if (!file) return;
  selected = null;
  clearResult();
  if (!/\.xlsx$/i.test(file.name)) return show("That isn't an .xlsx file. Save it as .xlsx and try again.", true);
  if (file.size > 20 * 1024 * 1024) return show("That file is over 20 MB.", true);
  run(file.name, "/audit", file);
}

$("file").addEventListener("change", (e) => {
  upload(e.target.files[0]);
  e.target.value = "";
});
for (const [key, name] of Object.entries({budget: "HackathonBudget", one: "OneError", repeated: "RepeatedError", sample: "Campus"})) {
  $(key).addEventListener("click", () => run(name + ".xlsx", "/audit/" + key));
}
$("again").addEventListener("click", () => {
  selected = null;
  clearResult();
  show("", false);
});

const CHECKS = {
  cell: "Compares each cell with the ones around it.",
  graph: "Also follows formulas to the cells they use.",
  operator: "Also guesses the + − × ÷ in formulas copied three or more times.",
};
$("description").textContent = CHECKS.cell;
$("profile").addEventListener("change", () => {
  $("description").textContent = CHECKS[$("profile").value];
  if (selected) run(selected.name, selected.url, selected.file);
});

const drop = $("drop");
drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
drop.addEventListener("dragleave", (e) => { if (!drop.contains(e.relatedTarget)) drop.classList.remove("over"); });
drop.addEventListener("drop", (e) => {
  e.preventDefault();
  drop.classList.remove("over");
  upload(e.dataTransfer.files[0]);
});

for (let i = 1; i <= 40; i++) {
  $("letters").append(make("span", letters(i)));
  $("numbers").append(make("span", i));
}
