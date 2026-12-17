"use strict";
// All workbook-derived text goes through textContent, never innerHTML.

const $ = (id) => document.getElementById(id);
let downloadUrl = null;
let latest = 0;

function clearResult() {
  latest++;
  $("results").hidden = true;
  $("findings").replaceChildren();
  $("operator").hidden = true;
  $("operator-findings").replaceChildren();
  $("unsupported").replaceChildren();
  $("download").removeAttribute("href");
  if (downloadUrl) URL.revokeObjectURL(downloadUrl);
  downloadUrl = null;
}

function show(message, isError) {
  $("status").textContent = message;
  $("status").className = isError ? "error" : "";
}

function cell(row, text, code) {
  const td = document.createElement("td");
  td.textContent = text === null || text === undefined ? "" : String(text);
  if (code) td.className = "code";
  row.appendChild(td);
}

function render(name, result) {
  $("title").textContent = name;
  $("summary").textContent =
    `${result.scored} of ${result.candidates} candidate cells scored, ` +
    `${result.findings.length} flagged at anomaly score ≥ ${result.threshold.toFixed(4)}.`;

  const body = $("findings");
  body.replaceChildren();
  for (const f of result.findings) {
    const row = document.createElement("tr");
    cell(row, `${f.sheet}!${f.address}`);
    cell(row, f.score.toFixed(4));
    cell(row, f.evidence.join("\n") || "High anomaly score without a specific rule match.");
    cell(row, f.observed, true);
    cell(row, f.neighbor_formula, true);
    cell(row, f.dependents);
    body.appendChild(row);
  }
  if (!result.findings.length) {
    const row = document.createElement("tr");
    cell(row, "No cells flagged.");
    body.appendChild(row);
  }

  renderOperator(result.operator);

  const list = $("unsupported");
  list.replaceChildren();
  for (const u of result.unsupported) {
    const li = document.createElement("li");
    li.textContent = `${u.sheet}!${u.address}: ${u.reason.join("; ")}`;
    list.appendChild(li);
  }
  $("unsupported-none").hidden = result.unsupported.length > 0;

  const bytes = Uint8Array.from(atob(result.review), (c) => c.charCodeAt(0));
  downloadUrl = URL.createObjectURL(new Blob([bytes], {
    type: "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
  }));
  $("download").href = downloadUrl;
  $("download").download = name.replace(/\.xlsx$/i, "") + ".review.xlsx";
  $("results").hidden = false;
}

function renderOperator(operator) {
  if (!operator) return;
  const {runs, cells, formulas} = operator.coverage;
  $("operator-summary").textContent = runs
    ? `Checked ${cells} cells in ${runs} copied ${runs === 1 ? "run" : "runs"}. ` +
      `Flagged ${operator.findings.length} cells at a score of ${operator.threshold.toFixed(4)} or higher.`
    : `Found ${formulas} supported arithmetic formulas. None formed a run of three or more copies ` +
      "using the same operator, so the operator network did not score any cells.";
  const body = $("operator-findings");
  body.replaceChildren();
  for (const f of operator.findings) {
    const row = document.createElement("tr");
    cell(row, `${f.sheet}!${f.address}`);
    cell(row, f.score.toFixed(4));
    cell(row, f.reason);
    cell(row, f.observed, true);
    cell(row, `${f.observed_operator} → ${f.proposed_operator}`);
    cell(row, f.proposed_formula, true);
    cell(row, f.base_score === null ? "Not scored" :
      f.base_score.toFixed(4) + (f.base_flagged ? " (also flagged)" : ""));
    body.appendChild(row);
  }
  if (!operator.findings.length) {
    const row = document.createElement("tr");
    cell(row, runs ? "No copied runs flagged." : "No eligible runs.");
    body.appendChild(row);
  }
  $("operator").hidden = false;
}

async function run(name, request) {
  clearResult();
  const id = latest;
  show(`Auditing ${name}…`, false);
  try {
    const response = await request;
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
  clearResult();
  if (!/\.xlsx$/i.test(file.name)) return show("Choose an .xlsx file.", true);
  if (file.size > 20 * 1024 * 1024) return show("Workbook is larger than 20 MB.", true);
  run(file.name, fetch("/audit", {
    method: "POST",
    headers: { "Content-Type": "application/octet-stream" },
    body: file,
  }));
}

$("file").addEventListener("change", (e) => {
  upload(e.target.files[0]);
  e.target.value = "";
});
$("sample").addEventListener("click", () =>
  run("Campus.xlsx", fetch("/audit/sample", { method: "POST" })));

const drop = $("drop");
drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", (e) => {
  e.preventDefault();
  drop.classList.remove("over");
  upload(e.dataTransfer.files[0]);
});
