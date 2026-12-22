// Static workbook decoding for miscell.bulk. The parent verifies the parser.
// argv: parser, cache dir, max cells. One JSON request per stdin line, one reply per stdout line.
import { pathToFileURL } from 'node:url';
import { readFileSync, writeFileSync, renameSync, mkdirSync, existsSync, unlinkSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { gzipSync } from 'node:zlib';
import { createInterface } from 'node:readline';
import { join } from 'node:path';
const XLSX = await import(pathToFileURL(process.argv[2]).href);
const cache = process.argv[3];
const maxCells = Number(process.argv[4]);
const OPTS = {
  type: 'buffer', dense: true, cellFormula: true, cellText: false, cellHTML: false,
  cellNF: false, cellStyles: false, cellDates: false, bookVBA: false, bookFiles: false,
  sheetStubs: true // keeps formulas saved without cached values (non-Excel writers)
};

class Skip extends Error {}

function decode(path) {
  const book = XLSX.read(readFileSync(path), OPTS);
  const cells = [], formulas = [];
  book.SheetNames.forEach((sheet, i) => {
    const data = (book.Sheets[sheet] || {})['!data'];
    if (!data) return;
    for (let r = 0; r < data.length; r++) {
      const row = data[r];
      if (!row) continue;
      for (let c = 0; c < row.length; c++) {
        const cell = row[c];
        if (!cell || (cell.t === 'z' && !cell.f)) continue;
        // Same value encoding as biff.mjs, so books match the benchmark decoder.
        let v = cell.v;
        if (cell.f) v = '=' + cell.f;
        else if (cell.t === 'e') v = '#ERROR!';
        else if (typeof v === 'string' && v.startsWith('=')) v = "'" + v;
        if (v === undefined || v === null || v === '') continue;
        if (typeof v === 'number' && !Number.isFinite(v)) continue;
        if (typeof v === 'object') v = String(v);
        const addr = XLSX.utils.encode_cell({ r, c });
        cells.push([sheet, addr, v]);
        if (cell.f) formulas.push([i, addr, v]);
        if (cells.length > maxCells) throw new Skip('too_many_cells');
      }
    }
  });
  if (!formulas.length) return { ok: true, cells: cells.length, formulas: [] };
  const text = JSON.stringify({ sheets: book.SheetNames, cells });
  const id = createHash('sha256').update(text).digest('hex');
  const rel = `books/${id.slice(0, 2)}/${id}.json.gz`;
  const target = join(cache, rel);
  if (!existsSync(target)) {
    mkdirSync(join(cache, 'books', id.slice(0, 2)), { recursive: true });
    const tmp = `${target}.${process.pid}.tmp`;
    writeFileSync(tmp, gzipSync(text));
    try { renameSync(tmp, target); } catch (e) {
      try { unlinkSync(tmp); } catch {}
      if (!existsSync(target)) throw e;
    }
  }
  return { ok: true, id, path: rel, cells: cells.length, formulas };
}

for await (const line of createInterface({ input: process.stdin, crlfDelay: Infinity })) {
  if (!line.trim()) continue;
  let reply;
  try {
    reply = decode(JSON.parse(line).path);
  } catch (e) {
    const message = String((e && e.message) || e).slice(0, 300);
    const status = e instanceof Skip ? message
      : /password|encrypt/i.test(message) ? 'encrypted' : 'error';
    reply = { ok: false, status, detail: message };
  }
  process.stdout.write(JSON.stringify(reply) + '\n');
}
