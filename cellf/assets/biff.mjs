// Static BIFF decoding only. The parent verifies both the archive and the parser.
import { pathToFileURL } from 'node:url';
import { readFileSync } from 'node:fs';
const XLSX = await import(pathToFileURL(process.argv[2]).href);
const files = JSON.parse(readFileSync(0, 'utf8'));
for (const [name, encoded] of files) {
  const book = XLSX.read(Buffer.from(encoded, 'base64'), {
    type: 'buffer', cellFormula: true, cellText: false, cellHTML: false
  });
  const cells = [];
  for (const sheet of book.SheetNames) {
    for (const [addr,cell] of Object.entries(book.Sheets[sheet])) {
      if (addr.startsWith('!')) continue;
      let v = cell.v;
      if (cell.f) v = '=' + cell.f;
      else if (cell.t === 'e') v = '#ERROR!';
      else if (typeof v === 'string' && v.startsWith('=')) v = "'" + v;
      if (v !== undefined && v !== null && v !== '') cells.push([sheet,addr,v]);
    }
  }
  process.stdout.write(JSON.stringify([name, book.SheetNames, cells]) + '\n');
}
