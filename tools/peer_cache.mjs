// Only the pinned external study archive enters this static decoder.
import { pathToFileURL } from "node:url";
import { readFileSync } from "node:fs";
const XLSX = await import(pathToFileURL(process.argv[2]).href);
for (const [id, bytes] of JSON.parse(readFileSync(0, "utf8"))) {
  const wb = XLSX.read(Buffer.from(bytes,"base64"), {
    type:"buffer", cellFormula:true,cellText:false,cellHTML:false
  });
  const rows = [];
  for (const sheet of wb.SheetNames) {
    for (const [addr,cell] of Object.entries(wb.Sheets[sheet])) {
      if (addr.startsWith("!") || cell.t !== "n" || !Number.isFinite(cell.v)) continue;
      rows.push([sheet,addr,cell.v]);
    }
  }
  const names = (wb.Workbook?.Names ?? []).filter(n=>n.Sheet==null && n.Ref).map(n=>[n.Name,n.Ref]);
  process.stdout.write(JSON.stringify([id,rows,names]) + "\n");
}
