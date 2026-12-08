// The key a second loaded file with the same name is given (`notes (2).md`,
// or `notes.md (2)` from before keys were per file) is internal: people see
// the file's own name, for the key and the keys derived from it
// (`notes (2).md@0`, `box (2).zip::a.txt`, `journal (2)-2024.json`).
// The engine's twin is `display_file_id` (rag_enricher.py).
let renames = [];

// Fed by the vault inputs list: each loaded file's key and real name.
export function setVaultInputs(rows) {
  renames = (Array.isArray(rows) ? rows : []).flatMap((r) => {
    const key = (r?.file_key || "").replace(/^file-/, "");
    const name = r?.name || "";
    return key && name && key !== name ? [{ key, name }] : [];
  });
}

// A Day One year's key, as the engine derives it from a file's key.
function yearKey(key, year) {
  const dot = key.lastIndexOf(".");
  return dot < 0 ? `${key}-${year}` : `${key.slice(0, dot)}-${year}${key.slice(dot)}`;
}

export function displayFileId(id) {
  if (typeof id !== "string") return id;
  const at = id.match(/@\d+$/);
  const fid = at ? id.slice(0, at.index) : id;
  const tail = at ? at[0] : "";
  for (const { key, name } of renames) {
    if (fid === key || fid.startsWith(`${key}::`)) {
      return name + fid.slice(key.length) + tail;
    }
    // Day One journals, the only files split by year, are JSON.
    if (!/\.json$/i.test(name)) continue;
    const [head, end] = yearKey(key, "\u0000").split("\u0000");
    const year = fid.startsWith(head) && fid.endsWith(end)
      && fid.slice(head.length, fid.length - end.length);
    if (year && /^(\d+|undated)$/.test(year)) return yearKey(name, year) + tail;
  }
  return id;
}
