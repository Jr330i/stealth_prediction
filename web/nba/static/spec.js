/**
 * Fetch docs/NBA_PROBLEM_STATEMENT.md via API and render a readable article (subset Markdown).
 */
const API_MD = "/api/nba/problem-statement.md";

function escapeHtml(s) {
  return s
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

/** Inline **bold** and `code` after escaping. */
function inlineFormat(s) {
  let out = escapeHtml(s);
  out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  out = out.replace(/`([^`]+)`/g, "<code>$1</code>");
  return out;
}

function parseTableRow(line) {
  const cells = line.split("|").map((c) => c.trim());
  if (cells.length && cells[0] === "") cells.shift();
  if (cells.length && cells[cells.length - 1] === "") cells.pop();
  return cells;
}

function isTableSep(line) {
  const t = line.trim();
  if (!t.includes("|")) return false;
  const parts = parseTableRow(line);
  return parts.every((p) => /^-+:?$|^-+$|:?-+:?$/.test(p.replace(/\s/g, "")));
}

function renderMarkdown(md) {
  const lines = md.replace(/\r\n/g, "\n").split("\n");
  const chunks = [];
  let i = 0;
  let inCode = false;
  const codeBuf = [];

  function flushCode() {
    if (!codeBuf.length) return;
    const text = codeBuf.join("\n");
    codeBuf.length = 0;
    chunks.push(`<pre><code>${escapeHtml(text)}</code></pre>`);
  }

  while (i < lines.length) {
    const line = lines[i];

    if (line.trim().startsWith("```")) {
      if (inCode) {
        inCode = false;
        flushCode();
      } else {
        inCode = true;
      }
      i += 1;
      continue;
    }

    if (inCode) {
      codeBuf.push(line);
      i += 1;
      continue;
    }

    if (line.trim() === "---") {
      chunks.push("<hr />");
      i += 1;
      continue;
    }

    const hMatch = /^(#{1,4})\s+(.+)$/.exec(line);
    if (hMatch) {
      const level = hMatch[1].length;
      const text = inlineFormat(hMatch[2].trim());
      chunks.push(`<h${level}>${text}</h${level}>`);
      i += 1;
      continue;
    }

    if (line.trim().startsWith("|") && lines[i + 1] != null && isTableSep(lines[i + 1])) {
      const headerCells = parseTableRow(line);
      i += 2;
      const bodyRows = [];
      while (i < lines.length && lines[i].trim().startsWith("|")) {
        bodyRows.push(parseTableRow(lines[i]));
        i += 1;
      }
      let html = "<table><thead><tr>";
      for (const c of headerCells) {
        html += `<th>${inlineFormat(c)}</th>`;
      }
      html += "</tr></thead><tbody>";
      for (const row of bodyRows) {
        html += "<tr>";
        for (let j = 0; j < row.length; j += 1) {
          html += `<td>${inlineFormat(row[j] || "")}</td>`;
        }
        html += "</tr>";
      }
      html += "</tbody></table>";
      chunks.push(html);
      continue;
    }

    if (/^\s*[-*]\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) {
        items.push(lines[i].replace(/^\s*[-*]\s+/, ""));
        i += 1;
      }
      chunks.push(`<ul>${items.map((t) => `<li>${inlineFormat(t)}</li>`).join("")}</ul>`);
      continue;
    }

    if (line.trim() === "") {
      i += 1;
      continue;
    }

    const para = [];
    while (i < lines.length && lines[i].trim() !== "" && !lines[i].trim().startsWith("```")) {
      const L = lines[i];
      if (/^(#{1,4})\s/.test(L) || L.trim() === "---") break;
      if (/^\s*[-*]\s+/.test(L)) break;
      if (L.trim().startsWith("|") && lines[i + 1] != null && isTableSep(lines[i + 1])) break;
      para.push(L);
      i += 1;
    }
    if (para.length) {
      chunks.push(`<p>${inlineFormat(para.join(" "))}</p>`);
    }
  }

  if (inCode && codeBuf.length) flushCode();

  return chunks.join("\n");
}

async function load() {
  const mount = document.getElementById("spec-content");
  const err = document.getElementById("spec-error");
  if (!mount) return;

  try {
    const res = await fetch(API_MD);
    if (!res.ok) throw new Error(String(res.status));
    const text = await res.text();
    mount.classList.remove("spec-loading");
    mount.innerHTML = renderMarkdown(text);
    if (err) err.hidden = true;
  } catch (e) {
    mount.innerHTML = "";
    if (err) {
      err.hidden = false;
      err.textContent = `Could not load specification (${e.message || e}).`;
    }
  }
}

load();
