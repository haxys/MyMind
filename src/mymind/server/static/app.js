"use strict";
// MyMind web UI. Everything is set with textContent: notes are shown as text, never as HTML.

const $ = (id) => document.getElementById(id);
const SECTIONS = ["login", "ask", "notes", "note", "devices", "settings"];
let open = null; // the note being edited: {path, title, version, base} (version null for a new note; base: its text then)
let deleted = null; // the note just deleted, for "Undo": {path, title, restore}

async function api(method, url, body) {
  const res = await fetch(url, {
    method,
    credentials: "same-origin",
    headers: { "X-MyMind": "1", ...(body ? { "Content-Type": "application/json" } : {}) },
    body: body ? JSON.stringify(body) : undefined,
  });
  const data = await res.json().catch(() => ({}));
  if (res.status === 401) { show("login"); throw new Error("Please pair this browser."); }
  if (!res.ok) throw new Error(data.detail || `${res.status} ${res.statusText}`);
  return data;
}

function show(name) {
  for (const s of SECTIONS) $(s).hidden = s !== name;
  $("tabs").hidden = name === "login";
  for (const b of $("tabs").querySelectorAll("button")) {
    b.classList.toggle("on", b.dataset.tab === name || (name === "note" && b.dataset.tab === "notes"));
  }
}

function fail(err) { $("error").textContent = err.message; $("error").hidden = false; }
function ok() { $("error").hidden = true; }
const run = (fn) => async (...args) => { try { ok(); await fn(...args); } catch (e) { fail(e); } };

function el(tag, text, cls) {
  const e = document.createElement(tag);
  if (text !== undefined) e.textContent = text;
  if (cls) e.className = cls;
  return e;
}

function link(text, onClick) { const a = el("a", text); a.href = "#"; a.addEventListener("click", (e) => { e.preventDefault(); run(onClick)(); }); return a; }
function when(n) { return (n.occurred || n.created || "").slice(0, 10); }

// ------------------------------------------------------------ status and login
async function showStatus() {
  const s = await api("GET", "/api/status");
  const total = Object.values(s.notes).reduce((a, b) => a + b, 0);
  $("who").textContent = `${s.device} · ${total} notes`;
  $("status").textContent = `Speech ${s.stt} / ${s.tts} · model ${s.llm} · search ${s.embedding}`
    + (s.degraded.length ? ` · ⚠ ${s.degraded.join("; ")}` : "");
  $("backup-warning").textContent = s.backup.due ? `⚠ ${s.backup.advice}` : "";
  $("backup-warning").hidden = !s.backup.due;
}

async function start() {
  try {
    await showStatus();
    show("ask");
  } catch (e) { if (!$("login").hidden) ok(); else fail(e); }
}

$("login-form").addEventListener("submit", run(async (e) => {
  e.preventDefault();
  const f = new FormData(e.target);
  await api("POST", "/api/login", { code: f.get("code"), device: f.get("device") });
  e.target.reset();
  await start();
}));

for (const b of $("tabs").querySelectorAll("button")) {
  b.addEventListener("click", run(async () => {
    if (b.dataset.tab === "me") { await openNote((await api("POST", "/api/me")).path); return; }
    show(b.dataset.tab);
    if (b.dataset.tab === "notes") await search();
    if (b.dataset.tab === "devices") await listDevices();
    if (b.dataset.tab === "settings") await showSettings();
  }));
}

// ------------------------------------------------------------ ask / say
$("ask-form").addEventListener("submit", run(async (e) => {
  e.preventDefault();
  const input = e.target.elements.text;
  $("reply").textContent = "…";
  $("matches").replaceChildren();
  const r = await api("POST", "/api/text", { text: input.value });
  $("reply").textContent = r.reply;
  for (const m of r.matches) {
    const li = el("li");
    li.append(link(m.title, () => openNote(m.path)));
    const score = m.similarity == null ? "" : `${Math.round(m.similarity * 100)}% · `;
    li.append(el("span", `${score}${m.date || ""} · ${m.found_by}`, "meta"));
    $("matches").append(li);
  }
  input.value = "";
}));

// ------------------------------------------------------------ notes
async function search() {
  const f = new FormData($("search-form"));
  const params = new URLSearchParams();
  if (f.get("q")) params.set("q", f.get("q"));
  if (f.get("type")) params.set("type", f.get("type"));
  const r = await api("GET", `/api/notes?${params}`);
  const list = $("note-list");
  list.replaceChildren();
  if (!r.notes.length) list.append(el("li", "Nothing found.", "quiet"));
  for (const n of r.notes) {
    const li = el("li");
    li.append(link(n.title || n.path, () => openNote(n.path)));
    li.append(el("span", [n.type, when(n)].filter(Boolean).join(" · "), "meta"));
    if (n.snippet || n.summary) li.append(el("div", n.snippet || n.summary, "quiet"));
    list.append(li);
  }
}
$("search-form").addEventListener("submit", run(async (e) => { e.preventDefault(); await search(); }));

// A small markdown renderer that only ever creates text nodes: notes can't inject HTML or scripts.
const INLINE = /\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|([^\]]*))?\]\]|\*\*(.+?)\*\*|`([^`]+)`|\*([^*\s][^*]*)\*|(https?:\/\/[^\s)<>]+)/g;

function inline(text, links) {
  const frag = document.createDocumentFragment();
  let last = 0;
  for (const m of text.matchAll(INLINE)) {
    frag.append(text.slice(last, m.index));
    last = m.index + m[0].length;
    if (m[1] !== undefined) frag.append(wikilink(m[1].trim(), (m[2] || m[1]).trim(), links));
    else if (m[3] !== undefined) frag.append(el("strong", m[3]));
    else if (m[4] !== undefined) frag.append(el("code", m[4]));
    else if (m[5] !== undefined) frag.append(el("em", m[5]));
    else { const a = el("a", m[6]); a.href = m[6]; a.rel = "noopener noreferrer"; a.target = "_blank"; frag.append(a); }
  }
  frag.append(text.slice(last));
  return frag;
}

function wikilink(target, shown, links) {
  const path = links[target.toLowerCase()];
  if (!path) { const s = el("span", shown, "missing"); s.title = "No note yet"; return s; }
  const a = link(shown, () => openNote(path));
  a.className = "wikilink";
  return a;
}

function render(body, links) {
  const out = document.createDocumentFragment();
  let para = [], list = null, quote = null, code = null;
  const flush = () => {
    if (para.length) { const p = el("p"); p.append(inline(para.join(" "), links)); (quote || out).append(p); para = []; }
  };
  const close = () => { flush(); list = null; if (quote) { out.append(quote); quote = null; } };
  for (const line of body.split("\n")) {
    if (code) { if (/^```/.test(line)) { out.append(code); code = null; } else code.firstChild.textContent += line + "\n"; continue; }
    if (/^```/.test(line)) { close(); code = el("pre"); code.append(el("code", "")); continue; }
    const h = line.match(/^(#{1,6})\s+(.*?)\s*#*\s*$/);
    const item = line.match(/^\s*(?:[-*+]|(\d+)\.)\s+(.*)$/);
    const q = line.match(/^>\s?(.*)$/);
    if (!line.trim()) { close(); continue; }
    if (h) { close(); const e = el(`h${Math.min(h[1].length + 1, 6)}`); e.append(inline(h[2], links)); out.append(e); continue; }
    if (q) { flush(); list = null; quote = quote || el("blockquote"); if (q[1].trim()) para.push(q[1]); else flush(); continue; }
    if (item) {
      flush();
      if (quote) { out.append(quote); quote = null; }
      const tag = item[1] ? "ol" : "ul";
      if (!list || list.tagName.toLowerCase() !== tag) { list = el(tag); out.append(list); }
      const li = el("li"); li.append(inline(item[2], links)); list.append(li);
      continue;
    }
    list = null;
    para.push(line.trim());
  }
  if (code) out.append(code);
  close();
  return out;
}

function showMeta(n) {
  const m = n.meta || {};
  const date = m.occurred || m.due || m.created || "";
  const state = m.type === "task" && "done" in m ? (m.done ? "done" : "to do") : "";
  const tags = Array.isArray(m.tags) ? m.tags.map((t) => `#${t}`).join(" ") : "";
  $("note-meta").textContent = [m.type, state, String(date).slice(0, 10), tags].filter(Boolean).join(" · ");
  const linkMap = Object.fromEntries(n.links.filter((l) => l.path).map((l) => [l.target.toLowerCase(), l.path]));
  const entities = $("note-entities");
  entities.replaceChildren();
  for (const l of n.links.filter((l) => ["person", "place", "project", "topic"].includes(l.kind))) {
    entities.append(wikilink(l.target, l.target, linkMap));
  }
  return linkMap;
}

function editing(on) {
  $("note-view").hidden = on;
  $("note-edit").hidden = !on;
  $("edit").hidden = on || !open || open.old;
  $("delete").hidden = on || !open || open.old;
  $("bring-up").hidden = on || !open || open.old;
}

async function openNote(path, version) {
  const q = new URLSearchParams({ path });
  if (version) q.set("version", version.sha);
  const n = await api("GET", `/api/note?${q}`);
  const current = version ? await api("GET", `/api/note?${new URLSearchParams({ path })}`) : n;
  open = { path: n.path, title: current.title, version: current.version, base: current.text, old: Boolean(version),
    quiet: current.meta.bring_up === false };
  $("bring-up").textContent = open.quiet ? "Bring up again" : "Don't bring up";
  $("quiet").hidden = !open.quiet;
  $("note-path").textContent = n.path;
  $("note-text").value = current.text;
  const links = showMeta(n);
  $("note-body").replaceChildren(render(n.body, links));
  const backs = $("backlinks");
  backs.replaceChildren();
  if (!current.backlinks.length) backs.append(el("li", "Nothing links here yet.", "quiet"));
  for (const b of current.backlinks) {
    const li = el("li");
    li.append(link(b.title, () => openNote(b.path)));
    li.append(el("span", [b.type, b.date, b.reason].filter(Boolean).join(" · "), "meta"));
    backs.append(li);
  }
  $("saved").textContent = "";
  $("deleted").hidden = true;
  $("stale").hidden = Boolean(version) || !current.stale;
  $("viewing-old").hidden = !version;
  $("viewing-old").textContent = version
    ? `Showing the version from ${new Date(version.time * 1000).toLocaleString()}. Restore it from the history below.` : "";
  editing(false);
  show("note");
  window.scrollTo(0, 0);
  await listVersions(n.path);
}

const LATEST = 3; // versions shown until you ask for all of them

function collapseVersions(collapsed) {
  const items = [...$("versions").children];
  items.forEach((li, i) => { li.hidden = collapsed && i >= LATEST; });
  const more = $("more-versions");
  more.hidden = items.length <= LATEST;
  more.textContent = collapsed ? `Show all ${items.length}` : "Show fewer";
  more.setAttribute("aria-expanded", String(!collapsed));
}
$("more-versions").addEventListener("click", (e) => collapseVersions(e.target.getAttribute("aria-expanded") === "true"));

async function listVersions(path) {
  const r = await api("GET", `/api/history?${new URLSearchParams({ path, n: 200 })}`);
  const list = $("versions");
  list.replaceChildren();
  if (!r.versions.length) list.append(el("li", "No history yet.", "quiet"));
  r.versions.forEach((v, i) => {
    const li = el("li");
    li.append(el("span", new Date(v.time * 1000).toLocaleString()));
    li.append(el("span", v.message, "meta"));
    if (i > 0) {
      const view = el("button", "View", "small");
      view.addEventListener("click", run(() => openNote(path, v)));
      const restore = el("button", "Restore", "small");
      restore.addEventListener("click", run(async () => {
        if (!confirm("Restore this version? The current text stays in the history.")) return;
        await openNote((await api("POST", "/api/restore", { path, sha: v.sha })).path);
        $("saved").textContent = "Restored.";
      }));
      li.append(view, restore);
    }
    list.append(li);
  });
  collapseVersions(true);
}

$("save").addEventListener("click", run(async () => {
  const from = open.path, isNew = open.version === null;
  const r = await api("PUT", "/api/note", { path: from, text: $("note-text").value, version: open.version, base: open.base });
  await openNote(r.path);
  if (r.combined) { $("saved").textContent = "Saved, together with a change made while you were editing."; return; }
  $("saved").textContent = isNew || r.path === from ? "Saved." : `Saved. Its file is now ${r.path}, and links to it follow.`;
}));

$("resummarize").addEventListener("click", run(async () => {
  if (!confirm("Replace your summary with one made from the transcript? Yours stays in the history.")) return;
  await api("POST", "/api/resummarize", { path: open.path, version: open.version });
  await openNote(open.path);
  $("saved").textContent = "Summary rewritten.";
}));

$("delete").addEventListener("click", run(async () => {
  if (!confirm(`Delete "${open.title}"? You can undo it, and it stays in the history.`)) return;
  const q = new URLSearchParams({ path: open.path, version: open.version });
  const r = await api("DELETE", `/api/note?${q}`);
  deleted = { path: open.path, title: open.title, restore: r.restore };
  $("deleted-text").textContent = `Deleted "${open.title}".`;
  $("undelete").hidden = !r.restore;
  $("deleted").hidden = false;
  show("notes");
  await search();
}));

$("bring-up").addEventListener("click", run(async () => {
  await api("POST", "/api/bring-up", { path: open.path, version: open.version, wanted: open.quiet });
  await openNote(open.path);
}));
$("undelete").addEventListener("click", run(async () => {
  await api("POST", "/api/restore", { path: deleted.path, sha: deleted.restore });
  $("deleted").hidden = true;
  await openNote(deleted.path);
  $("saved").textContent = "Brought back.";
}));

$("edit").addEventListener("click", () => { editing(true); $("note-text").focus(); });
$("cancel").addEventListener("click", run(async () => {
  if (open.version === null) { show("notes"); await search(); return; }
  await openNote(open.path);
}));

$("back").addEventListener("click", run(async () => { show("notes"); await search(); }));

$("new-note").addEventListener("click", run(async () => {
  const title = prompt("Title of the new note?");
  if (!title) return;
  const slug = title.trim().replace(/[\\/:*?"<>|#^[\]]+/g, "").replace(/\s+/g, " ");
  open = { path: `cards/${slug}.md`, version: null, old: false };
  $("note-path").textContent = open.path;
  $("note-text").value = `# ${title.trim()}\n\n`;
  $("viewing-old").hidden = true;
  $("versions").replaceChildren();
  collapseVersions(true);
  $("saved").textContent = "";
  editing(true);
  show("note");
}));

// ------------------------------------------------------------ settings
let shownSettings = {};

function settingInput(s) {
  let input;
  if (s.choices.length) {
    input = el("select");
    const options = s.choices.includes(s.value) ? s.choices : [s.value, ...s.choices];
    for (const c of options) input.append(el("option", c));
  } else {
    input = el("input");
    if (s.low !== null) Object.assign(input, { type: "number", step: "0.01", min: s.low, max: s.high });
  }
  input.value = s.value;
  input.name = s.key;
  input.id = `set-${s.key}`;
  return input;
}

function fillSettings(r) {
  shownSettings = Object.fromEntries(r.settings.map((s) => [s.key, s.value]));
  const form = $("settings-form");
  form.replaceChildren();
  for (const s of r.settings) {
    const label = el("label", s.label);
    label.htmlFor = `set-${s.key}`;
    form.append(label, settingInput(s));
    if (s.help) form.append(el("p", s.help, "help quiet"));
  }
  const dl = $("restart-only");
  dl.replaceChildren();
  for (const [k, v] of Object.entries(r.needs_restart)) dl.append(el("dt", k), el("dd", String(v)));
}

const gb = (bytes) => (bytes / 1e9).toFixed(1);
let watching = null; // the timer that follows a model's download

function showDownload(d) {
  const going = d !== null && ["downloading", "trying"].includes(d.state);
  let text = d ? d.message : "";
  if (going && d.state === "trying") text = `${d.model} is downloaded. Trying it…`;
  else if (going) {
    const progress = d.total ? ` ${Math.floor((100 * d.done) / d.total)}% (${gb(d.done)} of ${gb(d.total)} GB)` : "";
    text = `Downloading ${d.model}…${progress} You can leave this page; the model in use stays until it's ready.`;
  }
  $("download").hidden = !text;
  $("download-text").textContent = text;
  $("cancel-download").hidden = !d || d.state !== "downloading";
  clearTimeout(watching);
  if (going) watching = setTimeout(run(followDownload), 1000);
}

async function followDownload() {
  const r = await api("GET", "/api/settings");
  if (r.download && r.download.state === "done") await showStatus();
  // the boxes aren't filled again, as you may be typing in one: only a model that has just been switched to
  for (const s of r.settings) {
    const input = $(`set-${s.key}`);
    if (s.value !== shownSettings[s.key] && input.value === String(shownSettings[s.key])) {
      input.value = s.value;
      shownSettings[s.key] = s.value;
    }
  }
  showDownload(r.download);
}

$("cancel-download").addEventListener("click", run(async () => {
  await api("DELETE", "/api/settings/download");
  await followDownload();
}));

async function showSettings() {
  $("settings-saved").textContent = "";
  const r = await api("GET", "/api/settings");
  fillSettings(r);
  showDownload(r.download);
}

$("settings-form").addEventListener("submit", (e) => e.preventDefault());
$("save-settings").addEventListener("click", run(async () => {
  const changes = {};
  for (const input of $("settings-form").elements) {
    const before = shownSettings[input.name];
    const value = typeof before === "number" ? Number(input.value) : input.value;
    if (value !== before) changes[input.name] = value;
  }
  if (!Object.keys(changes).length) { $("settings-saved").textContent = "Nothing changed."; return; }
  $("settings-saved").textContent = "Applying… (a new speech model can take a minute to load)";
  try {
    const r = await api("PUT", "/api/settings", { changes });
    fillSettings(r);
    showDownload(r.download);
    $("settings-saved").textContent = r.download ? "" : "Saved and applied.";
    await showStatus();
  } catch (e) { $("settings-saved").textContent = ""; throw e; }
}));

// ------------------------------------------------------------ devices
async function listDevices() {
  const r = await api("GET", "/api/devices");
  const list = $("device-list");
  list.replaceChildren();
  for (const d of r.devices) {
    const li = el("li", d.name);
    const seen = d.last_seen ? `last seen ${new Date(d.last_seen * 1000).toLocaleString()}` : "never used";
    li.append(el("span", d.this ? "this browser" : seen, "meta"));
    const lang = el("input", undefined, "language");
    lang.value = d.language || "";
    lang.placeholder = `${r.language} (server)`;
    lang.size = 10;
    lang.title = "The language this device speaks and hears: en, de, fr… Blank: the server's.";
    lang.addEventListener("change", run(async () => {
      await api("PUT", `/api/devices/${encodeURIComponent(d.name)}/language`, { language: lang.value.trim() });
      await listDevices();
    }));
    li.append(lang);
    if (!d.this) {
      const b = el("button", "Unpair", "small");
      b.addEventListener("click", run(async () => {
        if (!confirm(`Unpair ${d.name}? It will need a new code to connect.`)) return;
        await api("DELETE", `/api/devices/${encodeURIComponent(d.name)}`);
        await listDevices();
      }));
      li.append(b);
    }
    list.append(li);
  }
}

$("pair-new").addEventListener("click", run(async () => {
  const r = await api("POST", "/api/devices/code");
  $("new-code").textContent = `${r.code.slice(0, 3)} ${r.code.slice(3)} (valid for 5 minutes, once)`;
  $("new-fingerprint").textContent = `Server fingerprint: ${r.fingerprint}`;
}));

$("logout").addEventListener("click", run(async () => {
  if (!confirm("Sign this browser out? You'll need a new pairing code to sign back in.")) return;
  await api("POST", "/api/logout");
  show("login");
}));

start();
