const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.hash.slice(1));
const token = params.get("token");
const webAssembly = params.get("runtime") === "wasm";
const filename = params.get("name") || "notebook.tuar";
let dashboard = params.get("view") === "dashboard";
let initialSource = "";
let snapshot;
let worker;
let pendingWorker;
let busy = false;
let revision = 0;
const drafts = new Map();
const images = [];

function element(tag, className, content) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (content !== undefined) node.textContent = content;
  return node;
}

async function command(message) {
  if (webAssembly) {
    if (!worker) {
      worker = new Worker("/worker.js", { type: "module" });
      worker.onmessage = ({ data }) => {
        if (!pendingWorker) return;
        const { resolve, reject } = pendingWorker;
        pendingWorker = undefined;
        if (data.error) reject(new Error(data.error));
        else resolve(data.snapshot);
      };
      worker.onerror = (event) => {
        if (pendingWorker) pendingWorker.reject(new Error(event.message || "The WebAssembly worker stopped."));
        pendingWorker = undefined;
        worker?.terminate();
        worker = undefined;
      };
    }
    return new Promise((resolve, reject) => {
      pendingWorker = { resolve, reject };
      worker.postMessage(message);
    });
  }
  const response = await fetch("/session", {
    method: "POST",
    headers: { "X-Tuar-Token": token, "Content-Type": "text/plain;charset=UTF-8" },
    body: message,
  });
  if (!response.ok) throw new Error(await response.text());
  return response.json();
}

function status(message, failed = false) {
  $("status").textContent = message;
  $("status").classList.toggle("failure", failed);
}

function setBusy(value) {
  busy = value;
  for (const id of ["run-all", "reactive", "add-code", "add-markdown"]) {
    $(id).disabled = value || !snapshot;
  }
  $("download").disabled = !snapshot;
  $("stop").hidden = !webAssembly || !value;
  $("cells").setAttribute("aria-busy", String(value));
  for (const control of document.querySelectorAll(".cell-run, .slider input, textarea")) {
    control.disabled = value;
  }
}

function report() {
  const cells = snapshot.cells;
  const problems = cells.filter((cell) => cell.status === "error" || cell.status === "blocked").length;
  const stale = cells.filter((cell) => cell.status === "stale").length;
  if (problems) status(problems + " " + (problems === 1 ? "cell needs" : "cells need") + " attention.", true);
  else if (stale) status(stale + " " + (stale === 1 ? "cell is" : "cells are") + " stale.");
  else if (cells.some((cell) => cell.status === "pending")) status("Ready to run.");
  else status("All cells up to date.");
}

async function execute(message, onSuccess, focusId) {
  if (busy) return;
  const current = ++revision;
  setBusy(true);
  status("Running…");
  try {
    snapshot = await command(message);
    if (current !== revision) return;
    onSuccess?.();
    render();
    report();
  } catch (error) {
    if (current !== revision) return;
    if (snapshot) render();
    status(error.message, true);
  } finally {
    if (current === revision) {
      setBusy(false);
      if (focusId) $(focusId)?.focus();
    }
  }
}

function reconstruct(includeDrafts, extra) {
  const cells = snapshot.cells.map((cell, i) => ({
    kind: cell.kind,
    source: includeDrafts && drafts.has(i) ? drafts.get(i) : cell.source,
  }));
  if (extra) cells.push({ kind: extra, source: "" });
  return cells.map(({ kind, source }) => {
    const header = kind === "markdown" ? "# %% [markdown]\n" : "# %%\n";
    return header + source + (source && !source.endsWith("\n") ? "\n" : "");
  }).join("");
}

function runCell(index) {
  if (drafts.has(index)) {
    execute("edit/" + index + "\n" + drafts.get(index), () => drafts.delete(index), "run-" + index);
  } else {
    execute("run/" + index, undefined, "run-" + index);
  }
}

function sliderInput(slider, index) {
  const group = element("div", "slider");
  const id = "slider-" + index;
  const label = element("label", "", slider.name);
  label.htmlFor = id;
  const value = element("output", "", slider.value);
  value.htmlFor = id;
  const input = element("input");
  input.type = "range";
  input.id = id;
  input.min = slider.min;
  input.max = slider.max;
  input.value = slider.value;
  input.addEventListener("input", () => { value.value = input.value; });
  input.addEventListener("change", () => {
    execute("slider/" + index + "\n" + input.value, undefined, id);
  });
  const bounds = element("div", "bounds");
  bounds.setAttribute("aria-hidden", "true");
  bounds.append(element("span", "", slider.min), element("span", "", slider.max));
  group.append(label, value, input, bounds);
  return group;
}

function inlineMarkdown(parent, text) {
  const token = /(`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*|\[[^\]]+\]\(https?:\/\/[^\s)]+\))/g;
  let cursor = 0;
  for (const item of text.matchAll(token)) {
    parent.append(text.slice(cursor, item.index));
    const mark = item[0];
    if (mark.startsWith("[")) {
      const boundary = mark.indexOf("](");
      const link = element("a", "", mark.slice(1, boundary));
      link.href = mark.slice(boundary + 2, -1);
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      parent.append(link);
    } else if (mark.startsWith("**")) {
      parent.append(element("strong", "", mark.slice(2, -2)));
    } else {
      parent.append(element(mark.startsWith("`") ? "code" : "em", "", mark.slice(1, -1)));
    }
    cursor = item.index + mark.length;
  }
  parent.append(text.slice(cursor));
}

function markdown(source) {
  const view = element("div", "markdown");
  const lines = source.trim().split(/\r?\n/);
  for (let i = 0; i < lines.length;) {
    const line = lines[i++];
    if (!line.trim()) continue;
    const heading = /^(#{1,6})\s+(.+)$/.exec(line);
    const unordered = /^\s*[-*+]\s+(.+)$/;
    const ordered = /^\s*\d+\.\s+(.+)$/;
    if (heading) {
      const head = element("h" + heading[1].length);
      inlineMarkdown(head, heading[2]);
      view.append(head);
    } else if (line.startsWith("```")) {
      const block = [];
      while (i < lines.length && !lines[i].startsWith("```")) block.push(lines[i++]);
      if (i < lines.length) i++;
      view.append(element("pre", "", block.join("\n")));
    } else if (unordered.test(line) || ordered.test(line)) {
      const pattern = unordered.test(line) ? unordered : ordered;
      const list = element(pattern === unordered ? "ul" : "ol");
      let entry = pattern.exec(line);
      while (entry) {
        const item = element("li");
        inlineMarkdown(item, entry[1]);
        list.append(item);
        entry = pattern.exec(lines[i] || "");
        if (entry) i++;
      }
      view.append(list);
    } else {
      const paragraph = element("p");
      let text = line;
      while (i < lines.length && lines[i].trim() && !/^(#|```)/.test(lines[i])
          && !unordered.test(lines[i]) && !ordered.test(lines[i])) text += " " + lines[i++];
      inlineMarkdown(paragraph, text);
      view.append(paragraph);
    }
  }
  return view;
}

function draw(display) {
  if (display.kind === "svg") {
    const image = element("img", "plot");
    image.alt = "Tuar plot";
    image.src = URL.createObjectURL(new Blob([display.text], { type: "image/svg+xml" }));
    images.push(image.src);
    return image;
  }
  if (display.kind === "markdown") return markdown(display.text);
  if (display.kind === "scalar") return element("div", "scalar", display.text);
  if (display.kind === "table") {
    const wrapper = element("div", "table-scroll");
    const table = element("table");
    const size = display.totalRows + " rows × " + display.totalColumns + " columns";
    const truncated = display.rows.length < display.totalRows || display.columns.length < display.totalColumns;
    table.append(element("caption", "", truncated
      ? "Showing " + display.rows.length + " × " + display.columns.length + " of " + size : size));
    const header = table.createTHead().insertRow();
    for (const name of display.columns) {
      const th = element("th", "", name);
      th.scope = "col";
      header.append(th);
    }
    const body = table.createTBody();
    for (const row of display.rows) {
      const tr = body.insertRow();
      for (const text of row) tr.append(element("td", "", text));
    }
    wrapper.append(table);
    return wrapper;
  }
  return element("pre", "", display.text);
}

function cellCard(cell, i) {
  const hasOutput = cell.error || cell.printed || cell.display;
  if (dashboard && !hasOutput) return null;
  const card = element("article", "cell");
  if (cell.kind === "markdown" || ["svg", "table"].includes(cell.display?.kind)) card.classList.add("wide");
  if (!dashboard) {
    const header = element("div", "cell-head");
    const type = (cell.kind === "markdown" ? "Markdown" : "Code") + " " + (i + 1);
    const hint = () => drafts.has(i) ? " · edited" : cell.status === "ready" ? "" : " · " + cell.status;
    const label = element("span", "cell-label", type + hint());
    const run = element("button", "cell-run", cell.kind === "markdown" ? "Preview" : "Run");
    run.type = "button";
    run.id = "run-" + i;
    run.setAttribute("aria-label", "Run cell " + (i + 1));
    run.addEventListener("click", () => runCell(i));
    header.append(label, run);
    const editor = element("textarea");
    editor.id = "source-" + i;
    editor.setAttribute("aria-label", type + " source");
    editor.spellcheck = false;
    editor.value = drafts.get(i) ?? cell.source;
    editor.rows = Math.min(14, Math.max(2, editor.value.trimEnd().split("\n").length));
    editor.addEventListener("input", () => {
      if (editor.value === cell.source) drafts.delete(i); else drafts.set(i, editor.value);
      label.textContent = type + hint();
    });
    editor.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
        event.preventDefault();
        runCell(i);
      }
    });
    card.append(header, editor);
  }
  const output = element("div", "output");
  if (dashboard && cell.status === "stale") output.append(element("p", "cell-label", "Stale"));
  if (cell.slider && !dashboard) output.append(sliderInput(cell.slider, i));
  if (cell.printed) output.append(element("pre", "", cell.printed));
  if (cell.error) output.append(element("pre", "error", cell.error));
  if (cell.display) {
    if (dashboard && cell.display.kind === "scalar") {
      const name = /(?:^|\n)\s*([\p{L}_][\p{L}\p{N}_]*)\s*(?:=[^=\n].*|\n*)$/u.exec(cell.source.trimEnd());
      if (name) output.append(element("span", "cell-label", name[1].replaceAll("_", " ")));
    }
    output.append(draw(cell.display));
  }
  card.append(output);
  return card;
}

function render() {
  document.body.classList.toggle("dashboard", dashboard);
  document.title = filename + " · Tuar " + (dashboard ? "Dashboard" : "Notebook");
  $("notebook-view").setAttribute("aria-pressed", String(!dashboard));
  $("dashboard-view").setAttribute("aria-pressed", String(dashboard));
  const controls = $("controls");
  controls.hidden = !dashboard;
  if (!snapshot) return;
  for (const url of images.splice(0)) URL.revokeObjectURL(url);
  $("reactive").checked = snapshot.reactive;
  $("cells").setAttribute("aria-label", dashboard ? "Dashboard outputs" : "Notebook cells");
  $("cells").replaceChildren();
  controls.replaceChildren(element("h2", "", "Controls"));
  const widgets = [];
  for (const [i, cell] of snapshot.cells.entries()) {
    const card = cellCard(cell, i);
    if (card) $("cells").append(card);
    if (dashboard && cell.slider) widgets.push(sliderInput(cell.slider, i));
  }
  if (dashboard) {
    controls.append(...(widgets.length ? widgets : [element("p", "", "This dashboard has no controls.")]));
    if (!$("cells").childElementCount) $("cells").append(element("p", "status", "Run all to generate dashboard outputs."));
  }
  setBusy(busy);
}

function add(kind) {
  const index = snapshot.cells.length;
  execute("load\n" + reconstruct(true, kind), () => drafts.clear(), "source-" + index);
}

$("filename").textContent = filename;
$("runtime").textContent = webAssembly ? "WebAssembly" : "Local Tuar";
$("notebook-view").addEventListener("click", () => { dashboard = false; render(); });
$("dashboard-view").addEventListener("click", () => { dashboard = true; render(); });
$("run-all").addEventListener("click", () => {
  if (drafts.size) execute("load\n" + reconstruct(true), () => drafts.clear());
  else execute("all");
});
$("reactive").addEventListener("change", (event) => execute("reactive\n" + event.target.checked));
$("add-code").addEventListener("click", () => add("code"));
$("add-markdown").addEventListener("click", () => add("markdown"));
$("download").addEventListener("click", () => {
  const anchor = element("a");
  anchor.download = filename;
  anchor.href = URL.createObjectURL(new Blob([reconstruct(true)], { type: "text/plain;charset=utf-8" }));
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(anchor.href), 1000);
});
$("stop").addEventListener("click", () => {
  revision++;
  worker?.terminate();
  worker = undefined;
  pendingWorker?.reject(new Error("Execution stopped."));
  pendingWorker = undefined;
  setBusy(false);
  // A new worker needs the document before it can respond to individual cell commands.
  if (snapshot) {
    const source = reconstruct(false);
    const mode = snapshot.reactive ? "reactive" : "manual";
    execute("restore/" + mode + "\n" + source);
  } else {
    execute("restore/reactive\n" + initialSource);
  }
});

async function start() {
  setBusy(true);
  render();
  try {
    if (!token) throw new Error("Open the full notebook URL printed by Tuar.");
    if (webAssembly) {
      const response = await fetch("/source", { headers: { "X-Tuar-Token": token } });
      if (!response.ok) throw new Error(await response.text());
      initialSource = await response.text();
    }
    setBusy(false);
    await execute(webAssembly ? "load\n" + initialSource : "all");
  } catch (error) {
    setBusy(false);
    status(error.message, true);
  }
}

start();
