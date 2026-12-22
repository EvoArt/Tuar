// Run the test programs through the wasm build and compare with their .out files:
//   node tools/wasm/test.mjs target/wasm32-wasip1/release/tuar_wasm.wasm [--typst tuar_typst.wasm] [name ...]
// Needs Node 22 (tools/wasm/test.sh builds the modules and runs this).
// tests/run and tests/run/tuar_only, each program in a fresh instance. Numbers may differ in the
// last digits (native code uses fused multiply-add and wider vectors). Then load the module with
// the browser's WASI host (crates/tuar-notebook/web/wasi.js) and run one line in it, and
// one chunk in the Typst plugin if given.
import { existsSync, mkdtempSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { WASI } from "node:wasi";
import { createWasi } from "../../crates/tuar-notebook/web/wasi.js";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
const [wasmPath, ...only] = process.argv.slice(2);
const typstPath = only[0] === "--typst" ? only.splice(0, 2)[1] : null;
const module = await WebAssembly.compile(readFileSync(wasmPath));
const skip = new Set(["commands"]); // runs other programs, which wasm cannot
const number = /-?\d+\.\d+(?:e[-+]?\d+)?/g;
const same = (a, b) => {
  if (a === b) return true;
  if (a === undefined || b === undefined || a.replace(number, "#") !== b.replace(number, "#")) return false;
  const y = b.match(number) ?? [];
  return (a.match(number) ?? []).every((x, i) => Math.abs(x - y[i]) <= 1e-13 * Math.abs(y[i]));
};
const enc = new TextEncoder(), dec = new TextDecoder();

function call(x, f, text) {
  const bytes = enc.encode(text);
  const p = x.tuar_alloc(bytes.length);
  new Uint8Array(x.memory.buffer, p, bytes.length).set(bytes);
  const status = x[f](p, bytes.length);
  return [status, dec.decode(new Uint8Array(x.memory.buffer, x.tuar_out_ptr(), x.tuar_out_len()))];
}

const tmp = mkdtempSync(join(tmpdir(), "tuar-wasm-"));
const text = (f) => readFileSync(f, "utf8").replaceAll("\r\n", "\n");
let passed = 0;
const failed = [];
for (const dir of ["tests/run", "tests/run/tuar_only"]) {
  for (const file of readdirSync(join(root, dir)).filter((f) => f.endsWith(".tuar")).sort()) {
    const name = file.slice(0, -5), out = join(root, dir, name + ".out");
    if (!existsSync(out) || skip.has(name) || (only.length && !only.includes(name))) continue;
    const wasi = new WASI({ version: "preview1", args: [], env: { TMPDIR: "/tmp" }, preopens: { "/tmp": tmp } });
    const { exports } = await WebAssembly.instantiate(module, { wasi_snapshot_preview1: wasi.wasiImport });
    wasi.initialize({ exports });
    let got;
    try {
      got = call(exports, "tuar_eval", text(join(root, dir, file)))[1];
    } catch (e) {
      got = `<trap> ${e.message}`;
    }
    const want = text(out);
    const g = got.split("\n"), w = want.split("\n");
    const i = Array.from({ length: Math.max(g.length, w.length) }).findIndex((_, k) => !same(g[k], w[k]));
    if (i < 0) { passed++; continue; }
    failed.push(name);
    console.log(`FAILED ${dir}/${file}, line ${i + 1}\n  expected ${w[i]}\n  got      ${g.slice(i, i + 4).join("\n           ")}`);
  }
}
rmSync(tmp, { recursive: true });

if (!only.length) {
  const host = createWasi();
  const instance = await WebAssembly.instantiate(module, host.imports);
  host.bind(instance);
  const [status, reply] = call(instance.exports, "tuar_eval", "using Statistics; println(mean([1.0, 2.0]), ' ', big(2)^100)");
  if (status === 0 && reply === "1.5 1267650600228229401496703205376\n") passed++;
  else { failed.push("browser host"); console.log(`FAILED in the browser's WASI host: ${reply}`); }
}
if (typstPath) {
  // Typst's plugin protocol: the arguments' lengths, then their bytes on request
  const args = ["", "x = big(2)^100; println(x, ' ', [1, 2, 3][2])", "block"].map((a) => enc.encode(a));
  let memory, reply = "";
  const { instance } = await WebAssembly.instantiate(readFileSync(typstPath), { typst_env: {
    wasm_minimal_protocol_write_args_to_buffer(p) {
      for (const a of args) { new Uint8Array(memory.buffer, p, a.length).set(a); p += a.length; }
    },
    wasm_minimal_protocol_send_result_to_host(p, n) { reply = dec.decode(new Uint8Array(memory.buffer, p, n)); },
  } });
  memory = instance.exports.memory;
  instance.exports.run_chunk(...args.map((a) => a.length));
  if (reply.includes("1267650600228229401496703205376 2")) passed++;
  else { failed.push("Typst plugin"); console.log(`FAILED in the Typst plugin: ${reply}`); }
}
console.log(`${passed} passed, ${failed.length} failed`);
process.exit(failed.length ? 1 : 0);
