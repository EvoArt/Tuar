// Run Tuar programs in the wasm build under Node's WASI:
//   node tools/wasm/run.mjs target/wasm32-wasip1/release/tuar_wasm.wasm 'println(1 + 1)' ['more code' ...]
// Each argument is evaluated in turn in one interpreter (state persists), like REPL inputs.
import { readFileSync } from "node:fs";
import { WASI } from "node:wasi";

const [wasmPath, ...inputs] = process.argv.slice(2);
const wasi = new WASI({ version: "preview1", args: [], env: {} });
const { instance } = await WebAssembly.instantiate(readFileSync(wasmPath), { wasi_snapshot_preview1: wasi.wasiImport });
wasi.initialize(instance);
const x = instance.exports;
const enc = new TextEncoder(), dec = new TextDecoder();
let status = 0;
for (const src of inputs) {
  const bytes = enc.encode(src);
  const p = x.tuar_alloc(bytes.length);
  new Uint8Array(x.memory.buffer, p, bytes.length).set(bytes);
  status = x.tuar_eval(p, bytes.length);
  x.tuar_free(p, bytes.length);
  process.stdout.write(dec.decode(new Uint8Array(x.memory.buffer, x.tuar_out_ptr(), x.tuar_out_len())));
}
process.exit(status);
