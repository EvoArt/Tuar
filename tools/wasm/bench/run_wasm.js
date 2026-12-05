// node run_wasm.js tuar_wasm.wasm file.tuar    run a program in the wasm interpreter
// node run_wasm.js --proxy proxy.wasm          run the Rust translations of the loop kernels
// Works on old Nodes: uses the notebook's own WASI shim (crates/tuar-notebook/web/wasi.js).
const fs = require("fs"), path = require("path");
if (!globalThis.crypto) globalThis.crypto = require("crypto").webcrypto;
if (!globalThis.performance) globalThis.performance = require("perf_hooks").performance;
const shim = process.env.WASI_SHIM || path.join(__dirname, "../../../crates/tuar-notebook/web/wasi.js");
// (the shim is an ES module: drop its `export` to load it here)
const createWasi = new Function(fs.readFileSync(shim, "utf8").replace(/^export /m, "") + "\nreturn createWasi;")();
let errText = "";
const wasi = createWasi((fd, b) => { errText += Buffer.from(b).toString(); });
const proxy = process.argv[2] === "--proxy";
const t0 = performance.now();
const bytes = fs.readFileSync(proxy ? process.argv[3] : process.argv[2]);
const mod = new WebAssembly.Module(bytes);
const inst = new WebAssembly.Instance(mod, wasi.imports);
wasi.bind(inst);
const x = inst.exports;
if (proxy) {
  const run = (name, n, reps) => {
    x["k_" + name](...n.map(v => Math.min(v, 10)));
    let best = Infinity, r;
    for (let i = 0; i < 5; i++) { const t = performance.now(); r = x["k_" + name](...n); best = Math.min(best, performance.now() - t); }
    console.log("RESULT", name, best / 1e3, String(r));
  };
  run("scalar_loop", [2000000]); run("rwmh", [500000]); run("array_loop", [100000, 10]); run("fib", [27]);
} else {
  const src = new TextEncoder().encode(fs.readFileSync(process.argv[3], "utf8"));
  const p = x.tuar_alloc(src.length);
  new Uint8Array(x.memory.buffer, p, src.length).set(src);
  const t1 = performance.now();
  let status;
  try { status = x.tuar_eval(p, src.length); } catch (e) { console.log("TRAP", e.message, errText.slice(0, 400)); process.exit(3); }
  process.stdout.write(Buffer.from(new Uint8Array(x.memory.buffer, x.tuar_out_ptr(), x.tuar_out_len())).toString());
  console.log("INIT", ((t1 - t0) / 1e3).toFixed(4), "EVAL", ((performance.now() - t1) / 1e3).toFixed(4), "STATUS", status);
}
