import { createWasi } from "./wasi.js";

const encoder = new TextEncoder();
const decoder = new TextDecoder();
const ready = (async () => {
  const wasi = createWasi();
  const response = await fetch("/tuar.wasm");
  if (!response.ok) throw new Error("Could not load the Tuar WebAssembly module.");
  const { instance } = await WebAssembly.instantiateStreaming(response, wasi.imports);
  wasi.bind(instance);
  return instance.exports;
})();

self.onmessage = async ({ data }) => {
  try {
    const wasm = await ready;
    const bytes = encoder.encode(data);
    const ptr = wasm.tuar_alloc(bytes.length);
    let status;
    try {
      new Uint8Array(wasm.memory.buffer, ptr, bytes.length).set(bytes);
      status = wasm.tuar_notebook(ptr, bytes.length);
    } finally {
      wasm.tuar_free(ptr, bytes.length);
    }
    const output = decoder.decode(new Uint8Array(wasm.memory.buffer, wasm.tuar_out_ptr(), wasm.tuar_out_len()));
    self.postMessage(status ? { error: output } : { snapshot: JSON.parse(output) });
  } catch (error) {
    self.postMessage({ error: error.message });
  }
};
