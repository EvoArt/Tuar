// A minimal WASI preview1 host for Tuar's wasm modules (browser worker or Node): clock, random
// numbers, printed output; no files. `createWasi(onWrite)` -> { imports, bind(instance) }.
export function createWasi(onWrite) {
  let memory = null;
  const view = () => new DataView(memory.buffer);
  const BADF = 8, NOENT = 44, NOSYS = 52;
  const imports = {
    random_get(p, n) {
      const b = new Uint8Array(memory.buffer, p, n);
      for (let i = 0; i < n; i += 65536) globalThis.crypto.getRandomValues(b.subarray(i, Math.min(n, i + 65536)));
      return 0;
    },
    environ_sizes_get(pc, ps) { view().setUint32(pc, 0, true); view().setUint32(ps, 0, true); return 0; },
    environ_get() { return 0; },
    clock_time_get(id, _precision, p) {
      const ms = id === 0 ? Date.now() : performance.now();
      view().setBigUint64(p, BigInt(Math.round(ms * 1e6)), true);
      return 0;
    },
    fd_write(fd, iovs, n, pw) {
      let total = 0;
      for (let i = 0; i < n; i++) {
        const p = view().getUint32(iovs + 8 * i, true), len = view().getUint32(iovs + 8 * i + 4, true);
        if (onWrite) onWrite(fd, new Uint8Array(memory.buffer, p, len).slice());
        total += len;
      }
      view().setUint32(pw, total, true);
      return 0;
    },
    fd_fdstat_get(fd, p) {
      if (fd > 2) return BADF;
      new Uint8Array(memory.buffer, p, 24).fill(0);
      view().setUint8(p, 2);
      return 0;
    },
    fd_filestat_get: () => BADF, fd_read: () => BADF, fd_readdir: () => BADF, fd_close: () => 0,
    fd_seek: () => BADF, fd_prestat_get: () => BADF, fd_prestat_dir_name: () => BADF,
    path_open: () => NOENT, path_filestat_get: () => NOENT, path_unlink_file: () => NOENT,
    path_create_directory: () => NOSYS, path_rename: () => NOSYS, path_remove_directory: () => NOSYS,
    sched_yield: () => 0, poll_oneoff: () => NOSYS, args_get: () => 0,
    args_sizes_get(pc, ps) { view().setUint32(pc, 0, true); view().setUint32(ps, 0, true); return 0; },
    proc_exit(code) { throw new Error("the program exited with status " + code); },
  };
  return { imports: { wasi_snapshot_preview1: imports }, bind(instance) { memory = instance.exports.memory; if (instance.exports._initialize) instance.exports._initialize(); } };
}
