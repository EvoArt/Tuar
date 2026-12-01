//! The precompiled standard library image (built by build.rs; empty with `TUAR_NO_AOT=1`). Install it
//! with `tuar_jit::aot::install_image(tuar_image::OBJ, tuar_image::MANIFEST)` before creating an `Interp`.
pub static OBJ: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/stdlib.o"));
pub static MANIFEST: &str = include_str!(concat!(env!("OUT_DIR"), "/stdlib.manifest"));
