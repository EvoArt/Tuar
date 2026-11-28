//! The precompiled standard library image (built by build.rs; empty with `J_NO_AOT=1`). Install it
//! with `j_jit::aot::install_image(j_image::OBJ, j_image::MANIFEST)` before creating an `Interp`.
pub static OBJ: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/stdlib.o"));
pub static MANIFEST: &str = include_str!(concat!(env!("OUT_DIR"), "/stdlib.manifest"));
