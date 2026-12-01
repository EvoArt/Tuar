//! Precompile the standard library: run the precompile workload with Tuar's own JIT writing an
//! object file, and build that native code into `tuar` (see `tuar_jit::aot`). Set `TUAR_NO_AOT=1` to
//! build without it (everything is then compiled at run time, as before).
use std::path::Path;

fn main() {
    let manifest_dir = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    let workload_path = Path::new(&manifest_dir).join("../tuar-vm/src/stdlib/precompile.tuar");
    println!("cargo:rerun-if-changed={}", workload_path.display());
    println!("cargo:rerun-if-changed=../tuar-vm/src/stdlib");
    println!("cargo:rerun-if-env-changed=TUAR_NO_AOT");
    let out = std::env::var("OUT_DIR").unwrap();
    let same_target = std::env::var("TARGET").ok() == std::env::var("HOST").ok();
    let (obj, manifest) = if std::env::var_os("TUAR_NO_AOT").is_some() || !same_target {
        (Vec::new(), String::new())
    } else {
        let workload = std::fs::read_to_string(&workload_path).expect("precompile workload");
        let t0 = std::time::Instant::now();
        match tuar_jit::aot::build_image(&workload) {
            Ok((obj, m)) => {
                let n = m.lines().filter(|l| l.starts_with("F\t")).count();
                println!("cargo:warning=precompiled {n} standard-library specialisations ({} KiB) in {:.1} s", obj.len() / 1024, t0.elapsed().as_secs_f64());
                (obj, m)
            }
            Err(e) => {
                println!("cargo:warning=precompiling the standard library failed, building without it: {e}");
                (Vec::new(), String::new())
            }
        }
    };
    std::fs::write(Path::new(&out).join("stdlib.o"), obj).unwrap();
    std::fs::write(Path::new(&out).join("stdlib.manifest"), manifest).unwrap();
}
