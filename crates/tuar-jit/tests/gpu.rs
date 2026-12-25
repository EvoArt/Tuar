//! Arrays on the GPU, with the CPU standing in for one (`TUAR_GPU=host`), so that this runs
//! anywhere: every program in tests/run/gpu must print its `.out`. On a machine with a GPU, run them
//! with `tuar` as well. (A test binary of its own, as the variable is the whole process's.)
use tuar_vm::Interp;
use tuar_vm::tier::JitMode;

fn check(name: &str) {
    // SAFETY: every test here sets the same value, before anything reads it
    unsafe { std::env::set_var("TUAR_GPU", "host") };
    let path = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/run/gpu")).join(name);
    let read = |p: &std::path::Path| std::fs::read_to_string(p).unwrap().replace("\r\n", "\n");
    let (src, expected) = (read(&path), read(&path.with_extension("out")));
    let got = std::thread::Builder::new()
        .stack_size(256 << 20)
        .spawn(move || {
            let mut it = Interp::new();
            it.capture = true;
            it.jit_mode = JitMode::Auto;
            it.jit = Some(Box::new(tuar_jit::Jit::new()));
            let r = it.run_source(&src);
            let mut out = String::from_utf8_lossy(&it.out).to_string();
            if let Err(e) = r {
                out.push_str(&format!("\n<Tuar ERROR> {}", it.format_error(&e)));
            }
            out
        })
        .unwrap()
        .join()
        .unwrap();
    assert_eq!(got.replace("\r\n", "\n"), expected, "{name}");
}

#[test]
fn gpu_arrays() {
    check("arrays.tuar");
}
#[test]
fn gpu_gradients() {
    check("gradients.tuar");
}
#[test]
fn gpu_models() {
    check("models.tuar");
}
#[test]
fn gpu_networks() {
    check("networks.tuar");
}
#[test]
fn gpu_brm() {
    check("brm.tuar");
}
#[test]
fn gpu_gp() {
    check("gp.tuar");
}
