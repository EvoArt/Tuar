//! Pre-initialises the Typst plugin: runs its `wizer.initialize` export (which loads the whole
//! standard library) and writes a module whose memory starts in that state.
//!
//! Usage: tuar-typst-snapshot IN.wasm OUT.wasm
//!
//! The plugin imports Typst's two protocol functions; initialisation calls neither, so they are
//! stubbed here and the imports stay in the output for Typst to provide.
use std::rc::Rc;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let [_, input, output] = args.as_slice() else {
        anyhow::bail!("usage: tuar-typst-snapshot IN.wasm OUT.wasm");
    };
    let wasm = std::fs::read(input)?;
    let linker = |engine: &wasmtime::Engine| -> anyhow::Result<wizer::Linker> {
        let mut l = wizer::Linker::new(engine);
        l.func_wrap("typst_env", "wasm_minimal_protocol_write_args_to_buffer", |_: i32| -> anyhow::Result<()> {
            anyhow::bail!("plugin arguments asked for during initialisation")
        })?;
        l.func_wrap("typst_env", "wasm_minimal_protocol_send_result_to_host", |_: i32, _: i32| -> anyhow::Result<()> {
            anyhow::bail!("plugin result sent during initialisation")
        })?;
        Ok(l)
    };
    let out = wizer::Wizer::new()
        .init_func("wizer.initialize")
        .make_linker(Some(Rc::new(linker)))?
        .run(&wasm)?;
    std::fs::write(output, &out)?;
    eprintln!("{input} ({} bytes) -> {output} ({} bytes)", wasm.len(), out.len());
    Ok(())
}
