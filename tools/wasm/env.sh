# Sourced by the scripts that build for wasm. No debug info (it would triple the size), and no
# precompiled standard library, which is native code.
export TUAR_NO_AOT=1 CARGO_PROFILE_RELEASE_DEBUG=false CARGO_PROFILE_RELEASE_STRIP=true
# Windows (GNU): Cargo does not apply .cargo/config.toml's linker flags to build scripts when it
# builds for another target, so an old gcc on the path would link them. Use Rust's own.
if [ "${OS:-}" = Windows_NT ]; then
    self=$(cygpath -u "$(rustc --print sysroot)")/lib/rustlib/x86_64-pc-windows-gnu
    if [ -d "$self/bin/self-contained" ]; then
        export PATH="$self/bin/self-contained:$PATH"
        export CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER="$(cygpath -m "$self/bin/self-contained/x86_64-w64-mingw32-gcc.exe")"
    fi
fi
