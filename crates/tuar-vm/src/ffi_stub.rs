//! The machine-level part of `ccall`: one assembly routine per calling convention that loads the
//! argument registers and the stack from a [`CallCtx`], calls, and stores the return registers.
//!
//! No code is generated per signature, so a first `ccall` costs no compile time (Tuar is meant to
//! start fast) and it works with the JIT off.

/// What the stub loads and stores. The offsets are used in the assembly below.
#[repr(C)]
#[derive(Default)]
pub struct CallCtx {
    /// integer argument registers (0)
    pub ints: [u64; 8],
    /// floating-point argument registers (64); on Windows a position's word is in both
    pub fps: [u64; 8],
    /// arguments on the stack (128) and their size in bytes, a multiple of 16 (136)
    pub stack: usize,
    pub nstack: usize,
    /// AArch64: where a large struct is returned, `x8` (144)
    pub x8: u64,
    /// returned integer registers (152) and floating-point registers (168)
    pub ret_i: [u64; 2],
    pub ret_f: [u64; 4],
}

/// Largest stack argument area: below a page, so the stub needs no stack probes.
pub const MAX_STACK: usize = 3072;

pub const SUPPORTED: bool = cfg!(all(any(unix, windows), any(target_arch = "x86_64", target_arch = "aarch64"))) && !cfg!(all(windows, target_arch = "aarch64"));

#[cfg(all(windows, target_arch = "x86_64"))]
core::arch::global_asm!(
    ".globl tuar_ccall_stub",
    ".seh_proc tuar_ccall_stub",
    "tuar_ccall_stub:",
    "push rbp",
    ".seh_pushreg rbp",
    "push rbx",
    ".seh_pushreg rbx",
    "sub rsp, 8",
    ".seh_stackalloc 8",
    "mov rbp, rsp",
    ".seh_setframe rbp, 0",
    ".seh_endprologue",
    "mov rbx, rdx",
    "mov r10, rcx",
    "mov rcx, [rbx + 136]",
    "mov rdx, [rbx + 128]",
    "sub rsp, rcx",
    "sub rsp, 32",
    "xor eax, eax",
    "2:",
    "cmp rax, rcx",
    "jae 3f",
    "mov r8, [rdx + rax]",
    "mov [rsp + rax + 32], r8",
    "add rax, 8",
    "jmp 2b",
    "3:",
    "mov rcx, [rbx]",
    "mov rdx, [rbx + 8]",
    "mov r8, [rbx + 16]",
    "mov r9, [rbx + 24]",
    "movsd xmm0, qword ptr [rbx + 64]",
    "movsd xmm1, qword ptr [rbx + 72]",
    "movsd xmm2, qword ptr [rbx + 80]",
    "movsd xmm3, qword ptr [rbx + 88]",
    "call r10",
    "mov [rbx + 152], rax",
    "movsd qword ptr [rbx + 168], xmm0",
    "lea rsp, [rbp + 8]",
    "pop rbx",
    "pop rbp",
    "ret",
    ".seh_endproc",
);

#[cfg(all(unix, target_arch = "x86_64"))]
macro_rules! sysv_stub {
    ($sym:literal) => {
        core::arch::global_asm!(
            concat!(".globl ", $sym),
            concat!($sym, ":"),
            ".cfi_startproc",
            "push rbp",
            ".cfi_def_cfa_offset 16",
            ".cfi_offset rbp, -16",
            "mov rbp, rsp",
            ".cfi_def_cfa_register rbp",
            "push rbx",
            "sub rsp, 8",
            ".cfi_offset rbx, -24",
            "mov rbx, rsi",
            "mov r11, rdi",
            "mov rcx, [rbx + 136]",
            "mov rdx, [rbx + 128]",
            "sub rsp, rcx",
            "xor eax, eax",
            "2:",
            "cmp rax, rcx",
            "jae 3f",
            "mov r8, [rdx + rax]",
            "mov [rsp + rax], r8",
            "add rax, 8",
            "jmp 2b",
            "3:",
            "mov rdi, [rbx]",
            "mov rsi, [rbx + 8]",
            "mov rdx, [rbx + 16]",
            "mov rcx, [rbx + 24]",
            "mov r8, [rbx + 32]",
            "mov r9, [rbx + 40]",
            "movsd xmm0, qword ptr [rbx + 64]",
            "movsd xmm1, qword ptr [rbx + 72]",
            "movsd xmm2, qword ptr [rbx + 80]",
            "movsd xmm3, qword ptr [rbx + 88]",
            "movsd xmm4, qword ptr [rbx + 96]",
            "movsd xmm5, qword ptr [rbx + 104]",
            "movsd xmm6, qword ptr [rbx + 112]",
            "movsd xmm7, qword ptr [rbx + 120]",
            // a variadic function reads the number of vector registers used from al
            "mov eax, 8",
            "call r11",
            "mov [rbx + 152], rax",
            "mov [rbx + 160], rdx",
            "movsd qword ptr [rbx + 168], xmm0",
            "movsd qword ptr [rbx + 176], xmm1",
            "lea rsp, [rbp - 8]",
            "pop rbx",
            "pop rbp",
            ".cfi_def_cfa rsp, 8",
            "ret",
            ".cfi_endproc",
        );
    };
}
#[cfg(all(unix, target_arch = "x86_64", not(target_vendor = "apple")))]
sysv_stub!("tuar_ccall_stub");
#[cfg(all(target_arch = "x86_64", target_vendor = "apple"))]
sysv_stub!("_tuar_ccall_stub");

#[cfg(all(unix, target_arch = "aarch64"))]
macro_rules! aapcs_stub {
    ($sym:literal) => {
        core::arch::global_asm!(
            ".p2align 2",
            concat!(".globl ", $sym),
            concat!($sym, ":"),
            ".cfi_startproc",
            "stp x29, x30, [sp, #-32]!",
            ".cfi_def_cfa_offset 32",
            ".cfi_offset w29, -32",
            ".cfi_offset w30, -24",
            "str x19, [sp, #16]",
            ".cfi_offset w19, -16",
            "mov x29, sp",
            ".cfi_def_cfa w29, 32",
            "mov x19, x1",
            "mov x9, x0",
            "ldr x10, [x19, #136]",
            "ldr x11, [x19, #128]",
            "sub sp, sp, x10",
            "mov x12, #0",
            "2:",
            "cmp x12, x10",
            "b.hs 3f",
            "ldr x13, [x11, x12]",
            "str x13, [sp, x12]",
            "add x12, x12, #8",
            "b 2b",
            "3:",
            "ldp d0, d1, [x19, #64]",
            "ldp d2, d3, [x19, #80]",
            "ldp d4, d5, [x19, #96]",
            "ldp d6, d7, [x19, #112]",
            "ldp x0, x1, [x19]",
            "ldp x2, x3, [x19, #16]",
            "ldp x4, x5, [x19, #32]",
            "ldp x6, x7, [x19, #48]",
            "ldr x8, [x19, #144]",
            "blr x9",
            "str x0, [x19, #152]",
            "str x1, [x19, #160]",
            "str d0, [x19, #168]",
            "str d1, [x19, #176]",
            "str d2, [x19, #184]",
            "str d3, [x19, #192]",
            "mov sp, x29",
            "ldr x19, [sp, #16]",
            "ldp x29, x30, [sp], #32",
            ".cfi_def_cfa sp, 0",
            "ret",
            ".cfi_endproc",
        );
    };
}
#[cfg(all(unix, target_arch = "aarch64", not(target_vendor = "apple")))]
aapcs_stub!("tuar_ccall_stub");
#[cfg(all(target_arch = "aarch64", target_vendor = "apple"))]
aapcs_stub!("_tuar_ccall_stub");

#[cfg(any(all(windows, target_arch = "x86_64"), all(unix, any(target_arch = "x86_64", target_arch = "aarch64"))))]
unsafe extern "C" {
    fn tuar_ccall_stub(f: usize, ctx: *mut CallCtx);
}

/// Call the C function at address `f`.
///
/// # Safety
/// `f` must be a function that takes what `ctx` holds.
pub unsafe fn invoke(f: usize, ctx: &mut CallCtx) {
    #[cfg(any(all(windows, target_arch = "x86_64"), all(unix, any(target_arch = "x86_64", target_arch = "aarch64"))))]
    unsafe {
        tuar_ccall_stub(f, ctx)
    }
    #[cfg(not(any(all(windows, target_arch = "x86_64"), all(unix, any(target_arch = "x86_64", target_arch = "aarch64")))))]
    {
        let _ = (f, ctx);
        unreachable!("ccall is not supported on this platform")
    }
}
