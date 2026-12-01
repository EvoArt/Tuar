//! The tuarembed C API driven from Rust, as a host program would (no Julia or R needed).
use tuar_interop::wire::{op, tag, Writer};
use tuarembed::*;
use std::ffi::CString;

fn init() {
    let opts = CString::new("").unwrap();
    let mut err = std::ptr::null_mut();
    assert_eq!(tuarembed_init(opts.as_ptr(), &mut err), 0);
}

/// Send a request, collect output until the reply.
fn exchange(msg: &[u8]) -> (Vec<u8>, String) {
    assert_eq!(tuarembed_send(msg.as_ptr(), msg.len(), TUAREMBED_REQUEST), 0);
    let mut out = String::new();
    loop {
        let (mut buf, mut len) = (std::ptr::null_mut(), 0usize);
        let k = tuarembed_recv(1000, &mut buf, &mut len);
        if k == TUAREMBED_TIMEOUT {
            continue;
        }
        assert!(k > 0, "recv failed");
        let data = unsafe { std::slice::from_raw_parts(buf, len) }.to_vec();
        tuarembed_free(buf, len);
        match k {
            TUAREMBED_DONE => return (data, out),
            TUAREMBED_OUTPUT => out.push_str(&String::from_utf8_lossy(&data)),
            TUAREMBED_CALLBACK => panic!("no host runtime: Tuar should not call back"),
            _ => unreachable!(),
        }
    }
}

fn eval(code: &str, flags: u8) -> (Vec<u8>, String) {
    let mut w = Writer::new();
    w.u8(op::EVAL);
    w.u8(flags);
    w.str(code);
    exchange(&w.buf)
}

#[test]
fn api() {
    init();
    init(); // idempotent
    assert_eq!(tuarembed_wire_version(), tuar_interop::wire::VERSION);

    // 1 + 2 -> OK, INT 3
    let (r, _) = eval("1 + 2", 0);
    assert_eq!(r[0], tuar_interop::wire::OK);
    assert_eq!(r[1], tag::INT);
    assert_eq!(i64::from_le_bytes(r[2..10].try_into().unwrap()), 3);

    // a Float64 vector
    let (r, _) = eval("[1.5, 2.5]", 0);
    assert_eq!(&r[..3], &[0, tag::ARRAY, tuar_interop::wire::elt::FLOAT]);

    // printed output arrives as OUTPUT events, before the reply
    let (r, out) = eval("println(\"hi\"); 7", 0);
    assert_eq!(out, "hi\n");
    assert_eq!(r[1], tag::INT);

    // display flag
    let (r, out) = eval("[1 2; 3 4]", op::F_DISPLAY);
    assert_eq!(out, "2×2 Matrix{Int64}:\n 1  2\n 3  4\n");
    assert_eq!(r[1], tag::NOTHING);

    // errors are replies, and Tuar keeps working
    let (r, _) = eval("error(\"boom\")", 0);
    assert_eq!(r[0], tuar_interop::wire::ERR);
    assert!(String::from_utf8_lossy(&r).contains("boom"));

    // a closure comes back as a callable handle; call it through CALL
    let (r, _) = eval("x -> 2x", 0);
    assert_eq!(r[1], tag::HANDLE);
    assert_eq!(r[2], 0); // owner Tuar
    let id = u64::from_le_bytes(r[3..11].try_into().unwrap());
    assert_eq!(r[11] & 1, 1); // callable
    let mut w = Writer::new();
    w.u8(op::CALL);
    w.u8(0);
    w.handle(0, id, true, "Function");
    w.u8(tag::TUPLE);
    w.u64(1);
    w.u8(tag::INT);
    w.i64(21);
    w.u8(tag::NAMEDTUPLE);
    w.u64(0);
    let (r, _) = exchange(&w.buf);
    assert_eq!((r[0], r[1]), (0, tag::INT));
    assert_eq!(i64::from_le_bytes(r[2..10].try_into().unwrap()), 42);

    // release it
    let mut w = Writer::new();
    w.u8(op::RELEASE);
    w.u8(0);
    w.u64(1);
    w.u64(id);
    let (r, _) = exchange(&w.buf);
    assert_eq!(r[0], 0);
    let (r, _) = eval("_interop_live()", 0);
    assert_eq!(i64::from_le_bytes(r[2..10].try_into().unwrap()), 0);

    // a Tuar DataFrame goes out as DATAFRAME
    let (r, _) = eval("DataFrame(a = [1, 2], b = [\"x\", \"y\"])", 0);
    assert_eq!(r[1], tag::DATAFRAME);
}
