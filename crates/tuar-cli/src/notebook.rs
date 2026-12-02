use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, TcpListener, TcpStream};
use std::path::Path;
use std::time::Duration;

use tuar_notebook::Document;
use tuar_vm::Interp;

const HTML: &str = include_str!("../../tuar-notebook/web/index.html");
const CSS: &str = include_str!("../../tuar-notebook/web/style.css");
const JS: &str = include_str!("../../tuar-notebook/web/notebook.js");
const WORKER: &str = include_str!("../../tuar-notebook/web/worker.js");
const WASI: &str = include_str!("../../tuar-notebook/web/wasi.js");
const MAX_HEADER: usize = 16 * 1024;
const MAX_SOURCE: usize = 8 * 1024 * 1024;

pub fn serve(args: &[String]) -> i32 {
    let usage = "usage: tuar notebook|dashboard file.tuar [--wasm tuar_wasm.wasm]";
    let (file, wasm) = match args {
        [_, flag] if flag == "--help" || flag == "-h" => {
            println!("{usage}");
            return 0;
        }
        [_, file] => (file, None),
        [_, file, flag, wasm] if flag == "--wasm" => (file, Some(wasm)),
        _ => {
            eprintln!("{usage}");
            return 2;
        }
    };
    let view = if args[0] == "dashboard" {
        "dashboard"
    } else {
        "notebook"
    };
    match listen(Path::new(file), wasm.map(Path::new), view) {
        Ok(()) => 0,
        Err(error) => {
            eprintln!("tuar {}: {error}", args[0]);
            1
        }
    }
}

fn listen(file: &Path, wasm_file: Option<&Path>, view: &str) -> io::Result<()> {
    let file = file.canonicalize()?;
    if file.metadata()?.len() > (MAX_SOURCE - 32) as u64 {
        return Err(io::Error::other("Notebook source is larger than 8 MiB."));
    }
    let source = std::fs::read_to_string(&file)?;
    let wasm = wasm_file.map(std::fs::read).transpose()?;
    let mut document = Document::new(&source, &file.to_string_lossy(), native_interp);
    let token = token()?;
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
    let host = listener.local_addr()?.to_string();
    let origin = format!("http://{host}");
    let runtime = if wasm.is_some() { "wasm" } else { "native" };
    let mut filename = String::new();
    for byte in file
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .bytes()
    {
        write!(filename, "%{byte:02X}").unwrap();
    }
    println!("Open {origin}/#token={token}&view={view}&runtime={runtime}&name={filename}");
    io::stdout().flush()?;

    for stream in listener.incoming() {
        let mut stream = stream?;
        let _ = handle(
            &mut stream,
            &host,
            &origin,
            &token,
            &source,
            wasm.as_deref(),
            &mut document,
        );
    }
    Ok(())
}

fn native_interp() -> Interp {
    let mut interp = Interp::new();
    tuar_jit::install(&mut interp);
    interp
}

fn handle(
    stream: &mut TcpStream,
    host: &str,
    origin: &str,
    token: &str,
    source: &str,
    wasm: Option<&[u8]>,
    document: &mut Document,
) -> io::Result<()> {
    let timeout = Some(Duration::from_secs(3));
    stream.set_read_timeout(timeout)?;
    stream.set_write_timeout(timeout)?;
    let mut reader = BufReader::new(&mut *stream);
    let request = match Request::read(&mut reader) {
        Ok(request) => request,
        Err(error) => {
            return reply(
                stream,
                "400 Bad Request",
                "text/plain",
                error.to_string().as_bytes(),
            );
        }
    };
    let header = |key| request.headers.get(key).map(String::as_str);
    if header("host") != Some(host) || header("origin").is_some_and(|value| value != origin) {
        return reply(
            stream,
            "403 Forbidden",
            "text/plain",
            b"Wrong host or origin.",
        );
    }

    match (request.method.as_str(), request.path.as_str()) {
        ("GET", "/") => reply(stream, "200 OK", "text/html", HTML.as_bytes()),
        ("GET", "/style.css") => reply(stream, "200 OK", "text/css", CSS.as_bytes()),
        ("GET", "/notebook.js") => reply(stream, "200 OK", "text/javascript", JS.as_bytes()),
        ("GET", "/worker.js") if wasm.is_some() => {
            reply(stream, "200 OK", "text/javascript", WORKER.as_bytes())
        }
        ("GET", "/wasi.js") if wasm.is_some() => {
            reply(stream, "200 OK", "text/javascript", WASI.as_bytes())
        }
        ("GET", "/tuar.wasm") if wasm.is_some() => {
            reply(stream, "200 OK", "application/wasm", wasm.unwrap())
        }
        ("GET", "/source") | ("POST", "/session") => {
            if header("x-tuar-token") != Some(token) {
                return reply(
                    stream,
                    "403 Forbidden",
                    "text/plain",
                    b"Notebook token required.",
                );
            }
            if request.method == "GET" {
                return reply(stream, "200 OK", "text/plain", source.as_bytes());
            }
            if wasm.is_some() {
                return reply(
                    stream,
                    "404 Not Found",
                    "text/plain",
                    b"This session runs in the browser.",
                );
            }
            let size = header("content-length").and_then(|value| value.parse::<usize>().ok());
            let Some(size) = size.filter(|&n| n <= MAX_SOURCE) else {
                return reply(
                    stream,
                    "400 Bad Request",
                    "text/plain",
                    b"Invalid command length.",
                );
            };
            if header("transfer-encoding").is_some()
                || !header("content-type").is_some_and(plain_utf8)
            {
                return reply(
                    stream,
                    "400 Bad Request",
                    "text/plain",
                    b"Expected a UTF-8 text command.",
                );
            }
            let mut bytes = vec![0; size];
            reader.read_exact(&mut bytes)?;
            let Ok(command) = std::str::from_utf8(&bytes) else {
                return reply(
                    stream,
                    "400 Bad Request",
                    "text/plain",
                    b"Invalid UTF-8 command.",
                );
            };
            match document.command(command) {
                Ok(()) => reply(
                    stream,
                    "200 OK",
                    "application/json",
                    document.snapshot().as_bytes(),
                ),
                Err(error) => reply(stream, "400 Bad Request", "text/plain", error.as_bytes()),
            }
        }
        _ => reply(stream, "404 Not Found", "text/plain", b"Not found."),
    }
}

fn plain_utf8(value: &str) -> bool {
    let (mime, charset) = value.split_once(';').unwrap_or((value, ""));
    mime.trim().eq_ignore_ascii_case("text/plain")
        && (charset.is_empty() || charset.trim().eq_ignore_ascii_case("charset=utf-8"))
}

struct Request {
    method: String,
    path: String,
    headers: BTreeMap<String, String>,
}

impl Request {
    fn read(reader: &mut impl BufRead) -> io::Result<Self> {
        let mut reader = reader.take(MAX_HEADER as u64);
        let invalid = || io::Error::other("Invalid HTTP request.");
        let mut line = String::new();
        reader.read_line(&mut line)?;
        let Some(line_end) = line.strip_suffix("\r\n") else {
            return Err(invalid());
        };
        let mut parts = line_end.split(' ');
        let method = parts.next().ok_or_else(invalid)?.to_string();
        let path = parts.next().ok_or_else(invalid)?.to_string();
        if parts.next() != Some("HTTP/1.1") || parts.next().is_some() {
            return Err(invalid());
        }
        let mut headers = BTreeMap::new();
        loop {
            line.clear();
            reader.read_line(&mut line)?;
            let Some(line_end) = line.strip_suffix("\r\n") else {
                return Err(invalid());
            };
            if line_end.is_empty() {
                break;
            }
            let (key, value) = line_end.split_once(':').ok_or_else(invalid)?;
            if key.is_empty() || !key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-') {
                return Err(invalid());
            }
            if headers
                .insert(key.to_ascii_lowercase(), value.trim().to_string())
                .is_some()
            {
                return Err(invalid());
            }
        }
        Ok(Self {
            method,
            path,
            headers,
        })
    }
}

fn reply(stream: &mut TcpStream, status: &str, content_type: &str, body: &[u8]) -> io::Result<()> {
    let charset = if content_type.starts_with("text/") {
        "; charset=utf-8"
    } else {
        ""
    };
    write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}{charset}\r\nContent-Length: {}\r\n\
        Connection: close\r\nCache-Control: no-store\r\nReferrer-Policy: no-referrer\r\n\
        X-Content-Type-Options: nosniff\r\nContent-Security-Policy: default-src 'none'; \
        script-src 'self' 'wasm-unsafe-eval'; style-src 'self'; img-src blob:; worker-src 'self'; \
        connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'\r\n\r\n",
        body.len()
    )?;
    stream.write_all(body)
}

fn token() -> io::Result<String> {
    let mut bytes = [0; 32];
    random(&mut bytes)?;
    let mut encoded = String::with_capacity(64);
    for byte in bytes {
        write!(encoded, "{byte:02x}").unwrap();
    }
    Ok(encoded)
}

#[cfg(unix)]
fn random(bytes: &mut [u8; 32]) -> io::Result<()> {
    std::fs::File::open("/dev/urandom")?.read_exact(bytes)
}

#[cfg(windows)]
fn random(bytes: &mut [u8; 32]) -> io::Result<()> {
    #[link(name = "bcrypt")]
    unsafe extern "system" {
        fn BCryptGenRandom(
            algorithm: *mut std::ffi::c_void,
            buffer: *mut u8,
            length: u32,
            flags: u32,
        ) -> i32;
    }
    // BCRYPT_USE_SYSTEM_PREFERRED_RNG allows a null algorithm handle.
    let status = unsafe { BCryptGenRandom(std::ptr::null_mut(), bytes.as_mut_ptr(), 32, 2) };
    if status == 0 {
        Ok(())
    } else {
        Err(io::Error::other(format!(
            "BCryptGenRandom failed ({status:#x})"
        )))
    }
}
