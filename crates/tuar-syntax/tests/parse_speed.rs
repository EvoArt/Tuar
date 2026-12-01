//! Parser throughput on the Tuar standard library (run with `--ignored --nocapture`).
#[test]
#[ignore]
fn parse_speed() {
    let src = include_str!("../../tuar-vm/src/stdlib/distributions.tuar");
    let mut best = f64::INFINITY;
    for _ in 0..20 {
        let t = std::time::Instant::now();
        tuar_syntax::parse_toplevel(src).unwrap();
        best = best.min(t.elapsed().as_secs_f64());
    }
    println!("distributions.tuar ({} bytes): {:.3} ms, {:.1} MB/s", src.len(), best * 1e3, src.len() as f64 / best / 1e6);
}

#[test]
#[ignore]
fn lex_speed() {
    let src = include_str!("../../tuar-vm/src/stdlib/distributions.tuar");
    let mut best = f64::INFINITY;
    let mut n = 0;
    for _ in 0..20 {
        let t = std::time::Instant::now();
        n = tuar_syntax::lexer::tokenize(src, 1).unwrap().len();
        best = best.min(t.elapsed().as_secs_f64());
    }
    println!("lexing distributions.tuar: {:.3} ms, {n} tokens", best * 1e3);
}
