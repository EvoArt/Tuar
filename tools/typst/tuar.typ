// Tuar in Typst. Put this file and tuar.wasm (crates/tuar-typst, built for
// wasm32-unknown-unknown) beside the document, then
//
//   #import "tuar.typ": tuar, tuar-inline
//   #tuar(```julia
//   x = randn(100)
//   scatter(x, 2 .* x)
//   ```)
//   The mean is #tuar-inline("round(mean(x), digits = 2)").
//
// Chunks run in document order and share variables. A plot comes back as CeTZ, so its text is
// set in the document's font; printed output and other values come back as raw text. A trailing
// semicolon hides a chunk's value. `echo: true` shows the code too.
//
// Each call passes the code of every chunk before it. The plugin keeps its session between calls
// and, when that code is what it has already run, runs only the new chunk; otherwise (after an
// edit, say) it runs the earlier chunks again first.

#let _tuar = plugin("tuar.wasm")
#let _chunks = state("tuar-chunks", ())

#let _source(code) = if type(code) == str { code } else { code.text }

// Typst lays a document out more than once. In the first pass the chunk list is not known yet
// (every chunk would see no earlier code and start a session of its own), so chunks run from the
// second pass on. The list then holds at least the chunk asking.
#let _ready() = _chunks.final().len() > 0

#let _run(code, kind) = {
  let earlier = _chunks.get().join("\u{0}", default: "")
  json(_tuar.run_chunk(bytes(earlier), bytes(code), bytes(kind)))
}

// The results of a chunk as content.
#let tuar(code, echo: false) = {
  let code = _source(code)
  context if _ready() {
    let r = _run(code, "block")
    if echo { raw(code, lang: "julia", block: true) }
    if r.printed != "" { raw(r.printed, block: true) }
    if r.error != none { block(text(fill: red.darken(30%), raw(r.error, block: true))) }
    if r.value != none { raw(r.value, block: true) }
    if r.graphic != none { align(center, eval(r.graphic, mode: "markup")) }
  }
  _chunks.update(c => c + (code,))
}

// The value of an expression, as text. Like a chunk, it runs after the chunks before it.
#let tuar-inline(code) = {
  let code = _source(code)
  context if _ready() {
    let r = _run(code, "inline")
    if r.error != none { text(fill: red.darken(30%), "??") } else { r.value }
  }
  _chunks.update(c => c + (code,))
}
