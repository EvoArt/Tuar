use tuar_notebook::{CellKind, Display, Notebook, Status, analyze, split_cells};
use tuar_syntax::parse_toplevel;
use tuar_vm::Interp;

fn open(source: &str) -> Notebook {
    let mut notebook = Notebook::new(source, "test.tuar", Interp::new);
    notebook.run_all();
    notebook
}

fn scalar(notebook: &Notebook, index: usize) -> Option<&str> {
    match notebook.cells().nth(index)?.2.display.as_ref()? {
        Display::Scalar(text) => Some(text),
        _ => None,
    }
}

fn status(notebook: &Notebook, index: usize) -> Status {
    notebook.cells().nth(index).unwrap().2.status
}

#[test]
fn markers_track_lines_and_keep_empty_cells() {
    let cells = split_cells("# %%\r\na = 1\r\n# %% [markdown]\r\n# Title\r\n# %%\r\n");
    assert_eq!(cells.len(), 3);
    assert_eq!(cells[0].line, 2);
    assert_eq!(cells[0].source, "a = 1\r\n");
    assert_eq!(cells[1].kind, CellKind::Markdown);
    assert_eq!(cells[1].line, 4);
    assert_eq!(cells[2].source, "");
    assert_eq!(split_cells("x = 1").len(), 1);
}

#[test]
fn syntax_analysis_tracks_updates_and_scope() {
    let tree = parse_toplevel("for i in indices\n  v[i] = x\n  total += i\nend\npush!(w, last)\na .= new\nf(y::T) = begin\n localvar = y + offset\n localvar\nend\ng = [i + bias for i in indices]\n").unwrap();
    let names = analyze(&tree);
    for name in ["v", "total", "w", "a", "f", "g"] {
        assert!(names.writes.contains(name), "missing write: {name}");
    }
    for name in [
        "v", "total", "w", "a", "x", "last", "new", "T", "offset", "bias", "indices",
    ] {
        assert!(names.reads.contains(name), "missing read: {name}");
    }
    for name in ["i", "y", "localvar"] {
        assert!(
            !names.reads.contains(name) && !names.writes.contains(name),
            "local leaked: {name}"
        );
    }
}

#[test]
fn slider_runs_in_dependency_order_and_manual_mode_preserves_stale_output() {
    let mut notebook = open(
        "# %%\nscore = times(n)\n# %%\ntimes(x) = x * 3\n# %%\n@bind n Slider(1:10)\n# %%\nprintln(\"independent\")\n",
    );
    assert_eq!(scalar(&notebook, 0), Some("3"));
    notebook.set_slider(2, 4).unwrap();
    assert_eq!(scalar(&notebook, 0), Some("12"));
    notebook.set_reactive(false);
    notebook.set_slider(2, 7).unwrap();
    assert_eq!(status(&notebook, 0), Status::Stale);
    assert_eq!(scalar(&notebook, 0), Some("12"));
    assert_eq!(status(&notebook, 3), Status::Ready);
    notebook.run_cell(0).unwrap();
    assert_eq!(scalar(&notebook, 0), Some("21"));
    assert!(notebook.set_slider(2, 11).is_err());
}

#[test]
fn detects_cycles_and_duplicate_loop_writes_and_recovers() {
    let mut notebook = open(
        "# %%\nx = 10; y = 20\n# %%\nfor i in 1:2\n x = i\nend\n# %%\ny + 1\n# %%\na = b\n# %%\nb = a\n# %%\n42\n",
    );
    assert_eq!(status(&notebook, 0), Status::Error);
    assert_eq!(status(&notebook, 1), Status::Error);
    assert_eq!(status(&notebook, 2), Status::Blocked);
    assert_eq!(status(&notebook, 3), Status::Error);
    assert_eq!(scalar(&notebook, 5), Some("42"));
    notebook.edit(1, "z = 2".into()).unwrap();
    assert_eq!(scalar(&notebook, 2), Some("21"));
    notebook.edit(4, "b = 5".into()).unwrap();
    assert_eq!(scalar(&notebook, 3), Some("5"));
    notebook.edit(1, "x = 1".into()).unwrap();
    assert_eq!(status(&notebook, 2), Status::Blocked);
}

#[test]
fn hot_body_edit_and_signature_reset() {
    thread_local! { static CREATED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }
    fn interp() -> Interp {
        CREATED.with(|count| count.set(count.get() + 1));
        Interp::new()
    }
    let mut notebook = Notebook::new("# %%\nf(x::Int) = x + 1\n# %%\nf(2)\n", "test.tuar", interp);
    notebook.run_all();
    assert_eq!(scalar(&notebook, 1), Some("3"));
    notebook.edit(0, "f(x::Int) = x + 5".into()).unwrap();
    assert_eq!(scalar(&notebook, 1), Some("7"));
    assert_eq!(CREATED.with(std::cell::Cell::get), 1);
    notebook.edit(0, "f(x::String) = x".into()).unwrap();
    assert_eq!(CREATED.with(std::cell::Cell::get), 2);
    assert_eq!(status(&notebook, 1), Status::Error);
    notebook.edit(0, "f = 18".into()).unwrap();
    notebook.edit(1, "f".into()).unwrap();
    assert_eq!(scalar(&notebook, 1), Some("18"));
}

#[test]
fn displays_markdown_text_svg_and_tables() {
    let notebook = open(
        "# %% [markdown]\n# Demo\n# %%\nprintln(\"hello\"); 42\n# %%\nplot([1, 2], [3, 4])\n# %%\nDataFrame(x = [1, 2], y = [\"α\", \"β\"])\n",
    );
    let outputs: Vec<_> = notebook.cells().map(|(_, _, output)| output).collect();
    assert!(matches!(outputs[0].display, Some(Display::Markdown(ref text)) if text == "# Demo\n"));
    assert_eq!(outputs[1].printed, "hello\n");
    assert_eq!(scalar(&notebook, 1), Some("42"));
    assert!(
        matches!(outputs[2].display, Some(Display::Svg(ref svg)) if svg.starts_with("<svg")),
        "{:?}",
        outputs[2]
    );
    assert!(
        matches!(outputs[3].display, Some(Display::Table { ref columns, ref rows, .. })
        if columns == &["x", "y"] && rows[1] == ["2", "β"]),
        "{:?}",
        outputs[3]
    );
}

#[test]
fn syntax_error_reports_source_line_and_does_not_break_independent_cells() {
    let notebook = open("# %% [markdown]\n# Intro\n# %%\nx = (\n# %%\n7\n");
    let error = notebook.cells().nth(1).unwrap().2.error.as_deref().unwrap();
    assert!(error.contains("line 5"), "{error}");
    assert_eq!(scalar(&notebook, 2), Some("7"));
}

#[test]
fn dashboard_can_render_bars_and_index_table_columns() {
    let notebook = open(
        "# %%\nbar([3, 1, 2], [2, -2, 0]; color = \"#235747\")\n# %%\ndf = DataFrame(a = [1, 2], b = [4, 7]);\n# %%\nsum(df[:, 2])\n# %%\ndf[:, 3]\n",
    );
    let first = notebook.cells().next().unwrap().2;
    assert!(
        matches!(first.display, Some(Display::Svg(ref svg))
        // one group in the bar colour; the bar of height 0 draws nothing
        if svg.matches("<g fill=\"#235747\"").count() == 1
            && svg.split("<g fill=\"#235747\"").nth(1).unwrap().split("</g>").next().unwrap().matches("<rect ").count() == 2),
        "{first:?}"
    );
    assert_eq!(scalar(&notebook, 2), Some("11"));
    let invalid = notebook.cells().nth(3).unwrap().2;
    assert!(
        invalid
            .error
            .as_deref()
            .is_some_and(|error| error.contains("BoundsError")),
        "{invalid:?}"
    );
}

#[test]
fn sliders_can_include_zero_and_negative_values() {
    let mut notebook = open("# %%\n@bind offset Slider(-2:2)\n# %%\n2 * offset\n");
    assert_eq!(scalar(&notebook, 1), Some("-4"));
    notebook.set_slider(0, 0).unwrap();
    assert_eq!(scalar(&notebook, 1), Some("0"));
}

#[test]
fn let_blocks_and_models_keep_their_names_to_themselves() {
    let tree = parse_toplevel("let p = plot(x), q = 2\n  for i in 1:3\n    p = lines(p, y)\n  end\n  g(t) = t + q\n  p\nend\n@model function m(w)\n  a ~ Normal(0, s)\n  b .~ Normal.(a, 1)\n  c := a + offset\nend\n(mean = 1, total = z)\n").unwrap();
    let names = analyze(&tree);
    assert_eq!(names.writes.iter().map(String::as_str).collect::<Vec<_>>(), ["m"]);
    for name in ["x", "y", "s", "offset", "z"] {
        assert!(names.reads.contains(name), "missing read: {name}");
    }
    for name in ["p", "q", "i", "t", "g", "a", "b", "c", "w"] {
        assert!(!names.reads.contains(name), "local leaked: {name}");
    }
}

#[test]
fn trailing_comment_after_a_semicolon_hides_the_value() {
    let mut notebook = open("# %%\nx = 41;    # the answer, nearly\n# %%\nx + 1\n");
    notebook.run_all();
    assert!(notebook.cells().next().unwrap().2.display.is_none());
    assert_eq!(scalar(&notebook, 1), Some("42"));
}

#[test]
fn exports_a_page_with_maths_tables_and_folded_code() {
    use tuar_notebook::export::{Site, notebook_page};
    let source = "# %% [markdown]\n# A & B\n\n$\\alpha_i \\sim \\text{Normal}(0, 1)$ and <b>.\n# %%\n#| fold: Data\nx = 1 < 2;\n# %%\n#| echo: false\nx\n";
    let mut notebook = open(source);
    notebook.run_all();
    let page = notebook_page(&notebook, "a.html", "a.tuar");
    assert!(page.errors.is_empty());
    let html = Site { title: "A".into(), repository: None }.html(&[page], 0);
    for part in ["<math", "A &amp; B", "&lt;b&gt;", "<details", "Data"] {
        assert!(html.contains(part), "missing {part}");
    }
}
