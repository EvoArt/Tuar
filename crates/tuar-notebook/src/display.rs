use tuar_vm::{Interp, Value};

#[derive(Debug)]
pub enum Display {
    Text(String),
    Scalar(String),
    Svg(String),
    Markdown(String),
    Table {
        columns: Vec<String>,
        rows: Vec<Vec<String>>,
        total_rows: usize,
        total_columns: usize,
    },
}

pub(crate) fn render(interp: &mut Interp, value: &Value) -> Option<Display> {
    match value {
        Value::Nothing | Value::Func(_) | Value::Type(_) => return None,
        Value::Struct(s) => match interp.types.structs[s.def as usize].name.as_ref() {
            "Plot" | "Plot3" | "PlotFigure" => {
                if let Ok(Value::Str(svg)) =
                    tuar_vm::plot::b_svg(interp, &mut vec![value.clone()], &[])
                {
                    return Some(Display::Svg(svg.to_string()));
                }
            }
            "DataFrame" => {
                if let Some(table) = table(interp, &s.fields) {
                    return Some(table);
                }
            }
            _ => {}
        },
        _ => {}
    }
    // a package's figure
    if let Ok(Some(svg)) = tuar_vm::builtins::show_svg(interp, value) {
        return Some(Display::Svg(svg));
    }
    let text = tuar_vm::builtins::display_string(interp, value)
        .unwrap_or_else(|_| interp.types.show(value));
    if matches!(value, Value::Int(_) | Value::Float(_) | Value::Bool(_)) {
        Some(Display::Scalar(text))
    } else {
        Some(Display::Text(text))
    }
}

fn table(interp: &Interp, fields: &[Value]) -> Option<Display> {
    let [Value::Arr(names), Value::Arr(data), Value::Arr(masks)] = fields else {
        return None;
    };
    if names.len() != data.len() || masks.len() != data.len() {
        return None;
    }
    let total_columns = data.len();
    let limit = total_columns.min(30);
    let columns = (0..limit)
        .map(|i| match names.get(i) {
            Value::Sym(name) => name.to_string(),
            other => interp.types.show(&other),
        })
        .collect();
    let data: Vec<_> = (0..limit)
        .map(|i| match data.get(i) {
            Value::Arr(column) | Value::SArr(column) => Some(column),
            _ => None,
        })
        .collect::<Option<_>>()?;
    let total_rows = data.first().map_or(0, |column| column.len());
    if data.iter().any(|column| column.len() != total_rows) {
        return None;
    }
    let masks: Vec<_> = (0..limit).map(|i| masks.get(i)).collect();
    let rows = (0..total_rows.min(100)).map(|row| {
        data.iter().zip(&masks).map(|(column, mask)| {
            if matches!(mask, Value::Arr(mask) if row < mask.len() && matches!(mask.get(row), Value::Bool(true))) {
                return "missing".to_string();
            }
            match column.get(row) {
                Value::Str(text) => text.chars().take(500).collect(),
                // 6 significant digits, as Julia prints data frames
                Value::Float(x) => tuar_syntax::fmt::fmt_float_compact(x),
                value => interp.types.show(&value).chars().take(500).collect(),
            }
        }).collect()
    }).collect();
    Some(Display::Table {
        columns,
        rows,
        total_rows,
        total_columns,
    })
}
