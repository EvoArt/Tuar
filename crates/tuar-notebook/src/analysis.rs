use std::collections::BTreeSet;
use tuar_syntax::Expr;

type Names = BTreeSet<String>;

#[derive(Default, Debug)]
pub struct NamesUsed {
    pub reads: Names,
    pub writes: Names,
}

pub fn analyze(tree: &Expr) -> NamesUsed {
    let mut analyzer = Analyzer::default();
    analyzer.visit(tree, &Scope::default());
    analyzer.names
}

#[derive(Clone, Default)]
struct Scope {
    locals: Names,
    globals: Names,
    in_function: bool,
}

impl Scope {
    fn is_local(&self, name: &str) -> bool {
        self.locals.contains(name) && !self.globals.contains(name)
    }
}

#[derive(Default)]
struct Analyzer {
    names: NamesUsed,
}

fn assignment(head: &str) -> bool {
    matches!(
        head.trim_start_matches('.'),
        "=" | "+="
            | "-="
            | "*="
            | "/="
            | "\\="
            | "^="
            | "÷="
            | "%="
            | "|="
            | "&="
            | "⊻="
            | "//="
            | "<<="
            | ">>="
            | ">>>="
    )
}

fn binding_names(expr: &Expr, names: &mut Names) {
    match expr {
        Expr::Sym(name) => {
            names.insert(name.clone());
        }
        Expr::Node(head, args) => match head.as_str() {
            "tuple" | "parameters" => args.iter().for_each(|arg| binding_names(arg, names)),
            "::" if args.len() == 1 => {}
            "::" | "..." | "kw" | "=" | "call" | "where" | "curly" | "<:" => {
                if let Some(first) = args.first() {
                    binding_names(first, names);
                }
            }
            _ => {}
        },
        _ => {}
    }
}

fn callable(expr: &Expr) -> &Expr {
    let mut expr = expr;
    while matches!(expr.head(), Some("where" | "::")) && expr.args().len() >= 2 {
        expr = &expr.args()[0];
    }
    expr
}

pub(crate) fn method_signature(stmt: &Expr) -> Option<&Expr> {
    let [signature, _] = stmt.args() else {
        return None;
    };
    (stmt.is_head("function") || (stmt.is_head("=") && callable(signature).is_head("call")))
        .then_some(signature)
}

fn function_locals(expr: &Expr, locals: &mut Names, globals: &mut Names) {
    let Expr::Node(head, args) = expr else { return };
    match head.as_str() {
        "->" | "quote" | "inert" | "macro" | "module" | "generator" | "comprehension"
        | "flatten" => {}
        "function" => {
            if let Some(signature) = args.first() {
                binding_names(signature, locals);
            }
        }
        "=" if method_signature(expr).is_some() => binding_names(&args[0], locals),
        "global" => {
            for arg in args {
                binding_names(arg, globals);
                if let [_, value] = arg.args() {
                    function_locals(value, locals, globals);
                }
            }
        }
        "for" | "let" => function_locals(&args[1], locals, globals),
        "try" => {
            binding_names(&args[1], locals);
            for part in args {
                function_locals(part, locals, globals);
            }
        }
        "tuple" if !args.is_empty() && args.iter().all(|arg| arg.is_head("=")) => {
            for arg in args {
                function_locals(&arg.args()[1], locals, globals);
            }
        }
        // in a `@model`, `x ~ d`, `x .~ d` and `x := v` define x
        "call" if args.len() == 3 && args[0].as_sym() == Some("~") => {
            binding_names(&args[1], locals);
            function_locals(&args[2], locals, globals);
        }
        ".~" | ":=" if args.len() == 2 => {
            binding_names(&args[0], locals);
            function_locals(&args[1], locals, globals);
        }
        h if assignment(h) && !h.starts_with('.') && args.len() == 2 => {
            binding_names(&args[0], locals);
            function_locals(&args[1], locals, globals);
        }
        _ => {
            for arg in args {
                function_locals(arg, locals, globals);
            }
        }
    }
}

impl Analyzer {
    fn read(&mut self, name: &str, scope: &Scope) {
        if !scope.is_local(name) {
            self.names.reads.insert(name.into());
        }
    }

    fn write(&mut self, name: &str, scope: &Scope, rebinds: bool) {
        if !scope.is_local(name) && (!scope.in_function || rebinds || scope.globals.contains(name))
        {
            self.names.writes.insert(name.into());
        }
    }

    fn target(&mut self, expr: &Expr, scope: &Scope, rebinds: bool) {
        match expr {
            Expr::Sym(name) => {
                if rebinds {
                    self.read(name, scope);
                }
                self.write(name, scope, rebinds);
            }
            Expr::Node(head, args) => match head.as_str() {
                "tuple" | "parameters" => {
                    for arg in args {
                        self.target(arg, scope, rebinds);
                    }
                }
                "::" if args.len() == 2 => {
                    self.target(&args[0], scope, rebinds);
                    self.visit(&args[1], scope);
                }
                "..." => self.target(&args[0], scope, rebinds),
                "ref" | "." => {
                    self.target(&args[0], scope, true);
                    self.children(&args[1..], scope);
                }
                _ => self.visit(expr, scope),
            },
            _ => {}
        }
    }

    fn children(&mut self, args: &[Expr], scope: &Scope) {
        for arg in args {
            self.visit(arg, scope);
        }
    }

    fn parameter(&mut self, expr: &Expr, scope: &mut Scope) {
        // `let f(x) = ...`: a function of the block's own
        if expr.is_head("=") && expr.args().len() == 2 && callable(&expr.args()[0]).is_head("call") {
            binding_names(callable(&expr.args()[0]).args().first().unwrap_or(&Expr::Nothing), &mut scope.locals);
            self.function(&expr.args()[0], &expr.args()[1], scope, true);
            return;
        }
        match expr.head() {
            Some("parameters" | "tuple") => {
                for arg in expr.args() {
                    self.parameter(arg, scope);
                }
            }
            Some("kw" | "=") => {
                self.visit(&expr.args()[1], scope);
                self.parameter(&expr.args()[0], scope);
            }
            Some("::") => {
                if let Some(ty) = expr.args().last() {
                    self.visit(ty, scope);
                }
                binding_names(expr, &mut scope.locals);
            }
            Some("...") => self.parameter(&expr.args()[0], scope),
            _ => binding_names(expr, &mut scope.locals),
        }
    }

    fn function(&mut self, mut signature: &Expr, body: &Expr, outer: &Scope, named: bool) {
        let mut scope = Scope {
            in_function: true,
            globals: Names::new(),
            locals: outer.locals.clone(),
        };
        let mut return_types = Vec::new();
        while let [first, rest @ ..] = signature.args() {
            match signature.head() {
                Some("where") => {
                    for var in rest {
                        binding_names(var, &mut scope.locals);
                        if var.is_head("<:") || var.is_head(">:") {
                            self.children(&var.args()[1..], &scope);
                        }
                    }
                }
                Some("::") if named && !rest.is_empty() => return_types.extend(rest),
                _ => break,
            }
            signature = first;
        }
        if named && let [callee, params @ ..] = signature.args() {
            if let Some(name) = callee.as_sym() {
                self.write(name, outer, false);
            } else {
                self.visit(callee, &scope);
            }
            for param in params.iter().filter(|param| !param.is_head("parameters")) {
                self.parameter(param, &mut scope);
            }
            for param in params.iter().filter(|param| param.is_head("parameters")) {
                self.parameter(param, &mut scope);
            }
        } else {
            self.parameter(signature, &mut scope);
        }
        for ty in return_types {
            self.visit(ty, &scope);
        }
        function_locals(body, &mut scope.locals, &mut scope.globals);
        self.visit(body, &scope);
    }

    fn iteration(&mut self, spec: &Expr, scope: &mut Scope) {
        if spec.is_head("filter") {
            for item in &spec.args()[1..] {
                self.iteration(item, scope);
            }
            self.visit(&spec.args()[0], scope);
        } else if let [binding, iter] = spec.args() {
            self.visit(iter, scope);
            binding_names(binding, &mut scope.locals);
        }
    }

    fn import(&mut self, path: &Expr, scope: &Scope) {
        if path.is_head("as") {
            self.target(&path.args()[1], scope, false);
        } else if let Some(name) = path.args().last().and_then(Expr::as_sym) {
            self.write(name, scope, false);
        }
    }

    fn visit(&mut self, expr: &Expr, scope: &Scope) {
        let (head, args) = match expr {
            Expr::Sym(name) => return self.read(name, scope),
            Expr::Node(head, args) => (head.as_str(), args.as_slice()),
            _ => return,
        };
        if let Some(signature) = method_signature(expr) {
            self.function(signature, &args[1], scope, true);
            return;
        }
        match head {
            "quote" | "inert" | "export" | "public" => {}
            "function" => self.target(&args[0], scope, false),
            "->" => self.function(&args[0], &args[1], scope, false),
            "for" => {
                let mut inner = scope.clone();
                if args[0].is_head("block") {
                    for spec in args[0].stmts() {
                        self.iteration(spec, &mut inner);
                    }
                } else {
                    self.iteration(&args[0], &mut inner);
                }
                self.visit(&args[1], &inner);
            }
            "generator" => {
                let mut inner = scope.clone();
                for spec in &args[1..] {
                    self.iteration(spec, &mut inner);
                }
                // (as `let`: what the body assigns is its own)
                function_locals(&args[0], &mut inner.locals, &mut inner.globals);
                self.visit(&args[0], &inner);
            }
            "let" => {
                let mut inner = scope.clone();
                if args[0].is_head("block") {
                    for binding in args[0].stmts() {
                        self.parameter(binding, &mut inner);
                    }
                } else {
                    self.parameter(&args[0], &mut inner);
                }
                // names the body assigns are the block's own, as a function's are
                function_locals(&args[1], &mut inner.locals, &mut inner.globals);
                self.visit(&args[1], &inner);
            }
            "struct" | "abstract" => {
                let decl = &args[usize::from(head == "struct")];
                let mut names = Names::new();
                binding_names(decl, &mut names);
                for name in names {
                    self.write(&name, scope, false);
                }
                let mut signature = decl;
                let mut inner = scope.clone();
                if decl.is_head("<:") {
                    signature = &decl.args()[0];
                }
                if signature.is_head("curly") {
                    for param in &signature.args()[1..] {
                        binding_names(param, &mut inner.locals);
                        if param.is_head("<:") {
                            self.children(&param.args()[1..], &inner);
                        }
                    }
                }
                if decl.is_head("<:") {
                    self.children(&decl.args()[1..], &inner);
                }
                if let Some(body) = args.get(2) {
                    for field in body.stmts() {
                        if field.is_head("::") {
                            self.children(&field.args()[1..], &inner);
                        } else if field.as_sym().is_none() {
                            self.visit(field, &inner);
                        }
                    }
                }
            }
            "module" => self.target(&args[1], scope, false),
            "macro" => {
                let mut names = Names::new();
                binding_names(&args[0], &mut names);
                for name in names {
                    self.write(&format!("@{name}"), scope, false);
                }
            }
            "macrocall" if args[0].as_sym() == Some("Core.@doc") => {
                if let Some(definition) = args.get(2)
                    && (method_signature(definition).is_some()
                        || matches!(
                            definition.head(),
                            Some("struct" | "abstract" | "macro" | "module")
                        ))
                {
                    self.visit(definition, scope);
                }
            }
            "macrocall" if args[0].as_sym() == Some("@bind") => {
                if let Some(binding) = args.get(1) {
                    self.target(binding, scope, false);
                }
            }
            "import" | "using" => {
                for path in args {
                    if let (Some(":"), [module, imported @ ..]) = (path.head(), path.args()) {
                        if let Some(name) = module.args().last().and_then(Expr::as_sym) {
                            self.read(name, scope);
                        }
                        for name in imported {
                            self.import(name, scope);
                        }
                    } else {
                        self.import(path, scope);
                    }
                }
            }
            "kw" => self.visit(&args[1], scope),
            "tuple" if !args.is_empty() && args.iter().all(|arg| arg.is_head("=")) => {
                for arg in args {
                    self.visit(&arg.args()[1], scope);
                }
            }
            "call" => {
                self.visit(&args[0], scope);
                let mutating = args[0]
                    .as_sym()
                    .or_else(|| {
                        let [_, field] = args[0].args() else {
                            return None;
                        };
                        args[0]
                            .is_head(".")
                            .then_some(field.args().first()?.as_sym()?)
                    })
                    .is_some_and(|name| name.ends_with('!') && name != "!");
                let mut first = true;
                for arg in &args[1..] {
                    if mutating && first && !matches!(arg.head(), Some("parameters" | "kw")) {
                        self.target(arg, scope, true);
                        first = false;
                    } else {
                        self.visit(arg, scope);
                    }
                }
            }
            "try" => {
                self.visit(&args[0], scope);
                self.target(&args[1], scope, false);
                self.children(&args[2..], scope);
            }
            _ if assignment(head) && args.len() == 2 => {
                self.visit(&args[1], scope);
                self.target(&args[0], scope, head != "=");
            }
            _ => self.children(args, scope),
        }
    }
}
