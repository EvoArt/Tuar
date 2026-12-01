library(TuarCall)

ok <- function(cond, what) if (!isTRUE(cond)) stop("FAILED: ", what) else cat("ok -", what, "\n")

tuar_setup()

# values both ways
ok(identical(tuar_eval("1 + 2"), 3L), "integer")
ok(identical(tuar_eval("1.5 * 2"), 3), "double")
ok(identical(tuar_eval("\"a\" * \"b\""), "ab"), "string")
ok(is.null(tuar_eval("nothing")), "nothing")
ok(identical(tuar_eval("[1.0, 2.0, 3.0]"), c(1, 2, 3)), "vector")
ok(identical(tuar_eval("[1 2; 3 4]"), matrix(c(1L, 3L, 2L, 4L), 2)), "matrix")
ok(identical(tuar_eval("[true, false]"), c(TRUE, FALSE)), "logical")
ok(identical(tuar_eval("1:4"), 1:4), "range")
ok(identical(tuar_eval("(a = 1, b = \"x\")"), list(a = 1L, b = "x")), "named tuple")
ok(identical(tuar_call("sum", c(1, 2, 3.5)), 6.5), "tuar_call")
ok(identical(tuar_call("round", 2.567, digits = 1L), 2.6), "keyword argument")
ok(identical(tuar_call("identity", c(1, NA, 3)), c(1, NA, 3)), "NA round trip")
ok(identical(tuar_call("identity", c("a", NA)), c("a", NA)), "NA string")
ok(identical(tuar_call("length", list(1, "a", TRUE)), 3L), "list")
m <- matrix(rnorm(6), 2)
ok(isTRUE(all.equal(tuar_call("identity", m), m)), "double matrix")
ok(isTRUE(all.equal(Tuar$mean(c(1, 2, 4)), 7 / 3)), "Tuar namespace")

# globals
tuar_assign("rx", c(1, 2, 3))
ok(identical(tuar_eval("sum(rx)"), 6), "tuar_assign")
ok(identical(tuar_get("rx"), c(1, 2, 3)), "tuar_get")
ok(tuar_exists("rx") && !tuar_exists("not_defined_here"), "tuar_exists")

# data frames
df <- data.frame(x = c(1, 2, 3, 4), y = c(2.1, 3.9, 6.2, 7.8), g = c("a", "b", "a", NA))
tuar_assign("df", df)
ok(identical(tuar_eval("nrow(df)"), 4L), "data frame to Tuar")
back <- tuar_eval("df")
ok(identical(back$x, df$x) && identical(back$g, df$g), "data frame back")

# Tuar objects
fit <- tuar_eval("lm(@formula(y ~ x), df)")
ok(inherits(fit, "TuarObject"), "TuarObject")
co <- tuar_call("coef", fit)
ok(abs(co[2] - lm(y ~ x, df)$coefficients[2]) < 1e-10, "lm agrees with R")
out <- capture.output(print(fit))
ok(any(grepl("x", out)), "print TuarObject")
f <- tuar_eval("x -> 3x")
ok(identical(f(2L), 6L), "Tuar function as R function")

# R functions in Tuar
tuar_assign("rsq", function(x) x^2)
ok(identical(tuar_eval("rsq(3.0)"), 9), "R function called from Tuar")
ok(identical(tuar_eval("map(rsq, [1.0, 2.0])"), c(1, 4)), "R function in map")
tuar_assign("rtwice", function(g) g(g(1)))
ok(identical(tuar_eval("rtwice(x -> x + 10)"), 21), "nested callbacks")

# errors
e <- tryCatch(tuar_eval("error(\"boom\")"), error = function(e) conditionMessage(e))
ok(grepl("boom", e), "Tuar error becomes R error")
ok(identical(tuar_eval("1 + 1"), 2L), "alive after error")
tuar_assign("rfail", function() stop("from R"))
e <- tryCatch(tuar_eval("rfail()"), error = function(e) conditionMessage(e))
ok(grepl("from R", e), "R error inside a callback")

# output
out <- capture.output(tuar_eval("println(\"hello from Tuar\")"))
ok(identical(out, "hello from Tuar"), "output")

# handles are released
invisible(gc())
n0 <- tuar_eval("_interop_live()")
for (i in 1:30) tuar_eval(sprintf("x -> x + %d", i))
invisible(gc()); invisible(gc())
tuar_eval("nothing")
ok(tuar_eval("_interop_live()") <= n0 + 2, "handles released")

cat("all TuarCall tests passed\n")
