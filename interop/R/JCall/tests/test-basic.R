library(JCall)

ok <- function(cond, what) if (!isTRUE(cond)) stop("FAILED: ", what) else cat("ok -", what, "\n")

j_setup()

# values both ways
ok(identical(j_eval("1 + 2"), 3L), "integer")
ok(identical(j_eval("1.5 * 2"), 3), "double")
ok(identical(j_eval("\"a\" * \"b\""), "ab"), "string")
ok(is.null(j_eval("nothing")), "nothing")
ok(identical(j_eval("[1.0, 2.0, 3.0]"), c(1, 2, 3)), "vector")
ok(identical(j_eval("[1 2; 3 4]"), matrix(c(1L, 3L, 2L, 4L), 2)), "matrix")
ok(identical(j_eval("[true, false]"), c(TRUE, FALSE)), "logical")
ok(identical(j_eval("1:4"), 1:4), "range")
ok(identical(j_eval("(a = 1, b = \"x\")"), list(a = 1L, b = "x")), "named tuple")
ok(identical(j_call("sum", c(1, 2, 3.5)), 6.5), "j_call")
ok(identical(j_call("round", 2.567, digits = 1L), 2.6), "keyword argument")
ok(identical(j_call("identity", c(1, NA, 3)), c(1, NA, 3)), "NA round trip")
ok(identical(j_call("identity", c("a", NA)), c("a", NA)), "NA string")
ok(identical(j_call("length", list(1, "a", TRUE)), 3L), "list")
m <- matrix(rnorm(6), 2)
ok(isTRUE(all.equal(j_call("identity", m), m)), "double matrix")
ok(isTRUE(all.equal(J$mean(c(1, 2, 4)), 7 / 3)), "J namespace")

# globals
j_assign("rx", c(1, 2, 3))
ok(identical(j_eval("sum(rx)"), 6), "j_assign")
ok(identical(j_get("rx"), c(1, 2, 3)), "j_get")
ok(j_exists("rx") && !j_exists("not_defined_here"), "j_exists")

# data frames
df <- data.frame(x = c(1, 2, 3, 4), y = c(2.1, 3.9, 6.2, 7.8), g = c("a", "b", "a", NA))
j_assign("df", df)
ok(identical(j_eval("nrow(df)"), 4L), "data frame to J")
back <- j_eval("df")
ok(identical(back$x, df$x) && identical(back$g, df$g), "data frame back")

# J objects
fit <- j_eval("lm(@formula(y ~ x), df)")
ok(inherits(fit, "JObject"), "JObject")
co <- j_call("coef", fit)
ok(abs(co[2] - lm(y ~ x, df)$coefficients[2]) < 1e-10, "lm agrees with R")
out <- capture.output(print(fit))
ok(any(grepl("x", out)), "print JObject")
f <- j_eval("x -> 3x")
ok(identical(f(2L), 6L), "J function as R function")

# R functions in J
j_assign("rsq", function(x) x^2)
ok(identical(j_eval("rsq(3.0)"), 9), "R function called from J")
ok(identical(j_eval("map(rsq, [1.0, 2.0])"), c(1, 4)), "R function in map")
j_assign("rtwice", function(g) g(g(1)))
ok(identical(j_eval("rtwice(x -> x + 10)"), 21), "nested callbacks")

# errors
e <- tryCatch(j_eval("error(\"boom\")"), error = function(e) conditionMessage(e))
ok(grepl("boom", e), "J error becomes R error")
ok(identical(j_eval("1 + 1"), 2L), "alive after error")
j_assign("rfail", function() stop("from R"))
e <- tryCatch(j_eval("rfail()"), error = function(e) conditionMessage(e))
ok(grepl("from R", e), "R error inside a callback")

# output
out <- capture.output(j_eval("println(\"hello from J\")"))
ok(identical(out, "hello from J"), "output")

# handles are released
invisible(gc())
n0 <- j_eval("_interop_live()")
for (i in 1:30) j_eval(sprintf("x -> x + %d", i))
invisible(gc()); invisible(gc())
j_eval("nothing")
ok(j_eval("_interop_live()") <= n0 + 2, "handles released")

cat("all JCall tests passed\n")
