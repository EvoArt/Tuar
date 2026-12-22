# Benchmark data: Friedman's function with noise columns (10,000 rows to train, 5,000 to test, 20 columns)
args <- commandArgs(TRUE); set.seed(1)
n <- 15000; p <- 20
X <- matrix(round(runif(n * p), 6), n, p); colnames(X) <- paste0("x", 1:p)
f <- 10 * sin(pi * X[, 1] * X[, 2]) + 20 * (X[, 3] - 0.5)^2 + 10 * X[, 4] + 5 * X[, 5]
y <- round(f + rnorm(n), 6)
s <- ifelse(runif(n) < plogis((f - mean(f)) / 2), "yes", "no")
d <- data.frame(X, y = y, s = s)
write.csv(d[1:10000, ], file.path(args[1], "train.csv"), row.names = FALSE, quote = FALSE)
write.csv(d[10001:n, ], file.path(args[1], "test.csv"), row.names = FALSE, quote = FALSE)
