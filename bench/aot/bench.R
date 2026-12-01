# Tuar compiled into an R package (examples/rpkg/tuarkernels) vs the same kernels in idiomatic R.
# Prints `RESULT <kernel> <impl> <seconds per call>`; run by bench/aot/run.sh.
suppressMessages(library(tuarkernels, lib.loc = Sys.getenv("RLIB")))
set.seed(1)
n <- 100000; p <- 10
X <- cbind(1, matrix(rnorm(n * (p - 1)), n))
beta <- rnorm(p) / 5
y <- as.double(runif(n) < plogis(drop(X %*% beta)))
z <- rnorm(200, 3, 2)

ll_r <- function(y, X, b) { eta <- drop(X %*% b); sum(y * eta - ifelse(eta > 0, eta + log1p(exp(-eta)), log1p(exp(eta)))) }
grad_r <- function(y, X, b) { eta <- drop(X %*% b); drop(crossprod(X, y - plogis(eta))) }
lp_r <- function(y, mu, logsd) { sd <- exp(logsd); sum(-0.5 * ((y - mu) / sd)^2) - length(y) * logsd - 0.5 * mu^2 / 100 }
rwmh_r <- function(y, n, step) {
  d <- matrix(0, n, 2); mu <- 0; logsd <- 0; lp <- lp_r(y, mu, logsd)
  for (t in 1:n) {
    mu2 <- mu + step * rnorm(1); logsd2 <- logsd + step * rnorm(1); lp2 <- lp_r(y, mu2, logsd2)
    if (log(runif(1)) < lp2 - lp) { mu <- mu2; logsd <- logsd2; lp <- lp2 }
    d[t, 1] <- mu; d[t, 2] <- exp(logsd)
  }
  d
}

stopifnot(abs(logistic_ll(y, X, beta) - ll_r(y, X, beta)) < 1e-6 * abs(ll_r(y, X, beta)))
stopifnot(max(abs(logistic_grad(y, X, beta) - grad_r(y, X, beta))) < 1e-6)

timeit <- function(f, reps) { f(); t <- system.time(for (i in seq_len(reps)) f())[["elapsed"]]; t / reps }
out <- function(k, impl, s) cat(sprintf("RESULT %s %s %.6g\n", k, impl, s))
out("logistic_ll", "tuarkernels", timeit(function() logistic_ll(y, X, beta), 50))
out("logistic_ll", "R", timeit(function() ll_r(y, X, beta), 50))
out("logistic_grad", "tuarkernels", timeit(function() logistic_grad(y, X, beta), 50))
out("logistic_grad", "R", timeit(function() grad_r(y, X, beta), 50))
out("rwmh_20000", "tuarkernels", timeit(function() rwmh_normal(z, 20000L, 0.3), 5))
out("rwmh_20000", "R", timeit(function() rwmh_r(z, 20000L, 0.3), 2))
