library(tuarkernels)

set.seed(42)
n <- 200
X <- cbind(1, rnorm(n), runif(n))
beta <- c(-0.3, 0.8, 1.5)
y <- as.double(runif(n) < plogis(drop(X %*% beta)))

# the log-likelihood agrees with R's
ll_r <- function(b) { eta <- drop(X %*% b); sum(y * eta - log1p(exp(eta))) }
stopifnot(abs(logistic_ll(y, X, beta) - ll_r(beta)) < 1e-10)

# the gradient agrees with finite differences
g <- logistic_grad(y, X, beta)
h <- 1e-6
fd <- sapply(1:3, function(j) { e <- replace(numeric(3), j, h); (ll_r(beta + e) - ll_r(beta - e)) / (2 * h) })
stopifnot(max(abs(g - fd)) < 1e-5)

# maximum likelihood agrees with glm
fit <- fit_logistic(y, X)
ref <- coef(glm(y ~ X - 1, family = binomial()))
stopifnot(max(abs(fit - ref)) < 1e-4)

# Tuar's errors become R errors
err <- tryCatch(logistic_ll(y[-1], X, beta), error = function(e) conditionMessage(e))
stopifnot(grepl("one row per observation", err))
err <- tryCatch(logistic_ll(y, X, "a"), error = function(e) conditionMessage(e))
stopifnot(grepl("numeric vector", err))

# integer input is converted; the caller's vectors are never modified
yi <- as.integer(y)
stopifnot(abs(logistic_ll(yi, X, beta) - ll_r(beta)) < 1e-10)

# a struct comes back as a named list
s <- summary_stats(c(2, 4, 4, 4, 5, 5, 7, 9))
stopifnot(identical(names(s), c("n", "mean", "sd", "min", "max")), s$n == 8L, s$mean == 5, abs(s$sd - sd(c(2, 4, 4, 4, 5, 5, 7, 9))) < 1e-12)

# R's RNG: set.seed makes the sampler reproducible
set.seed(7); a <- rwmh_normal(rnorm(30, 3, 2), 500, 0.4)
set.seed(7); b <- rwmh_normal(rnorm(30, 3, 2), 500, 0.4)
stopifnot(identical(a, b), dim(a) == c(500, 2))
cat("tuarkernels tests passed\n")
