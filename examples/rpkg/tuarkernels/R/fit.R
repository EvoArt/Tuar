#' Fit a logistic regression by maximum likelihood, with the log-likelihood and gradient
#' compiled from Tuar (see inst/tuar/kernels.tuar).
fit_logistic <- function(y, X) {
  X <- as.matrix(X)
  storage.mode(X) <- "double"
  y <- as.double(y)
  res <- stats::optim(rep(0, ncol(X)),
                      fn = function(b) -logistic_ll(y, X, b),
                      gr = function(b) -logistic_grad(y, X, b),
                      method = "BFGS")
  stats::setNames(res$par, colnames(X))
}
