\name{tuarkernels}
\alias{tuarkernels}
\alias{logistic_ll}
\alias{logistic_grad}
\alias{rwmh_normal}
\alias{summary_stats}
\alias{fit_logistic}
\title{Functions compiled from Tuar}
\description{
Numerical kernels written in Tuar (\file{inst/tuar/kernels.tuar}) and compiled ahead of time to C by
\code{tuar build --r}. They run without Tuar or Julia.
}
\usage{
logistic_ll(y, X, beta)
logistic_grad(y, X, beta)
rwmh_normal(y, n, step)
summary_stats(x)
fit_logistic(y, X)
}
\arguments{
\item{y}{numeric response (0/1 for the logistic functions), or a numeric sample.}
\item{X}{numeric design matrix with one row per observation.}
\item{beta}{numeric coefficients, one per column of \code{X}.}
\item{n}{number of Metropolis iterations.}
\item{step}{random-walk step size.}
\item{x}{numeric vector.}
}
\value{
\code{logistic_ll}: the log-likelihood. \code{logistic_grad}: its gradient.
\code{rwmh_normal}: an \code{n} by 2 matrix of draws of the mean and standard deviation
(uses R's random number generator, so \code{set.seed} applies). \code{summary_stats}: a
named list (\code{n}, \code{mean}, \code{sd}, \code{min}, \code{max}). \code{fit_logistic}:
the maximum likelihood estimates.
}
\examples{
set.seed(1)
X <- cbind(1, rnorm(100))
y <- as.double(runif(100) < plogis(X \%*\% c(-0.5, 1)))
logistic_ll(y, X, c(0, 0))
fit_logistic(y, X)
summary_stats(rnorm(10))
d <- rwmh_normal(rnorm(50, 3, 2), 2000, 0.3)
colMeans(d[-(1:500), ])
}
