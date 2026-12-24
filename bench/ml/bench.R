# The same fits with ranger, xgboost, glmnet and dbarts. Arguments: the data directory and the number of threads.
suppressMessages({library(ranger); library(xgboost); library(glmnet); library(dbarts)})
dir <- commandArgs(TRUE)[1]; nt <- as.integer(commandArgs(TRUE)[2]); if (is.na(nt)) nt <- 1L
tag <- if (nt > 1) paste0(" ", nt, " threads") else ""
tr <- read.csv(file.path(dir, "train.csv")); te <- read.csv(file.path(dir, "test.csv"))
x <- paste0("x", 1:20); X <- as.matrix(tr[x]); Xt <- as.matrix(te[x]); b <- as.integer(tr$s == "yes"); bt <- te$s == "yes"
rmse <- function(p) sqrt(mean((p - te$y)^2))
ll <- function(p) { p <- pmin(pmax(p, 1e-15), 1 - 1e-15); -mean(ifelse(bt, log(p), log(1 - p))) }
report <- function(lib, task, fit, score) {
  t <- numeric(4)
  for (i in 1:4) { set.seed(i); t[i] <- system.time(m <- fit())[["elapsed"]] }
  cat(sprintf("%s,%s,%.4f,%.4f,%.4f\n", paste0(lib, tag), task, t[1], min(t[-1]), score(m)))
}
report("ranger", "forest_reg", function() ranger(x = tr[x], y = tr$y, num.trees = 200, mtry = 6, min.bucket = 5, num.threads = nt), function(m) rmse(predict(m, te[x])$predictions))
report("ranger", "forest_class", function() ranger(x = tr[x], y = factor(tr$s), num.trees = 200, mtry = 4, min.bucket = 5, probability = TRUE, num.threads = nt), function(m) ll(predict(m, te[x])$predictions[, "yes"]))
xgb <- function(y, obj) function() xgb.train(list(objective = obj, max_depth = 4, eta = 0.1, tree_method = "hist", max_bin = 64, nthread = nt), xgb.DMatrix(X, label = y, nthread = nt), nrounds = 200)
report("xgboost", "boost_reg", xgb(tr$y, "reg:squarederror"), function(m) rmse(predict(m, xgb.DMatrix(Xt, nthread = nt))))
report("xgboost", "boost_class", xgb(b, "binary:logistic"), function(m) ll(predict(m, xgb.DMatrix(Xt, nthread = nt))))
report("glmnet", "lasso_reg_cv", function() cv.glmnet(X, tr$y), function(m) rmse(predict(m, Xt, s = "lambda.min")))
report("glmnet", "lasso_class_cv", function() cv.glmnet(X, b, family = "binomial"), function(m) ll(predict(m, Xt, s = "lambda.min", type = "response")))
report("dbarts", "bart_reg", function() bart2(X, tr$y, Xt, n.trees = 50, n.samples = 100, n.burn = 100, n.chains = 2, n.threads = nt, keepTrees = FALSE, verbose = FALSE), function(m) rmse(apply(m$yhat.test, length(dim(m$yhat.test)), mean)))
