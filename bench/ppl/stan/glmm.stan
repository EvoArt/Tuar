// models.jl `glmm` (poisson_log is Stan's idiom for Poisson(exp(η)))
data {
  int N;
  int G;
  array[N] int g;
  vector[N] x;
  array[N] int y;
}
parameters {
  real alpha;
  real beta;
  real<lower=0> sigma;
  vector[G] z;
}
model {
  alpha ~ normal(0, 1);
  beta ~ normal(0, 1);
  sigma ~ exponential(1);
  z ~ std_normal();
  y ~ poisson_log(alpha + sigma * z[g] + beta * x);
}
