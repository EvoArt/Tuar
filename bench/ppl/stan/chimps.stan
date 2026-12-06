// models.jl `chimps`
data {
  int N;
  array[N] int actor;
  array[N] int block;
  array[N] int treatment;
  array[N] int pulled;
}
parameters {
  real a_bar;
  real<lower=0> sigma_a;
  real<lower=0> sigma_g;
  vector[7] za;
  vector[6] zg;
  vector[4] b;
}
model {
  a_bar ~ normal(0, 1.5);
  sigma_a ~ exponential(1);
  sigma_g ~ exponential(1);
  za ~ std_normal();
  zg ~ std_normal();
  b ~ normal(0, 0.5);
  pulled ~ bernoulli_logit(a_bar + sigma_a * za[actor] + sigma_g * zg[block] + b[treatment]);
}
