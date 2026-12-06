// models.jl `cafes`
data {
  int N;
  int C;
  array[N] int cafe;
  vector[N] afternoon;
  vector[N] wait;
}
parameters {
  real a;
  real b;
  vector<lower=0>[2] sigma_cafe;
  real<lower=0> sigma;
  cholesky_factor_corr[2] L;
  matrix[2, C] z;
}
model {
  matrix[2, C] ab = rep_matrix([a, b]', C) + diag_pre_multiply(sigma_cafe, L) * z;
  a ~ normal(5, 2);
  b ~ normal(-1, 0.5);
  sigma_cafe ~ exponential(1);
  sigma ~ exponential(1);
  L ~ lkj_corr_cholesky(2);
  to_vector(z) ~ std_normal();
  wait ~ normal(to_vector(ab[1, cafe]) + to_vector(ab[2, cafe]) .* afternoon, sigma);
}
