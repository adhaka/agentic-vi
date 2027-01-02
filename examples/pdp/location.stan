data {
  int<lower=1> D;
  vector[D] y;
}
parameters {
  vector[D] theta;
}
model {
  theta ~ std_normal();
  y ~ normal(theta, 1);
}
