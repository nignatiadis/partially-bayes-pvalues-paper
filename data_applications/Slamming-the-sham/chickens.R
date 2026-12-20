library(rstan)
dir.create("../../results", showWarnings = FALSE)

chicks <- read.table("chickens.dat", header = TRUE)
J <- nrow(chicks)
y0 <- chicks$sham_est - 1
y1 <- chicks$exposed_est - 1
se0 <- chicks$sham_se
se1 <- chicks$exposed_se

fit <- stan("partially_bayes.stan", data = list(N = J, y = y0, se = se0),
            seed = 20261216, pars = c("mu_b", "sigma_b", "b"),
            chains = 4, cores = 4, iter = 501000, warmup = 1000,
            control = list(adapt_delta = 0.9), refresh = 50000)
check_hmc_diagnostics(fit)

# Average over all draws. Use every 500th draw for Figure 8.
bs <- as.matrix(fit, pars = "b")
pvalue_pb <- mcse <- numeric(J)
for (i in seq_len(J)) {
  p <- pnorm(-abs(y1[i]), bs[, i], se1[i]) +
       pnorm(abs(y1[i]), bs[, i], se1[i], lower.tail = FALSE)
  pvalue_pb[i] <- mean(p)
  batch_means <- colMeans(matrix(p, nrow = 5000))
  mcse[i] <- sd(batch_means) / sqrt(length(batch_means))
}

pvalues <- data.frame(experiment = seq_len(J), pvalue_pb,
                      pvalue_exp_only = 2 * pnorm(-abs(y1) / se1),
                      pvalue_sham = 2 * pnorm(-abs(y1 - y0) / sqrt(se1^2 + se0^2)), mcse)
write.csv(pvalues, "../../results/chickens_pvalues.csv", row.names = FALSE)
write.csv(bs[seq(500, nrow(bs), 500), ], "../../results/chickens_draws.csv", row.names = FALSE)

diagnostics <- apply(as.array(fit, pars = c("mu_b", "sigma_b", "b")), 3,
                     function(x) c(Rhat = Rhat(x), bulk_ESS = ess_bulk(x), tail_ESS = ess_tail(x)))
write.csv(t(diagnostics), "../../results/chickens_diagnostics.csv")
