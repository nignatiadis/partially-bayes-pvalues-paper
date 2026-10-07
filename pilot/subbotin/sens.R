args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 6)
source(args[1])
X <- as.matrix(read.csv(args[2], header = FALSE, check.names = FALSE))
stopifnot(ncol(X) == 12, all(is.finite(X)))
alpha <- as.numeric(args[4])
RNGkind("Mersenne-Twister", "Inversion", "Rejection")
set.seed(as.integer(args[5]))
general <- SENS(X, alpha, option = "General")
set.seed(as.integer(args[6]))
gaussian <- SENS(X, alpha, option = "Gaussian")
for (decision in list(general$de, gaussian$de)) {
    stopifnot(length(decision) == nrow(X), !anyNA(decision), all(decision %in% c(0, 1)))
}
write.csv(data.frame(row = seq_len(nrow(X)), general = general$de,
                    gaussian = gaussian$de), args[3], row.names = FALSE)
saveRDS(list(general = general, gaussian = gaussian, session = sessionInfo(),
             general_seed = args[5], gaussian_seed = args[6]), paste0(args[3], ".rds"))
