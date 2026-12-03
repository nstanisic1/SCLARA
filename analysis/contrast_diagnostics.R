suppressPackageStartupMessages(library(posterior))
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 2)
x <- read.csv(args[1], check.names = FALSE)
chains <- unique(x$chain)
iterations <- unique(x$iteration)
stopifnot(identical(x$chain, rep(chains, each = length(iterations))))
stopifnot(identical(x$iteration, rep(iterations, length(chains))))
rows <- lapply(names(x)[-(1:2)], function(name) {
  m <- matrix(x[[name]], nrow = length(iterations), ncol = length(chains))
  a <- as_draws_array(array(m, dim = c(nrow(m), ncol(m), 1),
                           dimnames = list(NULL, NULL, name)))
  s <- as.data.frame(summarise_draws(a, "rhat", "ess_bulk", "ess_tail", "mcse_mean"))
  se <- mcse_quantile(m, probs = c(.025, .975))
  data.frame(variable = name, rhat = s$rhat, ess_bulk = s$ess_bulk,
             ess_tail = s$ess_tail, mcse_mean = s$mcse_mean,
             mcse_lower = se[1], mcse_upper = se[2])
})
write.csv(do.call(rbind, rows), args[2], row.names = FALSE)
