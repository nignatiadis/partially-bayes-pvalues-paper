# Figure 8
library(ggplot2)
chicks <- read.table("../data_applications/Slamming-the-sham/chickens.dat", header = TRUE)
p <- read.csv("../results/chickens_pvalues.csv")
bs <- as.matrix(read.csv("../results/chickens_draws.csv"))

# Match the height of the markers in both panels.
draw_key_marker <- function(...) {
  middle <- unit(0.5, "npc")
  half_height <- unit(1.8, "mm")
  grid::editGrob(draw_key_vline(...), y0 = middle - half_height, y1 = middle + half_height)
}

d <- data.frame(experiment = factor(rep(p$experiment, each = nrow(bs))), b = as.vector(bs))
i <- as.integer(d$experiment)
t <- abs(chicks$exposed_est[i] - 1)
se <- chicks$exposed_se[i]
d$tail <- pnorm(-t, d$b, se) + pnorm(t, d$b, se, lower.tail = FALSE)

boxplots <- ggplot(d, aes(y = experiment)) +
  theme_minimal() +
  theme(axis.text.y = element_text(size = 6), legend.position = "bottom") +
  labs(y = "Experiment")

# Posterior draws of the biases with markers at ± the exposed standard error.
s <- data.frame(i = rep(p$experiment, 2), x = c(-chicks$exposed_se, chicks$exposed_se))
a <- boxplots +
  geom_boxplot(aes(x = b), fill = "lightblue", alpha = 0.7, outlier.size = 0.5) +
  geom_segment(data = s, aes(x = x, xend = x, y = i - 0.55, yend = i + 0.55, color = "sigma"),
               alpha = 0.62, linewidth = 1.5, key_glyph = draw_key_marker) +
  scale_color_manual(values = "darkgreen", labels = expression(paste("±", sigma[i1])), name = "") +
  labs(x = expression(b[i]))
ggsave("bs_boxplots.pdf", a, width = 4, height = 6)

# Posterior draws of the tail probability with the three p-values.
markers <- data.frame(i = rep(p$experiment, 3),
                      x = c(p$pvalue_pb, p$pvalue_exp_only, p$pvalue_sham),
                      method = rep(c("pb", "exposed", "sham"), each = nrow(p)))
b <- boxplots +
  geom_boxplot(aes(x = tail), fill = "lightblue", alpha = 0.7, outlier.size = 0.5) +
  geom_segment(data = markers, aes(x = x, xend = x, y = i - 0.55, yend = i + 0.55, color = method),
               alpha = 0.62, linewidth = 1.5, key_glyph = draw_key_marker) +
  scale_x_log10() +
  scale_color_manual(breaks = c("pb", "exposed", "sham"),
                     values = c(pb = "darkgreen", exposed = "blue", sham = "red"),
                     labels = c("Partially Bayes p-value", "Exp only", "Sham"), name = "") +
  labs(x = "p-value (log scale)")
ggsave("pvalue_boxplots.pdf", b, width = 4, height = 6)
