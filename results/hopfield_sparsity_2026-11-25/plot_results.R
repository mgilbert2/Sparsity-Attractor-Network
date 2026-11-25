# Render the experiment summaries with base R when Matplotlib is unavailable.
arguments <- commandArgs(trailingOnly = TRUE)
if (length(arguments) != 1) stop("Usage: Rscript plot_results.R OUTPUT_FOLDER")
output_folder <- arguments[[1]]

draw_family <- function(family) {
    # Plot the same four metrics for the hard and soft control grids.
    summary <- read.csv(file.path(output_folder, paste0(family, "_summary.csv")),
                        stringsAsFactors = FALSE, na.strings = "")
    if (family == "hard") {
        labels <- sprintf("%g%%\n(k=%d)", 100 * summary$sparsity, summary$k_active)
        title <- "Hard k-winner readout after 3 Hopfield sweeps"
        x_title <- "Fraction of hidden positions retained (40 hidden neurons)"
        color <- "#286A9D"
    } else {
        labels <- ifelse(is.na(summary$hidden_target), "none", summary$hidden_target)
        title <- "Soft activity penalty with 3 Hopfield sweeps"
        x_title <- "Requested mean activity target (none = no penalty)"
        color <- "#75509A"
    }
    metrics <- c("ab_after_ab", "ab_after_ac", "ac_after_ac", "mean_hidden")
    titles <- c("AB learned before AC", "AB retained after AC",
                "AC learned after AC", "Mean hidden activity on final recall probes")
    par(mfrow = c(2, 2), mar = c(5.2, 4.8, 3.3, 1), oma = c(0, 0, 4, 0),
        family = "sans", cex = 0.95)
    for (index in seq_along(metrics)) {
        metric <- metrics[[index]]
        means <- summary[[paste0(metric, "_mean")]]
        deviations <- summary[[paste0(metric, "_sd")]]
        y_title <- if (metric == "mean_hidden") "Mean activation" else "Recall fraction"
        # Establish axes and grid before adding the bars and deviations.
        positions <- barplot(means, plot = FALSE, width = 0.7, space = 0.55)
        plot(NA, xlim = c(0, max(positions) + 0.8), ylim = c(-0.04, 1.16),
             xlab = "", ylab = y_title, xaxt = "n", yaxt = "n", bty = "n",
             main = titles[[index]], cex.main = 1.02)
        abline(h = seq(0, 1, 0.2), col = "#E6E9ED", lwd = 0.8)
        rect(positions - 0.35, 0, positions + 0.35, means,
             col = color, border = NA)
        axis(1, at = positions, labels = labels, tick = FALSE, cex.axis = 0.9)
        axis(2, at = seq(0, 1, 0.2), las = 1, cex.axis = 0.9)
        positive <- deviations > 0
        if (any(positive)) {
            arrows(positions[positive], means[positive] - deviations[positive],
                   positions[positive], means[positive] + deviations[positive],
                   angle = 90, code = 3, length = 0.04, lwd = 1)
        }
        # Place values above the error bars so labels remain legible.
        text(positions, pmin(means + deviations + 0.035, 1.13),
             labels = sprintf("%.3f", means), cex = 0.82)
        if (index >= 3) mtext(x_title, side = 1, line = 3.5, cex = 0.8)
    }
    mtext(title, outer = TRUE, side = 3, line = 2.0, cex = 1.25, font = 2)
    mtext("Mean +/- sample SD across 5 matched seeds", outer = TRUE,
          side = 3, line = 0.5, cex = 0.9)
}

for (family in c("hard", "soft")) {
    png(file.path(output_folder, paste0(family, "_sparsity.png")),
        width = 1980, height = 1260, res = 180)
    draw_family(family)
    dev.off()
    svg(file.path(output_folder, paste0(family, "_sparsity.svg")),
        width = 11, height = 7)
    draw_family(family)
    dev.off()
    cat("Saved", family, "sparsity PNG and SVG plots\n")
}
