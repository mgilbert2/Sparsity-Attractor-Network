# Plot recorded experiment summaries using base R without extra packages.
arguments <- commandArgs(trailingOnly = TRUE)
output <- if (length(arguments)) arguments[1] else "results/high_sparsity_2026-12-02"
summary <- read.csv(file.path(output, "summary.csv"), check.names = FALSE)
counts <- sort(unique(summary$k_active))
steps <- sort(unique(summary$hopfield_steps))
active_labels <- paste0(format(100 * counts / 40, trim = TRUE), "%\n", "k=", counts)

draw_recall_map <- function() {
    # Put acquisition alongside retention so failed learning is visible.
    layout(matrix(1:4, nrow = 1), widths = c(1, 1, 1, 0.13))
    par(oma = c(3.5, 0, 5, 0), family = "sans")
    metrics <- c("ab_after_ab", "ab_after_ac", "ac_after_ac")
    titles <- c("AB learned before AC", "AB retained after AC", "AC learned after AC")
    colors <- hcl.colors(101, "YlGnBu", rev = TRUE)
    for (panel in seq_along(metrics)) {
        par(mar = c(5, 4.3, 2.5, 0.8))
        values <- matrix(NA_real_, nrow = length(counts), ncol = length(steps))
        for (column in seq_along(steps)) {
            group <- summary[summary$hopfield_steps == steps[column], ]
            values[, column] <- group[[paste0(metrics[panel], "_mean")]][match(counts, group$k_active)]
        }
        image(seq_along(counts), seq_along(steps), values, zlim = c(0, 1),
              col = colors, axes = FALSE, xlab = "Hidden positions retained", ylab = "",
              main = titles[panel], cex.main = 1.05,
              xlim = c(0.5, length(counts) + 0.5), ylim = c(0.5, length(steps) + 0.5))
        axis(1, at = seq_along(counts), labels = active_labels, tick = FALSE, cex.axis = 0.8)
        axis(2, at = seq_along(steps), labels = steps, las = 1, tick = FALSE)
        mtext("Hopfield sweeps per input", side = 2, line = 2.7)
        abline(v = seq(0.5, length(counts) + 0.5), h = seq(0.5, length(steps) + 0.5),
               col = "white", lwd = 2)
        for (column in seq_along(steps)) {
            for (row in seq_along(counts)) {
                value <- values[row, column]
                text(row, column, sprintf("%.1f%%", 100 * value), cex = 0.9,
                     col = if (value > 0.55) "white" else "#17232d")
            }
        }
    }
    par(mar = c(5, 0.4, 2.5, 2.8))
    legend_values <- seq(0, 1, length.out = 101)
    image(1, legend_values, matrix(legend_values, nrow = 1), col = colors,
          axes = FALSE, xlab = "", ylab = "")
    axis(4, at = seq(0, 1, 0.25), labels = c("0%", "25%", "50%", "75%", "100%"),
         las = 1, tick = FALSE, cex.axis = 0.8)
    mtext("Recall across sparsity and settling budgets", outer = TRUE, line = 3,
          font = 2, cex = 1.5)
    mtext("Mean across 10 matched seeds | 40 hidden neurons | 100 AB + 100 AC epochs",
          outer = TRUE, line = 1.2, cex = 0.95)
    mtext("2.5% retained = 97.5% zeroed. The hard gate follows recurrent settling. 0 sweeps = feedforward.",
          outer = TRUE, side = 1, line = 1.2, cex = 0.9)
}

draw_retention <- function() {
    # Show seed variability separately from the mean-only heatmaps.
    par(mfrow = c(2, 2), mar = c(4.8, 4.5, 2.4, 1), oma = c(1, 0, 4, 0), family = "sans")
    metrics <- c("ab_after_ab", "ab_after_ac", "ac_after_ac")
    colors <- c("#306da2", "#cf6b28", "#32805b")
    for (step_count in steps) {
        plot(NA, xlim = c(0.6, length(counts) + 0.4), ylim = c(0, 1.3), axes = FALSE,
             xlab = "Hidden positions retained", ylab = "Recall fraction",
             main = if (step_count == 0) "Feedforward (0 sweeps)" else paste("Hopfield:", step_count, "sweeps"))
        axis(1, at = seq_along(counts), labels = active_labels, cex.axis = 0.8, tick = FALSE)
        axis(2, at = seq(0, 1.25, 0.25), las = 1)
        abline(h = seq(0, 1.25, 0.25), col = "#e4e8ec")
        group <- summary[summary$hopfield_steps == step_count, ]
        group <- group[match(counts, group$k_active), ]
        for (index in seq_along(metrics)) {
            means <- group[[paste0(metrics[index], "_mean")]]
            deviations <- group[[paste0(metrics[index], "_sd")]]
            positions <- seq_along(counts) + (index - 2) * 0.12
            lines(positions, means, col = colors[index], type = "b", pch = c(16, 17, 15)[index])
            variable <- deviations > 0
            if (any(variable)) {
                arrows(positions[variable], pmax(0, means[variable] - deviations[variable]),
                       positions[variable], means[variable] + deviations[variable],
                       angle = 90, code = 3, length = 0.035, col = colors[index])
            }
        }
        if (step_count == 0) {
            legend("topright", legend = c("AB learned", "AB retained", "AC learned"),
                   col = colors, pch = c(16, 17, 15), lty = 1, bty = "n", cex = 0.8)
        }
    }
    mtext("Acquisition and retention: mean +/- sample SD across 10 seeds", outer = TRUE,
          line = 1.5, font = 2, cex = 1.3)
}

for (name in c("recall_map", "learning_and_retention")) {
    drawing <- if (name == "recall_map") draw_recall_map else draw_retention
    png(file.path(output, paste0(name, ".png")), width = 1900, height = 1100, res = 150)
    drawing()
    dev.off()
    svg(file.path(output, paste0(name, ".svg")), width = 12.67, height = 7.33)
    drawing()
    dev.off()
}
cat("Saved recall maps and learning/retention plots in", output, "\n")
