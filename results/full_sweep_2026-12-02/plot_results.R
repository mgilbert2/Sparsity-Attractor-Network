# Plot acquisition and retention for the requested 180-setting, 30-seed grid.
arguments <- commandArgs(trailingOnly = TRUE)
output <- if (length(arguments)) arguments[1] else "results/full_sweep_2026-12-02"
summary <- read.csv(file.path(output, "summary.csv"), check.names = FALSE)
widths <- c(40, 80, 200)
counts <- c(1, 2, 4, 6, 7, 8, 9, 10, 12, 16, 20, 32)
steps <- c(0, 1, 3, 5, 10)
metrics <- c("ab_after_ab", "ab_after_ac", "ac_after_ac")
metric_titles <- c("AB learned before AC", "AB retained after AC", "AC learned after AC")
colors <- c("#2166ac", "#bf5b17", "#238b45", "#756bb1", "#b32969")
shapes <- c(16, 17, 15, 18, 8)
full <- nrow(summary) == 180 && all(summary$n_seeds == 30)
completed_runs <- sum(summary$n_seeds)
status <- if (full) "5,400 networks | 30 matched seeds per setting" else
    paste0("PARTIAL: ", format(completed_runs, big.mark = ","), "/5,400 networks; only complete 30-seed settings shown")

# Show percentages with sufficient precision for 1/240 increments across seeds.
percent_label <- function(value) {
    sprintf("%.1f", 100 * value)
}

# Show all 60 mean recall values per width without confusing pending cells with zero.
draw_heatmap <- function(metric_index) {
    layout(matrix(1:4, nrow = 1), widths = c(1, 1, 1, 0.13))
    par(oma = c(3, 0, 5, 0), family = "sans")
    palette <- hcl.colors(101, "YlGnBu", rev = TRUE)
    for (width in widths) {
        par(mar = c(5, 4.6, 2.6, 0.6))
        values <- matrix(NA_real_, nrow = length(counts), ncol = length(steps))
        for (x in seq_along(counts)) {
            for (y in seq_along(steps)) {
                cell <- summary[summary$n_hidden == width & summary$k_active == counts[x] &
                                summary$hopfield_steps == steps[y] & summary$n_seeds == 30, ]
                if (nrow(cell) == 1) values[x, y] <- cell[[paste0(metrics[metric_index], "_mean")]]
            }
        }
        image(seq_along(counts), seq_along(steps), values, col = palette,
              zlim = c(0, 1), axes = FALSE, xlab = "Active positions kept (k)",
              ylab = "Recurrent sweeps", main = paste(width, "hidden neurons"),
              xlim = c(0.5, length(counts) + 0.5), ylim = c(0.5, length(steps) + 0.5))
        axis(1, at = seq_along(counts), labels = counts, tick = FALSE, cex.axis = 0.85)
        axis(2, at = seq_along(steps), labels = steps, las = 1, tick = FALSE)
        abline(v = seq(0.5, length(counts) + 0.5), h = seq(0.5, length(steps) + 0.5),
               col = "white", lwd = 1.5)
        for (x in seq_along(counts)) {
            for (y in seq_along(steps)) {
                value <- values[x, y]
                text(x, y, if (is.na(value)) "--" else percent_label(value), cex = 0.75,
                     col = if (!is.na(value) && value > 0.55) "white" else "#17232d")
            }
        }
    }
    par(mar = c(5, 0.3, 2.6, 3.2))
    ticks <- seq(0, 1, length.out = 101)
    image(1, ticks, matrix(ticks, nrow = 1), col = palette, axes = FALSE, xlab = "", ylab = "")
    axis(4, at = seq(0, 1, 0.25), labels = paste0(seq(0, 100, 25), "%"), las = 1,
         tick = FALSE, cex.axis = 0.85)
    mtext(paste0(metric_titles[metric_index], " (%)"), outer = TRUE, line = 3.2,
          font = 2, cex = 1.5)
    mtext(status, outer = TRUE, line = 1.4, cex = 0.95)
    mtext("Sparsity is k/N retained; hard gate after settling. 0 sweeps = feedforward. -- = pending.",
          side = 1, outer = TRUE, line = 1, cex = 0.85)
}

# Use a numerical k axis so the dense sampling around six to twelve stays proportional.
draw_curves <- function() {
    par(mfrow = c(1, 3), mar = c(4.7, 4.6, 2.8, 0.8),
        oma = c(1, 0, 5.4, 0), family = "sans")
    for (width in widths) {
        plot(NA, xlim = c(0, 33), ylim = c(0, 100), axes = FALSE,
             xlab = "Active positions kept (k)", ylab = "AB retained after AC (%)",
             main = paste(width, "hidden neurons"))
        abline(h = seq(0, 100, 25), col = "#e5e8eb", lwd = 0.8)
        axis(1, at = c(1, 4, 8, 12, 16, 20, 32))
        axis(2, at = seq(0, 100, 25), las = 1)
        for (index in seq_along(steps)) {
            group <- summary[summary$n_hidden == width & summary$hopfield_steps == steps[index] &
                             summary$n_seeds == 30, ]
            group <- group[order(group$k_active), ]
            if (!nrow(group)) next
            group <- group[match(counts, group$k_active), ]
            lines(counts, 100 * group$ab_after_ac_mean, type = "b",
                  col = colors[index], pch = shapes[index], lty = index, lwd = 1.6, cex = 0.8)
        }
    }
    mtext("Readout size and recurrence: memory retained after interference", outer = TRUE,
          line = 3.6, font = 2, cex = 1.3)
    mtext(status, outer = TRUE, line = 2.1, cex = 0.9)
    par(fig = c(0, 1, 0, 1), new = TRUE, mar = rep(0, 4), xpd = NA)
    plot.new()
    legend("top", inset = 0.1,
           legend = c("Feedforward (0)", "Hopfield (1)", "Hopfield (3)", "Hopfield (5)", "Hopfield (10)"),
           col = colors, pch = shapes, lty = seq_along(steps), bty = "n", horiz = TRUE, cex = 0.85)
    mtext("Points are means. Learning of both lists is shown in the companion heatmaps.",
          side = 1, line = -0.5, cex = 0.85)
}

for (name in c("ab_learning", "ab_retention", "ac_learning", "retention_by_width")) {
    metric_index <- match(name, c("ab_learning", "ab_retention", "ac_learning"))
    png(file.path(output, paste0(name, ".png")), width = 2700, height = 1000, res = 180)
    if (is.na(metric_index)) draw_curves() else draw_heatmap(metric_index)
    dev.off()
    svg(file.path(output, paste0(name, ".svg")), width = 15, height = 5.56)
    if (is.na(metric_index)) draw_curves() else draw_heatmap(metric_index)
    dev.off()
}
cat("Saved sweep figures:", status, "\n")
