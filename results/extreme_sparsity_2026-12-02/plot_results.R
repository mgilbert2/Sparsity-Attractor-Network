# Render the original sweep and the wider-layer follow-up with acquisition checks.
arguments <- commandArgs(trailingOnly = TRUE)
output <- if (length(arguments)) arguments[1] else "results/extreme_sparsity_2026-12-02"
reference_path <- file.path(dirname(output), "high_sparsity_2026-12-02", "summary.csv")
reference <- read.csv(reference_path, check.names = FALSE)
new_path <- file.path(output, "summary.csv")
new_results <- if (file.exists(new_path)) read.csv(new_path, check.names = FALSE) else NULL
widths <- c(40, 80, 200)
metrics <- c("ab_after_ab", "ab_after_ac", "ac_after_ac")
metric_labels <- c("AB learned before AC", "AB retained after AC", "AC learned after AC")
model_colors <- c("#2166ac", "#bf5b17", "#238b45", "#756bb1")
model_shapes <- c(16, 17, 15, 18)

# Place quantitative axes and grid lines consistently across all panels.
draw_axes <- function(labels, title, y_label = "Recall (%)") {
    plot(NA, xlim = c(0.7, length(labels) + 0.3), ylim = c(0, 100),
         axes = FALSE, xlab = "", ylab = y_label, main = title, cex.main = 1.05)
    abline(h = seq(0, 100, 25), col = "#e5e8eb", lwd = 0.8)
    axis(2, at = seq(0, 100, 25), las = 1)
    axis(1, at = seq_along(labels), labels = labels, tick = FALSE, cex.axis = 0.8)
    mtext("Positions zeroed / winners kept", side = 1, line = 3.4, cex = 0.85)
}

# Overlay seed spread without treating sample standard deviation as uncertainty of a mean.
draw_series <- function(group, metric, index, series_count, show_spread = TRUE) {
    means <- 100 * group[[paste0(metric, "_mean")]]
    deviations <- 100 * group[[paste0(metric, "_sd")]]
    x <- seq_len(nrow(group)) + (index - (series_count + 1) / 2) * 0.065
    if (show_spread) {
        variable <- deviations > 0
        if (any(variable)) {
            arrows(x[variable], pmax(0, means[variable] - deviations[variable]),
                   x[variable], pmin(100, means[variable] + deviations[variable]),
                   angle = 90, code = 3, length = 0.035,
                   col = adjustcolor(model_colors[index], alpha.f = 0.6), lwd = 0.8)
        }
    }
    lines(x, means, col = model_colors[index], pch = model_shapes[index],
          type = "b", lty = index, lwd = 1.7, cex = 0.9)
}

# Show all three endpoints of the original 40-neuron, four-sweep-budget experiment.
draw_original <- function() {
    par(mfrow = c(1, 3), mar = c(5.7, 4.5, 2.6, 0.8),
        oma = c(1, 0, 5, 0), family = "sans")
    counts <- sort(unique(reference$k_active), decreasing = TRUE)
    labels <- paste0(format(100 * (1 - counts / 40), trim = TRUE), "%\nk=", counts)
    for (panel in seq_along(metrics)) {
        draw_axes(labels, metric_labels[panel])
        for (index in seq_along(c(0, 3, 6, 10))) {
            group <- reference[reference$hopfield_steps == c(0, 3, 6, 10)[index], ]
            group <- group[match(counts, group$k_active), ]
            draw_series(group, metrics[panel], index, 4, show_spread = FALSE)
        }
    }
    mtext("Original sweep: sparsity versus recurrence", outer = TRUE, line = 3.4,
          font = 2, cex = 1.35)
    par(fig = c(0, 1, 0, 1), new = TRUE, mar = rep(0, 4), xpd = NA)
    plot.new()
    legend("top", inset = 0.055,
           legend = c("Feedforward (0)", "Hopfield (3)", "Hopfield (6)", "Hopfield (10)"),
           col = model_colors, pch = model_shapes, lty = 1:4, bty = "n", horiz = TRUE, cex = 0.9)
    mtext("40 hidden neurons | 10 seeds per setting | means | equal spacing of tested settings",
          side = 1, line = -0.5, cex = 0.8)
}

# Compare old and new widths while keeping acquisition visible at extreme sparsity.
draw_followup <- function() {
    par(mfrow = c(3, 3), mar = c(4.9, 4.3, 2.2, 0.7),
        oma = c(1, 0, 5, 0), family = "sans")
    for (metric_index in seq_along(metrics)) {
        for (width in widths) {
            table <- if (width == 40) reference else new_results
            table <- table[table$n_hidden == width & table$hopfield_steps %in% c(0, 3), ]
            counts <- if (width == 40) c(40, 8, 4, 2, 1) else sort(unique(table$k_active), decreasing = TRUE)
            labels <- paste0(format(100 * (1 - counts / width), trim = TRUE), "%\nk=", counts)
            title <- if (metric_index == 1) paste(width, "hidden neurons") else ""
            draw_axes(labels, title, metric_labels[metric_index])
            for (index in 1:2) {
                group <- table[table$hopfield_steps == c(0, 3)[index], ]
                group <- group[match(counts, group$k_active), ]
                draw_series(group, metrics[metric_index], index, 2)
            }
        }
    }
    mtext("Higher sparsity retest: up to 99.5% zeroed", outer = TRUE, line = 3.3,
          font = 2, cex = 1.5)
    mtext("10 matched seeds | 100 AB + 100 AC epochs | mean +/- sample SD (clipped at 0-100%)",
          outer = TRUE, line = 1.7, cex = 0.9)
    par(fig = c(0, 1, 0, 1), new = TRUE, mar = rep(0, 4), xpd = NA)
    plot.new()
    legend("top", inset = 0.065,
           legend = c("Feedforward: 0 sweeps", "Hopfield: 3 sweeps"),
           col = model_colors[1:2], pch = model_shapes[1:2], lty = 1:2,
           bty = "n", horiz = TRUE, cex = 0.9)
    mtext("40-neuron panels reuse original results. Gate follows settling. Width changes capacity as well as sparse fraction.",
          side = 1, line = -0.5, cex = 0.8)
}

# Give retention its own larger view with raw seeds as well as group means.
draw_retention <- function() {
    par(mfrow = c(1, 3), mar = c(5.7, 4.5, 2.8, 0.8),
        oma = c(1, 0, 5, 0), family = "sans")
    original_raw <- read.csv(file.path(dirname(reference_path), "raw.csv"))
    new_raw <- read.csv(file.path(output, "raw.csv"))
    for (width in widths) {
        table <- if (width == 40) reference else new_results
        raw <- if (width == 40) original_raw else new_raw
        table <- table[table$n_hidden == width & table$hopfield_steps %in% c(0, 3), ]
        counts <- if (width == 40) c(40, 8, 4, 2, 1) else sort(unique(table$k_active), decreasing = TRUE)
        labels <- paste0(format(100 * (1 - counts / width), trim = TRUE), "%\nk=", counts)
        draw_axes(labels, paste(width, "hidden neurons"), "AB retained after AC (%)")
        for (index in 1:2) {
            steps <- c(0, 3)[index]
            for (count_index in seq_along(counts)) {
                seeds <- raw[raw$n_hidden == width & raw$k_active == counts[count_index] & raw$hopfield_steps == steps, ]
                x <- count_index + (index - 1.5) * 0.065 + (seeds$seed - 4.5) * 0.012
                points(x, 100 * seeds$ab_after_ac, pch = model_shapes[index], cex = 0.6,
                       col = adjustcolor(model_colors[index], alpha.f = 0.3))
            }
            group <- table[table$hopfield_steps == steps, ]
            group <- group[match(counts, group$k_active), ]
            draw_series(group, "ab_after_ac", index, 2, show_spread = FALSE)
        }
    }
    mtext("Does extreme sparsity preserve the first list?", outer = TRUE,
          line = 3.3, font = 2, cex = 1.4)
    par(fig = c(0, 1, 0, 1), new = TRUE, mar = rep(0, 4), xpd = NA)
    plot.new()
    legend("top", inset = 0.055,
           legend = c("Feedforward: 0 sweeps", "Hopfield: 3 sweeps"),
           col = model_colors[1:2], pch = model_shapes[1:2], lty = 1:2, bty = "n", horiz = TRUE)
    mtext("Large marks: 10-seed mean. Small marks: individual seeds. Check learning in the companion figure.",
          side = 1, line = -0.5, cex = 0.8)
}

drawings <- list(original_sweep = draw_original)
if (!is.null(new_results)) {
    drawings$learning_and_retention <- draw_followup
    drawings$retention_by_width <- draw_retention
}
for (name in names(drawings)) {
    tall <- name == "learning_and_retention"
    png(file.path(output, paste0(name, ".png")), width = 2300,
        height = if (tall) 1850 else 900, res = 170)
    drawings[[name]]()
    dev.off()
    svg(file.path(output, paste0(name, ".svg")), width = 13.53,
        height = if (tall) 10.88 else 5.29)
    drawings[[name]]()
    dev.off()
}
cat("Saved original and follow-up sweep figures in", output, "\n")
