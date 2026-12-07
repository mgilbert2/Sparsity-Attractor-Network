# Plot matched gate-location comparisons with base R and no extra packages.
args <- commandArgs(trailingOnly = TRUE)
output <- if (length(args)) args[1] else "results/recurrent_kwta_2026-12-06"
comparison <- read.csv(file.path(output, "comparison.csv"), stringsAsFactors = FALSE)
colors <- c(old = "#C16B32", new = "#087F8C", ff = "#687580", ab = "#386BB0", ac = "#B66B24")
panels <- list(c(40, 3), c(80, 3), c(200, 3), c(40, 6), c(40, 10))

save_plot <- function(stem, draw, width = 14, height = 8.5) {
  # Render the same standalone figure in raster and vector formats.
  png(file.path(output, paste0(stem, ".png")), width = width * 120, height = height * 120, res = 120)
  draw()
  dev.off()
  svg(file.path(output, paste0(stem, ".svg")), width = width, height = height)
  draw()
  dev.off()
}

select_panel <- function(width, sweeps) {
  # Keep category order identical across the old and new gate modes.
  rows <- comparison[comparison$n_hidden == width & comparison$hopfield_steps == sweeps, ]
  rows[order(rows$k_active), ]
}

base_panel <- function(rows, title) {
  # Use equal-spaced winner-count categories and the full recall range.
  x <- seq_len(nrow(rows))
  plot(x, rep(0, length(x)), type = "n", ylim = c(0, 100), xlim = c(0.6, length(x) + 0.4),
       xaxt = "n", xlab = "Winners retained (k)", ylab = "Recall (%)", main = title,
       las = 1, bty = "l", cex.main = 1.1)
  axis(1, at = x, labels = rows$k_active)
  abline(h = seq(0, 100, 25), col = "#E3E7EB", lwd = 0.8)
  x
}

draw_retention <- function() {
  # Compare matched recurrent settings with their feedforward reference.
  par(mfrow = c(2, 3), mar = c(4, 4.2, 3, 1), oma = c(1.5, 0, 3.5, 0), family = "sans")
  for (panel in panels) {
    rows <- select_panel(panel[1], panel[2])
    x <- base_panel(rows, sprintf("%d hidden units | %d sweeps", panel[1], panel[2]))
    ff <- select_panel(panel[1], 0)
    lines(x, 100 * ff$recurrent_ab_after_ac_mean, type = "b", pch = 1, col = colors["ff"], lty = 3, lwd = 1.5)
    for (mode in c("readout", "recurrent")) {
      offset <- if (mode == "readout") -0.07 else 0.07
      color <- colors[if (mode == "readout") "old" else "new"]
      mean <- 100 * rows[[paste0(mode, "_ab_after_ac_mean")]]
      deviation <- 100 * rows[[paste0(mode, "_ab_after_ac_sd")]]
      variable <- deviation > 0
      if (any(variable)) {
        arrows(x[variable] + offset, pmax(0, mean[variable] - deviation[variable]),
               x[variable] + offset, pmin(100, mean[variable] + deviation[variable]),
               angle = 90, code = 3, length = 0.04, col = adjustcolor(color, alpha.f = 0.5))
      }
      lines(x + offset, mean, type = "b", pch = if (mode == "readout") 17 else 16,
            col = color, lwd = 2, lty = if (mode == "readout") 2 else 1)
    }
  }
  plot.new()
  legend("topleft", inset = c(0.02, 0.05),
         legend = c("Old: gate after settling", "New: gate initially + each sweep", "Feedforward: 0 sweeps"),
         col = colors[c("old", "new", "ff")], lty = c(2, 1, 3), pch = c(17, 16, 1),
         lwd = c(2, 2, 1.5), bty = "n", cex = 1)
  text(0.02, 0.51, paste("AB recall after 100 AC epochs", "10 matched seeds per setting",
                         "Bars: mean +/- sample SD", "SD display clipped to [0, 100]",
                         "Category spacing is not numeric", sep = "\n"), adj = c(0, 1), cex = 1, col = "#46505A")
  mtext("Does kWTA inside Hopfield settling improve AB retention?", outer = TRUE, side = 3, line = 1.2, cex = 1.5, font = 2)
  mtext("Original 240- and 200-network grids rerun with the same seeds and training protocol", outer = TRUE, side = 1, line = 0.2, cex = 0.9)
}

draw_learning <- function() {
  # Show acquisition next to retention so weak learning cannot look protective.
  par(mfrow = c(2, 3), mar = c(4, 4.2, 3, 1), oma = c(1, 0, 3.5, 0), family = "sans")
  for (panel in panels) {
    rows <- select_panel(panel[1], panel[2])
    x <- base_panel(rows, sprintf("%d hidden units | %d sweeps", panel[1], panel[2]))
    for (metric in c("ab_after_ab", "ac_after_ac", "ab_after_ac")) {
      color <- colors[switch(metric, ab_after_ab = "ab", ac_after_ac = "ac", ab_after_ac = "new")]
      lines(x, 100 * rows[[paste0("recurrent_", metric, "_mean")]], type = "b",
            pch = switch(metric, ab_after_ab = 15, ac_after_ac = 17, ab_after_ac = 16), col = color, lwd = 2)
    }
    lines(x, 100 * rows$readout_ab_after_ac_mean, col = "#7A838B", lwd = 1.5, lty = 2)
  }
  plot.new()
  legend("topleft", inset = c(0.02, 0.05),
         legend = c("New: AB learned before AC", "New: AC learned", "New: AB retained after AC", "Old: AB retained after AC"),
         col = c(colors[c("ab", "ac", "new")], "#7A838B"), lty = c(1, 1, 1, 2),
         pch = c(15, 17, 16, NA), lwd = 2, bty = "n", cex = 1)
  text(0.02, 0.43, paste("Means across 10 matched seeds.", "Low acquisition limits what can", "be concluded about retention.", sep = "\n"),
       adj = c(0, 1), cex = 1, col = "#46505A")
  mtext("Learning both lists and retaining AB", outer = TRUE, side = 3, line = 1.2, cex = 1.5, font = 2)
}

draw_changes <- function() {
  # Display every sparse recurrent setting's paired mean retention change.
  par(mfrow = c(1, 2), mar = c(5, 8, 4, 1), oma = c(1, 0, 3, 0), family = "sans")
  for (experiment in c("high_240", "extreme_200")) {
    rows <- comparison[comparison$experiment == experiment & comparison$hopfield_steps > 0 &
                         comparison$k_active < comparison$n_hidden, ]
    rows <- rows[order(rows$retention_delta_mean), ]
    values <- 100 * rows$retention_delta_mean
    labels <- sprintf("%d/%d, %d sweeps", rows$k_active, rows$n_hidden, rows$hopfield_steps)
    limit <- max(5, ceiling(max(abs(100 * comparison$retention_delta_mean)) / 5) * 5)
    positions <- barplot(values, horiz = TRUE, names.arg = labels, las = 1, xlim = c(-limit, limit),
                         col = ifelse(values >= 0, colors["new"], colors["old"]), border = NA,
                         main = if (experiment == "high_240") "240-network grid (40 hidden)" else "200-network grid (80/200 hidden)",
                         xlab = "New minus old retention (percentage points)", cex.names = 0.9)
    abline(v = 0, col = "#46505A", lwd = 1)
    text(values + ifelse(values >= 0, 0.5, -0.5), positions, sprintf("%+.2f", values),
         adj = ifelse(values >= 0, 0, 1), cex = 0.8)
  }
  mtext("Matched-seed change from moving kWTA into recurrence", outer = TRUE, side = 3, line = 0.8, cex = 1.4, font = 2)
  mtext("Means of 10 paired seed differences per setting; positive values indicate better AB retention", outer = TRUE, side = 1, line = 0.1, cex = 0.9)
}

save_plot("retention_comparison", draw_retention)
save_plot("learning_and_retention", draw_learning)
save_plot("paired_changes", draw_changes, height = 9)
cat("Saved six PNG/SVG figures to", output, "\n")
