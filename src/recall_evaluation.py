"""Describe individual AB responses without changing historical recall scoring."""

import numpy as np


def _bc_line_geometry(reconstruction, target, same_cue_c):
    """Return the unclipped B-to-C projection and Euclidean line residual."""
    direction = same_cue_c - target
    squared_length = float(direction @ direction)
    if squared_length == 0:
        # Identical templates define a point, so the line is undefined.
        return None, None
    projection = float((reconstruction - target) @ direction / squared_length)
    closest_point = target + projection * direction
    residual = float(np.linalg.norm(reconstruction - closest_point))
    return projection, residual


def evaluate_ab_recall(net, task, *, ac_epochs, retrieval_k=None, tie_atol=1e-12,
                       retrieval_noise=None):
    """Return JSON-ready records for AB probes against every B and C item.

    ac_epochs is the number of AC epochs actually completed at this endpoint,
    not the requested count or a condition label. It is deliberately required:
    a unique C_i response is a learned same-cue competitor intrusion only after
    AC training, and otherwise is an untrained-C response.

    Candidate labels use zero-based pair indices, with all B items before all C
    items, exactly as in recall(). Distances are squared Euclidean distances.
    Nearest candidates within absolute distance tolerance tie_atol are ambiguous;
    there is no relative tolerance. target_rank is one-based, using the best
    rank in a tie; target_rank_max gives the other end of that tied rank range.
    target_vs_c_margin is d(C_i) - d(B_i), so positive values favor the target.

    bc_projection is the coefficient on the infinite line B_i + t*(C_i-B_i):
    B_i is 0 and C_i is 1. It is not clipped. bc_line_residual is the Euclidean
    distance from that line. Both are None for identical B_i/C_i templates.
    These exploratory measurements do not assign a blend category.

    legacy_correct and legacy_selected_candidate retain recall()'s first-argmin
    tie breaking, independently of the ambiguity-aware category. Evaluation
    forwards retrieval_k and optional fixed retrieval_noise without changing
    the network or task. Noise uses [probe, initialization/sweep, neuron] indices.
    """
    if (isinstance(ac_epochs, (bool, np.bool_))
            or not isinstance(ac_epochs, (int, np.integer)) or ac_epochs < 0):
        raise ValueError("ac_epochs must be the nonnegative number of completed AC epochs")
    if not np.isfinite(tie_atol) or tie_atol < 0:
        raise ValueError("tie_atol must be finite and nonnegative")

    noise_options = {} if retrieval_noise is None else {"retrieval_noise": retrieval_noise}
    reconstructions = net.forward(
        task.probe("AB"), retrieval_k=retrieval_k, **noise_options)[:, task.layout.bc]
    # Keep the same full candidate set even when C has never been trained.
    candidates = np.vstack([task.B, task.C])
    if not np.isfinite(reconstructions).all() or not np.isfinite(candidates).all():
        raise ValueError("Reconstructions and candidate vectors must be finite")
    distances = ((reconstructions[:, None, :] - candidates[None, :, :]) ** 2).sum(-1)
    labels = [f"{list_name}_{index}" for list_name in ("B", "C")
              for index in range(task.n_pairs)]

    records = []
    for index, (reconstruction, probe_distances) in enumerate(zip(reconstructions, distances)):
        legacy_winner = int(probe_distances.argmin())
        nearest = np.flatnonzero(np.isclose(
            probe_distances, probe_distances[legacy_winner], rtol=0, atol=tie_atol))
        ambiguity_reasons = []
        if len(nearest) > 1:
            # Duplicate winners cannot identify an item even at zero distance.
            distinct_vectors = len(np.unique(candidates[nearest], axis=0))
            if distinct_vectors > 1:
                ambiguity_reasons.append("tied_distances")
            if distinct_vectors < len(nearest):
                ambiguity_reasons.append("duplicate_candidates")
            category = "ambiguous"
        elif legacy_winner == index:
            category = "correct_target"
        elif legacy_winner == task.n_pairs + index:
            category = ("learned_same_cue_competitor_intrusion" if ac_epochs > 0
                        else "untrained_c_response")
        elif legacy_winner < task.n_pairs:
            category = "other_b"
        else:
            category = "other_c"

        # Rank all candidates, including ties away from the nearest response.
        target_distance = probe_distances[index]
        tied_with_target = np.isclose(probe_distances, target_distance,
                                      rtol=0, atol=tie_atol)
        closer = (probe_distances < target_distance) & ~tied_with_target
        target_rank = 1 + int(closer.sum())
        same_cue_c_index = task.n_pairs + index
        projection, residual = _bc_line_geometry(
            reconstruction, candidates[index], candidates[same_cue_c_index])
        records.append({
            "probe_index": index,
            "test_list": "AB",
            "ac_epochs": int(ac_epochs),
            "category": category,
            "ambiguity_reasons": ambiguity_reasons,
            "nearest_candidates": [labels[candidate] for candidate in nearest],
            "reconstructed_associate": reconstruction.tolist(),
            "candidate_distances": {
                label: float(distance) for label, distance in zip(labels, probe_distances)
            },
            "target_rank": target_rank,
            "target_rank_max": target_rank + int(tied_with_target.sum()) - 1,
            "target_vs_c_margin": float(probe_distances[same_cue_c_index] - target_distance),
            "bc_projection": projection,
            "bc_line_residual": residual,
            "legacy_selected_candidate": labels[legacy_winner],
            "legacy_correct": legacy_winner == index,
        })
    return records
