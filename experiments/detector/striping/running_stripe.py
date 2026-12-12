import numpy as np
from scipy.ndimage import median_filter


def has_moving_stripe(
    data,
    integration_axis=0,
    group_axis=1,
    row_axis=2,
    column_axis=3,
    velocities=(-1, 1),
    width=2,
    baseline_window=15,
    min_coverage=0.7,
    n_permutations=200,
    significance=0.01,
    random_state=42,
    return_diagnostics=False,
):
    """
    Detect a coherent moving horizontal stripe in detector ramps.

    The detector removes stable spatial structure, constructs
    row-residual profiles, and searches for linear trajectories
    across integrations.

    Stripe amplitude may vary between integrations.

    Parameters
    ----------
    data : ndarray
        Four-dimensional detector ramp data.
    integration_axis, group_axis, row_axis, column_axis : int
        Axis indices for the detector dimensions.
    velocities : sequence of int
        Candidate row displacements per integration.
    width : int
        Number of adjacent rows used for detection.
    baseline_window : int
        Median-filter window along the row axis.
    min_coverage : float
        Minimum fraction of integrations within the detector.
    n_permutations : int
        Number of permutations used for significance testing.
    significance : float
        Maximum empirical p-value for detection.
    random_state : int
        Random seed.
    return_diagnostics : bool
        Return diagnostic measurements when True.

    Returns
    -------
    bool or tuple
        Detection result and optional diagnostics.
    """
    data = np.asarray(data)

    if data.ndim != 4:
        raise ValueError("Expected four-dimensional ramp data")

    axes = (integration_axis, group_axis, row_axis, column_axis)

    if len(set(ax % 4 for ax in axes)) != 4:
        raise ValueError("Axes must be distinct")

    # Standardize to (integration, group, row, column).
    data = np.moveaxis(data, axes, (0, 1, 2, 3))

    nint, ngroup, ny, nx = data.shape

    if nint < 3:
        raise ValueError("At least three integrations required")

    if not 1 <= width <= ny:
        raise ValueError("Invalid stripe width")

    if baseline_window < 3 or baseline_window % 2 == 0:
        raise ValueError("baseline_window must be odd >= 3")

    if not 0 < min_coverage <= 1:
        raise ValueError("min_coverage must be in (0, 1]")

    if n_permutations < 1:
        raise ValueError("n_permutations must be positive")

    if not 0 < significance < 1:
        raise ValueError("significance must be in (0, 1)")

    velocities = tuple(int(v) for v in velocities)

    if not velocities or any(v == 0 for v in velocities):
        raise ValueError("Supply nonzero velocities")

    # --------------------------------------------------
    # 1. Construct row profiles.
    # --------------------------------------------------

    # Collapse columns, then groups.
    profiles = np.nanmedian(np.nanmedian(data, axis=3), axis=1)

    # Remove the detector-fixed row pattern.
    reference = np.nanmedian(profiles, axis=0)

    residual = profiles - reference

    # Remove integration-wide offsets.
    residual = residual - np.nanmedian(residual, axis=1, keepdims=True)

    # Remove broad row-dependent variations.
    baseline = median_filter(residual, size=(1, baseline_window), mode="reflect")

    excess = residual - baseline

    # --------------------------------------------------
    # 2. Score adjacent row windows.
    # --------------------------------------------------

    squared = excess**2

    cumulative = np.pad(np.cumsum(squared, axis=1), ((0, 0), (1, 0)))

    pair_score = np.sqrt(
        np.maximum(cumulative[:, width:] - cumulative[:, :-width], 0.0)
    )

    # --------------------------------------------------
    # 3. Search coherent trajectories.
    # --------------------------------------------------

    def search_trajectory(scores):
        nint, nrows = scores.shape

        integrations = np.arange(nint)
        best = None

        for velocity in velocities:
            for start_row in range(nrows):
                positions = start_row + velocity * integrations

                valid = (positions >= 0) & (positions < nrows)

                coverage = np.mean(valid)

                if coverage < min_coverage:
                    continue

                idx = integrations[valid]
                rows = positions[valid]

                values = scores[idx, rows]

                score = np.mean(values)

                if best is None or score > best["score"]:
                    best = {
                        "start_row": start_row,
                        "velocity": velocity,
                        "positions": positions,
                        "valid": valid,
                        "score": float(score),
                        "coverage": float(coverage),
                        "amplitudes": values,
                    }

        return best

    observed = search_trajectory(pair_score)

    if observed is None:
        raise ValueError("No trajectory satisfies min_coverage")

    # --------------------------------------------------
    # 4. Empirical significance test.
    # --------------------------------------------------

    rng = np.random.default_rng(random_state)

    null_scores = np.empty(n_permutations)

    for j in range(n_permutations):
        permutation = rng.permutation(nint)

        shuffled = pair_score[permutation]

        null_result = search_trajectory(shuffled)

        null_scores[j] = null_result["score"]

    p_value = (1 + np.count_nonzero(null_scores >= observed["score"])) / (
        n_permutations + 1
    )

    detected = bool(p_value <= significance)

    # --------------------------------------------------
    # 5. Return result.
    # --------------------------------------------------

    if return_diagnostics:
        diagnostics = {
            "profiles": profiles,
            "residual": residual,
            "excess": excess,
            "pair_score": pair_score,
            "trajectory": observed,
            "null_scores": null_scores,
            "p_value": float(p_value),
        }

        return detected, diagnostics

    return detected


# example usage
# detected, diagnostics = has_moving_stripe(
#     dark_data,
#     velocities=(-1, 1),
#     width=2,
#     n_permutations=200,
#     significance=0.01,
#     return_diagnostics=True,
# )

# trajectory = diagnostics["trajectory"]

# print("Moving stripe:", detected)
# print("Start row:", trajectory["start_row"])
# print("Velocity:", trajectory["velocity"])
# print("Coverage:", trajectory["coverage"])
# print("Score:", trajectory["score"])
# print("Empirical p-value:", diagnostics["p_value"])
