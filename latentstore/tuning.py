"""Window-based marginal-hit tuning shared by the two cache implementations."""


def next_alpha(
    alpha: float, step: float, lower: float, upper: float, *,
    requests: int, image_misses: int, full_misses: int,
    image_tail_hits: int, latent_tail_hits: int, T_d: float, T_m: float,
) -> float:
    """Take one bounded step toward the tier with greater marginal benefit.

    T_d and T_m are the costs of a latent hit and a full miss, respectively.
    Only requests missing the image tier reach the latent tier.
    """
    if not requests:
        return alpha

    MR_I = image_misses / requests
    MR_L = full_misses / image_misses if image_misses else 0.0
    dMR_I = image_tail_hits / requests
    dMR_L = latent_tail_hits / image_misses if image_misses else 0.0
    gradient = (
        -dMR_I * (T_d + (T_m - T_d) * MR_L)
        + (T_m - T_d) * MR_I * dMR_L
    )
    if gradient < 0:
        return min(upper, alpha + step)
    if gradient > 0:
        return max(lower, alpha - step)
    return alpha
