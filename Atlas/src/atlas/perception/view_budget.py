"""Select an ordered subset without changing the original scan manifest."""


def select_view_indices(count, max_views=None):
    if type(count) is not int or not 3 <= count <= 24:
        raise ValueError("Reconstruction requires 3–24 keyframes")
    if max_views is not None and (type(max_views) is not int or not 3 <= max_views <= 24):
        raise ValueError("Reconstruction view limit must be 3–24")
    limit = min(count, max_views) if max_views is not None else count
    # Integer rounding of an evenly spaced grid, including both endpoints.
    return [(i * (count - 1) + (limit - 1) // 2) // (limit - 1) for i in range(limit)]
