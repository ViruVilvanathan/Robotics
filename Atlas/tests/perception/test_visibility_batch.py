"""Batched visibility preserves the conservative scalar ray contract."""
import numpy as np
import pytest
from atlas.perception.grid import VoxelMap, FREE


@pytest.mark.parametrize("resolution", [.05, .15])
def test_visible_matches_scalar_samples(resolution):
    rng = np.random.default_rng(8)
    state = rng.choice([0,1,2], size=(18,20,12), p=[.1,.8,.1]).astype(np.uint8)
    origin = np.array([-.2,.1,-.05])
    v = VoxelMap("m", origin, resolution, state, {})
    centers = origin + (rng.integers(0,[18,20,12],size=(250,2,3))+.5)*resolution
    boundaries = origin + rng.integers(0,[18,20,12],size=(250,2,3))*resolution
    outside = origin + rng.uniform(-1,21,(250,2,3))*resolution
    for a,b in np.concatenate((centers,boundaries,outside)):
        expected = all(i is not None and v.state[i] == FREE for i in v.ray_indices(a,b))
        assert v.visible(a,b) == expected
    # Force an entirely free volume, including a zero-length ray.
    v.state[:] = FREE
    a = v.center((0,0,0))
    b = v.center((17,19,11))
    assert v.visible(a,a) and v.visible(a,b)
    v.state[17,19,11] = 0
    assert not v.visible(a,b)
    with pytest.raises(ValueError):
        v.visible(a,[100000,0,0])
