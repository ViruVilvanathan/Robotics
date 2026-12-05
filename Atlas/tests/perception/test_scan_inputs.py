import json

import numpy as np
import pytest

from atlas.perception.capture import sha256
from atlas.perception.reconstruct import load_scan_inputs, verify_reconstructed_rgb


@pytest.mark.parametrize("mode", ["legacy_calibrated", "calibrated", "image_only"])
def test_scan_inputs_preserve_measured_intrinsics_and_accept_image_only(tmp_path, mode):
    cv2 = pytest.importorskip("cv2")
    camera_source = dict(camera_key="webcam:0", width=32, height=24)
    K = np.array([[28, 0, 16], [0, 28, 12], [0, 0, 1]], dtype=np.float32)
    calibration = dict(**camera_source, K=K.tolist(), distortion=[0] * 5)
    image = np.full((24, 32, 3), [10, 20, 30], dtype=np.uint8)
    keyframes = []
    for index in range(3):
        path = tmp_path / f"keyframe_{index:04d}.png"
        assert cv2.imwrite(str(path), image)
        keyframes.append(dict(file=path.name, sha256=sha256(path)))
    manifest = dict(schema="atlas-scan/1", static_scene_operator_assertion=True,
                    calibration=calibration if mode != "image_only" else None,
                    stop_reason="capture_limit", keyframes=keyframes)
    if mode != "legacy_calibrated":
        manifest["camera_source"] = camera_source
    manifest_path = tmp_path / "scan.json"
    manifest_path.write_text(json.dumps(manifest))

    loaded, views = load_scan_inputs(tmp_path)

    assert loaded == manifest
    assert len(views) == len(keyframes)
    for view in views:
        np.testing.assert_array_equal(view["img"], image[:, :, ::-1])
        if mode == "image_only":
            assert set(view) == {"img"}
        else:
            np.testing.assert_array_equal(view["intrinsics"], K)

    (tmp_path / keyframes[0]["file"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="integrity"):
        load_scan_inputs(tmp_path)


def test_reconstruction_rejects_rgb_from_another_view():
    first = np.full((2, 3, 3), 64, dtype=np.uint8)
    second = np.full_like(first, 192)
    upstream_rgb = first.astype(np.float32) / 255
    np.testing.assert_array_equal(verify_reconstructed_rgb(upstream_rgb, first, 0), first)
    with pytest.raises(RuntimeError, match="view 1 RGB differs"):
        verify_reconstructed_rgb(upstream_rgb, second, 1)


def test_view_budget_keeps_order_and_endpoints():
    from atlas.perception.view_budget import select_view_indices
    for count in range(3,25):
        assert select_view_indices(count)==list(range(count))
        for budget in range(3,25):
            indices=select_view_indices(count,budget)
            assert len(indices)==min(count,budget)
            assert indices==sorted(set(indices))
            assert indices[0]==0 and indices[-1]==count-1
            gaps=[b-a for a,b in zip(indices,indices[1:])]
            assert max(gaps)-min(gaps)<=1
    assert select_view_indices(12,6)==[0,2,4,7,9,11]
    assert select_view_indices(12,4)==[0,4,7,11]


@pytest.mark.parametrize("count,budget",[(2,None),(25,None),(12,2),(12,25),(12,6.0),(12,True)])
def test_invalid_view_budget(count,budget):
    from atlas.perception.view_budget import select_view_indices
    with pytest.raises(ValueError):
        select_view_indices(count,budget)
