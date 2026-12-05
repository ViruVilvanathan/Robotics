"""Display-only scan preview must not mutate the input or retain partial JPEGs."""
import numpy as np
import pytest
from atlas.perception.capture import publish_dashboard_preview


def test_dashboard_preview_is_bounded_and_atomic(tmp_path):
    cv2 = pytest.importorskip("cv2")
    image = np.full((1080, 1920, 3), 80, dtype=np.uint8)
    publish_dashboard_preview(tmp_path, image)
    result = cv2.imread(str(tmp_path / "live.jpg"))
    assert result.shape == (540, 960, 3)
    assert not (tmp_path / "live.jpg.tmp").exists()
    assert np.all(image == 80)
    publish_dashboard_preview(tmp_path, np.full_like(image, 180))
    assert cv2.imread(str(tmp_path / "live.jpg")).mean() > 170
