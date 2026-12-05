import hashlib
import numpy as np
import pytest
from atlas.perception.video_scan import collect_video


def make_clip(path, moving=True):
    cv2 = pytest.importorskip('cv2')
    texture = np.random.default_rng(9).integers(0,256,(240,1200,3),dtype=np.uint8)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 20, (320,240))
    if not writer.isOpened():
        pytest.skip('MJPEG encoder unavailable')
    try:
        for i in range(240):
            x = i*3 if moving else 0
            writer.write(texture[:,x:x+320].copy())
    finally:
        writer.release()


def test_full_clip_coverage_and_provenance(tmp_path):
    video = tmp_path/'room.avi'
    make_clip(video)
    folder = tmp_path/'scan'
    manifest = collect_video(video, folder, 'video:test', 8, dashboard_preview=True)
    rows = manifest['keyframes']
    assert 3 <= len(rows) <= 8
    assert rows[-1]['frame_id'] > 180
    assert manifest['selection']['coverage_fraction'] > .70
    assert manifest['calibration'] is None
    assert manifest['camera_source']['camera_key'] == 'video:test'
    assert manifest['frame_count'] == 240
    assert all(hashlib.sha256((folder/r['file']).read_bytes()).hexdigest() == r['sha256'] for r in rows)
    assert manifest['source_sha256'] == hashlib.sha256(video.read_bytes()).hexdigest()
    assert (folder/'scan.json').is_file()
    assert not list(folder.glob('candidates-*'))


def test_stationary_clip_is_not_certified(tmp_path):
    video = tmp_path/'still.avi'
    make_clip(video, moving=False)
    folder = tmp_path/'scan'
    with pytest.raises(ValueError, match='Fewer than three'):
        collect_video(video, folder, 'video:test', 8)
    assert not (folder/'scan.json').exists()
