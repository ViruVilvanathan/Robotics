from copy import deepcopy
import numpy as np
from atlas.perception.live import accepted_box


def test_reject_pending_stale_and_wrong_target():
    e=dict(status="MATCH",target_uid="p",candidate_track_id=2,bound_track_id=2,
           source_id="webcam:r",frame_id=4,t_capture_ns=1000000000)
    t=dict(track_id=2,frame_id=4,t_capture_ns=1000000000,observed=True,bbox_xyxy=[10,20,100,200])
    s=dict(target_id="p",pipeline=dict(source="webcam",status="running",frame_stale=False,
           detector_status="OK",run_id="r",frame_id=4,t_capture_ns=1000000000,
           image_size=[640,480],identity=e,tracks=[t]))
    np.testing.assert_equal(accepted_box(s,now_ns=1100000000,max_age_s=.5),[10,20,100,200])
    for key,value in [("bound_track_id",3),("frame_id",3),("target_uid","wrong"),("status","UNKNOWN")]:
        bad=deepcopy(s);bad["pipeline"]["identity"][key]=value
        assert accepted_box(bad,now_ns=1100000000,max_age_s=.5) is None
    assert accepted_box(s,now_ns=2000000000,max_age_s=.5) is None
