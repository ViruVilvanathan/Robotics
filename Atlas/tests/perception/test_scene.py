import numpy as np
import pytest
from atlas.perception.scene import SceneBundle, similarity, align, export_ply


def bundle():
    points=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[1.,1.,0.],
                     [2.,0.,0.],[0.,2.,0.]]).reshape(2,3,3)
    xyz=np.repeat(points[None],3,axis=0).astype(np.float32)
    return SceneBundle(xyz,np.zeros(xyz.shape,np.uint8),np.ones(xyz.shape[:-1]),
                       np.ones(xyz.shape[:-1],bool),np.repeat(np.eye(3)[None],3,axis=0),
                       np.repeat(np.eye(4)[None],3,axis=0),
                       {"schema":"atlas-scene/1","metric_status":"unvalidated"})


def anchors(b):
    rows=[]
    for i,p in enumerate(b.xyz[0].reshape(-1,3)):
        rows.append({"view":0,"u":i%3,"v":i//3,"world_xyz_m":(2*p+[1,2,0]).tolist()})
    return {"fit":rows[:4],"holdout":rows[4:]}


def test_similarity_and_heldout_alignment(tmp_path):
    b=bundle()
    a=align(b,anchors(b))
    assert a.require_metric() is a
    np.testing.assert_allclose(a.xyz,2*b.xyz+[1,2,0],atol=1e-6)
    np.testing.assert_allclose(a.T_WC[:, :3,3],np.tile([1,2,0],(3,1)),atol=1e-6)
    path=tmp_path/"scene.npz"
    a.save(path)
    np.testing.assert_allclose(SceneBundle.load(path).xyz,a.xyz)
    ply=tmp_path/"scene.ply"
    export_ply(a,ply,1)
    assert b"element vertex 18" in ply.read_bytes()[:200]


def test_bad_heldout_not_approved():
    b=bundle()
    with pytest.raises(ValueError):
        b.require_metric()
    data=anchors(b)
    data["holdout"][0]["world_xyz_m"][0]+=1
    a=align(b,data)
    assert a.meta["metric_status"]=="failed"
    with pytest.raises(ValueError):
        a.require_metric()


def test_collinear_anchors_rejected():
    x=np.c_[np.arange(4),np.zeros((4,2))]
    with pytest.raises(ValueError):
        similarity(x,x)
