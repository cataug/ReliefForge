"""Offline integration tests. Fixtures are generated in an isolated temporary directory."""
import csv
import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .core import Basis, grouped_splits, conformal_radius, shape_metrics, save_npz
from .data import micro_records, vision_records
from .engine import run_image, evaluate_saved, ensemble_outputs
from .cli import DEFAULTS, make_splits
from .tabular import run_tabular, physical_depth, physics_config, Blocked


def fixtures(folder,n=18):
    records=[]
    x=np.linspace(-1,1,28)
    rng=np.random.default_rng(17)
    for i in range(n):
        image=rng.integers(0,256,(28,28,3),dtype=np.uint8)
        y=((1+i/n)*np.sin(np.pi*x))[None].astype("float32")
        path=folder/f"cache_{i}.npz"
        save_npz(path,image=image,y=y)
        records.append(dict(id=str(i),group=f"g{i:02d}",stratum="all",cache=str(path),span_um=27.,
            groove=False,features=[1+i/n,1000.,1.,1.],feature_names=["Power","Frequency","Scanning Speed","Repetitions"]))
    return records


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix="rfbench_test_")
        self.root=Path(self.temp.name)
        self.cfg=dict(DEFAULTS,size=28,length=28,epochs=2,patience=3,batch_size=2,
            workers=0,device="cpu",cpu_threads=1,process_epochs=8,corruptions=False)
        torch.set_num_threads(1)

    def tearDown(self):
        self.temp.cleanup()

    def test_basis_and_polynomial(self):
        x=np.linspace(-1,1,28)
        y=(1+2*x-3*x*x)[None]
        for kind in ("poly","cheb","bspline"):
            basis=Basis(kind,5,28)
            np.testing.assert_allclose(basis.decode(basis.encode(y)),y,atol=1e-7)
        basis=Basis("bspline",13,28)
        np.testing.assert_allclose(basis.B.sum(-1),1,atol=1e-8)

    def test_groups_do_not_cross_partitions(self):
        records=fixtures(self.root,18)
        records=records+[dict(r,id=r["id"]+"_repeat") for r in records]
        splits=grouped_splits(records,3)
        tested=[]
        for split in splits:
            sets=[{records[i]["group"] for i in split[k]} for k in ("train","val","cal","test")]
            for a in range(4):
                for b in range(a):self.assertFalse(sets[a]&sets[b])
            tested+=split["test"]
        self.assertEqual(sorted(tested),list(range(len(records))))

    def test_nested_training_fraction(self):
        records=fixtures(self.root,30)
        full=make_splits(records,3,self.cfg,"micro")
        half=make_splits(records,3,dict(self.cfg,train_fraction=.5),"micro")
        for a,b in zip(full,half):
            self.assertEqual(a["test"],b["test"])
            self.assertTrue(set(b["train"])<set(a["train"]))

    def test_conformal_small_calibration(self):
        y=np.arange(1,10.)
        radius=conformal_radius(y,np.zeros(9),np.ones(9),np.arange(9),alpha=.1,floor=0)
        self.assertEqual(radius,9.)
        self.assertTrue(np.isinf(conformal_radius(y[:8],np.zeros(8),np.ones(8),np.arange(8),.1,0)))

    def test_geometry_units(self):
        x=np.linspace(-2,2,101)
        z=-np.maximum(1-abs(x),0)
        m=shape_metrics(z,z,4.,groove=True)
        self.assertEqual(m["mae_um"],0.)
        self.assertEqual(m["area_error_um2"],0.)
        self.assertEqual(m["depth_error_um"],0.)

    def test_micro_calibrates_before_subtracting(self):
        folder=self.root/"MicroTopo"; (folder/"npy").mkdir(parents=True)
        raw=np.full((28,28),100000,dtype="uint32")
        raw[:,7:20]+=10000
        np.save(folder/"npy/rgb.npy",np.ones((28,28,3),dtype="uint8")*127)
        np.save(folder/"npy/height.npy",raw)
        row=dict(path_rgb="rgb.npy",path_height="height.npy",sample_name="one",material="Steel",processing="Milling",
                 z_length_per_digit=".1",x_length_per_pixel="1000",img_columns="28")
        with open(folder/"dataset.csv","w",newline="") as f:
            w=csv.DictWriter(f,list(row));w.writeheader();w.writerow(row)
        cache=self.root/"cache";cache.mkdir()
        records=micro_records(self.root,cache,28,28)
        y=np.load(records[0]["cache"])["y"]
        self.assertLess(abs(float(np.ptp(y))-1.),.1)
        self.assertEqual(records[0]["span_um"],27.)

    def test_vision_uses_coco_and_deduplicates(self):
        folder=self.root/"VISION";folder.mkdir()
        image=Image.new("RGB",(28,28),(80,90,100))
        stream=io.BytesIO();image.save(stream,format="PNG");image_bytes=stream.getvalue()
        coco=dict(images=[dict(id=1,file_name="one.png",height=28,width=28)],
            annotations=[dict(id=1,image_id=1,category_id=1,segmentation=[[3,3,20,3,20,20,3,20]])],
            categories=[dict(id=1,name="s_burr"),dict(id=2,name="s_scratch")])
        with tarfile.open(folder/"Groove.tar.gz","w:gz") as tar:
            for split in ("train","val"):
                for name,payload in ((f"Groove/{split}/one.png",image_bytes),
                    (f"Groove/{split}/_annotations.coco.json",json.dumps(coco).encode()),
                    (f"Groove/{split}/._one.png",b"not an image")):
                    info=tarfile.TarInfo(name);info.size=len(payload);tar.addfile(info,io.BytesIO(payload))
        cache=self.root/"cache";cache.mkdir()
        records,audit=vision_records(self.root,cache,28)
        self.assertEqual(len(records),1)
        self.assertEqual(audit["exact_duplicates_removed"],1)
        self.assertGreater(np.load(records[0]["cache"])["mask"][0].sum(),0)

    def test_checkpoint_resumes_same_optimizer(self):
        records=fixtures(self.root,18)
        split=grouped_splits(records,3)[0]
        job=dict(id="test",block="micro",model="ours0",seed=42,fold=0)
        uninterrupted=self.root/"full";uninterrupted.mkdir()
        resumed=self.root/"resume";resumed.mkdir()
        run_image(records,split,job,self.cfg,self.root,uninterrupted)
        run_image(records,split,job,dict(self.cfg,epochs=1),self.root,resumed)
        run_image(records,split,job,self.cfg,self.root,resumed)
        np.testing.assert_allclose(np.load(uninterrupted/"test.npz")["pred"],
                                   np.load(resumed/"test.npz")["pred"],atol=1e-6)
        # Compare the final optimizer trajectory, even when early stopping keeps epoch 1.
        a=torch.load(uninterrupted/"last.pt",map_location="cpu",weights_only=False)
        b=torch.load(resumed/"last.pt",map_location="cpu",weights_only=False)
        self.assertEqual(a["epoch"],b["epoch"])
        for key in a["model"]:
            torch.testing.assert_close(a["model"][key],b["model"][key],atol=1e-6,rtol=1e-6)
        rows=evaluate_saved(records,resumed)
        self.assertEqual(len(rows),len(split["test"]))

    def test_ensemble_total_variance(self):
        folders=[]
        for i,mean in enumerate((0.,2.)):
            p=self.root/f"member{i}";p.mkdir();folders.append(p)
            save_npz(p/"test.npz",pred=np.full((1,1,28),mean),variance=np.ones((1,1,28)),
                     y=np.zeros((1,1,28)),indices=np.array([0]))
        output=self.root/"ensemble"
        ensemble_outputs(folders,output)
        result=np.load(output/"test.npz")
        np.testing.assert_allclose(result["pred"],1.)
        np.testing.assert_allclose(result["variance"],2.)

    def test_physics_is_not_invented(self):
        records=fixtures(self.root)
        with self.assertRaises(Blocked):physics_config(self.root,"ti",records)
        cfg=dict(radius_m=1e-5,power_to_w=1.,frequency_to_hz=1.,speed_to_m_s=1.)
        x=np.array([[1.,1000.,1.,1.],[2.,1000.,1.,1.],[1.,1000.,1.,2.]])
        names=records[0]["feature_names"]
        d=physical_depth(x,names,cfg,.01,1000.)
        self.assertGreater(d[1],d[0]);self.assertAlmostEqual(d[2],2*d[0])

    def test_tabular_models_train_and_predict(self):
        records=fixtures(self.root,18)
        split=grouped_splits(records,5)[0]
        for name in ("mean","ridge","svr","gpr","rf","mlp","polynomial4_mlp","huber_mlp"):
            out=self.root/name;out.mkdir()
            job=dict(id=name,block="ti",dataset="ti",model=name,seed=42,fold=0)
            stats=run_tabular(records,split,job,self.cfg,dict(root=str(self.root)),self.root,out)
            result=np.load(out/"test.npz")
            self.assertEqual(result["pred"].shape,result["y"].shape)
            self.assertTrue(np.isfinite(result["pred"]).all())
            self.assertGreaterEqual(stats["model_fits"],1)


def main():
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(Tests)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():raise SystemExit(1)


if __name__=="__main__":main()
