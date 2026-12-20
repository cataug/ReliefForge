import unittest,tempfile
from seg import *
class Tests(unittest.TestCase):
    def test_stripe(self):
        x=np.arange(256)
        a=np.tile(.03*x-9*np.exp(-((x-127)/10)**2),(80,1))
        a[25:40]=.03*x
        a[61:65,120:126]=np.nan
        r={'id':'synthetic','dx':1,'dy':1,'tracks':{'V':[[1,127]],'H':[]}}
        t,rows=masks(a,r)
        self.assertTrue(t[2,0,10,127]==1 and not t[2,0,30].any())
        self.assertTrue(np.all(t[:,:,61:65,120:126]==255))
        self.assertTrue(np.all(t[2,1,:20]==0))
        b,_=masks(a.T,dict(r,tracks={'H':[[1,127]],'V':[]}))
        np.testing.assert_array_equal(t[2,0],b[2,1].T)
    def test_constant(self):
        r={'id':'synthetic','dx':1,'dy':1,'tracks':{'V':[[1,127]],'H':[]}}
        self.assertFalse(masks(np.ones((10,256)),r)[0].any())
    def test_audit(self):
        with tempfile.TemporaryDirectory() as d:
            audit(HERE/'input/sections_1d.csv',Path(d))
            with open(Path(d)/'intervals.csv') as f: row=list(csv.DictReader(f))[-1]
            self.assertAlmostEqual(float(row['iou']),.760378,places=5)
    def test_pixel(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); (p/'X').mkdir()
            for m in ['local_otsu','local_refine','seg2_dp']:
                Image.fromarray(np.array([[1,0,255,1]],dtype='uint8')).save(p/'X'/(m+'.png'))
            Image.fromarray(np.array([[1,1,1,255]],dtype='uint8')).save(p/'GT.png')
            (p/'test.csv').write_text('map,reader,mask_path\nX,A,GT.png\n')
            evaluate(p/'test.csv',p,[dict(id='X',shape=[1,4],group='Y')])
            with open(p/'pixel.csv') as f:self.assertEqual(float(next(csv.DictReader(f))['iou']),.5)
if __name__=='__main__':unittest.main()
