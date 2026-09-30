"""Fast regression checks; no BEM generation or scientific training.

Run: python -m unittest discover -s code/Seq2Seq4Adhesion -p test_revision_pipeline.py -v
"""
import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES','-1')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','3')
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS','0')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS','2')
os.environ.setdefault('TF_NUM_INTEROP_THREADS','1')
import unittest
import tempfile
from pathlib import Path
import numpy as np
from revision_data import tabor_bands,make_split,features,resample,symlog,invlog,write_json,digest,save_npz
from revision_metrics import dtw_batch,fms_metrics,physical_metrics


def sample():
    t=np.arange(28,dtype=float)
    x=np.r_[np.linspace(-1,5,10),np.full(8,5.),np.linspace(4.5,-2,10)]
    return dict(t=t,x=x,w=np.sin(t/4),intervals=np.array([10,9,11]))


class RevisionTests(unittest.TestCase):
    def test_mu_ties_and_order(self):
        mu=np.repeat([.2,.3,.4,.8,1.6,3.2],[11,4,4,9,7,6])
        bands,spec=tabor_bands(mu)
        self.assertEqual(set(bands),{0,1,2,3})
        self.assertTrue(np.all(np.diff(bands)>=0))
        for value in np.unique(mu):self.assertEqual(len(np.unique(bands[mu==value])),1)
        self.assertEqual(sum(b['count'] for b in spec['bands']),len(mu))
        shuffled=np.random.default_rng(4).permutation(len(mu))
        other,_=tabor_bands(mu[shuffled]);np.testing.assert_array_equal(other,bands[shuffled])

    def test_grouped_partitions(self):
        metadata=[dict(protocol_group=f'g{i//2}') for i in range(80)]
        for split in [make_split(metadata),make_split(metadata,np.arange(80)<20)]:
            for a,b in [('train','val'),('train','test'),('val','test')]:
                self.assertFalse({metadata[i]['protocol_group'] for i in split[a]}&{metadata[i]['protocol_group'] for i in split[b]})
            self.assertEqual(len(np.unique(np.concatenate(list(split.values())))),80)

    def test_fms_masks_do_not_extrapolate_force(self):
        s=sample();s['w']=s['w'][:24]
        for n in (90,120,150):
            data=resample(s,n)
            self.assertEqual(data.shape,(n,4));self.assertTrue((np.diff(data[:,0])>0).all())
            mask=data[:,3].astype(bool)
            self.assertTrue(mask.any() and (~mask).any())
            self.assertTrue((data[mask,0]<=23+1e-9).all())
            self.assertTrue((data[~mask,2]==0).all())

    def test_inputs_do_not_use_force(self):
        data=np.stack([resample(sample(),120)]*2)
        a=features(data,np.array([.3,.7]));data[:,:,2]+=10000
        b=features(data,np.array([.3,.7]))
        np.testing.assert_array_equal(a[0],b[0]);np.testing.assert_array_equal(a[1],b[1])

    def test_symlog_roundtrip(self):
        a=np.array([-1e5,-1.,0.,1e-5,100.]);np.testing.assert_allclose(invlog(symlog(a)),a,rtol=1e-12)

    def test_dtw_against_independent_scalar_dp(self):
        def scalar(a,b):
            costs=np.full((len(a)+1,len(b)+1),np.inf);steps=np.zeros_like(costs)
            costs[0,0]=0
            for i in range(1,len(a)+1):
                for j in range(1,len(b)+1):
                    prev=[(i-1,j-1),(i-1,j),(i,j-1)]
                    k=min(range(3),key=lambda k:costs[prev[k]])
                    pos=prev[k];costs[i,j]=costs[pos]+(a[i-1]-b[j-1])**2;steps[i,j]=steps[pos]+1
            return np.sqrt(costs[-1,-1]/steps[-1,-1])
        rng=np.random.default_rng(12);a=rng.integers(-2,3,(8,7));b=rng.integers(-2,3,(8,7))
        np.testing.assert_allclose(dtw_batch(a,b),[scalar(x,y) for x,y in zip(a,b)])
        np.testing.assert_array_equal(dtw_batch(a,a),np.zeros(8))

    def test_tensile_peak_not_compression(self):
        t=np.arange(8.);x=np.array([0,2,3,3,2,1,0,-1.]);w=np.array([0,-100,-10,-8,-4,2,5,0.])
        meta=dict(t_dwell_end=3,t_load_end=2,t_end=7,complete_force=True)
        r=physical_metrics(t,x,w,w,meta)
        self.assertEqual(r['po_reference'],5);self.assertEqual(r['po_time_reference'],6)
        self.assertEqual(r['po_pct'],0);self.assertEqual(r['hysteresis_pct'],0)
        self.assertFalse(r['po_at_observed_boundary'])
        q=w.copy();q[6]=6;r=physical_metrics(t,x,w,q,meta)
        self.assertAlmostEqual(r['po_pct'],20)

    def test_fms_metrics_match_table2_definitions(self):
        n=90
        fms=np.zeros((n,4),dtype=float)
        fms[:,0]=np.arange(n)
        fms[:,1]=np.r_[np.linspace(0,1,37),np.ones(16),np.linspace(1,0,37)]
        fms[:,2]=np.r_[np.zeros(53),np.linspace(0,2,37)]
        fms[:,3]=1
        pred=fms[:,2].copy();pred[-1]=3
        result=fms_metrics(fms,pred,n)
        expected_mse=np.mean((symlog(pred)-symlog(fms[:,2]))**2)
        self.assertAlmostEqual(result['fms_symlog_mse'],expected_mse)
        self.assertAlmostEqual(result['fms_po_pct'],50)
        self.assertTrue(result['fms_complete_loop'])
        self.assertTrue(np.isfinite(result['fms_hysteresis_pct']))

    def test_incomplete_and_zero_area_not_full_loop(self):
        t=np.arange(8.);x=np.arange(8.);w=np.ones(8)
        m=dict(t_dwell_end=3,t_load_end=2,t_end=7,complete_force=False)
        r=physical_metrics(t,x,w,w,m);self.assertTrue(np.isnan(r['hysteresis_pct']));self.assertFalse(r['complete_loop'])
        m['complete_force']=True;r=physical_metrics(t,np.zeros(8),w,w,m)
        self.assertTrue(np.isnan(r['hysteresis_pct']))

    def test_scalers_fit_training_only_and_fixed_ablation_size(self):
        from revision_models import fit_scalers,prepare_inputs
        data=np.stack([resample(sample(),120)]*4);mu=np.array([.2,.3,.5,3.2])
        data[2:,:,1]*=100
        scalers=fit_scalers(data,mu,np.array([0,1]))
        seq=features(data,mu)[0]
        np.testing.assert_allclose(scalers['seq'].mean_,seq[:2].reshape(-1,4).mean(axis=0))
        full,y=prepare_inputs(data,mu,scalers)
        for name,channel in [('no_velocity',2),('no_edge',3)]:
            a,_=prepare_inputs(data,mu,scalers,name)
            self.assertEqual(a[0].shape,full[0].shape);self.assertTrue((a[0][:,:,channel]==0).all())
        a,_=prepare_inputs(data,mu,scalers,'no_mu');self.assertTrue((a[1]==0).all())

    def test_masked_loss_and_saved_model(self):
        import tensorflow as tf
        from revision_models import masked_mse,build,reset
        target=tf.constant([[[1.,1.],[200.,0.]],[[3.,1.],[5.,1.]]])
        pred=tf.constant([[[2.],[999.]],[[5.],[5.]]])
        np.testing.assert_allclose(masked_mse(target,pred).numpy(),[1.,2.])
        reset(1337);m=build('M1-concat',90)
        self.assertEqual(m.count_params(),473729)
        inputs=[np.zeros((1,90,4),np.float32),np.zeros((1,1),np.float32)]
        expected=m(inputs,training=False).numpy()
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'test.keras';m.save(p);other=tf.keras.models.load_model(p)
            np.testing.assert_allclose(other(inputs,training=False).numpy(),expected)

    def test_serialization_and_paired_seed_interval(self):
        from revision_report import paired_interval
        ci=paired_interval([1,2,3,4,5],[2,3,4,5,6])
        self.assertEqual(ci['mean'],-1);self.assertEqual(ci['lower'],-1)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'x.json';write_json(p,{'a':3})
            self.assertIn('3',p.read_text())
            with self.assertRaises(ValueError):write_json(p,{'a':np.nan})


if __name__=='__main__':unittest.main()
