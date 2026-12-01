import unittest
from collections import Counter
import itertools
import math

from expert_method_comparison import METHODS, TASKS, sample_panel, summarize, first_episode_step, paired_welch
from expert_comparison_assets import pair_config, capture_return

class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.keys=[(round(.2+.2*i/9,10),round(.25+.2*j/9,10),f'k{k}',f'a{a}')
                   for i,j,k,a in itertools.product(range(10),range(10),range(5),range(5))]
        self.panel=sample_panel(self.keys,42)

    def test_frozen_balanced_disjoint_panels(self):
        self.assertEqual(self.panel,sample_panel(reversed(self.keys),42))
        self.assertEqual(len(self.panel),200)
        inside=[tuple(r['key']) for r in self.panel if r['split']=='in_bank']
        outside=[tuple(r['key']) for r in self.panel if r['split']=='out_of_bank']
        self.assertEqual(len(set(inside)),100)
        self.assertEqual(len(set(outside)),100)
        self.assertTrue(set(inside)<=set(self.keys))
        self.assertFalse(set(outside)&set(self.keys))
        for keys in (inside,outside):
            self.assertEqual(set(Counter(k[2:] for k in keys).values()),{4})
            self.assertEqual(set(Counter((k[2:],k[0]>=.3,k[1]>=.35) for k in keys).values()),{1})
        self.assertFalse({k[0] for k in outside}&{k[0] for k in self.keys})
        self.assertFalse({k[1] for k in outside}&{k[1] for k in self.keys})

    def test_return_mask_includes_terminal_step(self):
        total,active=0,True
        for reward,done in [(2,False),(-3,True),(100,False)]:
            total,active=first_episode_step(total,active,reward,done)
        self.assertEqual(total,-1)
        self.assertFalse(active)

    def test_independent_launcher_uses_native_argv(self):
        import sys
        from types import SimpleNamespace
        from expert_comparison_worker import run_independent
        before=sys.argv.copy()
        def native():
            self.assertEqual(sys.argv[1:],['--task','stairs'])
            if False:yield None
            return 0
        self.assertEqual(run_independent(SimpleNamespace(__file__='native.py',prepare_rollout=native),['--task','stairs']),0)
        self.assertEqual(sys.argv,before)

    def test_offgrid_native_pair_config(self):
        selected=[r['key'] for r in self.panel if r['split']=='out_of_bank'][:4]
        config=pair_config(selected,dict(configuration=dict(num_envs=4096,motor_seed=42,gp_extrapolation=True),context_schema='leg_motor_inertia_v1'))
        g=config['grid']
        self.assertEqual(g['length_count'],2)
        self.assertEqual(set(itertools.product(g['thigh_range_m'],g['calf_range_m'],g['knee_pool'],g['ankle_pool'])),set(map(tuple,selected)))

    def test_t_tests_match_scipy(self):
        from scipy.stats import ttest_rel,ttest_ind
        a=[2.,5.,1.,4.,2.];b=[1.,1.,3.,2.,0.]
        result=paired_welch(a,b)
        self.assertAlmostEqual(result['paired']['p'],ttest_rel(a,b).pvalue)
        self.assertAlmostEqual(result['welch']['p'],ttest_ind(a,b,equal_var=False).pvalue)

    def test_real_tensor_return_capture(self):
        try:import torch
        except ImportError:self.skipTest('Torch not installed in local test environment')
        total=torch.zeros(2,dtype=torch.float64);trace=[];command=torch.tensor([[.5,0.,0.],[.5,0.,0.]])
        capture_return(total,trace,torch.tensor([2.,3.]),torch.tensor([True,True]),command,.5)
        capture_return(total,trace,torch.tensor([100.,-1.]),torch.tensor([False,True]),command,.5)
        self.assertEqual(total.tolist(),[2.,2.]);self.assertEqual(torch.stack(trace).sum(0).tolist(),[2.,2.])
        with self.assertRaises(ValueError):capture_return(total,trace,torch.tensor([0.,0.]),torch.tensor([True,True]),command,1.5)

    def test_stats_strict_coverage_and_pairs(self):
        rows=[]
        for method,task,record in itertools.product(METHODS,TASKS,self.panel):
            x=record['number']*.01
            rows.append(dict(method=method,task=task,number=record['number'],split=record['split'],
                episode_return=x+(1 if method=='hybrid' else 0),seconds=20.,success=True))
        result=summarize(rows,self.panel)
        self.assertEqual(len(result['groups']),18)
        self.assertEqual(len(result['comparisons']),12)
        self.assertTrue(all(math.isclose(r['difference'],1.) for r in result['comparisons']))
        with self.assertRaises(ValueError): summarize(rows[:-1],self.panel)
        with self.assertRaises(ValueError): summarize(rows+[rows[0]],self.panel)

if __name__=='__main__': unittest.main()
