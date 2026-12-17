import unittest
import numpy as np
from keyboard_sim import command_from_keys, History, make_observation, target_from_action, load_config, parse_args

class KeyboardContract(unittest.TestCase):
    def test_default_matches_mirror_200_backpack_launch(self):
        a=parse_args([])
        self.assertEqual(a,parse_args(['--mirror-200','--task','backpack']))
        self.assertTrue(a.mirror_200 and a.sw_gp)
        self.assertEqual((a.task,a.scene,a.payload_kg,a.speed_scale),('backpack','flat',10.,.5))
        self.assertEqual(parse_args(['--task','stairs']).payload_kg,0.)
        self.assertEqual(parse_args(['--payload-kg','0']).payload_kg,0.)

    def test_explicit_comparisons(self):
        for flag,sw in [('--sw-gp',True),('--sw-gp-1000',True),('--official-1000',False)]:
            a=parse_args([flag])
            self.assertEqual((a.sw_gp,a.mirror_200,a.task,a.payload_kg),(sw,False,'stairs',0.))
        with self.assertRaises(SystemExit):
            parse_args(['--mirror-200','--official-1000'])

    def test_directions_and_limits(self):
        limits=[-.4,.6,-.4,.4,-.8,.8]
        np.testing.assert_allclose(command_from_keys({'W','A','Q'},limits,1),[.6,.4,.8])
        np.testing.assert_allclose(command_from_keys({'S','D','E'},limits,.5),[-.2,-.2,-.4])
        np.testing.assert_allclose(command_from_keys({'W','S','A','D','Q','E'},limits,1),0)
    def test_release_focus_stop(self):
        limits=[-.4,.6,-.4,.4,-.8,.8]
        for keys,focus in [(set(),True),({'W','SPACE'},True),({'W'},False)]:
            np.testing.assert_array_equal(command_from_keys(keys,limits,1,focused=focus),np.zeros(3))
    def test_history_and_action_mapping(self):
        h=History();a=np.arange(78,dtype=np.float32);b=a+100
        np.testing.assert_array_equal(h.push(a).reshape(10,78),np.tile(a,(10,1)));np.testing.assert_array_equal(h.push(b).reshape(10,78)[-1],b);h.reset();np.testing.assert_array_equal(h.push(b).reshape(10,78),np.tile(b,(10,1)))
        q0=np.arange(23.)/100;q=q0+.2;qd=np.arange(23.);mapping=np.arange(23)[::-1];last=np.arange(23,dtype=np.float32)
        x=make_observation([1,2,3],[0,0,-1],[.3,0,.2],q,qd,q0,last,mapping);self.assertEqual(x.shape,(78,));np.testing.assert_allclose(x[9:32],.2);np.testing.assert_array_equal(x[32:55],qd[mapping]);np.testing.assert_array_equal(x[55:],last)
        goal=target_from_action(last,q0,mapping,.25);np.testing.assert_allclose(goal[mapping],q0[mapping]+last*.25)
    def test_task_config(self):
        self.assertEqual(load_config('stairs')['clip_cmd'],[-.4,.6,-.4,.4,-.8,.8]);self.assertEqual(load_config('backpack')['clip_cmd'],[-.4,.6,-.4,.4,-.8,.8]);self.assertEqual(load_config('run')['clip_cmd'],[-.5,2.,-.6,.6,-1.57,1.57]);self.assertEqual(load_config('run')['frame_stacks'],[10])
if __name__=='__main__':unittest.main()
