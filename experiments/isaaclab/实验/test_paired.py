import json,unittest
import numpy as np
from paired_eval import HERE,pose_cases,extra_metrics

class PairedValidation(unittest.TestCase):
    def test_published_paths_resolve_checkpoints_and_robot(self):
        from evaluate_reference import completed_run
        from paired_eval import ASSETS, CHECKPOINTS

        self.assertTrue((ASSETS / "urdf" / "go2.urdf").is_file())
        for index, name in ((10000, "model_10000.pt"), (None, "model_15000.pt")):
            config, checkpoint = completed_run(CHECKPOINTS, index)
            self.assertEqual(config["max_iterations"], 15000)
            self.assertEqual(checkpoint.name, name)

    def test_twenty_conditions_with_identical_angles_for_each_speed(self):
        plan=json.loads((HERE/"poses.json").read_text())
        conditions=pose_cases(plan)
        self.assertEqual(len(conditions),20)
        for low,high in zip(conditions[:10],conditions[10:]):
            self.assertEqual(low["pose"],high["pose"])
            self.assertEqual(low["q_rad"],high["q_rad"])
            self.assertEqual((low["command"],high["command"]),(.4,.8))
        self.assertEqual({p["seed"] for p in conditions},set(range(2,12)))
    def test_refuse_duplicated_pose(self):
        plan=json.loads((HERE/"poses.json").read_text())
        plan["poses"][1]["q_rad"]=plan["poses"][0]["q_rad"]
        with self.assertRaises(ValueError):pose_cases(plan)
    def test_drift_and_unwrapped_heading(self):
        xy=np.array([[2.,3.,0.],[3.,2.8,0.],[4.,2.5,0.]])
        a=np.deg2rad([175.,179.,-177.])/2
        q=np.stack([np.cos(a),np.zeros(3),np.zeros(3),np.sin(a)],axis=1)
        v=np.array([[0.,.1,0.],[.4,-.02,0.],[.4,-.02,0.]])
        f={"time_s":np.array([0.,1.,2.]),"root_xyz":xy,"root_quat_wxyz":q,"body_velocity":v}
        m=extra_metrics(f,{})
        self.assertAlmostEqual(m["lateral_abs_per_forward_m"],.25)
        self.assertAlmostEqual(m["final_heading_deg"],8.)
        self.assertAlmostEqual(m["steady_mean_body_lateral_mps"],-.02)
        xy[-1,0]=1.
        self.assertIsNone(extra_metrics(f,{})["lateral_abs_per_forward_m"])
if __name__=="__main__":unittest.main()
