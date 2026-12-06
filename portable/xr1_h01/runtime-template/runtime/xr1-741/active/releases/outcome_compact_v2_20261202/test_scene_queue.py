import multiprocessing as mp
from pathlib import Path
import re
import tempfile
import time
import unittest
from fullspeed import write,read,digest
from scene_queue import Queue, RULE_HASH, case_keys, LeaseLost, totals, checkpoint_scene
from queue_ui import frame, color_for, cells


def claim(args):
    path,worker=args
    return Queue(path).claim(worker)


class SceneQueueTest(unittest.TestCase):
    def test_shared_claim_resume_fencing_and_display(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            q=Queue(tmp)
            spec=dict(checkpoint=dict(id="pi05-a",display_name="pi0.5 Industry 训练 权重"))
            q.register(spec);q.register(spec)
            for scene in "HOR":
                q.register(dict(checkpoint=dict(id="pi05-"+scene,eval_scene=scene)))
            ctx=mp.get_context("spawn")
            with ctx.Pool(4) as pool:grants=pool.map(claim,[(tmp,f"worker-{i}") for i in range(4)])
            self.assertEqual({key[-1] for key,_ in grants},set("HOIR"))
            self.assertIsNone(q.claim("fifth"))
            self.assertEqual(sum(len(case_keys(k[-1])) for k,_ in grants),800)
            key,token=grants[0];ck,s=key.split("/");case=case_keys(s)[0];task,idx=case.split("/")
            def result(t,id_=idx):
                path=Path(tmp)/"attempts"/ck/s/t/task/id_/"outcome.json"
                write(path,dict(checkpoint=ck,task=task,trial=int(id_),rules_sha256=RULE_HASH,status="SUCCESS",
                                max_control_steps=9000,smoke_test=False,formal_denominator=1))
                return path
            q.commit(key,token,case,result(token));q.commit(key,token,case,result(token))
            self.assertEqual(len(q.snapshot()["jobs"][key]["results"]),1)
            with q.edit() as data:data["jobs"][key]["lease"]["expires"]=time.time()-1
            key2,token2=q.claim("replacement");self.assertEqual(key,key2)
            with self.assertRaises(LeaseLost):q.commit(key,token,case,result(token))
            q.commit(key,token2,f"{task}/01",result(token2,"01"))
            self.assertEqual(len(q.snapshot()["jobs"][key]["results"]),2)
            q.register(dict(checkpoint=dict(id="pi05-b",display_name="pi0.5 Office 训练 权重")))
            data=q.snapshot()
            self.assertNotEqual(data["checkpoints"]["pi05-a"]["color"],data["checkpoints"]["pi05-b"]["color"])
            self.assertEqual(len({color_for(i) for i in range(20)}),20)
            for width in (36,80,120,150,230):
                txt=frame(data,width,enabled=True,free=100,now=time.time())
                stripped=re.sub(r"\x1b\[[\d;]*m","",txt)
                self.assertLessEqual(max(map(cells,stripped.splitlines())),width)
                self.assertIn("2/1000",stripped)
                self.assertNotIn("\x1b[1m",txt)
            q.register(spec)
            with self.assertRaises(ValueError):q.register(dict(checkpoint=dict(id="pi05-a",display_name="changed",eval_scene="I")))

    def test_legacy_scope_reduction_is_idempotent_and_keeps_results(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            q=Queue(tmp)
            ck=dict(id="industry_40k",spec=dict(training_asset_id="I01_I10",train_config="office_50hz"))
            cases={k:{"seed":k} for s in "HOIR" for k in case_keys(s)}
            old=dict(checkpoint=ck,cases=cases,inputs=[])
            op=Path(tmp)/"plans/original.json";write(op,old)
            with q.edit() as data:
                data["checkpoints"][ck["id"]]=dict(path=str(op),digest=digest(old),label=ck["id"],color=2)
                for s in "HOIR":
                    data["jobs"][ck["id"]+"/"+s]=dict(checkpoint=ck["id"],scene=s,lease=None,
                        attempts=0,first_started=None,finished=None,recent_error=None,results={})
                for s in "IO":data["jobs"][ck["id"]+"/"+s]["results"][s+"01/00"]=dict(status="SUCCESS")
            scoped=dict(old,cases={k:cases[k] for k in case_keys("I")},scene="I")
            broken=dict(scoped,cases={**scoped["cases"],"I01/00":dict(seed="different")})
            with self.assertRaises(ValueError):q.register(broken)
            q.register(scoped);q.register(scoped)
            data=q.snapshot()
            self.assertEqual(set(data["jobs"]),{"industry_40k/I"})
            self.assertIn("I01/00",data["jobs"]["industry_40k/I"]["results"])
            self.assertIn("O01/00",data["retired_jobs"]["industry_40k/O"]["job"]["results"])
            self.assertEqual(data["checkpoints"][ck["id"]]["color"],2)
            self.assertEqual(digest(read(op)),digest(old))

    def test_scene_uses_training_data_and_does_not_guess(self):
        for label,scene in (("ApartmentV3_H01_H10","H"),("Office_O04_O08","O"),("Industry_I01_I10","I"),("Retail_R01_R10","R")):
            self.assertEqual(checkpoint_scene(dict(id=label)),scene)
        self.assertEqual(checkpoint_scene(dict(id="run",spec=dict(training_asset_id="I01_I10",train_config="pi05_office"))),"I")
        for ck in (dict(id="mixed_H01_O05"),dict(id="unlabelled")):
            with self.assertRaises(ValueError):checkpoint_scene(ck)
        with self.assertRaises(ValueError):checkpoint_scene(dict(id="I01_I10"),"O")

    def test_denominators(self):
        stats=totals(["SUCCESS","FAILURE","REVIEW","INVALID"])
        self.assertEqual(stats["success_rate"],.5)
        self.assertEqual(stats["success_interval"],[1/3,2/3])
        self.assertIsNone(totals([])["success_rate"])


if __name__=="__main__":unittest.main()
