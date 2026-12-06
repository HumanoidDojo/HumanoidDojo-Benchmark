"""Exercise eight GPU slots on an isolated queue without loading any inference or simulation runtime."""
from argparse import Namespace
import multiprocessing as mp
import os
from pathlib import Path
import signal
import tempfile
import unittest
from unittest.mock import patch

from fullspeed import file_sha, write
from gpu_slots import DeviceInUse, selected_cards, reserve_devices
from scene_queue import Queue, RULE_HASH, case_keys
import scene_worker


def cards(namespace):
    return [dict(index=i,uuid=f"test-{namespace}-{i}",cuda_ordinal=i) for i in range(8)]


def exercise_slot(path,index,barrier,reports):
    queue=Queue(path)
    device=cards(Path(path).name)[index]
    args=Namespace(worker_id=f"test-host/gpu{index}",once=True)
    served=[]
    def stub(plan,scene,attempt,missing,policy,renderer,check,commit):
        assert policy==renderer==device and len(missing)==1
        checkpoint=plan["checkpoint"]["id"]
        lease=queue.snapshot()["jobs"][checkpoint+"/"+scene]["lease"]
        assert (lease["policy_gpu"],lease["render_gpu"],lease["device_uuids"])==(index,index,[device["uuid"]])
        if not served:barrier.wait(timeout=45)
        case=missing[0];task,trial=case.split("/")
        out=attempt/task/trial/"outcome.json"
        write(out,dict(checkpoint=checkpoint,task=task,trial=int(trial),rules_sha256=RULE_HASH,
                       formal_denominator=1,max_control_steps=9000,smoke_test=False,status="SUCCESS"))
        commit(case,out)
        served.append(checkpoint+"/"+scene)
    with reserve_devices([device]), patch.object(scene_worker,"run_scene",stub), patch.object(scene_worker,"gpu_sample",return_value=(0,0)):
        for _ in range(2):scene_worker.work(queue,args,device,device)
    reports.put((index,served))


class PoolTest(unittest.TestCase):
    def test_eight_cards_claim_and_refill(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            queue=Queue(tmp)
            manifest=str(Path(tmp)/"assets.json")
            write(manifest,{})
            for i in range(12):
                scene="HOIR"[i%4]
                queue.register(dict(checkpoint=dict(id=f"weight-{i}",eval_scene=scene),config=dict(assets_manifest=manifest),
                                    inputs=[dict(path=manifest,sha256=file_sha(manifest))]))
            with queue.edit() as data:
                for job in data["jobs"].values():
                    job["results"]={k:dict(status="SUCCESS",at=1) for k in case_keys(job["scene"])[:-1]}
            ctx=mp.get_context("spawn");barrier=ctx.Barrier(8);reports=ctx.Queue()
            processes=[ctx.Process(target=exercise_slot,args=(tmp,i,barrier,reports)) for i in range(8)]
            try:
                for p in processes:p.start()
                for p in processes:p.join(60)
                self.assertEqual([p.exitcode for p in processes],[0]*8)
                served=dict(reports.get(timeout=3) for _ in processes)
                self.assertEqual(len({v[0] for v in served.values()}),8)
                self.assertEqual(sum(len(v)==2 for v in served.values()),4)
                self.assertEqual(len({k for values in served.values() for k in values}),12)
                jobs=list(queue.snapshot()["jobs"].values())
                self.assertTrue(all(j["finished"] and j["attempts"]==1 and len(j["results"])==200 for j in jobs))
            finally:
                for p in processes:
                    if p.is_alive():p.terminate();p.join()
                reports.close()

    def test_pool_and_single_card_selection(self):
        devices=cards("mock")
        self.assertEqual([d["index"] for d in selected_cards(devices,[6,3],"3,6")],[6,3])
        with self.assertRaises(ValueError):selected_cards(devices,[2,2])
        with self.assertRaises(ValueError):selected_cards(devices,[0],"3,6")
        with reserve_devices([devices[0]]),self.assertRaises(DeviceInUse):
            with reserve_devices([devices[0]]):pass
        class Finished:
            def poll(self):return 0
        args=Namespace(policy_gpu=None,render_gpu=None,gpus=None,worker_id="lab",once=True)
        self.addCleanup(signal.signal,signal.SIGTERM,signal.getsignal(signal.SIGTERM))
        with (patch.object(scene_worker,"inventory",return_value=devices),
              patch.dict(os.environ,{},clear=True),
              patch.object(scene_worker,"child",return_value=Finished()) as spawn):
            scene_worker.start_workers(Queue("."),args)
        bindings=[(argv[argv.index("--worker-id")+1],argv[argv.index("--policy-gpu")+1],
                   argv[argv.index("--render-gpu")+1]) for (argv,_,_),_ in spawn.call_args_list]
        self.assertEqual(bindings,[(f"lab/gpu{i}",i,i) for i in range(8)])


if __name__=="__main__":
    unittest.main()
