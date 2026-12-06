"""Independent, evidence-backed outcome scoring and compact physics-step audit log."""
import json
from pathlib import Path
import numpy as np
import zstandard as zstd
from fullspeed import read, write, digest, file_sha
from outcome_rules_v1.verdict_reference import VerdictReference
from outcome_physics import Physics
from scene_queue import RULES, RULE_HASH, RULE_ID
from terminal_monitor import EpisodeTerminal


def plain(obj):
    if isinstance(obj,np.generic):return obj.item()
    if isinstance(obj,np.ndarray):return obj.tolist()
    raise TypeError(str(type(obj)))


class OutcomeMonitor:
    def __init__(self,env,root,identity,case,asset):
        self.root=Path(root)
        self.identity=identity
        manifest=read(self.root/"episode_manifest.json")
        self.deadline=manifest["max_control_steps"]/manifest["control_hz"]
        self.rule=next(t for t in read(RULES)["tasks"] if t["id"]==identity["task"])
        if file_sha(RULES)!=RULE_HASH:raise ValueError("Unrecognized outcome rule revision")
        self.env=env
        self.origin=float(env.data.time)
        self.step=0
        self.schema={c["id"]:c["kind"] for c in self.rule["success_all"]}
        self.threshold=self.rule["confirmation_s"]
        self.binding_error=None
        self.phys=None
        self.init_valid=case.get("status")=="accepted" and case.get("task")==identity["task"]
        self.bind_valid=self.rule["bindings"]["scene"]==asset["scene"]
        try:
            self.phys=Physics(env,self.rule)
            self.rule=self.phys.rule
            self.candidates=[k for k,v in self.phys.eligible.items() if v] if self.phys.candidates else [None]
            if not self.candidates:
                self.bind_valid=False
                self.binding_error="No eligible object in the specified source at reset"
                self.candidates=[None]
            binding=self.phys.binding
        except (KeyError,ValueError,IndexError) as exc:
            self.bind_valid=False
            self.binding_error=str(exc)
            self.candidates=[None]
            binding={}
        binding.update(task=identity["task"],scene=asset["scene"],model_sha256=asset["model_sha256"],
                       initial_sha256=asset["cases"][identity["trial"]]["sha256"],
                       deadline_s=self.deadline,geometry_reference=self.rule["bindings"],error=self.binding_error)
        self.binding_hash=digest(binding)
        write(self.root/"outcome_binding.json",binding)
        self.machines={c:VerdictReference(self.rule,deadline_s=self.deadline,candidate_ids=[c] if c else [])
                       for c in self.candidates}
        self.coverage=dict.fromkeys(self.candidates,True)
        self.starts={};self.last_tags={};self.last_values={};self.last_clock=None
        self.result=None;self.rows={}
        self.stream=(self.root/"outcome_physics.jsonl.zst").open("xb")
        self.writer=zstd.ZstdCompressor(level=3).stream_writer(self.stream,closefd=False)
        self.closed=False
        self._observe(None,initial=True)

    def emit(self,row):
        self.writer.write((json.dumps(row,ensure_ascii=False,separators=(",",":"),default=plain,allow_nan=False)+"\n").encode())

    def progress(self):
        return dict(outcome_status=self.result["status"] if self.result else "RUNNING",
                    scoring_ruleset=RULE_ID)

    def capture_step(self):
        self.step+=1
        self._observe(None)
        self.check()

    def check(self):
        if self.result and self.result["status"] in ("SUCCESS","FAILURE","INVALID"):
            raise EpisodeTerminal("outcome_"+self.result["status"].lower(),self.result)

    def _observe(self,end,initial=False):
        at=round(self.step*.002,9)
        clock=float(self.env.data.time)-self.origin
        execution_ok=np.isfinite(self.env.data.qpos).all() and np.isfinite(self.env.data.qvel).all() and abs(clock-at)<1e-5
        observations={}
        p=self.phys
        guards={}
        if p and self.bind_valid:
            p.measure_contacts();guards=p.guards(at)
        for candidate in self.candidates:
            try:
                if not p or not self.bind_valid:
                    observations[candidate]=({},None,{"binding_error":self.binding_error})
                    continue
                vals,tag=p.facts(candidate,at)
                vals={k:bool(v) if v is not None else None for k,v in vals.items()}
                details=p.detail.copy()
                if self.rule["safety_guards"]:details["guard_excursions"]=p.guard_observations
                observations[candidate]=vals,tag,details
            except (KeyError,IndexError,ValueError) as error:
                observations[candidate]=({},None,{"measurement_error":str(error)})
        if initial:
            samples=[v for v,_,_ in observations.values()]
            if any(all(v.get(k) is True for k in self.schema) for v in samples):self.init_valid=False
            elif self.init_valid and self.bind_valid and any(not any(v.get(k) is False for k in self.schema) for v in samples):
                self.init_valid=None
            if p and self.rule["id"]=="O10" and p.initial_ink<=0:self.init_valid=False
        rows={}
        for candidate,(values,tag,details) in observations.items():
            if self.last_clock is not None and at-self.last_clock>.10:
                self.coverage[candidate]=False
                for cond in self.schema:self.starts.pop((candidate,cond),None)
            if not any(values.get(k) is False for k in self.schema) and any(values.get(k) is None for k in self.schema):
                self.coverage[candidate]=False
            if any(v is None for v in guards.values()):self.coverage[candidate]=False
            if self.last_tags.get(candidate)!=tag:
                self.starts.pop((candidate,"control"),None)
            self.last_tags[candidate]=tag
            facts={}
            for cond,kind in self.schema.items():
                val=values.get(cond)
                key=(candidate,cond)
                f=dict(value=val,evidence=[f"outcome_physics.jsonl.zst#step={self.step},candidate={candidate or '-'}"],
                       entity_id=candidate)
                if val is True:
                    if kind=="event":f["event_time_s"]=p.events[cond]
                    else:f["interval_s"]=[self.starts.setdefault(key,at),at]
                else:self.starts.pop(key,None)
                facts[cond]=f
            row=self.machines[candidate].update(at,facts,initialization_valid=self.init_valid,
                bindings_valid=bool(self.bind_valid),execution_valid=bool(execution_ok),irreversible_failure=False,
                guards=guards,trace_coverage_complete=self.coverage[candidate],end_reason=end,candidate_id=candidate)
            changed=(values,tag,guards,row["status"])!=self.last_values.get(candidate)
            if changed or self.step%10==0 or end:
                self.emit(dict(step=self.step,at_s=at,candidate=candidate,values=values,hand=tag,
                               guards=guards,physical=details,decision=row["status"]))
            self.last_values[candidate]=(values,tag,dict(guards),row["status"])
            rows[candidate]=row
        self.last_clock=at
        self.rows=rows
        statuses=[r["status"] for r in rows.values()]
        if "SUCCESS" in statuses:
            winner=min(((c,r) for c,r in rows.items() if r["status"]=="SUCCESS"),key=lambda e:e[1]["completed_at_s"])
            selected=winner[1];candidate=winner[0]
        elif len(set(statuses))==1: candidate,selected=next(iter(rows.items()))
        else:
            status="REVIEW" if end or "REVIEW" in statuses or at>=self.deadline else "RUNNING"
            candidate,selected=None,dict(status=status,completed_at_s=None,reasons=["mixed_candidate_evidence"])
        self.result=dict(**self.identity,status=selected["status"],completed_at_s=selected["completed_at_s"],
                         candidate=candidate,reasons=selected["reasons"],candidate_results=list(
                             dict(candidate=c,**r) for c,r in rows.items()),ruleset=RULE_ID,rules_sha256=RULE_HASH,
                         binding_sha256=self.binding_hash,simulated_s=at,physics_step=self.step,
                         evidence="outcome_physics.jsonl.zst",initialization_valid=self.init_valid,
                         binding_valid=self.bind_valid,coverage=all(self.coverage.values()),deadline_s=self.deadline)

    def close(self,reason):
        if self.closed:return self.result
        try:
            if reason=="system_error":
                self._observe(reason)
                self.result.update(status="INVALID",reasons=["system_or_execution_error"],completed_at_s=None)
            elif self.result["status"] not in ("SUCCESS","FAILURE","INVALID"):
                self._observe(reason)
            if self.result["status"]=="RUNNING":
                self.result.update(status="REVIEW",reasons=["execution_ended_before_outcome"])
            self.emit(dict(final=self.result))
        finally:
            self.writer.close();self.stream.close();self.closed=True
        write(self.root/"outcome.json",self.result)
        return self.result
