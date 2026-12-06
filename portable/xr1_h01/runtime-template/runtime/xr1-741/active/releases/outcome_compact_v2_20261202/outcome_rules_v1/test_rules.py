"""Protocol and aggregation tests only, not physical goal-observer tests."""
import hashlib
import io
import json
from pathlib import Path
import unittest

from verdict_reference import VerdictReference

ROOT = Path(__file__).resolve().parent
RULES = json.loads((ROOT/'terminal_only_rules.json').read_text())
TASKS = {t['id']:t for t in RULES['tasks']}


def facts_for(task, begin=1., end=2., candidate='candidate_A'):
    result={}
    for c in task['success_all']:
        row=dict(value=True,evidence=['fixture://physical-proof/'+c['id']])
        if c['kind']=='event': row['event_time_s']=begin
        else: row['interval_s']=[begin,end]
        if c.get('same_entity_group'): row['entity_id']=candidate
        result[c['id']]=row
    return result


def update(assessor, facts, at=2., **kw):
    params=dict(initialization_valid=True,bindings_valid=True,execution_valid=True,
                irreversible_failure=False,guards={g:True for g in assessor.task['safety_guards']})
    params.update(kw)
    return assessor.update(at,facts,**params)


def assessor(tid='H02', deadline=10.):
    return VerdictReference(TASKS[tid],deadline_s=deadline,candidate_ids=['candidate_A','candidate_B'])


class RulesTests(unittest.TestCase):
    def test_catalog_has_exactly_40_unique_tasks(self):
        self.assertEqual(set(TASKS),{f'{p}{i:02d}' for p in 'HORI' for i in range(1,11)})
        for task in TASKS.values():
            self.assertTrue(task['bindings']['object_ids'])
            keys=[c['id'] for c in task['success_all']]
            self.assertEqual(len(keys),len(set(keys)))
            self.assertGreaterEqual(task['confirmation_s'],0.)

    def test_no_phase_points_or_quality_fields(self):
        forbidden={'phases','weight','weights','score','F','B','quality','grasp_hold_s',
                   'driven_path_fraction_min','minimum_push_progress_m','min_distance_m'}
        # R08 legitimate optical range min_distance_m is an outcome condition.
        def visit(value, path=()):
            if isinstance(value,dict):
                for key,child in value.items():
                    if not (key=='min_distance_m' and path and path[-1]=='parameters'):
                        self.assertNotIn(key,forbidden,(*path,key))
                    visit(child,(*path,key))
            elif isinstance(value,list):
                for child in value:visit(child,path)
        for task in TASKS.values(): visit(task)

    def test_every_task_accepts_complete_joint_outcome_evidence(self):
        for tid in TASKS:
            with self.subTest(task=tid):
                a=assessor(tid)
                r=update(a,facts_for(a.task),candidate_id='candidate_A')
                self.assertEqual(r['status'],'SUCCESS',r)

    def test_old_stage_failure_does_not_override_final_success(self):
        a=assessor('I04');facts=facts_for(a.task)
        facts['legacy_phase_01']={'value':False,'evidence':['fixture://old-phase']}
        self.assertEqual(update(a,facts)['status'],'SUCCESS')

    def test_i08_no_handle_record_is_needed(self):
        a=assessor('I08')
        self.assertNotIn('handle',{c['id'] for c in a.task['success_all']})
        self.assertEqual(update(a,facts_for(a.task))['status'],'SUCCESS')

    def test_i08_moving_far_from_goal_cannot_succeed(self):
        a=assessor('I08');f=facts_for(a.task);f['location']['value']=False
        self.assertEqual(update(a,f)['status'],'RUNNING')
        self.assertEqual(update(a,f,at=10.,trace_coverage_complete=True)['status'],'FAILURE')

    def test_unknown_support_is_review_not_failure_or_success(self):
        a=assessor();f=facts_for(a.task);f['support']['value']=None
        self.assertEqual(update(a,f,at=10.,trace_coverage_complete=True)['status'],'REVIEW')

    def test_no_evidence_cannot_be_filled_as_true(self):
        a=assessor();f=facts_for(a.task);f['support']['evidence']=[]
        self.assertEqual(update(a,f)['status'],'REVIEW')

    def test_missing_past_observation_prevents_false_timeout_failure(self):
        a=assessor();f=facts_for(a.task);f['location']['value']=False
        self.assertEqual(update(a,f,at=10.,trace_coverage_complete=False)['status'],'REVIEW')

    def test_manual_truncation_is_review(self):
        a=assessor();f=facts_for(a.task);f['location']['value']=False
        self.assertEqual(update(a,f,end_reason='manual')['status'],'REVIEW')

    def test_success_survives_later_motion_and_manual_stop(self):
        a=assessor();f=facts_for(a.task);first=update(a,f)
        f['location']['value']=False
        self.assertEqual(update(a,f,at=3.,end_reason='manual'),first)

    def test_nonoverlapping_object_conditions_cannot_be_combined(self):
        a=assessor('R10');f=facts_for(a.task)
        f['both_boxes_released']['interval_s']=[2.,3.]
        self.assertEqual(update(a,f,at=3.)['status'],'RUNNING')

    def test_required_time_not_invented(self):
        a=assessor();f=facts_for(a.task,begin=1.5,end=2.)
        self.assertEqual(update(a,f)['status'],'RUNNING')

    def test_r08_single_event_and_latch(self):
        a=assessor('R08');f=facts_for(a.task,begin=.02,end=.02)
        r=update(a,f,at=.02)
        self.assertEqual(r['status'],'SUCCESS')
        self.assertEqual(r['completed_at_s'],.02)
        self.assertEqual(update(a,{},at=.03),r)

    def test_r10_arrival_event_required_but_not_grip_or_order(self):
        a=assessor('R10');f=facts_for(a.task);f['cart_arrived']['value']=None
        self.assertEqual(update(a,f)['status'],'REVIEW')
        f['cart_arrived']['value']=True
        self.assertEqual(update(a,f)['status'],'SUCCESS')

    def test_event_after_deadline_cannot_succeed(self):
        a=assessor('R08');f=facts_for(a.task,begin=10.1,end=10.1)
        self.assertEqual(update(a,f,at=10.1,trace_coverage_complete=True)['status'],'FAILURE')

    def test_known_invalid_initialization_is_not_task_failure(self):
        a=assessor();f=facts_for(a.task)
        self.assertEqual(update(a,f,initialization_valid=False)['status'],'INVALID')

    def test_binding_uncertainty_and_known_error(self):
        a=assessor();f=facts_for(a.task)
        self.assertEqual(update(a,f,bindings_valid=None)['status'],'REVIEW')
        self.assertEqual(update(a,f,bindings_valid=False)['status'],'INVALID')

    def test_confirmed_prohibited_topple_overrides_goal(self):
        a=assessor('I07');f=facts_for(a.task)
        self.assertEqual(update(a,f,guards={'no_prohibited_neighbor_topple':False})['status'],'FAILURE')

    def test_unknown_safety_monitor_is_not_assumed_clear(self):
        a=assessor('I07');f=facts_for(a.task)
        self.assertEqual(update(a,f,guards={})['status'],'REVIEW')

    def test_mixed_candidates_cannot_be_combined(self):
        a=assessor('I01');f=facts_for(a.task)
        f['support']['entity_id']='candidate_B'
        self.assertEqual(update(a,f,candidate_id='candidate_A')['status'],'REVIEW')

    def test_any_valid_candidate_can_satisfy_final_goal(self):
        for tid in ('I01','I02','I03','R09'):
            a=assessor(tid);f=facts_for(a.task,candidate='candidate_B')
            self.assertEqual(update(a,f,candidate_id='candidate_B')['status'],'SUCCESS')

    def test_unknown_candidate_not_accepted(self):
        a=assessor('I01');f=facts_for(a.task,candidate='wrong_part')
        self.assertEqual(update(a,f,candidate_id='wrong_part')['status'],'REVIEW')

    def test_source_binding_conflicts_are_explicit(self):
        self.assertEqual(TASKS['H06']['bindings']['object_ids'][1],'living_side_table')
        self.assertIn('H06',{r['task'] for r in RULES['binding_audit']})
        self.assertTrue(TASKS['I09']['notes'])

    def test_real_unstable_outcome_cannot_pass(self):
        a=assessor();f=facts_for(a.task);f['stable']['value']=False
        self.assertEqual(update(a,f)['status'],'RUNNING')
        self.assertEqual(update(a,f,at=10.,trace_coverage_complete=True)['status'],'FAILURE')

    def test_completion_at_deadline_is_not_lost_to_reporting_delay(self):
        a=assessor(deadline=2.);f=facts_for(a.task)
        r=update(a,f,at=2.2,trace_coverage_complete=True)
        self.assertEqual(r['status'],'SUCCESS')
        self.assertEqual(r['completed_at_s'],2.)

    def test_actual_completion_after_budget_is_not_backdated(self):
        a=assessor(deadline=2.);f=facts_for(a.task,begin=1.5,end=2.5)
        self.assertEqual(update(a,f,at=2.5,trace_coverage_complete=True)['status'],'FAILURE')

    def test_live_benchmark_sources_unchanged(self):
        before=json.loads((ROOT/'local_source_hashes_before.json').read_text())
        after={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in before}
        self.assertEqual(after,before)
        (ROOT/'local_source_hashes_after.json').write_text(json.dumps(after,indent=2)+'\n')


if __name__=='__main__':
    stream=io.StringIO()
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(RulesTests))
    log=stream.getvalue();print(log)
    (ROOT/'validation.log').write_text(log)
    (ROOT/'validation_report.json').write_text(json.dumps(dict(
        ruleset_id=RULES['ruleset_id'],tests_run=result.testsRun,failures=len(result.failures),
        errors=len(result.errors),passed=result.wasSuccessful(),
        scope='rule structure, evidence aggregation and source non-modification only; no physics adapter or rollout validation',
        physical_rollouts_run=0,local_benchmark_deployed=False),ensure_ascii=False,indent=2)+'\n')
    raise SystemExit(0 if result.wasSuccessful() else 1)
