"""Equal-metric scoring, missing-data and unified public-task regressions."""
from copy import deepcopy
from itertools import product
from pathlib import Path
import json
import unittest

import g1_equal_quality as equal
import g1_task_scoring as scoring
import g1_factory_scoring_backend as backend


def package(values):
    return {'components': {g: {k: values.get(k) for k in keys} for g, keys in equal.GROUPS.items()}}


def observation(scorer, values, **extra):
    return dict(sim_time=1., phases={p['id']: {'complete': True} for p in scorer.task['phases']},
                terminal=True, constraints_ok=True,
                phase_quality={p['id']: package(values) for p in scorer.task['phases']}, **extra)


class EqualQualityTests(unittest.TestCase):
    def test_every_missing_subset_and_zero_included(self):
        scores=dict(zip(equal.KEYS, [0, 10, 20, 30, 40, 50, 60]))
        # Exhaust all 128 availability patterns, including an entirely absent
        # group and no measurements at all, through the public scorer API.
        for mask in product((False, True), repeat=7):
            with self.subTest(mask=mask):
                values={k:v if present else None for (k,v),present in zip(scores.items(),mask)}
                scorer=scoring.TaskScorer('O02', mode='autonomous');scorer.start(0.)
                scorer.update(observation(scorer, values));result=scorer.finish('completed')
                p=result['phases'][0];available=[v for v in values.values() if v is not None];n=len(available)
                self.assertEqual(p['quality_available_count'], n)
                self.assertEqual(p['quality_aggregation']['overall']['measured_or_fixed_count'], n)
                if not n:
                    self.assertIsNone(p['quality']);self.assertIsNone(result['official_score'])
                    self.assertEqual(result['status'],'success_pending_quality')
                else:
                    self.assertAlmostEqual(p['quality'],sum(available)/n)
                    self.assertAlmostEqual(result['official_score'],sum(available)/n)
                    self.assertAlmostEqual(sum(p['quality_metric_weights'].values()),1.)
                    for k in equal.KEYS:self.assertAlmostEqual(p['quality_metric_weights'][k],1/n if values[k] is not None else 0.)
                json.dumps(result,allow_nan=False)

    def test_category_means_reconstruct_quality(self):
        phase={};equal.automatic_update(phase,package(dict(zip(equal.KEYS,[0,10,None,30,40,None,60]))),'autonomous')
        self.assertEqual(phase['F'],40/3);self.assertEqual(phase['B'],50)
        self.assertEqual(phase['quality_weights'],{'F':3/5,'B':2/5})
        self.assertAlmostEqual(phase['quality'],phase['F']*3/5+phase['B']*2/5)

    def test_na_and_missing_audit(self):
        values=package({'smoothness':80,'continuity':0,'balance':70})
        values['metric_details']={'contact':{'status':'not_applicable','reason':'no relevant contact'},
            'pathEconomy':{'status':'not_measured','reason':'reference unavailable'},
            'objectRelation':{'status':'not_applicable'}}
        values['quality_source']={'config_sha256':'fixture','applied_na':['contact']}
        phase={};equal.automatic_update(phase,values,'autonomous')
        audit=phase['quality_aggregation']['overall']
        self.assertEqual(audit['excluded_na'],['contact']);self.assertEqual(audit['available_count'],3)
        self.assertIn('pathEconomy',audit['missing']);self.assertEqual(audit['missing_reasons']['pathEconomy'],'reference unavailable')
        self.assertEqual(phase['metric_details']['objectRelation']['status'],'not_measured')
        self.assertEqual(phase['quality'],50)
        del values['quality_source']['config_sha256']
        with self.assertRaises(ValueError):equal.automatic_update({},values,'autonomous')

    def test_teleop_fixed_components_preserved(self):
        phase={};equal.automatic_update(phase,package({'balance':0}),'teleop')
        self.assertEqual(phase['components']['fluency']['pathEconomy'],100.)
        self.assertEqual(phase['metric_details']['timeEfficiency']['status'],'fixed')
        self.assertEqual(phase['quality_available_count'],3);self.assertAlmostEqual(phase['quality'],200/3)

    def test_invalid_scores_leave_scorer_unchanged(self):
        scorer=scoring.TaskScorer('O02',mode='autonomous');scorer.start(0.);before=scorer.snapshot()
        for value in (-1,101,True,float('nan'),float('inf'),'90'):
            with self.subTest(value=value),self.assertRaises(ValueError):scorer.update(observation(scorer,{'contact':value}))
            self.assertEqual(scorer.snapshot(),before)

    def test_manual_partial_components_keep_original_automatic_evidence(self):
        scorer=scoring.TaskScorer('O02',mode='autonomous');scorer.start(0.)
        scorer.update(observation(scorer,dict.fromkeys(equal.KEYS,50)))
        original=scorer.finish('completed')
        reviewed=scoring.apply_quality(original,{'O02-01':package({'smoothness':0,'contact':100})},reviewer='fixture')
        p=reviewed['phases'][0]
        self.assertEqual(p['quality'],50);self.assertEqual(p['quality_available_count'],2)
        self.assertEqual(p['automatic_quality'],original['phases'][0]['automatic_quality'])
        self.assertEqual(original['phases'][0]['quality_available_count'],7)

    def test_manual_declared_group_means_are_audited(self):
        s=scoring.TaskScorer('O02',mode='autonomous')
        p=s.set_quality('O02-01',F=80,B=90)['phases'][0]
        self.assertAlmostEqual(p['quality'],(4*80+3*90)/7)
        a=p['quality_aggregation']['overall']
        self.assertEqual(a['status'],'manual_group_mean');self.assertEqual(a['measured_or_fixed_count'],0)
        self.assertEqual(a['manual_group_means']['fluency']['declared_metric_count'],4)
        self.assertAlmostEqual(sum(p['quality_metric_weights'].values()),1.)
        self.assertTrue(all(v is None for g in p['components'].values() for v in g.values()))

    def test_legacy_snapshot_keeps_old_weights(self):
        s=scoring.TaskScorer('O02',mode='autonomous');s.start(0.)
        s.update(observation(s,{}));old=s.finish('completed')
        old['quality_policy']={'mode':'autonomous'}
        for phase in old['phases']:phase.pop('quality_policy_version')
        reviewed=scoring.apply_quality(old,{'O02-01':{'F':80,'B':90}})
        self.assertAlmostEqual(reviewed['official_score'],86.)
        self.assertNotIn('version',reviewed['quality_policy'])

    def test_failure_and_invalid_are_distinct(self):
        for invalid in (False,True):
            s=scoring.TaskScorer('O02',mode='autonomous');s.start(0.)
            obs=observation(s,{'contact':75});obs['terminal']=False
            s.update(obs);result=s.finish('user_stop',invalid=invalid)
            self.assertEqual(result['official_score'],None if invalid else 0.)
            self.assertEqual(result['status'],'invalid' if invalid else 'failed')

    def test_unified_40_tasks_and_legacy_import(self):
        from factory_scoring_20261123 import g1_task_scoring as legacy
        from factory_scoring_20261123 import remap_task
        import g1_motion_quality as motion
        self.assertIs(legacy.TaskScorer,scoring.TaskScorer)
        tasks=scoring.load_rubric()['tasks'];self.assertEqual(len(tasks),40)
        self.assertEqual(len(motion.load_config()['task_phase_profiles']),40)
        old=json.loads((Path(scoring.__file__).parent/'factory_scoring_20261123/configs/g1_task_scoring_rubric_20261122_r08_ray_hit.json').read_text())
        by_id={t['id']:t for t in old['tasks']}
        for task in tasks:
            scene={'H':'reference_apartment','O':'office','R':'retail','I':'factory'}[task['id'][0]]
            self.assertIs(backend.module('g1_task_scoring',scene,task['id']),scoring)
            self.assertIs(backend.module('g1_motion_quality',scene,task['id']),motion)
            s=scoring.TaskScorer(task['id'],mode='autonomous');s.start(0.)
            s.update(observation(s,{'smoothness':0,'balance':100}));r=s.finish('completed')
            self.assertAlmostEqual(r['official_score'],50.)
            if task['id'] in ('I01','I02','I03'):
                src={'I01':'I11','I02':'I12','I03':'I13'}[task['id']]
                expected=remap_task(by_id[src],src,task['id'])
                expected['scoring_condition_version']='factory-wide-flat-real-parts-20261121-v1'
                self.assertEqual(task,expected)
                self.assertIn('factory_scoring_20261123',str(backend.source_path('g1_scoring_observer.py',scene,task['id'])))
            self.assertEqual(backend.source_path('g1_equal_quality.py',scene,task['id']).parent,Path(scoring.__file__).parent)

    def test_unchanged_non_part_rules_and_measurement_thresholds(self):
        root=Path(scoring.__file__).parent
        before=scoring.load_rubric(root/'configs/g1_task_scoring_rubric_20261125_i10_upper_edge_manual_finish.json')
        old={t['id']:t for t in before['tasks']}
        for task in scoring.load_rubric()['tasks']:
            if task['id'] not in ('I01','I02','I03'):self.assertEqual(task,old[task['id']])
        a=scoring.load_thresholds();b=scoring.load_thresholds(root/'configs/g1_task_scoring_thresholds_20261130_r09_kneeling.json')
        self.assertEqual(a['values'],b['values']);self.assertEqual(a['task_overrides'],b['task_overrides'])
        import g1_motion_quality as m
        a=m.load_config();b=m.load_config(root/'configs/g1_motion_quality_20261125_i10_upper_edge_manual_finish.json')
        for key in ('smoothness','continuity','reference','balance','objectRelation','contact','recoverable_events','na_by_task_phase'):
            self.assertEqual(a[key],b[key],key)

if __name__=='__main__':unittest.main(verbosity=2)
