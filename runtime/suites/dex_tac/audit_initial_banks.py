"""Compare two exact Wuji initial banks without changing or simulating them."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from evaluate import REPO,SCORING,initial_pins,read,sha,write


def typed_json(value):
    """Preserve JSON types; bool/int/float equality is never coerced."""
    if type(value) is dict:return ['object',[[key,typed_json(value[key])] for key in sorted(value)]]
    if type(value) is list:return ['array',[typed_json(v) for v in value]]
    if type(value) is bool:return ['bool',value]
    if type(value) is int:return ['int',str(value)]
    if type(value) is float:
        if not math.isfinite(value):raise ValueError('Nonfinite JSON number')
        return ['float',value.hex()]
    if type(value) is str:return ['str',value]
    if value is None:return ['null']
    raise TypeError(type(value).__name__)


def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()


def audit(fixed,english,output):
    import numpy as np
    fixed=Path(fixed).resolve(strict=True);english=Path(english).resolve(strict=True);output=Path(output).absolute()
    if output.exists() or output.is_relative_to(fixed) or output.is_relative_to(english):raise ValueError('Use a new output outside both resource trees')
    banks={'fixed-delivery':initial_pins('fixed-delivery'),'english-assets':initial_pins('english-assets')}
    rows=[];models=[]
    for task in read(SCORING/'scene-tasks.json')['tasks']:
        for root in (fixed,english):
            if sha(root/task['model'])!=task['model_sha256']:raise ValueError('Original model identity differs')
        models.append(dict(task_id=task['id'],model_sha256=task['model_sha256'],both_exact=True))
        for case in task['cases']:
            raw={};arrays=[];objects={}
            for bank,root in [('fixed-delivery',fixed),('english-assets',english)]:
                entries={}
                for key,name in [('initial',case['initial']),('case',case['case'])]:
                    pin=banks[bank][name];path=root/name
                    if path.stat().st_size!=pin['bytes'] or sha(path)!=pin['sha256']:raise ValueError('Bank file identity mismatch: '+bank+'/'+name)
                    entries[key]=dict(bytes=path.stat().st_size,sha256=pin['sha256'])
                raw[bank]=entries;objects[bank]=read(root/case['case'])
                with np.load(root/case['initial'],allow_pickle=False) as values:
                    arrays.append({name:values[name].copy() for name in values.files})
            left,right=arrays
            if set(left)!=set(right):raise ValueError('Bank array field names differ')
            fields=[]
            for key in sorted(left):
                a,b=left[key],right[key]
                if a.dtype.str!=b.dtype.str or a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('Array type/shape/finite contract differs')
                equal=a.tobytes()==b.tobytes()
                fields.append(dict(name=key,dtype=a.dtype.str,shape=list(a.shape),bytes=a.nbytes,
                    fixed_sha256=hashlib.sha256(a.tobytes()).hexdigest(),english_sha256=hashlib.sha256(b.tobytes()).hexdigest(),
                    values_bytes_exact=equal,changed_elements=int(np.count_nonzero(a!=b)),max_abs_difference=float(np.max(np.abs(a-b))) if a.size else 0.))
            l,r=objects['fixed-delivery'],objects['english-assets']
            changed=[key for key in sorted(set(l)|set(r)) if key not in l or key not in r or typed_json(l[key])!=typed_json(r[key])]
            rows.append(dict(task_id=task['id'],trial=case['trial'],raw=raw,array_fields=fields,
                all_array_values_bytes_exact=all(row['values_bytes_exact'] for row in fields),
                case_typed_semantic_equal=typed_json(l)==typed_json(r),case_changed_keys=changed,
                case_without_sha_typed_equal=typed_json({k:v for k,v in l.items() if k!='sha256'})==typed_json({k:v for k,v in r.items() if k!='sha256'}),
                case_typed_sha256=dict(fixed=digest(typed_json(l)),english=digest(typed_json(r)))))
    result=dict(schema='humanoiddojo-wuji-initial-bank-comparison-v1',status='compared_distinct_banks',rows=rows,models=models,
        source_identity_verified=True,raw_banks_interchangeable=False,
        semantically_identical_initial_slots=sum(r['all_array_values_bytes_exact'] for r in rows),distinct_initial_slots=sum(not r['all_array_values_bytes_exact'] for r in rows),
        source_manifests={name:dict(path=path,sha256=sha(REPO/path)) for name,path in [('fixed-delivery','runtime/scene-bundles/fivefinger-cpu/DELIVERY.json'),('english-assets','resources/scene-bundles/fivefinger-cpu.json')]},
        json_comparison='Recursive tagged types; float.hex preserves signed zero and exact finite binary float; bool/int/float are distinct. SHA fields are separately reported, never silently ignored.',
        array_comparison='Same field names, dtype.str and shape; finite arrays compared as C-order raw bytes with individual SHA256, and numeric differences separately reported.',
        scope='Read-only source-file comparison of80 frozen slots per bank; no physics/GPU/renderer/VLA/scoring run. Different banks are separate benchmark initial conditions.')
    output.parent.mkdir(parents=True,exist_ok=True);write(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fixed',type=Path,required=True);p.add_argument('--english',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=audit(a.fixed,a.english,a.output)
    print(json.dumps({k:v for k,v in r.items() if k not in ('rows','models')}))
