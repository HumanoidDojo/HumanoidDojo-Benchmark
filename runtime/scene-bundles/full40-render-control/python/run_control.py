import sys,json,subprocess
from pathlib import Path
B=Path(__file__).resolve().parents[1];O=Path('/output')
tasks=sys.argv[1:] or sorted(json.loads((B/'task-numbering.json').read_text())['public_to_runtime'])
rows=[]
for task in tasks:
 with (O/(task+'.log')).open('w') as f:p=subprocess.run([sys.executable,'-I','-B',str(B/'python/check_control.py'),task],stdout=f,stderr=subprocess.STDOUT)
 row=json.loads((O/task/'result.json').read_text()) if p.returncode==0 else dict(public_task=task,status='failed',exit_code=p.returncode,error=(O/(task+'.log')).read_text()[-3000:])
 rows.append(row);(O/'control-results.json').write_text(json.dumps(dict(status='passed' if all(r['status']=='passed' for r in rows) else 'failed',completed=len(rows),requested=len(tasks),tasks=rows),indent=2));print(task,row['status'],flush=True)
sys.exit(0 if all(r['status']=='passed' for r in rows) else 1)
