"""Keep Xiaomi prefix validation exports separate from formal inference weights."""
from pathlib import Path
import json


def prefix_directory(job, ident, run_id, model, formal_output):
    formal_output=Path(formal_output)
    if model!='XiaomiXR1':
        return formal_output
    assert Path(ident).name==ident and Path(run_id).name==run_id
    assert run_id.startswith(ident+'-r') and formal_output.name==run_id
    return Path(job)/'validation_runs'/ident/run_id/'prefix100'


def with_output(command, output):
    command=list(command)
    assert command.count('--output')==1
    command[command.index('--output')+1]=str(output)
    return command


def prefix_resume(prefix):
    prefix=Path(prefix)
    latest=json.loads((prefix/'checkpoints/latest.json').read_text())
    checkpoint=Path(latest['path'])
    assert checkpoint.resolve().is_relative_to((prefix/'checkpoints').resolve())
    meta=json.loads((checkpoint/'complete.json').read_text())
    assert latest['step']==meta['step']==100 and meta['passed']
    assert meta['global_batch']==64 and meta['world_size']==8
    return str(checkpoint)


def check_export_destination(model, output, steps):
    if model=='XiaomiXR1' and int(steps)>100 and (Path(output)/'final_model').exists():
        raise FileExistsError('Existing Xiaomi final_model is preserved. Use an isolated prefix100 output and a fresh formal output; do not overwrite old weights.')
