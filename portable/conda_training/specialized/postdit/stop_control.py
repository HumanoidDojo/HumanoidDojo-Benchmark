"""Audited private early-stop controls; native target and update math stay intact."""
import ast
import hashlib
import json
from pathlib import Path


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def validate(value):
    if value is not None and (type(value) is not int or not 0 < value <= 40000):
        raise ValueError('stop-after-updates must be an integer in 1..40000')
    return value


def transform(text, kind, stop):
    """Only replace the explicit formal loop boundary and save trigger.

    Inputs are already private copies of separately hash-verified original files.
    Configured target=40000 is never assigned a different value. In particular,
    scheduler construction, loader creation, optimizer calls and RNG are intact.
    """
    validate(stop)
    if stop is None:
        return text, dict(applied=False, changes=[])
    tree=ast.parse(text);changes=[]
    class Control(ast.NodeTransformer):
        def visit_While(self,node):
            self.generic_visit(node)
            if kind=='xr1' and ast.unparse(node.test)=="step < cfg['steps']":
                before=ast.unparse(node.test);node.test=ast.parse(f'step < {stop}',mode='eval').body
                changes.append(dict(role='formal_loop_bound',line=node.lineno,old=before,new=ast.unparse(node.test)))
            return node
        def visit_If(self,node):
            self.generic_visit(node);before=ast.unparse(node.test);after=None
            if kind=='xr1' and before=="step == cfg['steps']":after=f'step == {stop}'
            if kind=='psi0' and before in ('global_step >= trainer.max_training_steps','global_step != trainer.max_training_steps'):
                after=before.replace('trainer.max_training_steps',str(stop))
            if kind=='psi0' and isinstance(node.test,ast.Call) and isinstance(node.test.func,ast.Name) and node.test.func.id=='should_save_training_checkpoint':
                if ast.unparse(node.test)!="should_save_training_checkpoint(completed_step, config.train.checkpointing_steps, trainer.max_training_steps)":
                    raise ValueError('Original native Psi0 save trigger context changed')
                after=f'({before}) or completed_step == {stop}'
            if after is not None:
                node.test=ast.parse(after,mode='eval').body
                changes.append(dict(role='save_trigger' if 'should_save' in before else 'formal_stop_boundary',line=node.lineno,old=before,new=ast.unparse(node.test)))
            return node
        def visit_Call(self,node):
            self.generic_visit(node)
            if kind=='psi0-status' and isinstance(node.func,ast.Name) and node.func.id=='report':
                for keyword in node.keywords:
                    if keyword.arg=='latest_step' and isinstance(keyword.value,ast.Constant) and keyword.value.value==40000:
                        keyword.value=ast.Constant(stop)
                        changes.append(dict(role='completion_identity_only',line=node.lineno,old='latest_step=40000',new=f'latest_step={stop}'))
            return node
    tree=ast.fix_missing_locations(Control().visit(tree))
    expected={'xr1':2,'psi0':3,'psi0-status':1}[kind]
    if len(changes)!=expected:raise ValueError(f'Original {kind} stop contexts changed: {changes}')
    derived=ast.unparse(tree)+'\n';compile(derived,'<native-private-stop-control>','exec')
    return derived,dict(applied=True,kind=kind,actual_stop_after_updates=stop,
        configured_target_updates=40000,source_sha256=_sha(text),derived_sha256=_sha(derived),
        original_files_modified=False,math_loader_rng_optimizer_scheduler_changed=False,changes=changes)


def apply(source, model, stop):
    """Apply controls to a new private materialization, with exact-match guards."""
    validate(stop);source=Path(source)
    selected=[('overlay/xr1/dex_entry.py','xr1')] if model=='XR1' else [
        ('overlay/psi/train_core.py','psi0'),('overlay/psi/dex_entry.py','psi0-status'),
        ('overlay/psi/train_wuji20.py','psi0-status')]
    rows=[]
    for name,kind in selected:
        path=source/name;text=path.read_text();derived,receipt=transform(text,kind,stop)
        if receipt['applied']:path.write_text(derived)
        rows.append(dict(path=name,**receipt))
    receipt=dict(schema='native-formal-stop-control-v1',stop_after_updates=stop,
        original_formal_target_updates=40000,formal_loader_unchanged=True,
        diagnostic_contact_batch=False,original_source_files_modified=False,files=rows)
    (source.parent/'stop-control.json').write_text(json.dumps(receipt,indent=2)+'\n')
    return receipt
