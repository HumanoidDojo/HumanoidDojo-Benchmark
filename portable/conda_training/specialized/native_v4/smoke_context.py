"""Explicit private data-count binding; no optimizer/model/update expression changes."""
import ast
import hashlib
import json
from pathlib import Path


def bind(text,count):
    if type(count)is not int or count!=10:raise ValueError('This bounded acceptance selects exactly10 complete episodes')
    tree=ast.parse(text);changes=[]
    for node in tree.body:
        if isinstance(node,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='GROUPS'for t in node.targets):
            if not isinstance(node.value,ast.Dict):raise ValueError('Original GROUPS metadata changed')
            for name,group in zip(node.value.keys,node.value.values):
                for key,value in zip(group.keys,group.values):
                    if isinstance(key,ast.Constant)and key.value=='episodes':
                        if not isinstance(value,ast.Constant)or value.value!=200:raise ValueError('Original episode metadata context changed')
                        changes.append(dict(group=ast.literal_eval(name),old=200,new=count));value.value=count
    if len(changes)!=4:raise ValueError('Expected four original Dex/Tac data-count metadata entries')
    result=ast.unparse(tree)+'\n';compile(result,'<explicit-ten-episode-count>','exec')
    return result,dict(schema='native-ten-episode-metadata-binding-v1',episodes=count,changes=changes,
        before_sha256=hashlib.sha256(text.encode()).hexdigest(),after_sha256=hashlib.sha256(result.encode()).hexdigest(),
        model_loss_optimizer_scheduler_or_sampler_changed=False,original_source_file_modified=False)


def apply(job,count):
    path=Path(job)/'common.py';text,receipt=bind(path.read_text(),count);path.write_text(text)
    return dict(path=str(path),**receipt)
