"""Publish completed exports; viewers reload only committed scene revisions."""
import json,os,time,uuid
from pathlib import Path

def publish(root,scene):
    folder=Path(root)/'artifacts/live_reload';folder.mkdir(parents=True,exist_ok=True)
    path=folder/(scene+'.json');tmp=folder/(uuid.uuid4().hex+'.tmp')
    tmp.write_text(json.dumps({'revision':uuid.uuid4().hex,'scene':scene,'completed_at':time.time()}));tmp.replace(path)

class Watcher:
    def __init__(self,root,scene):
        self.path=Path(root)/'artifacts/live_reload'/(scene+'.json');self.current=self.read();self.next_poll=0
    def read(self):
        try:return json.loads(self.path.read_text())['revision']
        except (OSError,ValueError,KeyError):return None
    def poll(self,layout):
        if time.monotonic()<self.next_poll:return False
        self.next_poll=time.monotonic()+1
        revision=self.read()
        if not revision or revision==self.current:return False
        if layout.process:
            if layout.process.poll() is None:return False
            try:
                if json.loads((layout.job/'status.json').read_text())['state']!='complete':return False
            except (OSError,ValueError,KeyError):return False
        elif layout.changes['poses'] or layout.changes['deleted']:
            layout.message='New assets ready. F8 save or R discard local edits before auto-reload.'
            return False
        self.current=revision;return True

def take_view(backend,scene):
    try:
        data=json.loads(os.environ.pop('HB_RELOAD_VIEW','{}'))
        return data if data.get('backend')==backend and data.get('scene')==scene else {}
    except ValueError:return {}

def keep_view(backend,scene,**fields):
    os.environ['HB_RELOAD_VIEW']=json.dumps(dict(backend=backend,scene=scene,**fields))
