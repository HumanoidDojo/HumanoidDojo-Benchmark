"""Locked, backed-up Blender save and dual-engine export; restores files on failure."""
import json,sys,shutil,subprocess,fcntl,hashlib,os
from pathlib import Path
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from humanoidbench.layout import validate_request
from humanoidbench.live_reload import publish

def save(request_path):
    request_path=Path(request_path).resolve();folder=request_path.parent;req=json.loads(request_path.read_text());scene=req['scene']
    def status(state,message):
        temp=folder/'status.tmp';temp.write_text(json.dumps({'state':state,'message':message}));temp.replace(folder/'status.json')
    status('running','Saving Blender and rebuilding MuJoCo / Isaac...')
    lockdir=R/'artifacts/layout_edits';lockdir.mkdir(exist_ok=True)
    with (lockdir/'save.lock').open('w') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:status('failed','Another layout export is running; reload and retry later.');return 1
        backup=folder/'backup';paths=[Path('source/blender_master')/f'{scene}.blend',Path('scenes')/scene,Path('isaac_assets')/scene,Path('isaac_assets/source_looks.json')];copied=[]
        try:
            validate_request(R,req)
            for relative in paths:
                source=R/relative;dest=backup/relative;dest.parent.mkdir(parents=True,exist_ok=True)
                if source.is_dir():shutil.copytree(source,dest)
                else:shutil.copy2(source,dest)
                copied.append(relative)
            subprocess.run([str(R/'.blender-venv/bin/python'),str(R/'tools/blender_pipeline/apply_layout_edit.py'),str(request_path)],cwd=R,check=True)
            subprocess.run([str(R/'.venv/bin/python'),str(R/'tools/build_from_blender.py'),scene,'--skip-bake'],cwd=R,check=True,env={**os.environ,'HB_DEFER_RELOAD':'1'})
            # Verify exported provenance and both physics variants can load.
            import mujoco,numpy as np
            from humanoidbench.env import SceneEnv
            meta=json.loads((R/'isaac_assets'/scene/'authoring_manifest.json').read_text());assert meta['source_sha256']==hashlib.sha256((R/paths[0]).read_bytes()).hexdigest()
            for robot in (False,True):
                with SceneEnv(scene,robot=robot,task=req.get('task')) as e:assert np.isfinite(e.data.qpos).all()
            publish(R,scene)
            shutil.rmtree(backup)
            (R/'source/blender_master'/f'{scene}.blend1').unlink(missing_ok=True)
            status('complete','Saved to Blender; both engines rebuilt. Auto-reload ready. Temporary rollback backup removed.')
            return 0
        except Exception as exc:
            for relative in copied:
                src=backup/relative;dest=R/relative
                if src.is_dir():
                    if dest.exists():shutil.rmtree(dest)
                    shutil.copytree(src,dest)
                else:shutil.copy2(src,dest)
            detail=str(exc)
            log=folder/'build.log'
            if log.exists():
                errors=[line.strip() for line in log.read_text(errors='replace').splitlines() if 'Error:' in line or 'Exception:' in line]
                if errors:detail=errors[-1]
            status('failed','保存失败，已回滚；窗口修改仍保留，可 Ctrl+S 重试。原因：'+detail)
            return 1
if __name__=='__main__':sys.exit(save(sys.argv[1]))
