"""Lossless physical-step archives for scoring without policy/Isaac deployment.

Snapshots include complete native mjData, runtime mutable model parameters,
whiteboard/magnet state, and exact policy observations/actions. Physics records
are never downsampled or dropped. Codec and C ABI are versioned and checked.
"""
from __future__ import annotations
import ctypes
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import struct
import subprocess
import sys
import time
import numpy as np
import zstandard as zstd
from fullspeed import write,file_sha


HOT_MODEL_FIELDS=tuple('body_pos body_quat body_mass body_inertia body_ipos body_iquat geom_pos geom_quat geom_size geom_rgba geom_contype geom_conaffinity geom_group geom_friction geom_solref geom_solimp geom_margin geom_gap site_pos site_quat site_size site_rgba mat_rgba light_pos light_dir eq_data eq_active0 qpos0 qpos_spring dof_damping dof_armature dof_frictionloss jnt_range jnt_limited jnt_actfrcrange jnt_actfrclimited actuator_ctrlrange actuator_forcerange actuator_gainprm actuator_biasprm actuator_gear pair_friction pair_solref pair_solreffriction pair_solimp pair_margin pair_gap cam_pos cam_quat cam_fovy'.split())
FRAME=struct.Struct('<BBHQQQQ')  # kind, XOR flag, phase, global step, scored step, raw bytes, compressed bytes
MAGIC=b'GBPHYS1\0'
KINDS=dict(initial=0,physics=1,boundary=2,inference_state=3)
PHASES=dict(preparation=0,scored=1)


class NativeSnapshot:
    def __init__(self,root=None):
        import mujoco
        if mujoco.__version__!='3.3.1':raise ValueError('Snapshot ABI requires MuJoCo 3.3.1')
        self.source=Path(__file__).with_name('physics_snapshot.cc')
        self.binary=Path(root or Path(__file__).parent)/'libphysics_snapshot.so'
        stamp=self.binary.with_suffix('.build.json')
        if not self.binary.exists() or not stamp.exists() or json.loads(stamp.read_text())['source_sha256']!=file_sha(self.source):
            package=Path(mujoco.__file__).parent
            library=next(package.glob('libmujoco.so*'))
            self.binary.parent.mkdir(parents=True,exist_ok=True)
            temporary=self.binary.with_name(self.binary.name+f'.{os.getpid()}.tmp')
            subprocess.run(['c++','-std=c++17','-O3','-fPIC','-shared',str(self.source),'-I'+str(package/'include'),
                str(library),'-Wl,-rpath,'+str(package),'-o',str(temporary)],check=True)
            temporary.replace(self.binary)
            write(stamp,dict(source_sha256=file_sha(self.source),binary_sha256=file_sha(self.binary),mujoco_version=mujoco.__version__,platform=platform.platform()))
        self.lib=ctypes.CDLL(str(self.binary));self.buffer=None;self.capacity=0
        self.lib.gb_snapshot_size.argtypes=[ctypes.c_void_p,ctypes.c_void_p];self.lib.gb_snapshot_size.restype=ctypes.c_size_t
        self.lib.gb_snapshot_error.restype=ctypes.c_char_p
        self.lib.gb_snapshot_pack.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_size_t];self.lib.gb_snapshot_pack.restype=ctypes.c_int
        self.lib.gb_snapshot_restore.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_size_t];self.lib.gb_snapshot_restore.restype=ctypes.c_int

    def pack(self,model,data):
        size=self.lib.gb_snapshot_size(model._address,data._address)
        if not size:raise ValueError(self.lib.gb_snapshot_error().decode())
        if size>self.capacity:self.capacity=size*2;self.buffer=ctypes.create_string_buffer(self.capacity)
        if self.lib.gb_snapshot_pack(model._address,data._address,self.buffer,size):raise ValueError(self.lib.gb_snapshot_error().decode())
        return ctypes.string_at(self.buffer,size)

    def restore(self,model,data,value):
        buffer=ctypes.create_string_buffer(value)
        if self.lib.gb_snapshot_restore(model._address,data._address,buffer,len(value)):raise ValueError(self.lib.gb_snapshot_error().decode())


def auxiliary(env):
    arrays=[('whiteboard.erased',env.whiteboard.erased),('magnet.previous',env.magnet.previous)]
    if hasattr(env.magnet,'previous_drag'):
        arrays.append(('magnet.previous_drag',env.magnet.previous_drag))
    return arrays


class PhysicalState:
    def __init__(self,env,native,schema=None):
        self.env=env;self.native=native
        self.arrays=[('model.'+n,getattr(env.model,n)) for n in HOT_MODEL_FIELDS if hasattr(env.model,n)] + auxiliary(env)
        self.schema=[dict(name=n,shape=list(a.shape),dtype=a.dtype.str,bytes=a.nbytes) for n,a in self.arrays]
        if schema is not None and self.schema!=schema:raise ValueError('Mutable model state schema mismatch')
        self.bytes=sum(x['bytes'] for x in self.schema)

    def pack(self):
        hot=b''.join(a.tobytes(order='C') for _,a in self.arrays)
        return hot+self.native.pack(self.env.model,self.env.data)

    def restore(self,value):
        offset=0
        for (_,array),entry in zip(self.arrays,self.schema,strict=True):
            length=entry['bytes'];array[:]=np.frombuffer(value,dtype=entry['dtype'],count=array.size,offset=offset).reshape(array.shape);offset+=length
        self.native.restore(self.env.model,self.env.data,value[offset:])


class TrajectoryRecorder:
    def __init__(self,env,path,*,identity,case,task_spec,chunk_frames=256):
        import mujoco
        self.env=env;self.path=Path(path);self.path.mkdir(parents=True,exist_ok=False)
        self.native=NativeSnapshot();self.state=PhysicalState(env,self.native)
        model=self.path/'model.mjb';mujoco.mj_saveModel(env.model,str(model))
        self.manifest=dict(schema='guobench-lossless-physics-v1',identity=identity,case=case,task_spec=task_spec,
            mujoco_version=mujoco.__version__,native_binary_sha256=file_sha(self.native.binary),
            native_source_sha256=file_sha(self.native.source),model_sha256=file_sha(model),
            state_schema=self.state.schema,frame_header='<BBHQQQQ',kinds=KINDS,phases=PHASES,
            physics_timestep_s=float(env.model.opt.timestep),control_substeps=10,precision='lossless native bytes; no downsampling',
            record_images='lossless exact policy input only, inside inference arrays; no videos',
            replay_requires_policy=False,replay_requires_isaac=False,complete=False,chunks=[],
            platform=platform.platform(),python=sys.version,recording_started_unix_ns=time.time_ns())
        write(self.path/'manifest.json',self.manifest)
        self.chunk_frames=chunk_frames;self.stream=None;self.previous=None;self.chunk_count=0;self.frames=0;self.physics_frames=0
        self.compressor=zstd.ZstdCompressor(level=1);self.started=time.monotonic();self.closed=False
        self.inference_rows=[];self.control_rows=[]
        self.manifest.update(inference_blocks=[],control_blocks=[])
        self._open()

    def _open(self):
        self.temp=self.path/f'physics-{len(self.manifest["chunks"]):06d}.bin.zst.partial'
        self.stream=self.temp.open('wb');self.stream.write(MAGIC);self.previous=None;self.chunk_count=0

    def capture(self,*,kind='physics',phase='scored',global_step,scored_step):
        if self.closed:raise ValueError('Trajectory is already sealed')
        raw=self.state.pack();delta=self.previous is not None and len(raw)==len(self.previous)
        value=np.bitwise_xor(np.frombuffer(raw,np.uint8),np.frombuffer(self.previous,np.uint8)).tobytes() if delta else raw
        payload=self.compressor.compress(value)
        self.stream.write(FRAME.pack(KINDS[kind],int(delta),PHASES[phase],global_step,scored_step,len(raw),len(payload)))
        self.stream.write(payload);self.previous=raw;self.frames+=1;self.chunk_count+=1
        if kind=='physics':self.physics_frames+=1
        if self.chunk_count>=self.chunk_frames:self._seal_chunk();self._open()

    def _seal_chunk(self):
        self.stream.flush();os.fsync(self.stream.fileno());self.stream.close()
        if self.chunk_count:
            target=self.temp.with_suffix('');self.temp.replace(target)
            self.manifest['chunks'].append(dict(path=target.name,frames=self.chunk_count,bytes=target.stat().st_size,sha256=file_sha(target)))
            self.manifest.update(frames=self.frames,physics_frames=self.physics_frames)
            write(self.path/'manifest.json',self.manifest)
        else:self.temp.unlink(missing_ok=True)

    def inference(self,index,*,rgb,state,actions,seed,prompt,global_step,scored_step,latency_s):
        self.inference_rows.append(dict(index=index,rgb=rgb.copy(),state=state.copy(),actions=actions.copy(),seed=seed,
            prompt=prompt,global_step=global_step,scored_step=scored_step,latency_s=latency_s))
        if len(self.inference_rows)>=8:self._flush_arrays('inference')

    def control(self,index,command,*,token,hands,global_step,scored_step):
        self.control_rows.append(dict(index=index,command=np.asarray(command).copy(),token=np.asarray(token).copy(),
            hands=np.asarray(hands).copy(),global_step=global_step,scored_step=scored_step))
        if len(self.control_rows)>=256:self._flush_arrays('control')

    def _flush_arrays(self,kind):
        rows=getattr(self,kind+'_rows')
        if not rows:return
        arrays={key:np.stack([r[key] for r in rows]) for key in rows[0] if key!='prompt'}
        if kind=='inference':arrays['prompt']=np.asarray([r['prompt'] for r in rows])
        buffer=io.BytesIO();np.savez(buffer,**arrays)
        directory=self.path/kind;directory.mkdir(exist_ok=True)
        name=f"{rows[0]['index']:06d}-{rows[-1]['index']:06d}.npz.zst";file=directory/name
        temporary=file.with_suffix(file.suffix+'.partial')
        with temporary.open('wb') as stream:
            stream.write(self.compressor.compress(buffer.getvalue()))
            stream.flush();os.fsync(stream.fileno())
        temporary.replace(file)
        self.manifest[kind+'_blocks'].append(dict(path=kind+'/'+name,rows=len(rows),sha256=file_sha(file),bytes=file.stat().st_size))
        rows.clear()

    def close(self,*,finish_reason='returned',error=None):
        if self.closed:return
        self._flush_arrays('inference');self._flush_arrays('control');self._seal_chunk();self.closed=True
        self.manifest.update(complete=error is None,finish_reason=finish_reason,error=error,frames=self.frames,
            physics_frames=self.physics_frames,wall_seconds=time.monotonic()-self.started,
            total_chunk_bytes=sum(x['bytes'] for x in self.manifest['chunks']))
        write(self.path/'manifest.json',self.manifest)


class TrajectoryReader:
    def __init__(self,path):
        self.path=Path(path);raw=(self.path/'manifest.json').read_bytes()
        self.manifest=json.loads(raw);self.manifest_sha256=hashlib.sha256(raw).hexdigest()
        if self.manifest['schema'] not in ('guobench-lossless-physics-v1','guobench-replay-frame-physics-v2'):raise ValueError('Unsupported physics archive')
        if file_sha(self.path/'model.mjb')!=self.manifest['model_sha256']:raise ValueError('Saved model checksum mismatch')
        self.decompressor=zstd.ZstdDecompressor()

    def arrays(self,kind):
        if kind not in ('inference','control'):raise ValueError('Unknown array stream')
        for block in self.manifest.get(kind+'_blocks',[]):
            file=self.path/block['path']
            if not file.resolve().is_relative_to(self.path.resolve()):raise ValueError('Array path escapes trajectory')
            if file_sha(file)!=block['sha256']:raise ValueError('Array block checksum mismatch: '+str(file))
            payload=self.decompressor.decompress(file.read_bytes(),max_output_size=256<<20)
            with np.load(io.BytesIO(payload),allow_pickle=False) as arrays:
                if len(arrays['index'])!=block['rows']:raise ValueError('Array row count mismatch')
                if any(len(arrays[k])!=block['rows'] for k in arrays.files):raise ValueError('Unequal array row counts')
                for index in range(block['rows']):
                    yield {key:arrays[key][index].copy() for key in arrays.files}

    def frames(self):
        if self.manifest['schema']=='guobench-replay-frame-physics-v2':
            from sampled_archive import read_frames
            yield from read_frames(self)
            return
        for chunk in self.manifest['chunks']:
            file=self.path/chunk['path']
            if not file.resolve().is_relative_to(self.path.resolve()):raise ValueError('Physics path escapes trajectory')
            if file_sha(file)!=chunk['sha256']:raise ValueError('Physics chunk checksum mismatch: '+str(file))
            previous=None;count=0
            with file.open('rb') as f:
                if f.read(len(MAGIC))!=MAGIC:raise ValueError('Physics chunk magic mismatch')
                while head:=f.read(FRAME.size):
                    if len(head)!=FRAME.size:raise ValueError('Truncated physics record header')
                    kind,delta,phase,step,scored_step,size,packed=FRAME.unpack(head)
                    compressed=f.read(packed)
                    if len(compressed)!=packed or size>1<<31:raise ValueError('Truncated or oversized physics record')
                    value=self.decompressor.decompress(compressed,max_output_size=size)
                    if len(value)!=size:raise ValueError('Invalid physics state size')
                    if delta:
                        if previous is None or len(previous)!=size:raise ValueError('Broken physics delta chain')
                        value=np.bitwise_xor(np.frombuffer(value,np.uint8),np.frombuffer(previous,np.uint8)).tobytes()
                    previous=value;count+=1
                    yield dict(kind=kind,phase=phase,global_step=step,scored_step=scored_step,state=value)
            if count!=chunk['frames']:raise ValueError('Physics frame count mismatch')
