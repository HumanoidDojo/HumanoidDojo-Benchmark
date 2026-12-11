"""Native Xiaomi prepare/Lightning training plus tactile health and fixed-RNG ablation."""
from pathlib import Path
import os,sys,json,time,random,math,hashlib
import numpy as np
J=Path(__file__).resolve().parent;B=Path('/gaozt-test1/guoerxin/guobench')
OLD=B/'jobs/xiaomi_xr1_oden50_40k_20261130'
sys.path[:0]=[str(J),str(OLD/'code/xr1')]
import torch
from deepspeed.ops.op_builder import FusedAdamBuilder
binary=B/'models/Xiaomi-Robotics-1/prebuilt_adam/fused_adam.so'
assert hashlib.file_digest(binary.open('rb'),'sha256').hexdigest()=='68d7804878f0d07877e2e8bf76c5f39d8333a25fd7837ace6c56d0fa4b1278a4'
sys.path.insert(0,str(binary.parent));import fused_adam
FusedAdamBuilder.load=lambda self,verbose=True:fused_adam
from lightning import Trainer
from lightning.pytorch.callbacks import Callback,ModelCheckpoint
from omegaconf import OmegaConf
from tools.train import prepare
import tactile_extension
torch.set_num_threads(2);torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
torch.cuda.set_per_process_memory_fraction(.94)
rank=int(os.environ.get('RANK','0'))
started=time.monotonic();report=dict(status='RUNNING',model='Xiaomi Robotics-1 + tactile',rank=rank,optimizer_steps=0,steps=[],encoder_gradients=[],state_dim=72,action_dim=104,tactile_used=True)
def save():
 report['elapsed_s']=time.monotonic()-started;report['peak_gpu_gib']=torch.cuda.max_memory_allocated()/1024**3
 (J/f'result_rank{rank}.json').write_text(json.dumps(report,indent=2,allow_nan=False))
def clone_batch(batch):return {k:v.detach().clone() if isinstance(v,torch.Tensor) else v for k,v in batch.items()}
def rng_state():return (random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all())
def restore(state):
 random.setstate(state[0]);np.random.set_state(state[1]);torch.set_rng_state(state[2]);torch.cuda.set_rng_state_all(state[3])
class Health(Callback):
 def on_train_start(self,t,m):
  self.model=m.model;self.encoder=self.model.tactile_encoder
  self.initial={k:v.detach().float().cpu().clone() for k,v in self.encoder.named_parameters()}
  from deepspeed.utils import safe_get_full_fp32_param
  master=safe_get_full_fp32_param(self.encoder.shared_cnn[0].weight)
  assert master is not None
  self.initial_master=master.detach().cpu().clone()
  report['new_parameters']=m.new_parameters;report['encoder_parameters']=sum(p.numel() for p in self.encoder.parameters())
  report['encoder_dtype']=str(next(self.encoder.parameters()).dtype)
  report['trainable_parameters']=sum(p.numel() for p in m.parameters() if p.requires_grad)
  def hook(g):
   assert torch.isfinite(g).all()
   report['encoder_gradients'].append(dict(parameter='shared_cnn.0.weight',norm=float(g.float().norm()),finite=True))
   return g
  self.encoder.shared_cnn[0].weight.register_hook(hook);save()
 def on_train_batch_start(self,t,m,b,idx):
  assert tuple(b['action'].shape)==(1,30,104) and tuple(b['tactile'].shape)==(1,2,1,24,32)
  assert b['state'].shape[-1]==72 and (b['tactile']>0).any()
  self.batch=clone_batch(b)
  report['batch_shapes']={k:list(v.shape) for k,v in b.items() if isinstance(v,torch.Tensor)}
  report['frames']=b['tactile_frame_index'].tolist();save()
 def on_train_batch_end(self,t,m,o,b,idx):
  loss=float(o['loss'].detach().float());assert math.isfinite(loss)
  report['steps'].append(dict(step=t.global_step,loss=loss));report['optimizer_steps']=t.global_step
  report['token_shape']=self.model.last_token_shape;report['causal_mask']=self.model.last_mask_audit
  save();print('TACTILE_STEP',rank,t.global_step,loss,flush=True)
 def on_train_end(self,t,m):
  updates={k:float((v.detach().float().cpu()-self.initial[k]).abs().max()) for k,v in self.encoder.named_parameters()}
  report['encoder_parameter_updates']=updates
  save()
  from deepspeed.utils import safe_get_full_fp32_param
  master=safe_get_full_fp32_param(self.encoder.shared_cnn[0].weight).detach().cpu()
  report['first_cnn_fp32_master_max_update']=float((master-self.initial_master).abs().max())
  report['first_cnn_bf16_visible_max_update']=updates['shared_cnn.0.weight']
  assert t.global_step==8 and report['first_cnn_fp32_master_max_update']>0
  assert max(v for k,v in updates.items() if k.startswith('shared_cnn.'))>0
  assert report['encoder_gradients'] and any(g['norm']>0 for g in report['encoder_gradients'])
  report['encoder_parameter_updates']=updates
  state=rng_state();saved={};inputs={}
  with torch.no_grad():
   for name in ['real','repeat','zero','masked']:
    restore(state);batch=clone_batch(self.batch)
    if name=='zero':batch['tactile'].zero_()
    if name=='masked':batch['tactile_enabled']=torch.zeros(batch['tactile'].shape[0],dtype=torch.bool,device=batch['tactile'].device)
    out=self.model(batch,return_loss=True);torch.cuda.synchronize()
    saved[name]=dict(loss=float(out['loss'].float()),pred=self.model.last_prediction.detach().float().cpu())
    assert math.isfinite(saved[name]['loss'])
   restore(state)
  diff=lambda a,b:float((saved[a]['pred']-saved[b]['pred']).abs().max())
  ablation=dict(frames=self.batch['tactile_frame_index'].tolist(),same_input_prediction_max_abs=diff('real','repeat'),
    real_zero_prediction_max_abs=diff('real','zero'),real_masked_prediction_max_abs=diff('real','masked'),
    losses={k:v['loss'] for k,v in saved.items()},fixed_python_numpy_torch_cpu_cuda_rng=True,
    same_rgb_state_action_targets=True,raw_tactile_unscaled=True,native_model_training_mode=True)
  report['ablation']=ablation
  assert ablation['same_input_prediction_max_abs']==0
  assert abs(saved['real']['loss']-saved['repeat']['loss'])==0
  report['native_raw_touch_sensitivity_observed']=ablation['real_zero_prediction_max_abs']>0
  assert ablation['real_masked_prediction_max_abs']>0
  from adapter_checks import verify_adapter
  present=torch.ones(self.batch['tactile'].shape[:1]+(2,),device=self.batch['tactile'].device,dtype=torch.bool)
  report['postdit_validation']=verify_adapter(self.encoder,self.model.tactile_fusion,self.batch['tactile'],present,J/f'tactile_adapter_rank{rank}.pt')
  self.model.eval()
  inference=clone_batch(self.batch)
  for key in ['vlm_action_actual_length','vlm_action_target','vlm_action_mask']:inference.pop(key,None)
  # Native training collate packs an auxiliary state/action-choice turn after
  # the RGB-language conditioning segment. Inference consumes only that prefix.
  segments=inference.pop('action_vlm_condition_segments')
  assert segments.shape==(1,2) and int(segments[0,0])==0
  end=int(segments[0,1]);assert end>0
  inference['input_ids']=inference['input_ids'][:,:end]
  inference['attention_mask']=torch.ones_like(inference['input_ids'],dtype=torch.bool)
  inference['position_ids']=inference['position_ids'][:,:,:end]
  for key in ['cu_seq_lens_q','cu_seq_lens_k']:
   inference[key]=torch.tensor([0,end],dtype=torch.int32,device=inference['input_ids'].device)
  inference['max_length_q']=inference['max_length_k']=end
  inference.pop('action_segments',None)
  assert not ((inference['input_ids']>=151669)&(inference['input_ids']<=151730)).any()
  inference['action']=torch.zeros_like(inference['action'])
  before_calls=self.model.tactile_fusion.calls
  with torch.no_grad():actions=self.model.generate(inference)
  assert torch.isfinite(actions).all() and actions.shape[-1]==self.batch['action'].shape[-1]
  report['native_inference']=dict(shape=list(actions.shape),fusion_calls=self.model.tactile_fusion.calls-before_calls,expected_steps=self.model.num_steps,future_action_values_supplied=False)
  assert report['native_inference']['fusion_calls']==self.model.num_steps
  report['status']='PASS';save();print('TACTILE_PASS',rank,json.dumps(ablation),flush=True)
try:
 cfg,data,model,logger=prepare(OmegaConf.load(J/'config.yaml'))
 cfg.trainer.callbacks=[c for c in cfg.trainer.callbacks if not isinstance(c,ModelCheckpoint)]+[Health()]
 cfg.trainer.enable_checkpointing=False;cfg.trainer.pop('ckpt_path',None)
 trainer=Trainer(**cfg.trainer,logger=logger);trainer.fit(model=model,datamodule=data)
 assert report['status']=='PASS'
except BaseException as e:
 report.update(status='FAIL',error=f'{type(e).__name__}: {e}');save();raise
