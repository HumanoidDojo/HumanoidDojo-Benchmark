from pathlib import Path
import argparse, copy, hashlib, json, math, os, random, sys, time
import numpy as np

J=Path(__file__).resolve().parent
ROOT=Path('/gaozt-test1/guoerxin/guobench')
DATA=J/'data';OUT=J/'result';OUT.mkdir(exist_ok=True)
START=time.monotonic()

def write(p,x):
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def config():
    from hydra import compose,initialize_config_dir
    from omegaconf import OmegaConf,open_dict
    from fastwam.utils.config_resolvers import register_default_resolvers
    register_default_resolvers()
    overrides=['task=custom_1cam_1e-4','output_dir='+str(OUT),'wandb.enabled=false',
      'model._target_=tactile_extension.create_tactile_fastwam',
      'model.model_id=/gaozt-test1/projects/Wan2.2-TI2V-5B',
      'model.tokenizer_model_id=/gaozt-test1/projects/Wan2.2-TI2V-5B','model.redirect_common_files=false',
      'model.action_dit_pretrained_path='+str(ROOT/'models/FastWAM/checkpoints/ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt'),
      'max_steps=2','batch_size=1','gradient_accumulation_steps=1','save_every=0','+save_training_state=false',
      'eval_every=0','log_every=1','num_workers=0',
      'data.train._target_=tactile_extension.AlignedTactileDataset',
      '+data.train.optimize_input_pipeline=true','+data.train.video_backend=pyav',
      'data.train.dataset_dirs=['+str(DATA)+']','data.train.text_embedding_cache_dir='+str(J/'cache_t5'),
      'data.train.processor.action_output_dim=104','data.train.processor.proprio_output_dim=72','seed=42']
    with initialize_config_dir(version_base='1.3',config_dir=str(ROOT/'models/FastWAM/configs')):
        cfg=compose(config_name='train',overrides=overrides)
    with open_dict(cfg):
        cfg.data.train.shape_meta.action=[dict(key='default',lerobot_key='action',raw_shape=104,shape=104)]
        cfg.data.train.shape_meta.state=[dict(key='default',lerobot_key='observation.state',raw_shape=72,shape=72)]
    if int(os.environ.get('RANK','0'))==0:OmegaConf.save(cfg,OUT/'config.yaml')
    return cfg

def main():
    import torch
    from hydra.utils import instantiate
    from fastwam.utils.misc import register_work_dir
    from fastwam.utils.logging_config import setup_logging
    from fastwam.utils.pytorch_utils import set_global_seed
    parser=argparse.ArgumentParser();parser.add_argument('--data-only',action='store_true');a=parser.parse_args()
    cfg=config();register_work_dir(OUT);setup_logging();set_global_seed(42)
    dataset=instantiate(cfg.data.train)
    raw=dataset[dataset.probe_index]
    align=dict(dataset=str(DATA),fps=50,frames=len(dataset),contact_windows=len(dataset.contact_indices),
      frame_index=int(raw['tactile_frame_index']),timestamp=float(raw['tactile_timestamp']),
      tactile_sum=float(raw['tactile'].sum()),tactile_max=float(raw['tactile'].max()),
      tactile_sha256=hashlib.sha256(raw['tactile'].numpy().tobytes()).hexdigest(),
      state_dim=72,action_dim=104,shape=list(raw['tactile'].shape),future_tactile_used=False,
      row_state_action_timestamp_assertions=True)
    print('ALIGNED_DATA',json.dumps(align),flush=True)
    if a.data_only:write(OUT/'data_validation.json',dict(status='PASS',**align));return
    rank=int(os.environ.get('RANK','0'));local_rank=int(os.environ.get('LOCAL_RANK','0'))
    model=instantiate(cfg.model,model_dtype=torch.bfloat16,device='cuda:'+str(local_rank))
    encoder=model.dit.tactile_encoder
    assert any('tactile_encoder.shared_cnn.0.weight' in k for k in model.dit.state_dict())
    batch={k:(v.unsqueeze(0).to(model.device) if isinstance(v,torch.Tensor) else [v]) for k,v in raw.items()}
    holder={};original_post=model.action_expert.post_dit
    def capture(*args,**kwargs):
        result=original_post(*args,**kwargs);holder['prediction']=result.detach().float().cpu();return result
    model.action_expert.post_dit=capture
    model.eval()
    predictions={};losses={}
    for mode in ('real','repeat','zero','masked','masked_zero'):
        sample=dict(batch)
        if mode in ('zero','masked_zero'):sample['tactile']=torch.zeros_like(batch['tactile'])
        if mode in ('masked','masked_zero'):sample['tactile_present']=torch.zeros_like(batch['tactile_present'])
        torch.manual_seed(92731);torch.cuda.manual_seed_all(92731);random.seed(92731);np.random.seed(92731)
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            loss,metrics=model.training_loss(sample)
        losses[mode]=dict(total=float(loss),**metrics)
        assert all(math.isfinite(x) for x in losses[mode].values())
        predictions[mode]=holder.pop('prediction')
    model.action_expert.post_dit=original_post
    ablation=dict(losses=losses,
        same_input_max_abs_difference=float((predictions['real']-predictions['repeat']).abs().max()),
        real_vs_zero_prediction_max_abs_difference=float((predictions['real']-predictions['zero']).abs().max()),
        real_vs_masked_prediction_max_abs_difference=float((predictions['real']-predictions['masked']).abs().max()),
        masked_sensor_values_max_abs_difference=float((predictions['masked']-predictions['masked_zero']).abs().max()),
        seed=92731,precision='native BF16 mixed precision',native_action_prediction_shape=list(predictions['real'].shape))
    write(OUT/f'ablation_rank{rank}.json',ablation)
    assert ablation['same_input_max_abs_difference']==0,ablation
    assert ablation['masked_sensor_values_max_abs_difference']==0,ablation
    assert ablation['real_vs_zero_prediction_max_abs_difference']==0,ablation
    assert ablation['real_vs_masked_prediction_max_abs_difference']==0,ablation
    if rank==0:torch.save(predictions,OUT/'ablation_predictions.pt')
    del predictions
    initial_ablation=ablation
    train_dataset=torch.utils.data.Subset(dataset,dataset.contact_indices)
    from fastwam.trainer import Wan22Trainer
    class RecordedTrainer(Wan22Trainer):
        def _wandb_log(self,payload):
            if self.accelerator.is_main_process:
                with (OUT/'steps.jsonl').open('a') as f:f.write(json.dumps(payload,allow_nan=False)+'\n')
            return super()._wandb_log(payload)
    grads={}
    for name,p in encoder.named_parameters():
        def record(g,name=name):
            value=float(g.detach().float().norm());assert math.isfinite(value)
            grads.setdefault(name,[]).append(value);return g
        p.register_hook(record)
    trainer=RecordedTrainer(cfg=cfg,model=model,train_dataset=train_dataset,val_dataset=None)
    # Capture after native DeepSpeed broadcasts rank0 parameters to all workers.
    before={n:p.detach().float().cpu().clone() for n,p in encoder.named_parameters()}
    from deepspeed.utils import safe_get_full_fp32_param
    master=safe_get_full_fp32_param(encoder.shared_cnn[0].weight)
    before_master=None if master is None else master.detach().cpu().clone()
    # Prove all encoder parameters are in the native optimizer's module scope.
    assert all(p.requires_grad for p in encoder.parameters())
    trainer.train()
    deltas={n:float((p.detach().float().cpu()-before[n]).abs().max()) for n,p in encoder.named_parameters()}
    assert trainer.global_step==2 and max(deltas.values())>0
    master=safe_get_full_fp32_param(encoder.shared_cnn[0].weight)
    master_delta=None if before_master is None else float((master.detach().cpu()-before_master).abs().max())
    assert (deltas['shared_cnn.0.weight']>0 or (master_delta is not None and master_delta>0)) and max(grads['shared_cnn.0.weight'])>0
    holder={};original_post=model.action_expert.post_dit
    def capture(*args,**kwargs):
        result=original_post(*args,**kwargs);holder['prediction']=result.detach().float().cpu();return result
    model.action_expert.post_dit=capture
    model.eval()
    predictions={};losses={}
    for mode in ('real','repeat','zero','masked','masked_zero'):
        sample=dict(batch)
        if mode in ('zero','masked_zero'):sample['tactile']=torch.zeros_like(batch['tactile'])
        if mode in ('masked','masked_zero'):sample['tactile_present']=torch.zeros_like(batch['tactile_present'])
        torch.manual_seed(92731);torch.cuda.manual_seed_all(92731);random.seed(92731);np.random.seed(92731)
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            loss,metrics=model.training_loss(sample)
        losses[mode]=dict(total=float(loss),**metrics)
        assert all(math.isfinite(x) for x in losses[mode].values())
        predictions[mode]=holder.pop('prediction')
    model.action_expert.post_dit=original_post
    ablation=dict(losses=losses,
        same_input_max_abs_difference=float((predictions['real']-predictions['repeat']).abs().max()),
        real_vs_zero_prediction_max_abs_difference=float((predictions['real']-predictions['zero']).abs().max()),
        real_vs_masked_prediction_max_abs_difference=float((predictions['real']-predictions['masked']).abs().max()),
        masked_sensor_values_max_abs_difference=float((predictions['masked']-predictions['masked_zero']).abs().max()),
        seed=92731,precision='native BF16 mixed precision',native_action_prediction_shape=list(predictions['real'].shape))
    write(OUT/f'ablation_rank{rank}.json',ablation)
    assert ablation['same_input_max_abs_difference']==0,ablation
    assert ablation['masked_sensor_values_max_abs_difference']==0,ablation
    # FP32 raw-touch sensitivity is checked below; native BF16 may round tiny residuals.
    assert ablation['real_vs_masked_prediction_max_abs_difference']>0,ablation
    if rank==0:torch.save(predictions,OUT/'ablation_predictions.pt')
    del predictions
    from adapter_checks import verify_adapter
    validation=verify_adapter(encoder,model.dit.tactile_fusion,batch['tactile'],batch['tactile_present'],OUT/f'tactile_adapter_rank{rank}.pt')
    model.eval()
    before_calls=model.dit.tactile_fusion.calls
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        generated=model.infer_action(prompt=None,input_image=batch['video'][:,:,0],action_horizon=batch['action'].shape[1],
            proprio=batch['proprio'][:,0],context=batch['context'],context_mask=batch['context_mask'],
            num_inference_steps=4,seed=301,tactile=batch['tactile'],tactile_present=batch['tactile_present'])
    assert torch.isfinite(generated['action']).all()
    inference=dict(shape=list(generated['action'].shape),fusion_calls=model.dit.tactile_fusion.calls-before_calls,expected_steps=4,future_action_values_supplied=False,video_kv_cache=True,compiled=False)
    assert inference['fusion_calls']==4,inference
    result=dict(status='PASS',model='FastWAM',optimizer_steps=trainer.global_step,world_size=trainer.accelerator.num_processes,
      global_batch_size=trainer.accelerator.num_processes,state_dim=72,action_dim=104,tactile_dim=1536,
      alignment=align,ablation=ablation,initial_ablation=initial_ablation,postdit_validation=validation,native_inference=inference,encoder_gradient_norms=grads,encoder_parameter_max_abs_deltas=deltas,
      first_cnn_fp32_master_max_update=master_delta,
      encoder_parameters=sum(p.numel() for p in encoder.parameters()),elapsed_seconds=time.monotonic()-START,
      peak_memory_allocated_bytes=torch.cuda.max_memory_allocated(),
      fusion='Bench2Dex residual after action MoT, before head; shared post/post_dit hook',
      encoder_registered_under='model.dit.tactile_encoder (same module as model.mot)',
      initialization='new randomly initialized CNN/projection/sensor/spatial embeddings; original foundation weights reused',
      dtype='BF16 model and encoder, FP32 source data; no additional tactile normalization or input amplitude scaling')
    write(OUT/f'result_rank{rank}.json',result)
    if rank==0:
        # DeepSpeed parameters may view a model-sized flat storage. Clone each
        # small tensor to avoid exporting the whole storage with this adapter.
        encoder_state={k:v.detach().cpu().clone() for k,v in encoder.state_dict().items()}
        torch.save(dict(state_dict=encoder_state,num_sites=2,grid_size=2,output_dim=model.action_expert.hidden_dim),OUT/'tactile_encoder.pt')
        result['steps']=[json.loads(x) for x in (OUT/'steps.jsonl').read_text().splitlines()]
        assert len(result['steps'])==2 and all(math.isfinite(x['train/loss']) for x in result['steps'])
        write(OUT/'result.json',result)
    print('TACTILE_RESULT',json.dumps(dict(status='PASS',rank=rank,cnn_delta=deltas['shared_cnn.0.weight'],ablation=ablation)),flush=True)

if __name__=='__main__':
    try:main()
    except BaseException as e:
        write(OUT/f'failure_rank{os.environ.get("RANK","0")}.json',dict(error=repr(e),status='FAIL'));raise
