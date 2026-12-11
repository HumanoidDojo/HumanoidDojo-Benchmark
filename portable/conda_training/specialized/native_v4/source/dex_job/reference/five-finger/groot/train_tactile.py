"""Real single-trajectory tactile training through native GR00T Trainer."""
from pathlib import Path
import copy, hashlib, json, math, os, shutil, sys, time, traceback

J=Path(__file__).resolve().parent
B=Path('/gaozt-test1/guoerxin/guobench')
OLD=B/'jobs/oden_wuji104_newstore50_groot17_40k_20261129_8gpu'
SOURCE=J.parent/'data/S01/50hz'
sys.path[:0]=[str(OLD),str(OLD/'code')]
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import TrainerCallback,TrainingArguments,set_seed
from gr00t.configs.base_config import get_default_config
from gr00t.model import MODEL_REGISTRY
from gr00t.experiment.trainer import Gr00tTrainer
import wuji20_config
from tactile_extension import install_tactile_head

torch.set_num_threads(2)
torch.cuda.set_per_process_memory_fraction(.92)
set_seed(42)
started=time.time()
report={'status':'RUNNING','model':'GR00T N1.7','server_port':59130,'gpu':2,'optimizer_steps':0,'steps':[],
    'training_scope':'native action projector + DiT + VL norm; frozen VLM; added tactile encoder',
    'state_dim':72,'action_dim':104,'tactile_dim':1536}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
sources={str(p):sha(p) for p in OLD.rglob('*.py')}
source_data={str(p):sha(p) for p in SOURCE.rglob('*') if p.is_file()}
def save():
    report['elapsed_s']=time.time()-started
    report['peak_gpu_gib']=torch.cuda.max_memory_allocated()/1024**3
    (J/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False))

class FixedRealFrame(torch.utils.data.IterableDataset):
    """Repeat one native processed actual contact frame for bounded training."""
    def __init__(self,sample):super().__init__();self.sample=sample
    def __iter__(self):
        while True:yield copy.deepcopy(self.sample)

class Health(TrainerCallback):
    def on_train_begin(self,args,state,control,model=None,optimizer=None,**kw):
        enc=model.action_head.tactile_encoder
        self.encoder=enc
        self.conv=enc.shared_cnn[0].weight
        self.decoder=model.action_head.action_decoder.layer2.b
        self.initial=self.conv.detach().cpu().clone()
        self.initial_decoder=self.decoder.detach().cpu().clone()
        ids={id(p) for g in optimizer.param_groups for p in g['params']}
        assert all(id(p) in ids for p in list(enc.parameters())+list(model.action_head.tactile_fusion.parameters()))
        report['encoder_in_optimizer']=True
        report['encoder_parameters']=sum(p.numel() for p in enc.parameters())
        report['encoder_state_dict_keys']=[k for k in model.state_dict() if k.startswith('action_head.tactile_encoder.')]
        report['gradient_norms']={'cnn':[],'encoder':[],'decoder':[]}
        def hook(label):
            def f(g):
                assert torch.isfinite(g).all()
                n=float(g.float().norm());assert n>=0
                report['gradient_norms'][label].append(n)
                return g
            return f
        self.conv.register_hook(hook('cnn'))
        enc.output_projection.weight.register_hook(hook('encoder'))
        self.decoder.register_hook(hook('decoder'))
        save()
    def on_log(self,args,state,control,logs=None,**kw):
        if logs and 'loss' in logs:
            assert math.isfinite(logs['loss']);report['steps'].append(dict(step=state.global_step,**logs));save()
    def on_train_end(self,args,state,control,**kw):
        assert state.global_step>=2
        report['optimizer_steps']=state.global_step
        report['cnn_max_parameter_delta']=float((self.conv.detach().cpu()-self.initial).abs().max())
        report['decoder_max_parameter_delta']=float((self.decoder.detach().cpu()-self.initial_decoder).abs().max())
        assert report['cnn_max_parameter_delta']>0 and report['decoder_max_parameter_delta']>0
        report['status']='TRAINING_PASS';save()

try:
    data=J/'data_50hz'
    if not data.exists():shutil.copytree(SOURCE,data)
    assert all(sha(data/Path(p).relative_to(SOURCE))==h for p,h in source_data.items())
    table=pq.read_table(data/'data/chunk-000/episode_000000.parquet')
    info=json.loads((data/'meta/info.json').read_text())
    tactile=np.asarray(table['observation.tactile.tacmap'].to_pylist(),np.float32).reshape(-1,2,1,24,32)
    assert tactile.shape[0]==861 and np.isfinite(tactile).all() and (tactile>=0).all() and (tactile<=1).all()
    contract=json.loads((data/'meta/tactile_contract.json').read_text())
    valid=np.asarray(contract['valid_mask'],bool)
    assert np.all(tactile[:,:,0][:,~valid]==0)
    index=int(tactile.reshape(len(tactile),-1).sum(1).argmax())
    assert index+64<=len(table) and tactile[index].sum()>0
    np.testing.assert_array_equal(table['frame_index'].to_numpy(),np.arange(len(table)))
    np.testing.assert_allclose(table['timestamp'].to_numpy(),np.arange(len(table))/50,atol=1e-6)
    assert set(table['episode_index'].to_pylist())=={0}
    report['alignment']={'source_dataset':str(SOURCE),'derived_dataset':str(data),'episode_index':0,
        'frame_index':index,'rgb_frame_index':index,'state_frame_index':index,'tactile_frame_index':index,
        'timestamp_s':float(table['timestamp'][index].as_py()),'action_indices':[index,index+63],
        'tactile_delta_indices':[0],'future_tactile_used':False,'normalization':'stored [0,1] values unchanged',
        'tactile_max':float(tactile[index].max()),'tactile_sum':float(tactile[index].sum()),
        'nonzero_taxels':int(np.count_nonzero(tactile[index])),'source_parquet_sha256':sha(SOURCE/'data/chunk-000/episode_000000.parquet')}
    c=get_default_config().load_dict({'data':{'download_cache':False,'datasets':[{'dataset_paths':[str(data)],'mix_ratio':1.0,'embodiment_tag':'new_embodiment'}]}})
    c.load_config_path=None;m=c.model
    m.tune_llm=False;m.tune_visual=False;m.tune_projector=True;m.tune_diffusion_model=True;m.tune_vlln=True;m.tune_top_llm_layers=0
    m.action_horizon=64;m.num_inference_timesteps=4;m.max_state_dim=m.max_action_dim=132;m.state_dropout_prob=.2
    m.use_percentiles=True;m.use_mean_std=False;m.letter_box_transform=True;m.use_albumentations_transforms=True
    m.image_crop_size=m.image_target_size=None;m.shortest_image_edge=256;m.crop_fraction=.95;m.random_rotation_angle=None
    m.color_jitter_params=dict(brightness=.2,contrast=.2,saturation=.2,hue=.05);m.extra_augmentation_config=None
    m.load_bf16=False;m.reproject_vision=False;m.model_name='nvidia/Cosmos-Reason2-2B';m.backbone_trainable_params_fp32=True;m.use_relative_action=True
    t=c.training;t.output_dir=str(J/'output');t.start_from_checkpoint=str(B/'models/GR00T-N1.7-3B');t.num_gpus=1;t.global_batch_size=1;t.max_steps=2
    t.optim='adamw_torch';t.learning_rate=1e-4;t.warmup_ratio=0;t.max_grad_norm=.8;t.logging_steps=1;t.save_steps=10000
    t.gradient_checkpointing=False;t.transformers_local_files_only=True;t.transformers_trust_remote_code=False;t.dataloader_num_workers=0;t.use_wandb=False
    c.data.seed=42;c.data.shard_size=1024;c.data.episode_sampling_rate=1.0
    c.save(J/'config.yaml')
    save_cfg=J/'pipeline';save_cfg.mkdir(exist_ok=True)
    pipeline=MODEL_REGISTRY.get(type(c.model))(c,save_cfg);pipeline.setup()
    model=pipeline.return_model()
    encoder=install_tactile_head(model)
    train_dataset,_=pipeline.return_dataset()
    single=train_dataset.datasets[0]
    episode=single.episode_loader[0]
    native_sample=single.get_datapoint(episode,index)
    native_collator=pipeline.return_collator()
    # Collate once: image augmentations and language/state transforms are fixed
    # for comparisons; all variants use the identical resulting tensor batch.
    batch=native_collator([native_sample])
    batch['inputs']['tactile']=torch.from_numpy(tactile[index:index+1].copy())
    batch['inputs']['tactile_present']=torch.ones((1,2),dtype=torch.bool)
    assert batch['inputs']['action'].shape==(1,64,132)
    assert batch['inputs']['state'].shape[-1]==132
    assert batch['inputs']['action_mask'].shape==(1,64,132)
    assert (batch['inputs']['action_mask'][...,:104]>0).all() and (batch['inputs']['action_mask'][...,104:]==0).all()
    report['batch_shapes']={k:list(v.shape) for k,v in batch['inputs'].items() if torch.is_tensor(v)}
    report['fusion']={'point':'post-DiT, before embodiment-conditioned action decoder',
        'tokens':8,'width':model.config.hidden_size,'branch':'independent tactile residual',
        'mask':'per-hand presence; no VL prefix changes',
        'initialization':'common encoder PyTorch default Conv2d/Linear/Embedding initialization; seed42',
        'input_dtype':'float32; no re-normalization','training_dtype':'native BF16 autocast; FP32 added encoder parameters',
        'registered_before_optimizer':True,'module_path':'action_head.tactile_encoder'}
    args=TrainingArguments(output_dir=str(J/'output'),max_steps=2,per_device_train_batch_size=1,
        gradient_accumulation_steps=1,learning_rate=1e-4,lr_scheduler_type='constant',weight_decay=t.weight_decay,
        warmup_ratio=0,max_grad_norm=.8,logging_steps=1,save_strategy='no',bf16=True,tf32=True,
        gradient_checkpointing=False,optim='adamw_torch',dataloader_num_workers=0,report_to='none',seed=42,
        remove_unused_columns=False)
    # Native Trainer/loss/optimizer; only the tiny dataset and collation are
    # bounded to this one genuine observation for the integration test.
    trainer=Gr00tTrainer(model=model,args=args,train_dataset=FixedRealFrame(batch),
        data_collator=lambda examples:copy.deepcopy(examples[0]))
    trainer.add_callback(Health());trainer.train()
    assert report['status']=='TRAINING_PASS'
    model.eval()
    device=next(model.parameters()).device
    fixed=trainer._prepare_inputs(copy.deepcopy(batch))['inputs']
    fixed_noise=torch.randn((1,64,132),device=device,dtype=torch.float32,generator=torch.Generator(device=device).manual_seed(3107))
    def evaluate(kind):
        inp=copy.deepcopy(fixed)
        if kind=='zero':inp['tactile'].zero_()
        if kind=='masked':inp['tactile_present'].zero_()
        with torch.random.fork_rng(devices=[0]),torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            torch.manual_seed(7441);torch.cuda.manual_seed_all(7441)
            out=model(inputs=copy.deepcopy(inp))
            inference={k:v for k,v in inp.items() if k!='action'}
            pred=model.get_action(inputs=copy.deepcopy(inference),options={'initial_noise':fixed_noise})['action_pred']
        assert torch.isfinite(out['loss']) and torch.isfinite(pred).all()
        return {'loss':float(out['loss']),'prediction':pred.detach().float().cpu()}
    real=evaluate('real');repeat=evaluate('real');zero=evaluate('zero');masked=evaluate('masked')
    same_delta=float((real['prediction']-repeat['prediction']).abs().max())
    zero_delta=float((real['prediction'][...,:104]-zero['prediction'][...,:104]).abs().max())
    masked_delta=float((real['prediction'][...,:104]-masked['prediction'][...,:104]).abs().max())
    report['sensitivity']={'dtype':'BF16 autocast, same as training','seed':7441,'inference_initial_noise_seed':3107,
        'fixed_processed_RGB_state_language_actions':True,'same_input_prediction_max_diff':same_delta,
        'same_input_loss_diff':abs(real['loss']-repeat['loss']),'real_vs_zero_prediction_max_diff_104':zero_delta,
        'real_vs_masked_prediction_max_diff_104':masked_delta,'loss_real':real['loss'],'loss_repeat':repeat['loss'],
        'loss_zero':zero['loss'],'loss_masked':masked['loss'],'inference_future_action_input_removed':True}
    assert same_delta==0 and real['loss']==repeat['loss']
    assert masked_delta>0
    report['native_raw_touch_sensitivity_observed']=zero_delta>0
    from adapter_checks import verify_adapter
    report['postdit_validation']=verify_adapter(encoder,model.action_head.tactile_fusion,fixed['tactile'],fixed['tactile_present'],J/'tactile_adapter.pt')
    report['last_fusion']=model.action_head.last_fusion
    from safetensors.torch import save_file,load_file
    state={k:v.detach().cpu().contiguous() for k,v in encoder.state_dict().items()}
    save_file(state,str(J/'tactile_encoder.safetensors'))
    loaded=load_file(str(J/'tactile_encoder.safetensors'));assert all(torch.equal(v,loaded[k]) for k,v in state.items())
    report['encoder_checkpoint_roundtrip']=True
    torch.save({k:v['prediction'] for k,v in [('real',real),('repeat',repeat),('zero',zero),('masked',masked)]},J/'prediction_comparison.pt')
    report['status']='PASS'
except BaseException as error:
    report.update(status='FAIL',error=repr(error),traceback=traceback.format_exc());traceback.print_exc()
finally:
    report['original_interface_hashes_unchanged']=all(Path(p).exists() and sha(p)==h for p,h in sources.items())
    report['shared_source_data_unchanged']=all(Path(p).exists() and sha(p)==h for p,h in source_data.items())
    (J/'interface_hashes.json').write_text(json.dumps(sources,indent=2))
    save();print('RESULT',json.dumps(report),flush=True)
if report['status']!='PASS':raise SystemExit(1)
