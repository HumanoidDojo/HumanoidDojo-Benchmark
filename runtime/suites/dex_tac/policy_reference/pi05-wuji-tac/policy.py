"""Native JAX pi0.5 inference using the trained five-finger tactile checkpoint."""
from pathlib import Path
import json,os,sys,time
import numpy as np

ROOT=Path(__file__).resolve().parent
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')


class Pi05Policy:
    horizon=16
    def __init__(self):
        sys.path[:0]=[str(ROOT/'source/src'),str(ROOT/'source/packages/openpi-client/src')]
        import jax,jax.numpy as jnp,sentencepiece
        from openpi.models import model,pi0_config,tokenizer
        from openpi.policies.policy import Policy
        from openpi import transforms
        from openpi.shared import normalize
        self.jax=jax
        assert jax.devices()[0].platform=='gpu','JAX CUDA device required'
        jax.config.update('jax_compilation_cache_dir',str(ROOT/'cache/jax'))
        spec=json.loads((ROOT/'model/checkpoints/40000/adapter_config.json').read_text())
        assert spec['tactile'] is True and (spec['state'],spec['action'],spec['horizon'],spec['fps'])==(72,104,16,50)
        saved_config=(ROOT/'model/effective_config.txt').read_text()
        assert 'max_token_len=384' in saved_config and 'pi05=True' in saved_config
        integrity=json.loads((ROOT/'model/checkpoints/40000/integrity.json').read_text())
        assert integrity['step']==40000 and integrity['ema_parameters'] is True
        config=pi0_config.Pi0Config(pi05=True,action_dim=104,action_horizon=16,max_token_len=384)
        params=model.restore_params(ROOT/'model/checkpoints/40000/params',dtype=jnp.bfloat16)
        from flax import traverse_util
        keys=list(traverse_util.flatten_dict(params,sep='/'))
        assert any(k.startswith('tactile_encoder/') for k in keys)
        assert any(k.startswith('tactile_fusion/') for k in keys)
        native=config.load(params,remove_extra_params=False)
        native.eval()
        norm=normalize.load(ROOT/'model/checkpoints/40000/assets/fivefinger_tactile')
        assert np.asarray(norm['state'].q01).shape==(72,)
        assert np.asarray(norm['actions'].q01).shape==(104,)
        # Native factory selects quantile normalization for PI05. Tokenization
        # precedes state padding, preserving the exact 72-state training prompt.
        tok=tokenizer.PaligemmaTokenizer.__new__(tokenizer.PaligemmaTokenizer)
        tok._max_len=384
        tok._tokenizer=sentencepiece.SentencePieceProcessor(model_file=str(ROOT/'model/assets/paligemma_tokenizer.model'))
        self.policy=Policy(native,transforms=[transforms.Normalize(norm,use_quantiles=True),
            transforms.ResizeImages(224,224),transforms.TokenizePrompt(tok,discrete_state_input=True),
            transforms.PadStatesAndActions(104)],
            output_transforms=[transforms.Unnormalize({'actions':norm['actions']},use_quantiles=True)],
            sample_kwargs={'num_steps':10})
        self.prompt=json.loads((ROOT/'tasks.json').read_text())['COFFEE']['prompt']
        assert self.prompt==json.loads((ROOT/'model/input_meta/tasks.jsonl').read_text().splitlines()[3])['task']
        self.metadata=dict(model='Pi0.5 with TAC',step=40000,ema_parameters=True,state_dim=72,action_dim=104,
            horizon=16,action_hz=50,precision='bfloat16',flow_steps=10,max_token_len=384,
            backend='jax_cuda',strict_weight_load=True,tensors=len(jax.tree.leaves(params)),
            tactile=True,normalization='quantile',state_tokenization_before_padding=True)

    def reseed(self,seed):
        # Fold both halves of the recorded 63-bit seed into the native JAX key.
        key=self.jax.random.key(seed&0xffffffff)
        self.policy._rng=self.jax.random.fold_in(key,(seed>>32)&0xffffffff)

    def infer(self,rgb,state,tactile,tactile_mask=None):
        tactile=np.asarray(tactile,np.float32)
        assert tactile.shape==(2,1,24,32) and np.isfinite(tactile).all()
        assert tactile.min()>=0 and tactile.max()<=1
        if tactile_mask is None:tactile_mask=np.ones(2,np.bool_)
        zeros=np.zeros_like(rgb)
        observation=dict(state=state,prompt=self.prompt,tactile=tactile,tactile_mask=tactile_mask,
            image={'base_0_rgb':rgb,'left_wrist_0_rgb':zeros,'right_wrist_0_rgb':zeros},
            image_mask={'base_0_rgb':np.True_,'left_wrist_0_rgb':np.False_,'right_wrist_0_rgb':np.False_})
        return np.asarray(self.policy.infer(observation)['actions'],np.float32)


def main():
    import argparse
    from common import atomic_npz,write_json,validate_observation
    from trial_plan import seed_generators
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True);args=parser.parse_args()
    started=time.monotonic();policy=Pi05Policy()
    write_json(args.run/'policy_ready.json',dict(**policy.metadata,load_seconds=time.monotonic()-started))
    last=None;stamp=None;seeded_epoch=None
    while not (args.run/'stop').exists():
        path=args.run/'observation.npz'
        if not path.exists():time.sleep(.01);continue
        current=path.stat().st_mtime_ns
        if stamp==current:time.sleep(.002);continue
        with np.load(path,allow_pickle=False) as z:
            epoch=str(z['epoch']);ident=int(z['request_id']);frame=int(z['frame'])
            rgb=z['rgb'].copy();state=z['state'].copy();tactile=z['tactile'].copy()
            seed=int(z['seed']) if 'seed' in z else None
            camera_s=float(z['camera_s']) if 'camera_s' in z else 0.
        stamp=current
        if (epoch,ident)==last:continue
        validate_observation(rgb,state)
        if ident<0:
            policy.infer(rgb,state,tactile);last=(epoch,ident);continue
        if epoch!=seeded_epoch:
            if seed is None:raise ValueError('Trial seed required')
            seed_generators(seed);policy.reseed(seed);seeded_epoch=epoch
        started=time.monotonic();action=policy.infer(rgb,state,tactile);elapsed=time.monotonic()-started
        if action.shape!=(16,104) or not np.isfinite(action).all():raise ValueError('Invalid policy action')
        atomic_npz(args.run/'prediction.npz',epoch=epoch,request_id=ident,frame=frame,action=action,
            inference_s=elapsed,camera_s=camera_s)
        print(json.dumps(dict(epoch=epoch,request_id=ident,frame=frame,inference_s=elapsed,tactile_input=True,tactile_max=float(tactile.max()),tactile_nonzero=int(np.count_nonzero(tactile)))),flush=True)
        last=(epoch,ident)


if __name__=='__main__':main()
