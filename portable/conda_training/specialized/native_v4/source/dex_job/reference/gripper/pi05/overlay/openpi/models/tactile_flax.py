"""NNX spatial tactile tokens; architectural port of the shared PyTorch encoder."""
import flax.nnx as nnx
import jax.numpy as jnp

EMBED_INIT=nnx.initializers.normal(stddev=0.02)


class TactileTokenEncoderNNX(nnx.Module):
    def __init__(self, output_dim, *, rngs, dtype=jnp.bfloat16):
        self.compute_dtype=dtype
        self.conv1=nnx.Conv(1,32,(5,5),strides=(2,2),padding=((2,2),(2,2)),dtype=dtype,rngs=rngs)
        self.conv2=nnx.Conv(32,64,(3,3),strides=(2,2),padding=((1,1),(1,1)),dtype=dtype,rngs=rngs)
        self.conv3=nnx.Conv(64,128,(3,3),strides=(2,2),padding=((1,1),(1,1)),dtype=dtype,rngs=rngs)
        self.output_projection=nnx.Linear(128,output_dim,dtype=dtype,rngs=rngs)
        # Fresh modality/position embeddings, conventional small new-token init.
        # This changes no tactile values. CNN/linear use NNX Lecun kernels and zero biases.
        init=EMBED_INIT
        self.sensor_embedding=nnx.Embed(2,output_dim,embedding_init=init,dtype=dtype,rngs=rngs)
        self.spatial_embedding=nnx.Embed(4,output_dim,embedding_init=init,dtype=dtype,rngs=rngs)

    def __call__(self,tactile):
        assert tactile.ndim==5 and tactile.shape[1:]==(2,1,3,11)
        b=tactile.shape[0];h,w=tactile.shape[-2:]
        x=jnp.transpose(tactile,(0,1,3,4,2)).reshape(b*2,h,w,1).astype(self.compute_dtype)
        x=nnx.relu(self.conv1(x));x=nnx.relu(self.conv2(x));x=nnx.relu(self.conv3(x))
        h,w=x.shape[1:3]
        # Exact AdaptiveAvgPool2d(2,2) bins: height [0:2],[1:3], width [0:2],[2:4].
        pooled=jnp.stack([jnp.mean(x[:,hs:he,ws:we,:],axis=(1,2),dtype=jnp.float32) for hs,he in [(i*h//2,((i+1)*h+1)//2) for i in range(2)] for ws,we in [(i*w//2,((i+1)*w+1)//2) for i in range(2)]],axis=1)
        z=self.output_projection(pooled.astype(self.compute_dtype)).reshape(b,2,4,-1)
        z=z+self.sensor_embedding(jnp.arange(2))[None,:,None,:]+self.spatial_embedding(jnp.arange(4))[None,None,:,:]
        return z.reshape(b,8,-1)

class Bench2DexPostFusionNNX(nnx.Module):
    def __init__(self,width,*,rngs,heads=8):
        self.width=width;self.heads=heads
        self.query_norm=nnx.LayerNorm(width,epsilon=1e-5,rngs=rngs)
        self.key_norm=nnx.LayerNorm(width,epsilon=1e-5,rngs=rngs)
        self.q=nnx.Linear(width,width,rngs=rngs)
        self.k=nnx.Linear(width,width,rngs=rngs)
        self.v=nnx.Linear(width,width,rngs=rngs)
        self.out=nnx.Linear(width,width,kernel_init=nnx.initializers.zeros,bias_init=nnx.initializers.zeros,rngs=rngs)
    def __call__(self,h,tokens,present):
        b,l,d=h.shape;n=tokens.shape[1];dh=d//self.heads
        q=self.q(self.query_norm(h)).reshape(b,l,self.heads,dh).transpose(0,2,1,3)
        k=self.k(self.key_norm(tokens)).reshape(b,n,self.heads,dh).transpose(0,2,1,3)
        v=self.v(tokens).reshape(b,n,self.heads,dh).transpose(0,2,1,3)
        keep=jnp.repeat(present,4,axis=1);any_present=keep.any(axis=1)
        safe=keep.at[:,0].set(keep[:,0]|~any_present)
        scores=jnp.einsum('bhld,bhnd->bhln',q,k)/jnp.sqrt(jnp.float32(dh))
        scores=jnp.where(safe[:,None,None,:],scores,jnp.finfo(scores.dtype).min)
        import jax
        prob=jax.nn.softmax(scores.astype(jnp.float32),axis=-1)
        value=jnp.einsum('bhln,bhnd->bhld',prob,v.astype(jnp.float32)).transpose(0,2,1,3).reshape(b,l,d)
        delta=self.out(value)
        return h+jnp.where(any_present[:,None,None],delta,jnp.zeros_like(delta)).astype(h.dtype)
