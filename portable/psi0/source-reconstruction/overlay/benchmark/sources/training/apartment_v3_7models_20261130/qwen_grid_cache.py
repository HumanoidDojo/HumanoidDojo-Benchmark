"""Cache only image-grid indices and constants. Learned parameters are evaluated each step."""
from collections import OrderedDict
from contextvars import ContextVar
from functools import wraps
import inspect
import json
import os
from pathlib import Path
import textwrap


def install(verify_directory=None, cache_attention_lengths=False):
    import torch
    from transformers.models.qwen3_vl import modeling_qwen3_vl as module
    vision = module.Qwen3VLVisionModel
    old_position, old_rotary, old_forward = vision.fast_pos_embed_interpolate, vision.rot_pos_emb, vision.forward
    context = ContextVar('guobench_qwen_grid', default=None)
    pos = textwrap.dedent(inspect.getsource(old_position))
    split = '    pos_embeds = self.pos_embed(idx_tensor) * weight_tensor[:, :, None]'
    if pos.count(split) != 1:
        raise ValueError('Unknown interpolation implementation')
    prefix, suffix = pos.split(split)
    # Reuse the installed exact arithmetic. Only the constant indices and
    # coefficients cross batches. The learned embedding lookup and gradient
    # accumulation are the original code with the original operation order.
    prefix = prefix[prefix.index('    grid_ts, grid_hs, grid_ws ='):]
    pos_builder = 'def build_position(self, grid_thw):\n' + prefix + '    return idx_tensor, weight_tensor\n'
    pos_apply = ('def apply_position(self, layout, idx_tensor, weight_tensor):\n'
                 '    grid_ts, grid_hs, grid_ws = zip(*layout)\n' + split + suffix)
    rot = textwrap.dedent(inspect.getsource(old_rotary))
    start, stop = '    total_tokens = ', '    embeddings = freq_table[pos_ids]'
    if rot.count(start) != 1 or rot.count(stop) != 1:
        raise ValueError('Unknown rotary implementation')
    rot_builder = ('def build_rotary(self, grid_thw, device):\n    merge_size = self.spatial_merge_size\n' +
                   rot[rot.index(start):rot.index(stop)] + '    return pos_ids\n')
    fn = {}
    exec(compile(pos_builder + '\n' + pos_apply + '\n' + rot_builder, '<qwen_native_grid_math>', 'exec'),
         module.__dict__, fn)

    @wraps(old_forward)
    def forward(self, hidden_states, grid_thw, **kwargs):
        layout = tuple(tuple(row) for row in grid_thw.detach().cpu().tolist())
        if not layout or sum(t*h*w for t,h,w in layout) > 65536:
            return old_forward(self, hidden_states, grid_thw, **kwargs)
        weight = self.pos_embed.weight
        key = (layout, weight.device, weight.dtype, grid_thw.dtype, self.spatial_merge_size,
               self.num_grid_per_side, torch.get_default_dtype())
        cache = getattr(self, '_guobench_geometry', None)
        if cache is None:
            cache = self._guobench_geometry = OrderedDict()
        if key not in cache:
            with torch.no_grad():
                indices, coefficients = fn['build_position'](self, grid_thw)
                rotary = fn['build_rotary'](self, grid_thw, self.rotary_pos_emb.inv_freq.device)
            if len(cache) >= 4:
                cache.popitem(last=False)
            cache[key] = (layout, indices, coefficients, rotary, max(max(h,w) for _,h,w in layout))
        cache.move_to_end(key)
        token = context.set((self, grid_thw, *cache[key]))
        try:
            return old_forward(self, hidden_states, grid_thw, **kwargs)
        finally:
            context.reset(token)

    checked = set()
    def compare(label, reference, result):
        if verify_directory is None or label in checked:
            return
        if not torch.equal(reference().detach(), result.detach()):
            raise RuntimeError(f'Qwen {label} differs on a real batch')
        checked.add(label)
        path = Path(verify_directory, f'geometry_exact_rank{os.environ.get("RANK",0)}.json')
        path.write_text(json.dumps(sorted(checked)))

    def position(self, grid_thw):
        g = context.get()
        if g is None or g[0] is not self or g[1] is not grid_thw:
            return old_position(self, grid_thw)
        result = fn['apply_position'](self, *g[2:5])
        compare('position', lambda: old_position(self, grid_thw), result)
        return result

    def rotary(self, grid_thw):
        g = context.get()
        if g is None or g[0] is not self or g[1] is not grid_thw:
            return old_rotary(self, grid_thw)
        result = self.rotary_pos_emb(g[6])[g[5]].flatten(1)
        compare('rotary', lambda: old_rotary(self, grid_thw), result)
        return result

    vision.forward, vision.fast_pos_embed_interpolate, vision.rot_pos_emb = forward, position, rotary
    if cache_attention_lengths:
        attention = module.Qwen3VLVisionAttention
        native_attention = attention.forward
        source = textwrap.dedent(inspect.getsource(native_attention))
        scalar = '(cu_seqlens[1:] - cu_seqlens[:-1]).max()'
        if source.count(scalar) != 1 or source.count('lengths.tolist()') != 1:
            raise RuntimeError('Unknown Qwen vision attention length calculation')
        source = source.replace(scalar, '_length_max(cu_seqlens)')
        source = source.replace('lengths.tolist()', '_length_list(lengths)')
        def max_length(offsets):
            g = context.get()
            return max(h*w for _,h,w in g[2]) if g else (offsets[1:]-offsets[:-1]).max()
        def lengths(raw):
            g = context.get()
            return [h*w for t,h,w in g[2] for _ in range(t)] if g else raw.tolist()
        scope = dict(module.__dict__, _length_max=max_length, _length_list=lengths)
        exec(compile(source, '<qwen_attention_grid_lengths>', 'exec'), scope)
        attention.forward = scope['forward']
