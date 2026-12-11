"""Full saved-tensor audit; preserves original loader dtype conversions."""
from collections import Counter

def audit_weights(policy,payload):
    import torch
    from safetensors import safe_open
    actual=policy.model.state_dict();mapped=set();rows=[]
    with safe_open(str(payload),framework='pt',device='cpu') as saved:
        for name in saved.keys():
            if name not in actual:raise ValueError('Original model does not expose saved tensor: '+name)
            expected=saved.get_tensor(name);value=actual[name].detach().cpu()
            if value.shape!=expected.shape or not torch.isfinite(expected).all() or not torch.isfinite(value).all():
                raise ValueError('Saved/loaded tensor shape or finite contract differs: '+name)
            equal=torch.equal(value,expected.to(value.dtype))
            if not equal:raise ValueError('Original loader failed exact restoration after its intentional dtype conversion: '+name)
            rows.append(dict(name=name,shape=list(value.shape),saved_dtype=str(expected.dtype),
                loaded_dtype=str(value.dtype),equal_after_original_dtype_conversion=equal,
                saved_dtype_preserved=value.dtype==expected.dtype))
            mapped.add(name)
    extra=[]
    for name in set(actual)-mapped:
        aliases=[name.replace('.model.embed_tokens.weight','.lm_head.weight'),
                 name.replace('.lm_head.weight','.model.embed_tokens.weight')]
        if name=='vlm_model.lm_head.weight':aliases.append('vlm_model.model.language_model.embed_tokens.weight')
        match=next((key for key in aliases if key!=name and key in mapped and torch.equal(actual[name],actual[key])),None)
        if match is None:raise ValueError('Unaccounted persistent model tensor: '+name)
        extra.append(dict(name=name,original_tied_alias_of=match))
    return dict(saved_tensors=len(rows),all_saved_keys_restored=True,all_saved_values_finite=True,
        no_ignored_saved_keys=True,extra_model_tensors_only_original_tied_aliases=extra,
        exact_after_original_loader_cast=True,saved_dtypes_preserved=all(r['saved_dtype_preserved'] for r in rows),
        saved_dtype_counts=dict(Counter(r['saved_dtype'] for r in rows)),
        loaded_dtype_counts=dict(Counter(r['loaded_dtype'] for r in rows)),
        intentional_casts=[r for r in rows if not r['saved_dtype_preserved']],tensors=rows)
