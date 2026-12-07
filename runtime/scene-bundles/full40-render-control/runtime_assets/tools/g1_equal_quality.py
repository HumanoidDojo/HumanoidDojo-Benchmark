"""Seven equal quality metrics; missing values remain null and leave the denominator."""
from copy import deepcopy
import math

VERSION = 'equal-seven-available-v1-20261201'
GROUPS = {'fluency': ('smoothness', 'continuity', 'pathEconomy', 'timeEfficiency'),
          'stability': ('balance', 'objectRelation', 'contact')}
KEYS = tuple(k for keys in GROUPS.values() for k in keys)

def policy(mode):
    return dict(version=VERSION, mode=mode, aggregation='mean_of_available_seven_metrics',
        missing_policy='exclude_null_and_renormalize_available', zero_policy='include_zero',
        all_missing_policy='null', na_policy='preserve_declared_na_and_exclude',
        component_weights={k: 1/7 for k in KEYS},
        fluency_weights={k: 1/4 for k in GROUPS['fluency']},
        stability_weights={k: 1/3 for k in GROUPS['stability']},
        group_weight_policy='available_metric_counts',
        teleop_fixed_components=['pathEconomy','timeEfficiency'] if mode=='teleop' else [],
        path_time_policy='teleop_fixed_100' if mode=='teleop' else 'reference_required')

def number(v, name):
    if v is None:return None
    if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not 0<=v<=100:
        raise ValueError(f'{name} must be null or a finite score between 0 and 100')
    return float(v)

def aggregate(phase):
    components=phase.get('components',{});details=phase.get('metric_details',{})
    overrides=phase.get('manual_group_means',{})
    aggregation={};available=[];missing=[];na=[];count=0;total=0.;review_groups={};declared_keys=[]
    for group,keys in GROUPS.items():
        supplied=components.get(group,{})
        active={k:number(supplied.get(k),k) for k in keys if supplied.get(k) is not None}
        absent=[k for k in keys if k not in active]
        excluded=[k for k in absent if details.get(k,{}).get('status')=='not_applicable']
        unmeasured=[k for k in absent if k not in excluded]
        if group in overrides:
            # Explicit human category means cover the whole category by declaration;
            # do not manufacture individual component scores from that mean.
            value=number(overrides[group],group)
            n=len(keys) if value is not None else 0
            review_groups[group]={'value':value,'declared_metric_count':n}
            if n:declared_keys.extend(keys)
            active={};absent=list(keys);excluded=[];unmeasured=list(keys)
        else:
            n=len(active);value=sum(active.values())/n if n else None
            available.extend(active)
        if n:total+=value*n
        count+=n;missing.extend(unmeasured);na.extend(excluded)
        phase['F' if group=='fluency' else 'B']=value
        aggregation[group]=dict(original_weights={k:1/len(keys) for k in keys},
            effective_weights={k:1/n for k in (keys if group in overrides else active)} if n else {},
            available_count=n,available=list(active),missing=unmeasured,excluded_na=excluded,
            status=('manual_group_mean' if group in overrides else 'partial' if unmeasured else 'measured') if n else ('not_applicable' if len(excluded)==len(keys) else 'not_measured'))
    group_weights={key:aggregation[group]['available_count']/count
        for key,group in [('F','fluency'),('B','stability')]
        if count and aggregation[group]['available_count']}
    all_weights={k:(1/count if k in available or k in declared_keys else 0.) for k in KEYS}
    aggregation['overall']=dict(policy_version=VERSION,available_count=count,total_count=7,
        measured_or_fixed_count=len(available),available=available,missing=missing,excluded_na=na,
        effective_weights=all_weights,group_weights=group_weights,
        missing_reasons={k:details.get(k,{}).get('reason','not supplied') for k in missing},
        manual_group_means=review_groups,declared_group_metric_keys=declared_keys,
        status='not_measured' if not count else 'manual_group_mean' if review_groups else 'partial' if count<7 else 'measured')
    phase.update(quality_aggregation=aggregation,quality_weights=group_weights,
        quality_metric_weights=all_weights,quality_available_count=count,
        quality=total/count if count else None)
    return phase

def automatic_update(phase, values, mode):
    if not isinstance(values,dict):raise ValueError('Automatic phase quality must be an object')
    source=deepcopy(values.get('quality_source') or {})
    if not isinstance(source,dict):raise ValueError('quality_source must be an object')
    source.setdefault('kind','automatic_candidate');source['mode']=mode
    declared=source.get('applied_na',[])
    if not isinstance(declared,list) or set(declared)-set(KEYS):raise ValueError('Unknown applied_na metric')
    if declared and not source.get('config_sha256'):raise ValueError('Fixed NA declarations require a quality configuration hash')
    components=values.get('components',{})
    details=values.get('metric_details',{})
    if not isinstance(components,dict) or set(components)-set(GROUPS):raise ValueError('Unknown quality component group')
    if not isinstance(details,dict) or set(details)-set(KEYS):raise ValueError('Unknown metric details')
    normalized={};normalized_details={};excluded=[]
    for group,keys in GROUPS.items():
        supplied=components.get(group,{})
        if not isinstance(supplied,dict) or set(supplied)-set(keys):raise ValueError('Unknown quality component')
        normalized[group]={}
        for key in keys:
            detail=deepcopy(details.get(key,{}))
            if not isinstance(detail,dict):raise ValueError('Metric detail must be an object')
            value=number(supplied.get(key,detail.get('value')),key)
            status=detail.get('status','measured' if value is not None else 'not_measured')
            if status not in ('measured','not_measured','not_applicable','fixed'):raise ValueError('Unknown quality status')
            if mode=='teleop' and key in ('pathEconomy','timeEfficiency'):
                value,status=100.,'fixed';detail.update(reason='遥操作政策固定100，按一个有效指标等权计入；非参考轨迹实测',policy='teleop_fixed_100',measured=False)
            elif status=='not_applicable' and key in declared:
                value=None;excluded.append(key)
            elif status in ('not_measured','not_applicable') or value is None:
                if status=='not_applicable':detail['reason']='未在固定配置声明不适用；保留为缺测并退出等权分母'
                value,status=None,'not_measured'
            detail.update(value=value,status=status)
            if not detail.get('reason'):detail['reason']='已测量' if value is not None else '固定配置声明不适用' if status=='not_applicable' else '缺少测量'
            detail.setdefault('penalties',[])
            normalized[group][key]=value;normalized_details[key]=detail
    source.update(applied_na=excluded,aggregation_policy_version=VERSION,
        missing_policy='exclude_null_and_renormalize_available',na_policy='preserve_declared_na_and_exclude')
    phase.pop('manual_group_means',None)
    phase.update(components=normalized,metric_details=normalized_details,quality_source=source)
    aggregate(phase)
    phase['automatic_quality']=deepcopy({k:phase[k] for k in ('F','B','components','metric_details','quality_source','quality_aggregation','quality','quality_metric_weights','quality_weights','quality_available_count')})

def manual_update(phase,values,source):
    if not isinstance(values,dict):raise ValueError('Phase quality must be an object')
    supplied=values.get('components')
    phase.setdefault('components',{});phase.setdefault('metric_details',{})
    overrides=phase.setdefault('manual_group_means',{})
    if supplied is not None:
        if not isinstance(supplied,dict) or set(supplied)-set(GROUPS):raise ValueError('Unknown quality component group')
        for group,row in supplied.items():
            if not isinstance(row,dict) or set(row)-set(GROUPS[group]):raise ValueError('Unknown quality component')
            overrides.pop(group,None)
            phase['components'][group]={k:number(row.get(k),k) for k in GROUPS[group]}
            for k,v in phase['components'][group].items():
                phase['metric_details'][k]=dict(value=v,status='measured' if v is not None else 'not_measured',
                    reason='人工分项评分' if v is not None else '人工评分未提供该项',penalties=[])
    for key,alias,group in [('F','f','fluency'),('B','b','stability')]:
        if key in values or alias in values:
            v=number(values.get(key,values.get(alias)),key)
            overrides[group]=v
            # A category-level review supersedes stale component evidence only
            # for scoring; the original evidence remains under automatic_quality.
            phase['components'][group]={k:None for k in GROUPS[group]}
            for k in GROUPS[group]:phase['metric_details'][k]=dict(value=None,status='not_measured',reason='仅提供人工组均值，未提供分项分数',penalties=[])
    phase['quality_source']=dict(deepcopy(source),aggregation_policy_version=VERSION)
    aggregate(phase)
