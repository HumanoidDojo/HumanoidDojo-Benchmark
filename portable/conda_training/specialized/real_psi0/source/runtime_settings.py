"""Explicit limits shared by native workers and benchmark-only stages."""
import os

def benchmark_only():return os.environ.get('BENCHMARK_ONLY')=='yes'

def training_steps():
    expected=50 if benchmark_only() else 40000
    value=int(os.environ.get('TRAIN_STEPS',str(expected)))
    if value!=expected:raise ValueError(f'This stage requires exactly {expected} optimizer updates')
    return value

def global_batch(default=128):
    value=int(os.environ.get('GLOBAL_BATCH_SIZE',str(default)))
    if value!=128:raise ValueError('The user requires fixed global batch128; automatic batch selection is disabled')
    return value
