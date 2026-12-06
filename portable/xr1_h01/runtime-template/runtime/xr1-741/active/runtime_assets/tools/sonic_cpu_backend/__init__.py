"""Build local SONIC inference adapters with an opt-in simulation pause gate.

Source controller/DDS/observation code and installed assets are read-only.
Only generated source, object and executable files live in this cache.
"""
import hashlib
import os
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent


def ensure_backend(root, backend='cpu'):
    """Return a cached native executable using CPU, hybrid or TensorRT inference."""
    if backend not in ('cpu', 'hybrid', 'tensorrt'):
        raise ValueError('backend must be cpu, hybrid or tensorrt')
    return build_cpu_backend(root, 'cpu' if backend == 'cpu' else 'tensorrt',
                             policy_backend='tensorrt' if backend == 'tensorrt' else 'cpu')


def build_cpu_backend(root, planner_backend='cpu', policy_backend='cpu'):
    root = Path(root).resolve()
    if planner_backend not in ('cpu', 'tensorrt'):
        raise ValueError('planner_backend must be cpu or tensorrt')
    if policy_backend not in ('cpu', 'tensorrt'):
        raise ValueError('policy_backend must be cpu or tensorrt')
    if policy_backend == 'tensorrt' and planner_backend != 'tensorrt':
        raise ValueError('TensorRT policy requires TensorRT planner')
    deploy = root/'gear_sonic_deploy'
    source = deploy/'src/g1/g1_deploy_onnx_ref'
    main = source/'src/g1_deploy_onnx_ref.cpp'
    shared = deploy/'build/src/g1/g1_deploy_onnx_ref/libg1_deploy_shared.a'
    audio = deploy/'build/src/audio_thread/libaudio_thread.a'
    sdk = deploy/'thirdparty/unitree_sdk2'
    ort = Path(os.environ.get('SONIC_ORT_ROOT', '/opt/onnxruntime'))
    msgpack_candidates = [Path(os.environ.get('SONIC_MSGPACK_INCLUDE', '/usr/include')), Path('/usr/include'), Path('/usr/local/include'),
                          Path('/home/wbc/miniconda3.before-5090-20261022-172814/pkgs/msgpack-cxx-6.1.0-h8d566ae_2/include')]
    msgpack = next((p for p in msgpack_candidates if (p/'msgpack.hpp').is_file()), None)
    if msgpack is None:
        raise FileNotFoundError('CPU SONIC build needs msgpack.hpp (libmsgpack-dev or msgpack-cxx headers)')
    required = [main, shared, audio, sdk/'lib/x86_64/libunitree_sdk2.a',
                ort/'include/onnxruntime_cxx_api.h', ort/'lib/libonnxruntime.so']
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f'CPU SONIC build dependency missing: {path}')
    digest = hashlib.sha256()
    # Cache invalidates on controller/header changes as well as adapters and libraries.
    dependencies = [main, *sorted((source/'include').rglob('*')),
                    HERE/'cpu_engines.hpp', HERE/'sim_pause.hpp', HERE/'sim_pause_patch.py',
                    Path(__file__), shared, audio]
    for path in dependencies:
        if path.is_file():
            digest.update(str(path).encode()); digest.update(path.read_bytes())
    digest.update(planner_backend.encode())
    digest.update(policy_backend.encode())
    key = digest.hexdigest()
    cache = HERE/'build'/key[:20]
    executable = cache/'g1_deploy_onnx_ref'
    marker = cache/'backend.json'
    if executable.is_file() and marker.is_file():
        return executable
    cache.mkdir(parents=True, exist_ok=True)
    body = main.read_text()
    # Installed files remain unchanged. Generated source selects inference and
    # adds a local-files handshake that is inert unless explicitly enabled on lo.
    if policy_backend == 'cpu':
        for name in ('control_policy.hpp', 'encoder.hpp'):
            body = body.replace(f'#include "../include/{name}"', '#include "cpu_engines.hpp"' if name == 'control_policy.hpp' else '')
    if planner_backend == 'cpu':
        body = body.replace('#include <TRTInference/InferenceEngine.h>', '')
        body = body.replace('#include <cuda_runtime_api.h>', '').replace('#include <cuda_runtime.h>', '')
        body = body.replace('#include "../include/localmotion_kplanner_tensorrt.hpp"', '#include "localmotion_kplanner_cpu.hpp"')
        body = body.replace('std::make_unique<LocalMotionPlannerTensorRT>(planner_fp16, 0, planner_config)',
                            'std::make_unique<LocalMotionPlannerONNX>(sonic_cpu::env(), sonic_cpu::allocator(), planner_config)')
        planner = (source/'include/localmotion_kplanner_onnx.hpp').read_text()
        planner = planner.replace('"localmotion_kplanner.hpp"', json.dumps(str(source/'include/localmotion_kplanner.hpp'), ensure_ascii=False))
        planner = planner.replace('"ort_session.hpp"', '"ort_session_cpu.hpp"')
        # The archived ONNX adapter predates V2; its eleven inputs retain
        # the V1 names, and the active TRT planner's token mask must match.
        planner = planner.replace('config_.version == 1', '(config_.version == 1 || config_.version == 2)')
        for index in range(3):
            planner = planner.replace(f'allowed_pred_num_tokens_[{index}] = 1;',
                                      f'allowed_pred_num_tokens_[{index}] = 0;')
        # Reinitialization must discard tensors aliasing the previous input buffers.
        planner = planner.replace('mode_values_.clear();', 'planner_input_tensors_.clear();\n        mode_values_.clear();')
        (cache/'localmotion_kplanner_cpu.hpp').write_text(planner)
        session = (source/'include/ort_session.hpp').read_text()
        session = session.replace('Ort::SessionOptions {nullptr}', 'sonic_cpu::options()')
        (cache/'ort_session_cpu.hpp').write_text('#include "cpu_engines.hpp"\n'+session)
    if __package__:
        from .sim_pause_patch import patch_simulation_pause
    else:
        from sim_pause_patch import patch_simulation_pause
    body = patch_simulation_pause(body)
    # Original includes explicitly use ../include; resolve to installed source tree.
    body = body.replace('"../include/', '"'+str(source/'include')+'/')
    generated = cache/'g1_deploy_onnx_ref.cpp'
    generated.write_text(body)
    flags = ['c++', '-std=c++20', '-O3', '-DNDEBUG', '-DHAS_ROS2=0',
             '-I'+str(HERE), '-I'+str(cache), '-I'+str(source/'include'), '-I'+str(msgpack),
             '-I'+str(deploy/'src'), '-I'+os.environ.get('SONIC_EIGEN_INCLUDE', '/usr/include/eigen3'), '-I'+str(deploy/'src/audio_thread'),
             '-I'+str(sdk/'include'), '-I'+str(sdk/'thirdparty/include'),
             '-I'+str(sdk/'thirdparty/include/ddscxx'), '-I'+str(ort/'include'),
             str(generated), str(shared), str(audio), str(sdk/'lib/x86_64/libunitree_sdk2.a'),
             '-L'+str(sdk/'thirdparty/lib/x86_64'), '-L'+str(ort/'lib'),
             '-Wl,-rpath,'+str(sdk/'thirdparty/lib/x86_64')+':'+str(ort/'lib'),
             '-lonnxruntime', '-lzmq', '-lz', '-lddsc', '-lddscxx', '-lpthread']
    if planner_backend == 'tensorrt':
        cuda = Path('/usr/local/cuda-12.6')
        trt = Path('/home/wbc/TensorRT')
        flags += ['-DCUDA_12_6_PLUS=1', '-I'+str(cuda/'include'), '-I'+str(trt/'include'),
                  str(deploy/'build/src/TRTInference/libTRTInference.a'),
                  '-L'+str(cuda/'lib64'), '-L'+str(trt/'lib'), '-lcudart', '-lnvinfer', '-lnvonnxparser',
                  '-Wl,-rpath,'+str(cuda/'lib64')+':'+str(trt/'lib')]
    flags += ['-o', str(executable)]
    (cache/'compile-command.json').write_text(json.dumps(flags, indent=2)+'\n')
    with (cache/'build.log').open('w') as log:
        result = subprocess.run(flags, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f'CPU SONIC compile failed; see {cache/"build.log"}')
    marker.write_text(json.dumps({'backend': 'onnxruntime_cpu' if policy_backend == 'cpu' else 'tensorrt',
                                  'planner_backend': planner_backend, 'policy_backend': policy_backend,
                                  'source_sha256': key, 'source_root': str(root),
                                  'executable': str(executable), 'threads_per_session': 1,
                                  'controller_logic': 'installed C++ source plus opt-in loopback simulation pause gate',
                                  'simulation_pause_env': 'G1_SIM_PAUSE_DIR'}, indent=2)+'\n')
    return executable


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--sonic-root', type=Path, default=Path('/home/wbc/Psi0/third_party/GR00T-WholeBodyControl'))
    p.add_argument('--planner-backend', choices=('cpu', 'tensorrt'), default='cpu')
    a = p.parse_args()
    print(build_cpu_backend(a.sonic_root, a.planner_backend))
