"""Compile the actual CPU C++ engines and compare their outputs with Python ORT.

Uses unchanged encoder/decoder weights, zero and seeded random input fixtures.
This checks inference adapters only; it does not start DDS, PICO or a robot.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import onnxruntime as ort


DRIVER = r'''
#include "cpu_engines.hpp"
#include <chrono>
#include <fstream>
#include <iomanip>
#include <type_traits>

template<class Engine>
void compare(Engine& engine, const char* input, const char* output) {
    const size_t n = engine.GetInputDimension();
    std::ifstream fi(input, std::ios::binary);
    std::ofstream fo(output, std::ios::binary);
    if (!fi || !fo) throw std::runtime_error("fixture I/O failed");
    std::vector<float> values(n);
    int cases = 0;
    while (fi.read(reinterpret_cast<char*>(values.data()), n*sizeof(float))) {
        // Keep the vector's storage unchanged: the engine tensor aliases it.
        std::copy(values.begin(), values.end(), engine.GetInputBuffer().begin());
        if (!engine.Run()) throw std::runtime_error("inference failed");
        const auto& result = [&]() -> const std::vector<float>& {
            if constexpr(std::is_same_v<Engine, EncoderEngine>)
                return engine.GetTokenBuffer();
            else return engine.GetActionBuffer();
        }();
        fo.write(reinterpret_cast<const char*>(result.data()), result.size()*sizeof(float));
        ++cases;
    }
    std::vector<double> timing;
    for (int j = 0; j < 100; ++j) {
        auto start = std::chrono::steady_clock::now();
        if (!engine.Run()) throw std::runtime_error("timing inference failed");
        timing.push_back(std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now()-start).count());
    }
    std::sort(timing.begin(), timing.end());
    std::cout << std::setprecision(12) << "TIMING " << n << " " << cases
              << " " << timing[50] << " " << timing[95] << " " << timing.back()
              << std::endl;
}

int main(int argc, char** argv) {
    if (argc != 7) return 2;
    std::cout << "ORT_VERSION " << OrtGetApiBase()->GetVersionString() << std::endl;
    EncoderEngine encoder;
    PolicyEngine decoder;
    if (!encoder.Initialize(argv[1]) || !decoder.Initialize(argv[2])) return 3;
    compare(encoder, argv[3], argv[5]);
    compare(decoder, argv[4], argv[6]);
}
'''


def fingerprint(path):
    return {'path': str(path.resolve()), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sonic-root', type=Path,
                        default=Path('/home/wbc/Psi0/third_party/GR00T-WholeBodyControl'))
    parser.add_argument('--ort-root', type=Path, default=Path('/opt/onnxruntime'))
    parser.add_argument('--header', type=Path, default=here/'sonic_cpu_backend/cpu_engines.hpp')
    parser.add_argument('--compiler', default='g++')
    parser.add_argument('--output', type=Path, default=here/'g1-sonic-cpu-engine-validation.json')
    args = parser.parse_args()
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    rng = np.random.default_rng(123)
    models = {name: args.sonic_root/'gear_sonic_deploy/policy/release'/f'model_{name}.onnx'
              for name in ('encoder', 'decoder')}
    report = {
        'status': 'running', 'scope': 'Actual C++ CPU inference adapters versus Python ONNX Runtime',
        'cpp_header': fingerprint(args.header), 'python_ort_version': ort.__version__,
        'fixtures_per_model': 4, 'fixture': 'zero and seed 123 float32 N(0, .2)',
        'onnx_provider': 'CPUExecutionProvider', 'threads_per_engine': 1,
        'actual_dds_pico_tested': False, 'complete_cpp_control_loop_tested': False,
        'gpu_contention_tested': False, 'models': {},
    }
    with tempfile.TemporaryDirectory(prefix='g1-sonic-cpu-check-') as temporary:
        folder = Path(temporary)
        source, executable = folder/'compare.cpp', folder/'compare'
        source.write_text(DRIVER)
        compiler_args = [args.compiler, '-std=c++20', '-O3', '-I'+str(args.header.resolve().parent),
                         '-I'+str(args.ort_root/'include'), str(source),
                         '-L'+str(args.ort_root/'lib'), '-Wl,-rpath,'+str(args.ort_root/'lib'),
                         '-lonnxruntime', '-o', str(executable)]
        subprocess.run(compiler_args, check=True, capture_output=True, text=True)
        expected = {}
        for name, width in [('encoder', 1762), ('decoder', 994)]:
            inputs = np.r_[np.zeros((1, width)), rng.normal(0, .2, (3, width))].astype(np.float32)
            inputs.tofile(folder/f'{name}.bin')
            session = ort.InferenceSession(str(models[name]), sess_options=options,
                                           providers=['CPUExecutionProvider'])
            assert session.get_inputs()[0].shape == [1, width]
            expected[name] = np.concatenate([session.run(None, {'obs_dict': row[None]})[0]
                                             for row in inputs])
        invocation = [str(executable), str(models['encoder']), str(models['decoder']),
                      str(folder/'encoder.bin'), str(folder/'decoder.bin'),
                      str(folder/'encoder.out'), str(folder/'decoder.out')]
        completed = subprocess.run(invocation, check=True, capture_output=True, text=True)
        report['cpp_stdout'] = completed.stdout
        report['cpp_ort_version'] = next(line.split()[1] for line in completed.stdout.splitlines()
                                          if line.startswith('ORT_VERSION '))
        timings = [line.split() for line in completed.stdout.splitlines() if line.startswith('TIMING ')]
        assert len(timings) == 2
        for (name, wanted), timing in zip(expected.items(), timings):
            actual = np.fromfile(folder/f'{name}.out', np.float32).reshape(wanted.shape)
            assert int(timing[2]) == 4
            np.testing.assert_allclose(actual, wanted, rtol=1e-4, atol=1e-5)
            report['models'][name] = {
                **fingerprint(models[name]), 'output_shape': list(actual.shape),
                'max_abs_error': float(np.max(np.abs(actual-wanted))),
                'rtol': 1e-4, 'atol': 1e-5, 'timed_calls': 100,
                'cpp_inference_median_ms': float(timing[3]),
                'cpp_inference_p95_ms': float(timing[4]),
                'cpp_inference_max_ms': float(timing[5]),
            }
    report['status'] = 'passed'
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
