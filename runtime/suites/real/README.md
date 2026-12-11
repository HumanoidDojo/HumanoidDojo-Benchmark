# Original Real Python software dependencies

This directory preserves original Python software sources so users do not need absolute paths on the development machine.
Sources are pinned to the `data-collection` branch of `ale4638/guobench` at commit
`750269cbc570cba2ce63ea2b09422e4d2857da90`.

There are 57 original files, totaling 563,845 bytes. `provenance.json` records each source path,
Git blob, and SHA-256, checked byte for byte. Algorithms, data formats, message protocols, and source bytes are unchanged.

| Directory | Preserved contents |
| --- | --- |
| `GR00T-WholeBodyControl/` | Original `psi_rtc_sonic_client.py`, Python dependencies for official collection/exporter/PICO, Apache-2.0 LICENSE, and legal notices; 51 files |
| `SIMPLE/` | Original camera stream, TCP control/video, protocol, package initialization, and MIT license; six files |

The private Real software preparation workflow references these sources. See
[Real software and offline data checks](../../../portable/real/README.md) and
[Real scope](../../../docs/REAL.md). Source restoration and actual software startup acceptance are recorded separately.

C++ controllers, Unitree/PICO native SDKs, weights, Conda environments, and recordings are not included.
Full controller builds, original model/observation configuration, and hardware drivers still need the resources specified by the original workflow.
Self-contained Python sources do not make hardware deployment self-contained or establish that a robot was connected or operated.
