# Source attribution

Recovered files are byte-for-byte copies of the original HumanoidDojo server
job snapshots identified individually in `provenance.json`. They include local
Bench2Dex training extensions and the exact OLD upstream source used by them.
No new upstream license is asserted by this restoration.

The recovered FastWAM, OpenPI (including `LICENSE_GEMMA.txt`) and GR00T license
files are retained with their original bytes under `source/dependencies/`.
The original Xiaomi OLD snapshot did not contain a root LICENSE file; this
restoration does not invent one. Repository-wide upstream attribution and
source-specific terms continue to apply through the root `THIRD_PARTY.md`.

Weights, demonstrations, cameras/hardware resources, compiled extensions,
environments, credentials and experiment results are not included. The old
launch scripts are retained only as provenance; the materializer never executes
them or their scheduling/transport operations.
