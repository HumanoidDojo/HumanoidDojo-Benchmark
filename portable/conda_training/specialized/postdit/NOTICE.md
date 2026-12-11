# Local restoration notice

These files restore the existing HumanoidDojo XR1/Psi0 four-task Wuji training
branch, including its original post-DiT tactile fusion. They are local working
copies, not a new public release or new GPU acceptance evidence.

Every restored file is byte-identical to a SHA-256 entry in the pre-existing
`release/OMITTED.json`. `provenance.json` records the archived relative path,
checksum, size, and original `hold_third_party_source` disposition. Missing local
files were recovered from another local snapshot only when the recorded hash
matched exactly. The hold status has not been relabeled as publication approval.
Upstream license review remains pending before a public redistribution.

The preceding paragraph records the restoration-time status. For the current
source-code publication review, see
[`resources/restored-source-notice-review.json`](../../../../resources/restored-source-notice-review.json)
and the root [`THIRD_PARTY.md`](../../../../THIRD_PARTY.md). The original
`hold_third_party_source` entries remain unmodified historical evidence; the
current review does not change their recorded disposition or relicense any
upstream component. Original source headers and license copies are retained.

The Psi0 derived model/configuration code retains its original file headers and
Apache-2.0 terms (Copyright 2026 PSI-lab, USC). The XR-1 derived model code retains
its original Apache-2.0 terms (Copyright 2025 The XR-1 team). Copies of the
repository's preserved notices are in `licenses/`. Other existing benchmark
adapter and fusion code retains the project's existing licensing. See the root
`THIRD_PARTY.md` and `LICENSE` as well.

The common frozen model trees are not modified. At run time, the launcher copies
their shared files into a new run directory and reapplies only the recorded
specialized differences. Two original absolute resource prefixes are bound
through Python string-constant AST nodes and recorded in `source-bindings.json`.
No numeric constants, losses, optimizers, model layers or training loops are
rewritten by the binding operation.
