# Wilkhahn AT Office Chair: Upstream CAD Acquisition & Terms

HumanoidDojo does **not** re-license Wilkhahn CAD files or derived chair geometry under the repository MIT License or dataset Apache-2.0 License. Machine-readable policy metadata is recorded in [`resources/office-chair-external-dependency.json`](../../resources/office-chair-external-dependency.json).

## Official Upstream Source

1. Visit the official [Wilkhahn AT Product Page](https://www.wilkhahn.com/en-us/products/task-chairs-office-chairs/at/) (`Downloads → CAD-Data / Revit`).
2. Review Wilkhahn's applicable terms ([Legal Imprint](https://www.wilkhahn.com/en/about/imprint/)) for your institution and use case before downloading `Wilkhahn-187-AT-task-chair-3DS.zip`.
3. Keep external vendor CAD archives in a local workspace directory outside the Git repository (for example, `workspace/external-assets/wilkhahn-at/`) and do not commit them to public code forks or container images.
4. Reference archive checksum for identity verification:
   - `SHA-256`: `319267a5588d15ba30a6a8a1b75ae1af94675a8336ef7e5ddad3b906154d1262` (`29,604,676` bytes).

## Affected Tasks

Public task **`O07`** (pushing the wheeled office chair from the window workstation to the target desk) directly manipulates this chair model, and other Office tasks share the Office environment layout. Users must respect Wilkhahn's copyright and attribution terms when using or rendering the Office scene.
