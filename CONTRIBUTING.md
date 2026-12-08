# Contributing to HumanoidDojo

Thank you for your interest in contributing to **HumanoidDojo**! We welcome bug reports, documentation improvements, baseline policy integrations, and leaderboard submissions.

## Reporting Issues

- **Bugs & Reproduction Issues**: Use the [Bug Report](https://github.com/HumanoidDojo/HumanoidDojo-Benchmark/issues/new?template=bug_report.yml) template and include your OS, GPU/driver version, Python/Docker version, and full command output.
- **Policy & Leaderboard Submissions**: Use the [Policy / Leaderboard Submission](https://github.com/HumanoidDojo/HumanoidDojo-Benchmark/issues/new?template=policy_submission.yml) template.
- **Documentation**: Please check the [Official Documentation](https://humanoiddojo.github.io/docs/) before opening an issue.

## Pull Request Workflow

1. Fork the repository and create a feature branch from `main`.
2. Keep all runtime workspaces, downloaded datasets, scene archives, and model checkpoints **outside** the Git repository.
3. Do not commit credentials, tokens, large binary weights, or local absolute paths.
4. Run the CPU contract test suite before opening a PR:

```bash
python3 -I -B tools/check_candidate.py
python3 -I -B tools/test_dataset_v4.py
python3 -I -B tests/test_methods_cli.py
python3 -I -B tests/test_conversion_boundaries.py
python3 -I -B tests/test_resource_manifest_audit.py
python3 -I -B tests/test_scene_bundle_split.py
```

5. If your PR modifies, adds, or removes tracked files, ensure `release/FILES.json` is updated so `tools/check_candidate.py` passes cleanly in CI.

## Licensing

By contributing to this repository, you agree that your original code contributions will be licensed under the [MIT License](LICENSE). Third-party code and assets must retain their original licenses and attribution in [THIRD_PARTY.md](THIRD_PARTY.md).
