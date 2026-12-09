# FluxCommon

Small shared packages for code that multiple projects use with the same behavior.

- [Firebase client identity](packages/firebase-config/): validates required configuration fields without imposing app policy.
- [ML experiment contracts](packages/ml-experiments/): dataset partition integrity, comparable evaluation ranking, and runnable native ML study examples.
- [Certified arithmetic](packages/certified-arithmetic/): bounded serial Arb precision control shared by physical models.
- [Adaptive optimization policy](packages/optimization/): evidence-aware search, Gaussian surrogates and Pareto acquisition with npm and Python access.
- [Scientific run provenance](packages/run-provenance/): records external process invocations and outcomes without running the solver.

This is a release candidate. No distribution license has been selected. The packaging workflow builds and tests npm and Python artifacts but does not publish to any registry.

To reproduce locally with Node.js 24, Python 3.12, and pip:

```sh
python -m pip --isolated install --force-reinstall --index-url https://pypi.org/simple -r tools/build-requirements.txt
python -m pip install --require-hashes --only-binary=:all: -r packages/certified-arithmetic/locks/linux-abi3.txt
sh tools/build-packages.sh
```

Only certified arithmetic requires Python-FLINT; the other packages retain their existing dependency contracts. The output directory is `dist`.

## Dependency admission and upstream reuse

Use the existing package manager and native libraries; keep optional integrations separate. Before approving a dependency or updating a lock, resolve the complete dependency graph for the target Python/platform, check current security advisories (including transitive dependencies and build tools), verify release identity and hashes against the intended upstream and review its license. Hashes establish artifact identity, not absence of vulnerabilities. Prefer authenticated release provenance; if unavailable, establish identity through reviewed upstream evidence before approval. Run relevant behavior, resource and installation regressions before adoption. Reject unresolved vulnerabilities and unverified dependency sources; no automatic exceptions or unreviewed fallback to another package index. Recheck approved locks when advisory data or dependencies change.

The existing build requirements enforce wheel-only SHA-256 verification using pip itself. The three existing versions were retained; the published hashes are pinned, not a completed vulnerability or independent attestation audit. Packaging must use the approved build environment rather than arbitrary installed tooling. Before building, audit the build requirements with an independently provisioned, pinned and reviewed pip-audit tool: `pip-audit --strict --require-hashes -r tools/build-requirements.txt`. See the [ML operator guide](packages/ml-experiments/) for resolving and auditing optional experiment dependencies. Automated advisory admission and a connected full scan remain to be qualified.

Reuse or modify upstream source under its actual license: preserve required copyright, notices and source obligations, record upstream revision and local modifications, and avoid duplicating runtime implementations. Use upstream APIs/extensions before copying; contribute general improvements where practical. FluxCommon's own distribution license is still undecided. Exercise/company data and private source stay outside the public distribution.

## Repository boundary

Keep this repository application-independent. Only reusable implementations, generic tests, synthetic examples and package documentation belong here. Consumer names, repository references, deployment paths, configurations, production data, model artifacts and application-specific integration workflows belong in their owning repositories. Review contributions for this boundary before publication.
