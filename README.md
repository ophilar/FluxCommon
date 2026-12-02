# FluxCommon

Small shared packages for code that multiple projects use with the same behavior.

- [Firebase client identity](packages/firebase-config/): validates required configuration fields without imposing app policy.
- [Scientific run provenance](packages/run-provenance/): records external process invocations and outcomes without running the solver.

This is a release candidate. No distribution license has been selected. The packaging workflow builds and tests npm and Python artifacts but does not publish to any registry.

To reproduce locally with Node.js 24, Python 3.12, and pip:

```sh
python -m pip install -r tools/build-requirements.txt
sh tools/build-packages.sh
```

The packages have no runtime dependencies. The output directory is `dist`.
