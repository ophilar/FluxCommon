#!/bin/sh
# Build source-independent installable artifacts and verify offline installation.
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export npm_config_cache="$tmp/npm-cache"
export SOURCE_DATE_EPOCH=315532800
mkdir "$tmp/artifacts" "$tmp/js" "$tmp/python"

(
  cd "$root/packages/firebase-config"
  npm test
  npm pack --pack-destination "$tmp/artifacts"
)
(
  cd "$root/packages/optimization"
  npm test
  npm pack --pack-destination "$tmp/artifacts"
)
(
  cd "$tmp/js"
  npm install --offline --ignore-scripts --no-audit --no-fund --no-package-lock ../artifacts/*.tgz
  node --input-type=module -e 'import {inspectFirebaseIdentity} from "@fluxcommon/firebase-config"; if (inspectFirebaseIdentity({}).missing.length !== 6) process.exit(1);'
  node --input-type=module -e 'import {decideOptimizationStopping} from "@fluxcommon/optimization"; if (decideOptimizationStopping({catalogueSize: 1, resolvedCount: 1, searchTimedOut: false, noProbeFitsRemainingBudget: false}).reason !== "catalogue-exhausted") process.exit(1);'
)

python -m pip wheel --no-build-isolation --no-deps --no-index "$root/packages/run-provenance" --wheel-dir "$tmp/artifacts"
python -m pip wheel --no-build-isolation --no-deps --no-index "$root/packages/ml-experiments" --wheel-dir "$tmp/artifacts"
python -m pip wheel --no-build-isolation --no-deps --no-index "$root/packages/optimization" --wheel-dir "$tmp/artifacts"
python -m pip wheel --no-build-isolation --no-deps --no-index "$root/packages/certified-arithmetic" --wheel-dir "$tmp/artifacts"
python -m pip install --no-deps --no-index --target "$tmp/python" "$tmp/artifacts"/*.whl
(
  cd "$tmp"
  PYTHONPATH="$tmp/python" python -m unittest discover -s "$root/packages/run-provenance/tests" -v
  PYTHONPATH="$tmp/python" python -m unittest discover -s "$root/packages/ml-experiments/tests" -v
  PYTHONPATH="$tmp/python" python -m unittest discover -s "$root/packages/optimization/python-tests" -v
  PYTHONPATH="$tmp/python" python -m unittest discover -s "$root/packages/certified-arithmetic/tests" -v
)

mkdir -p "$root/dist"
cp "$tmp/artifacts/"* "$root/dist/"
