# UX Lint

Find UI problems in source, locally rendered pages and screenshots. This standalone MIT distribution includes the source adapters, design rules and image measurements from agent-tools. It works without an account or model API.

## Install and check a build

Use Python 3.12 or later. From a fresh clone run

```sh
python -m pip install '.[visual]'
python -m playwright install chromium
uxlint check --fail-on error index.html
uxlint-screen ./dist/index.html --width 390 --width 1440
uxlint-screen screenshot.png
```

For source alone use `pip install .`. Try `uxlint check --fail-on warn example.html`. The unnamed button triggers a warning and exit 1. Replace it with `<button>Save</button>` and run again. Use `--format sarif` for annotations or `--format json` for tooling. Without a threshold the source command reports findings without failing CI.

## What runs

Source checks use static estimates. Screen checks run a trusted self-contained build with local assets in a fresh Chromium context, measure boxes, contrast and prose and emit JSON. Screenshots use pixel heuristics and cannot recover DOM semantics. An empty findings list does not certify accessibility. Run `uxlint rules` to inspect the source registry. Some rules require richer inputs than HTML.

The public commands exclude account login, interactive popup probes, remote runners, corpus mining, automatic source rewriting and comparison of untrusted build archives. Use a dedicated static build directory without confidential files. Remote resources are blocked. This tool is not a sandbox for untrusted scripts.

## Development

Install the visual extras and pytest. Run `pytest -q`. The CI workflow builds and installs the wheel before running the tests. See LICENSE for attribution.

## Inspecting evidence

Run `uxlint-screen dist/index.html --out artifacts/run-1 --fail-on warning` to save full-page screenshots with numbered issues and a machine-readable findings.json. Numbers restart for each width. The command refuses to overwrite a previous report. Use a new directory outside the build root per run. With an image as input, the marked output is picture.png.

`uxlint run after.json --baseline before.json` compares compatible DOM snapshots in the schema defined in lib/agenttools_uxlint_source/snapshot.py. It does not accept arbitrary browser dumps. For a CI gate, combine `--fail-on warn` with an optional display filter. The filter cannot suppress the exit status.

Use `--pixels` on HTML to include pixel-based warnings for embedded imagery, or `--scale 2` to analyze a 2× screenshot. A missing or unstable page returns 3. When a later width fails, the output folder retains the earlier findings and a failure.json identifying the failed width. The settling window observes measured layout changes for up to five seconds. Content loaded after the quiet window may still be missed.
