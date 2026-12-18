# Contributing to certk

Thank you for helping. certk has one rule that every change must keep: every selection returns the exact k highest-scoring
causal keys of the active score rule. A change that makes indexing faster but misses a true top-k key for one query is a bug.

## Development setup

```bash
git clone https://github.com/hpdic/certk_release.git && cd certk_release
python -m pip install -e ".[dev]"
pre-commit install
```

A GPU of compute capability 8.0 or newer is needed for the CUDA exactness tests (`pytest -m gpu` or
`python tests/test_certk.py 0`), which check prefill, paged decode, and single-pass Hopper MQA fusion against dense
reference scoring; `pytest -m "not gpu"` (or `python tests/test_api.py`) runs the CPU checks that need no GPU.

## Making a change

1. Open an issue first for anything beyond a small fix, so that the design can be agreed on before the code.
2. Keep the exactness tests in `tests/` green, and add a test that would fail without your change.
3. A change to the exclusion certificate (`src/cuda/certk.cu` or `src/cuda/mqa_topk_fused.cu`) must explain in its
   comments why every excluded key still cannot belong to the top-k; reviews of such changes check that argument first.
4. Add an entry under `[Unreleased]` in `CHANGELOG.md`.
5. Every source file starts with the copyright and license header of the existing files.

## Sign your commits (DCO)

certk uses the [Developer Certificate of Origin](https://developercertificate.org/). Sign every commit with
`git commit -s`, which adds a line `Signed-off-by: Your Name <your@email>` and certifies that you have the right to
submit the change under the Apache License 2.0.

## Pull requests

- One topic per pull request, with a description of what changed and how it was tested (exactness and speed).
- Performance claims come with the command that measures them and the GPU model they ran on.
- CI must pass: lint and the checks without a GPU.

## Code of conduct

Participation is governed by the [Code of Conduct](CODE_OF_CONDUCT.md).
