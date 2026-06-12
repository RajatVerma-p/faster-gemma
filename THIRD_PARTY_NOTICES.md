# Third-Party Notices

This project is licensed under the GNU General Public License v3.0 (see `LICENSE`).
It does **not** bundle or redistribute any third-party code; the dependencies below
are imported at runtime and installed separately (see `requirements.txt`). They are
listed here for attribution and license transparency. Each remains under its own
license, held by its respective copyright owners.

The GPLv3 is compatible with the permissive licenses (Apache-2.0, BSD-3-Clause, MIT,
MPL-2.0) of all dependencies listed below when they are used as separate, unmodified
libraries.

## Runtime dependencies

| Package | Version (tested) | License | Project |
|---|---|---|---|
| PyTorch (`torch`) | 2.9.1 | BSD-3-Clause | https://github.com/pytorch/pytorch |
| Transformers | 5.11.0 | Apache-2.0 | https://github.com/huggingface/transformers |
| Accelerate | 1.10.0 | Apache-2.0 | https://github.com/huggingface/accelerate |
| Safetensors | 0.6.2 | Apache-2.0 | https://github.com/huggingface/safetensors |
| huggingface_hub | 1.18.0 | Apache-2.0 | https://github.com/huggingface/huggingface_hub |
| NumPy | 2.1.2 | BSD-3-Clause | https://github.com/numpy/numpy |
| Triton | 3.5.1 | MIT | https://github.com/triton-lang/triton |

## Test / development dependencies

| Package | Version (tested) | License | Project |
|---|---|---|---|
| pytest | 8.4.1 | MIT | https://github.com/pytest-dev/pytest |
| Hypothesis | 6.131.21 | MPL-2.0 | https://github.com/HypothesisWorks/hypothesis |

## Models

This code is built to run Google's Gemma family of models (e.g. `google/gemma-4-26B-A4B-it`).
The model weights are **not** included in this repository and are governed by the
[Gemma Terms of Use](https://ai.google.dev/gemma/terms), not by this project's license.
The code reuses HuggingFace Transformers' Gemma model implementation (Apache-2.0) for the
non-expert compute path.

## Full license texts

The full text of each license is available from the linked project repositories and at:

- Apache-2.0: https://www.apache.org/licenses/LICENSE-2.0
- BSD-3-Clause: https://opensource.org/license/bsd-3-clause
- MIT: https://opensource.org/license/mit
- MPL-2.0: https://www.mozilla.org/en-US/MPL/2.0/
