# Compatibility

| Dependency | Reference and source audit | Native combined candidate |
| --- | --- | --- |
| PyTorch | 2.9.1+cu128, tag commit d38164a545b4a4e4e0cf73ce67173f70574890b6 | 2.11.0, 70d99e998b4955e0049d13a98d77ae1b14db1f45 |
| Transformers | 5.6.2, aa935fb53dc38b56f10cc86b3a74354c2e99412f | 5.9.0, 0a2757da521a7a49b8143d9e0c938f08747d682e |
| veRL | 0.9.1, 1876b06d0a3e4e71e06230be10af14492ca8a75b | 0.9.1 |
| vLLM | Source audit only | 0.24.0, ee0da84ab9e04ac7610e28580af62c365e898389 |
| Python and accelerator libraries | Python 3.10.12, CUDA 12.8, NCCL 2.27.5 | Determine with the native wheel and driver qualification |

The native candidate follows [veRL's vLLM dependency extra and CUDA constraints](https://github.com/verl-project/verl/blob/v0.9.1/pyproject.toml#L89). A working veRL-only install does not establish that these combined wheels or vLLM kernels run on the server. The runtime qualification must run imports, report actual driver/runtime versions and pass a real Paged KV test before adding support.

LoopRL uses Apache-2.0. [veRL](https://github.com/verl-project/verl/blob/v0.9.1/LICENSE), [vLLM](https://github.com/vllm-project/vllm/blob/v0.24.0/LICENSE) and [Transformers](https://github.com/huggingface/transformers/blob/v5.6.2/LICENSE) use Apache-2.0. [PyTorch](https://github.com/pytorch/pytorch/blob/v2.9.1/LICENSE) uses BSD-style terms and includes bundled notices. Preserve source-file notices for adapted code and maintain the applicable license/notice files on redistribution. No framework binaries or model weights are shipped by this project.



The tested reference CUDA environment is recorded in [learner-cu128.txt](../requirements/learner-cu128.txt) and installed using the [learner runbook](learner.md). The freeze excludes the two editable packages and replaces the local wheel URL with the matching official CUDA 12.8 version.

## Validated native profile

The tiny native rollout and synchronous GRPO tests passed on two H100s running Python 3.11, PyTorch 2.13.0+cu130, Transformers 5.9.0, veRL 0.9.1, Ray 2.55.1 and vLLM 0.28.0. The environment passed `pip check`. The vLLM 0.24.0 candidate in the table remains a separate qualification. Use the tested native profile for the [rollout checks](rollout.md).

## Research CPU profile

The tested local development profile uses Windows x64, Python 3.13.1, PyTorch 2.12.1 CPU and Transformers 5.6.2. Install the matching CPU wheel and the [locked research dependencies](../requirements/research-cpu-py313-win.txt) in an isolated environment. Use `python -m pip install -e . --no-deps` with this lock. The optional `hf` extra retains the separate learner reference PyTorch pin.
