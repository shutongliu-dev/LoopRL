# Known issues

- vLLM 0.28.0 is the validated native profile. Runtime qualification of the vLLM 0.24.0 candidate is pending.
- The support matrix does not yet include sequence packing, Ulysses, quantized KV, CUDA graphs, chunked prefill, prefix caching, tensor parallelism beyond one or pipeline parallelism.

- HF recurrent generation supports greedy decoding and sampling with either no cache or the logical dynamic cache. Static/offloaded cache, beam search, speculative decoding and compile paths have no acceptance tests. Discard HF caches after any weight update.


- Synchronous GRPO has been tested on a synthetic tiny fixture. Research-scale model performance and training quality are outside that verification.
- veRL's MFU calculator does not recognize the LoopRL model type. Treat its MFU output as unavailable.
- In the expanded BF16 single-pass probe on Transformers 5.22.1, decode top-1 agreement with HF measured 97.84% against the 98% gate. Numerical log-prob and KL tolerances passed. The measured damped two-pass rollout on the validated GRPO profile passed the ranking gate.
