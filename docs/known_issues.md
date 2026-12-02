# Known issues

- The combined native wheel profile has been pinned and still needs driver and runtime qualification.
- Two-device acceptance requires two available GPUs checked immediately before use.
- The support matrix does not yet include sequence packing, Ulysses, quantized KV, CUDA graphs, chunked prefill, prefix caching, tensor parallelism beyond one or pipeline parallelism.

- HF recurrent generation supports greedy decoding and sampling with either no cache or the logical dynamic cache. Static/offloaded cache, beam search, speculative decoding and compile paths have no acceptance tests. Discard HF caches after any weight update.


- The two-GPU learner verifier is implemented and awaits two available H100s. The tested single-GPU path uses the actual veRL engine, while Ray controller, grouped data through actor workers, and rollout synchronization remain unverified. The M2 synthetic token objective checks the learner. End-to-end GRPO updates require the M4 rollout and synchronization gates.
