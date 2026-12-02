# Known issues

- The combined native wheel profile has been pinned and still needs driver and runtime qualification.
- Two-device acceptance requires two available GPUs checked immediately before use.
- The support matrix does not yet include sequence packing, Ulysses, quantized KV, CUDA graphs, chunked prefill, prefix caching, tensor parallelism beyond one or pipeline parallelism.

- HF recurrent generation supports greedy decoding and sampling with either no cache or the logical dynamic cache. Static/offloaded cache, beam search, speculative decoding and compile paths have no acceptance tests. Discard HF caches after any weight update.
