# Engine probes: vLLM and llama.cpp

Why these exist, what they measure, and what each one costs. Nothing here runs by itself:
each probe is a separate, explicit launch on free credit only, with billed cost at zero.

## The measurement we are comparing against

The transformers probe (`clipper.books.profile_probe`) ran on 2x L4 at commit 96fc24a5 and
reported, for Qwen3.6-35B-A3B-FP8:

| Measurement | Value |
| --- | --- |
| Timed decode, 256 tokens | 6.93 tok/s (36.95 s) |
| Baseline decode | 143.3 ms/token (6.98 tok/s) |
| Kernel launches per step | 8,871.7 (106,460 in 12 steps) |
| CPU time per step | 155.4 ms |
| CUDA time per step | 59.3 ms |
| Device busy fraction | 0.158 |
| Expert backend | `grouped_mm`, already the fastest of the three |
| Variants, 64-token decode | eager 2.30 tok/s, batched_mm 6.03 tok/s, grouped_mm 6.98 tok/s |

The step is launch-bound: the CPU spends 2.6x longer issuing work than the GPU spends doing
it, and the GPU sits idle about 84% of the time. No profile setting fixes that. The engine
probes answer whether a different engine does.

## vLLM probe

Code: `clipper.books.vllm_probe`. Same made-up sentence, same decode lengths, same two L4s.

- Image: the published `vllm/vllm-openai:v0.34.0` image pulled from the registry (its own torch,
  CUDA kernels and vLLM), with the entrypoint cleared so Modal can run its own interpreter. A
  pip build of vLLM plus the 35 GB checkpoint cannot finish inside the client window this
  environment gives a launcher, so the weights are downloaded at container start instead of
  baked, and the image's site-packages are added to `sys.path` at import time, because Modal's
  interpreter does not see them on its own.
- Runtime: network allowed only for the checkpoint download, tensor parallel 2,
  `language_model_only` so the vision encoder is not loaded, `max_model_len` 8192 for a probe,
  greedy sampling, `ignore_eos` so the token counts are exact.
- Reports: vLLM and torch versions, load seconds, 24-token warmup, 64-token decode,
  256-token timed decode, peak GiB per GPU, and the same text digest shape as the
  transformers probe.
- Launch: `--execute --detach` writes a call id next to the journal root; `--collect <id>`
  fetches the result later. A non-detached probe dies with its client, which is what killed
  every earlier attempt.
- Plumbing first: `--cpu-check --execute` runs the same image on 2 CPU cores and 4 GB, imports
  `torch` and `vllm`, and returns their versions. It answers "does this image work under
  Modal's interpreter" for a few cents instead of a GPU launch.

Risks, stated before spending:

1. L4 (SM89) is not in vLLM's verified hardware list for this model. The FP8 MoE kernels may
   fall back to a slower path or refuse to load; that outcome is itself the answer.
2. The image pull and the 35 GB weights download are the expensive part, in both wall time
   and free credit. A failed pull still consumes container start time.
3. This checkpoint needs `trust_remote_code`. That runs the model repo's code inside a
   network-blocked container with no credentials, which is why it is acceptable at all, but
   it is a difference from the pinned stack, which does not use it.

### What the first real run showed (2026-12-04, 01:41)

The probe reached the model and stopped there: vLLM reported
`Model architectures ['Qwen3_5MoeForConditionalGeneration'] failed to be inspected`, and its
own pydantic error could not be serialised back to the client, so the cause was not visible.
No tokens were produced, so there is still no vLLM tokens-per-second number.

The CPU import check then narrowed it down without a GPU: vLLM 0.34.0 does ship that
architecture, the checkpoint declares exactly it, the model class imports cleanly, and the
image's `transformers` 5.22.2 and `torch` 2.14.0 satisfy vLLM's own pins. So the failure is
inside vLLM's inspection step on the GPU, not a missing model and not the container plumbing.

The probe now catches the load and returns the traceback as a string (`PROBE_LOAD_FAILED`),
so a failed run names its own cause instead of losing it in serialisation.

### Root cause of that failure (found 2026-12-04, 02:13, CPU only)

vLLM inspects a model architecture by running a subprocess,
`python -m vllm.model_executor.models.registry`, and raises its generic "failed to be
inspected" over whatever that subprocess did. The subprocess is a fresh interpreter, so it
only sees what the environment gives it, and in this container it could not import `vllm` at
all: `ModuleNotFoundError: No module named 'vllm'`. The architecture was never the problem.

The fix is in `_ensure_image_packages`: the image's site-packages go into `PYTHONPATH` as
well as `sys.path`, so child processes inherit them. Verified without a GPU on the same
image - `EngineArgs(...).create_model_config()` for this checkpoint, the exact call that
failed on the GPU, now returns `model_config: ok`.

No GPU run has confirmed the decode numbers since. Modal work on the `mahmoud-bayoumi-mm`
workspace stopped on 2026-12-04 at 03:07 at the owner's instruction, so the next launch
needs his go-ahead, not just a green check.

## llama.cpp probe

This one is not a drop-in comparison, and the plan says so up front.

- llama.cpp does not load FP8 safetensors. It needs a GGUF conversion, and the practical
  path is converting to `Q4_K_M` or `Q8_0`, which is a different quantization from the FP8
  checkpoint. A win or loss against the transformers FP8 number would therefore mix engine
  effect with quantization effect, and could not be read as "llama.cpp is faster".
- A like-for-like attempt would be Q8_0, which is roughly 37 GB for 35B parameters and still
  not FP8. The conversion runs on CPU and needs disk for both the source snapshot and the
  GGUF.
- What a llama.cpp probe can honestly answer: does a CPU/GPU hybrid or a smaller-quant GGUF
  produce usable tokens per second on the hardware we already have, at a quality cost the
  human review step can judge? That is a product question, not an engine benchmark.
- Cost: one conversion job (CPU only, no GPU, cheap) plus one GPU probe with the same
  measurement shape. The conversion is the part that cannot be done inside the network-blocked
  pinned image.

## Guard rails for both

- Free credit only. If billed cost moves off $0.00, stop the app immediately and report.
- Detached launch, so a probe outlives the client that started it, with a journal marker that
  refuses a second start of the same plan.
- One launch at a time; no probe runs while another probe holds the two L4s.
- The probe prompt is a made-up public sentence. No book text, no private packet, no private
  artifact leaves the volume.
- A probe result qualifies the engine, never the chapter pipeline: `narrative_complete` and
  the human review pause are untouched by anything measured here.
