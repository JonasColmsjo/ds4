# Running GLM 5.2 resident — options and trade-offs

Internal decision note, 2026-08-06. Lives on `gizur-patches` only.

## Where we are today

GLM 5.2 **works** on gpu1 (ASUS Ascent GX10, GB10, 128 GB unified) but only via SSD
streaming, which is disk-bound:

| Model on gpu1 | Size | Decode | Notes |
|---|---|---|---|
| DeepSeek V4 Flash q2, **resident** | 87 GB | **~20 t/s** | works today, nothing to buy |
| GLM 5.2 IQ2_XXS, streaming | 211 GB | **0.49 t/s** | needs our CUDA fixes (PR #717) |
| GLM 5.2 Q2_K, streaming | 262 GB | 0.25 t/s | superseded by IQ2_XXS |

All measured on our hardware. Streaming reads experts from NVMe every token at a
sustained ~3 GB/s, which is why decode is ~40x slower than resident.

**A 22 KB analysis report takes ~7 hours at 0.49 t/s.** That is the practical problem.

## The constraint

Measured from the IQ2_XXS GGUF (`scripts/` one-off, `gguf` reader):

| | GiB |
|---|---|
| Routed experts (splittable across machines) | 177.0 |
| Replicated (dense, attention, shared expert, embedding, output) | 19.6 |
| **Total** | **196.6** |

One GB10 has ~113 GiB usable. So GLM cannot be resident on one box — it is 84 GiB short.
With 2-way tensor parallelism each machine holds `177/2 + 19.6 = 108.1 GiB`, which fits
with roughly 5 GiB spare for KV and scratch. **Tight but viable.**

Note this only works because IQ2_XXS runs at all, which needed the CUDA work in PR #717.
The Q2_K build would need ~133 GiB per machine and would not fit.

## Hardware comparison

Same model, from upstream's benchmark tables (`README.md`, DeepSeek V4 Flash q2):

| ctx | M5 Max prefill | GB10 prefill | M5 Max decode | GB10 decode |
|---|---|---|---|---|
| 2048 | 790 t/s | **826 t/s** | **39.4 t/s** | 18.1 t/s |
| 65536 | 398 t/s | **823 t/s** | **27.6 t/s** | 13.8 t/s |

- **GB10 wins prefill**, decisively at long context (2.1x at 64k — it barely degrades).
- **M5 Max wins decode by ~2.2x.**

That ratio is memory bandwidth, not architecture generation: **M5 Max 614 GB/s vs GB10
~273 GB/s = 2.25x**, matching the decode gap almost exactly. Decode is bandwidth-bound,
so *no software work will close it*. Prefill is compute-bound, where Blackwell wins.

Both are current-generation parts optimised for different things. "Newer" is the wrong
axis; bandwidth-per-krona for decode and compute-per-krona for prefill are the right ones.

## Options

### A. Do nothing — use DeepSeek, keep GLM for occasional use

**Cost: 0**

- DeepSeek q2 resident at **~20 t/s today** is faster than *every* GLM option below,
  including two Macs at 16.8 t/s.
- Keeps CUDA, which gpu1 also uses for `micromamba-vllm-k3`, the SGLang proxy behind
  `claude-switch local`, and the distillation work.
- GLM stays available at 0.49 t/s for things that specifically need it.

**Against:** GLM remains impractical for agent runs.

**This is the default, and the bar the paid options must clear.** We have not yet
demonstrated that GLM gives us anything DeepSeek does not.

### B. Second ASUS Ascent GX10, tensor parallel

**Cost: ~48 000 SEK**

- Cheapest path to resident GLM, and ~1/3 the cost of the Mac options.
- Best cost-per-t/s of the paid options (~6 900 SEK per t/s gained).
- Keeps CUDA and the existing toolchain; second box is a full peer install
  (same tree, same commit, its own 211 GB copy of the GGUF), roles are runtime flags.
- GB10's prefill advantage suits long-prompt agent work, where it beats the Macs outright.

**Estimated decode ~7–8 t/s** (16.8 t/s Mac TP figure scaled by the 0.46 decode ratio).
This is an estimate, not a measurement.

**Against — and this is the real risk:**
- ds4's two-machine TP is documented and measured **only for Thunderbolt-connected Macs**.
  RoCE over the ConnectX-7 QSFP ports is unexercised. gpu1's port is currently unpopulated
  (`cx7-pcie-hotplug: Cable removal`).
- `glm_graph_routed_moe_one_dispatch` **rejects TP split for anything but Q2_K experts**,
  so IQ2_XXS TP likely needs ownership-aware kernels — the same class of work as PR #717.
- ~5 GiB headroom per machine is thin; context growth could push it over.
- The 24 KB GLM gate vector is split into two ordered RDMA messages tuned for Thunderbolt;
  that ordering is untested on RoCE.

### C. Sell the GX10, buy two MacBook Pro M5 Max 128 GB

**Cost: ~180 000 SEK gross, ~135 000 SEK net after resale**

- **16.8 t/s decode — measured by upstream on this exact model**, not estimated. The only
  option with a real number behind it.
- The validated configuration: Thunderbolt 5 RDMA is what ds4's TP was built and tested on.

**Against:**
- ~3x the cost of option B for ~2x the decode.
- **Loses CUDA entirely.** vLLM, SGLang, the distill work do not run on Metal. This is a
  large hidden cost that the t/s numbers hide.
- Worse prefill than GB10, especially at long context.
- Two laptops is an awkward shape for a permanently-cabled pair.

### D. Single Mac Studio M3 Ultra, 512 GB unified

**Cost: needs a real quote — likely 120 000–150 000 SEK, unverified**

- **Fully resident on one machine.** No tensor parallelism, no RDMA, no unvalidated code
  path, no second box to maintain. By far the lowest technical risk.
- Upstream benchmarks M3 Ultra 512 GB directly (DeepSeek q2: 84 t/s prefill short,
  36.9 t/s decode), so it is a supported configuration.

**Against:**
- Most expensive, and loses CUDA like option C.
- M3 Ultra is a generation behind M5 Max on single-thread and bandwidth.
- Pricing unconfirmed: web results conflate 512 GB *storage* with 512 GB *memory*.
  **Get a quote before taking this seriously.**

### E. Wait

**Cost: 0**

- GB10 memory prices are elevated (NVIDIA raised Spark MSRP $3 999 → $4 699 on supply
  constraints), so hardware may get cheaper or better.
- If antirez merges PR #717 and someone else does CUDA TP, option B's risk drops sharply.
- A smaller or better-quantised GLM could appear and change the arithmetic entirely.

## Cost summary

| Option | Net cost (SEK) | Decode | CUDA kept | Confidence |
|---|---|---|---|---|
| A. Do nothing | **0** | 20 t/s (DeepSeek) | yes | measured |
| B. Second GX10 | **~48 000** | ~7–8 t/s | yes | **estimated** |
| C. Two M5 Max | ~135 000 | 16.8 t/s | **no** | measured upstream |
| D. Mac Studio 512 GB | ~120–150 000? | ~30+ t/s? | **no** | **unverified** |
| E. Wait | 0 | — | yes | — |

## Recommendation

**Do not spend yet.** Two free steps first, in this order:

1. **Run a real workload on DeepSeek resident** (an edrkit-style analysis at ~20 t/s).
   If DeepSeek does the job, every option above is moot. This is the cheapest and most
   informative experiment available, and it has not been done.
2. **Ask antirez on PR #717 whether two-machine TP has ever run on CUDA.** Free, and it
   collapses most of option B's risk either way.

If GLM proves genuinely necessary *and* CUDA TP is viable, **option B (second GX10) is the
clear choice** — a third of the cost of the alternatives, best cost-per-t/s, keeps CUDA,
and its prefill advantage suits long-prompt agent work.

Option C only made sense at US list prices excluding VAT; at Swedish prices it is not
close. Option D is worth a quote purely because it removes all the distributed-systems
risk, but it is the most expensive way to solve this.

## Open questions

- Has ds4 tensor parallelism ever run on CUDA/Linux? (blocks option B)
- Do IQ2_XXS routed experts need ownership-aware TP kernels? (likely yes — same work as #717)
- Does RoCE over ConnectX-7 satisfy ds4's RDMA expectations, or does it fall back to TCP?
- What does a Mac Studio M3 Ultra 512 GB actually cost in Sweden?
- **What does GLM 5.2 give us that DeepSeek V4 Flash does not?** Unanswered, and it
  determines whether any of this matters.
