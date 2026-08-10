# Running GLM 5.2 resident — options and trade-offs

Internal decision note, 2026-08-06. Lives on `gizur-patches` only.

> **Conclusion (revised 2026-08-06, after the capability research): do not buy.**
> GLM 5.2 shows no clear capability advantage over DeepSeek V4 Flash, while spending
> 2.5x the parameters and ~4x the activated compute per token, and the two have the
> same 1M context window. Separately, `ds4-server` and `ds4-agent` **cannot use a
> second machine at all** — multi-machine tensor parallelism is `ds4`-CLI-only — so
> option B would not accelerate any workload we actually run. Two free fixes (the 0731
> checkpoint, and a bigger expert cache) come first.
>
> Caveat on the evidence: the head-to-head numbers below are DeepSeek's own, and no
> independent source scoring both models could be found. The conclusion rests mainly on
> the architecture and the `ds4-server` blocker, which are verified, rather than on the
> benchmark table, which is not.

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

**Both numbers above are suspect, in opposite directions.** The DeepSeek row is measured
on a superseded checkpoint, and the GLM row is measured with a starved expert cache. See
"Two free fixes" below.

## Capability: what the benchmarks say

This is the question the first version of this note left open. It is now answered, and it
removes most of the motivation for spending anything.

Head-to-head. **Every row except the first comes from DeepSeek's own model card**, so it is
a vendor-selected set. See the evidence-quality warning below before relying on it.

| Benchmark                 | GLM 5.2 | DeepSeek V4 Flash 0731 | Winner   |
| ------------------------- | ------- | ---------------------- | -------- |
| Artificial Analysis Index | 51 (?)  | 50                     | contested |
| Terminal-Bench 2.1        | 81.0    | 82.7                   | DeepSeek |
| DeepSWE                   | 46.2    | 54.4                   | DeepSeek |
| NL2Repo                   | 48.9    | 54.2                   | DeepSeek |
| Toolathlon-Verified       | 59.9    | 70.3                   | DeepSeek |
| AutomationBench Public    | 12.9    | 25.1                   | DeepSeek |
| DSBench-FullStack         | 61.8    | 68.7                   | DeepSeek |
| DSBench-Hard              | 54.5    | 59.6                   | DeepSeek |
| Agents' Last Exam         | 23.8    | 25.2                   | DeepSeek |
| GPQA Diamond              | 91.2    | 90.1                   | GLM      |

Reported by only one side, so not comparable:

| Model                  | Reported alone                                                        |
| ---------------------- | --------------------------------------------------------------------- |
| GLM 5.2                | AIME 2026 99.2, HLE 40.5 (54.7 w/ tools), SWE-bench Pro 62.1           |
| DeepSeek V4 Flash 0731 | LiveCodeBench 91.6, Codeforces 3206, SWE-bench Verified 79.0, MMLU-Pro 87.5 |

**How good is this evidence? Weaker than it looks.** Two independent research passes
failed to find *any* third party scoring both models on the same benchmark. LiveCodeBench,
LMArena, Aider, SWE-rebench and OpenCompass were unreachable, 404, or did not list them.
Worse, the one apparently neutral number is contested: one pass read GLM 5.2 at 51 on
Artificial Analysis, a second could not find GLM 5.2 on that site at all. Treat the table
as DeepSeek's marketing until an independent source appears. The maths and reasoning
benchmarks GLM leads on — AIME, HLE — have no DeepSeek counterpart published, so GLM may
well be ahead there and we would not know.

### Architecture, read from the GGUFs we actually run

`just gguf-arch` on gpu1's two files, corroborated against both HuggingFace `config.json`s:

|                          | GLM 5.2 (`glm-dsa`) | DeepSeek V4 Flash (`deepseek4`) |
| ------------------------ | ------------------- | ------------------------------- |
| Blocks (excl. nextn)     | 78 (3 dense)        | 42                              |
| Embedding length         | 6144                | 4096                            |
| Routed experts           | 256                 | 256                             |
| **Experts used / token** | **8**               | **6**                           |
| Shared experts           | 1                   | 1                               |
| Expert FFN width         | 2048                | 2048                            |
| **Context length**       | **1 048 576**       | **1 048 576**                   |
| Attn heads / KV heads    | 64 / 1              | 64 / 1                          |
| Sparse-indexer top-k     | 2048                | 512                             |
| Total parameters         | 753B                | ~304B                           |
| **Active per token**     | **~40B**            | **~10B**                        |

Two things follow, and both matter more than the benchmark table.

**GLM has no context advantage.** Both GGUFs declare a 1 048 576-token context. An earlier
version of this note claimed GLM's differentiator was 1M against DeepSeek's 384K; that 384K
figure came from a hosted-API page, not from the weights, and is wrong for what we run.

**GLM burns about 4x the compute per token for a tie.** The MoE term alone is
9 active experts x 3 x 6144 x 2048 x 75 layers = 25.5B for GLM against
7 x 3 x 4096 x 2048 x ~40 layers = 7.0B for DeepSeek. Exact totals are approximate —
both models use MLA with LoRA-factored attention, which is awkward to count — but the
ratio is robust. This also explains the decode gap mechanically: GLM would be far slower
than DeepSeek even fully resident, quite apart from streaming.

**So the surprise is real.** GLM spends 2.5x the parameters and ~4x the activated compute
and does not clearly win. Scale is not the explanation, and neither is architecture. What
is left is data and post-training — supported by DeepSeek's own preview-to-0731 bump, which
moved Terminal-Bench 20.9 points and DeepSWE 47.1 points for only +13B parameters
(291B to 304B, most of which appears to be the attached speculative-decoding module),
against roughly 2 points from the 5.3x parameter jump from Flash to PRO. DeepSeek's card
makes the same point explicitly: 0731 "outperforms DeepSeek-V4-Pro (Preview) on all
benchmarks despite smaller activated parameter count".

Sources: [GLM 5.2 model card](https://huggingface.co/zai-org/GLM-5.2),
[DeepSeek V4 Flash 0731 model card](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731),
[Artificial Analysis](https://artificialanalysis.ai/models).

**Caveat, unresolved:** every number above is for the BF16 weights. We run both at
IQ2_XXS. No quantitative 2-bit degradation data was found for either model. It does not
differentiate them — both are quantized the same way — but it does mean the absolute
scores are optimistic for both. `gguf-tools/quality-testing/` can measure this locally for
free: it has tracked 100-prompt fixtures for GLM 5.2, Flash **and** PRO, and scores a local
GGUF by NLL against the hosted API's continuations. No results have ever been committed.

## Two free fixes, both untried

Neither costs anything, and both change the numbers this decision is based on.

### 1. gpu1 is running a superseded DeepSeek checkpoint

`gpu1:~/models/` holds `DeepSeek-V4-Flash-IQ2XXS-...-chat-v2-imatrix.gguf` — **no `-0731`
suffix.** Upstream commit `ae504c9` (2026-08-04 12:26) replaced exactly that filename with
the `-0731` variant; our copy was fetched at 10:53, about 1.5 hours earlier.

That is not a cosmetic bump. On DeepSeek's own numbers the 0731 release moves
**Terminal-Bench 2.1 from 61.8 to 82.7**, and it is the 0731 numbers that beat GLM in the
table above. Our entire DeepSeek baseline is measured on the preview.

The fix is `./download_model.sh ds4f-q2` (81 GB, against 505 GB free on gpu1). While there,
`ds4f-dspark` (~6 GB) enables DSpark speculative decoding — and unlike tensor parallelism,
`--dspark`/`--mtp` **are** wired into `ds4-server` and `ds4-agent`, not just the CLI.
DSpark is checkpoint-specific and only works with 0731.

### 2. The GLM expert cache is starved

`SERVING.md` runs GLM with `--ssd-streaming-cache-experts 30GB` and records **83 GB still
free**. Upstream's auto budget is "80% working set minus non-routed weights", far above
30 GB. `ds4_help.c` also notes GLM **demand-fills unless `--ssd-streaming-preload-experts`
is passed explicitly**, so the cache additionally starts cold.

Upstream measures one M5 Max streaming this same GGUF at **4.8 t/s against our 0.49 t/s**.
Some of that 10x is Mac memory bandwidth and a faster SSD, but cache residency is a real
lever we have simply never pulled. Raise it incrementally — overshooting the weight cache
is what cost four power cycles.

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
- **The benchmarks say this is also the more capable option for agent work** — see the
  capability section. And it has not yet been tried at its best: the 0731 checkpoint and
  DSpark are both free and both unapplied.

**Against:** GLM remains impractical for agent runs. Note we give up nothing on context —
both GGUFs are 1M.

**This is the default, and the bar the paid options must clear. Nothing below clears it.**

### B. Second ASUS Ascent GX10, tensor parallel

**Cost: ~48 000 SEK**

- Cheapest path to resident GLM, and ~1/3 the cost of the Mac options.
- Best cost-per-t/s of the paid options (~6 900 SEK per t/s gained).
- Keeps CUDA and the existing toolchain; second box is a full peer install
  (same tree, same commit, its own 211 GB copy of the GGUF), roles are runtime flags.
- GB10's prefill advantage suits long-prompt agent work, where it beats the Macs outright.

**Estimated decode ~7–8 t/s** (16.8 t/s Mac TP figure scaled by the 0.46 decode ratio).
This is an estimate, not a measurement.

**Against — the blocker, found 2026-08-06:**

**`ds4-server` and `ds4-agent` cannot use a second machine at all.** Multi-machine tensor
parallelism is parsed by `ds4_tp_parse_cli_arg()`, and the only caller is `ds4_cli.c`
(line 1816). `ds4_server.c` and `ds4_agent.c` accept just `--cuda-tensor-parallel`, which
splits across GPUs *inside one box*. Pipeline parallelism is the same story:
`ds4_dist_parse_cli_arg()` is called from `ds4_cli.c`, `ds4_bench.c` and `ds4_eval.c` only.
Upstream's README states it plainly: *"Tensor parallel roles are currently exposed by the
`ds4` CLI, not by `ds4-server` or `ds4-agent`."*

So ~48 000 SEK buys resident GLM **on the bare `ds4` CLI only** — no `claude-switch local`
backend, no `ds4-agent` runs, no malware-analysis local-LLM harness. Every workload that motivates the
purchase is precisely the set that cannot use it. This would have to be fixed upstream, or
by us, before the hardware is worth anything.

**Against — the risks already known:**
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
- **The `ds4-server` / `ds4-agent` blocker in option B applies here too.** It is a property
  of ds4's CLI surface, not of the hardware — two Macs would also serve GLM only through
  the bare `ds4` binary.
- ~3x the cost of option B for ~2x the decode.
- **Loses CUDA entirely.** vLLM, SGLang, the distill work do not run on Metal. This is a
  large hidden cost that the t/s numbers hide.
- Worse prefill than GB10, especially at long context.
- Two laptops is an awkward shape for a permanently-cabled pair.

### D. Single Mac Studio with enough memory — **NO LONGER POSSIBLE**

**Ruled out 2026-03. Apple withdrew every high-memory Mac Studio configuration.**

This would have been the lowest-risk option: GLM fully resident on one machine, no tensor
parallelism, no RDMA, no unvalidated code path, no second box. It is no longer purchasable.

Apple removed the 512 GB M3 Ultra option (previously $9 499) from the store between
4 and 6 March 2026 with no announcement, then removed the 256 GB option as well.
**96 GB is now the only Mac Studio memory configuration** — not enough for GLM even
streamed comfortably, let alone resident. Reported cause is the global DRAM shortage
driven by AI server demand.

Sources: [9to5Mac](https://9to5mac.com/2026/03/05/apple-no-longer-offers-m3-ultra-mac-studio-with-original-highest-ram-configuration/),
[VideoCardz](https://videocardz.com/newz/apple-removes-high-memory-mac-studio-m3-ultra-options-96gb-is-now-the-only-configuration),
[Cult of Mac](https://www.cultofmac.com/news/apple-quietly-kills-512gb-m3-ultra-mac-studio-option).

**This matters beyond option D.** The same DRAM shortage pushed NVIDIA to raise DGX Spark
MSRP from $3 999 to $4 699 in February 2026. High-memory machines are becoming scarcer and
more expensive across vendors, which cuts against option E (wait) and argues for checking
that the 128 GB M5 Max in option C is still configurable before relying on it.

### E. Wait

**Cost: 0**

- GB10 memory prices are elevated (NVIDIA raised Spark MSRP $3 999 → $4 699 on supply
  constraints), so hardware may get cheaper or better.
- If antirez merges PR #717 and someone else does CUDA TP, option B's risk drops sharply.
- A smaller or better-quantised GLM could appear and change the arithmetic entirely.

## Cost summary

| Option                   | Net cost (SEK) | Decode            | CUDA kept | Works in server/agent? | Confidence               |
| ------------------------ | -------------- | ----------------- | --------- | ---------------------- | ------------------------ |
| A. Do nothing            | **0**          | 20 t/s (DeepSeek) | yes       | **yes**                | measured                 |
| B. Second GX10           | ~48 000        | ~7–8 t/s          | yes       | **no — CLI only**      | estimated                |
| C. Two M5 Max            | ~135 000       | 16.8 t/s          | **no**    | **no — CLI only**      | measured upstream        |
| D. Mac Studio 512 GB     | —              | —                 | —         | —                      | withdrawn by Apple 2026-03 |
| E. Wait                  | 0              | —                 | yes       | —                      | —                        |

## Recommendation

**Do not spend.** The case for buying rested on GLM being materially better than DeepSeek,
and it is not — the two are a tie on general capability and DeepSeek wins agentic and
tool-use. Even if GLM *were* better, options B and C cannot deliver it to `ds4-server` or
`ds4-agent`, which is where the work happens.

Three free steps, in this order:

1. **Install the 0731 DeepSeek checkpoint and DSpark** (`./download_model.sh ds4f-q2` and
   `ds4f-dspark`). Largest capability gain available, costs a download, and re-baselines
   option A on the model the benchmarks actually describe.
2. **Raise the GLM expert cache** toward the 83 GB of measured headroom, and try
   `--ssd-streaming-preload-experts`. Incrementally — mind `DS4_CUDA_WEIGHT_CACHE_LIMIT_GB`.
   If this gets GLM to a few t/s, the "GLM is impractical" premise weakens without spending.
3. **Score the IQ2_XXS damage locally** with `gguf-tools/quality-testing/` against the
   tracked `glm52-openrouter-100` and `flash` fixtures. Free, and it is the one number
   nobody publishes.

Only if all three land and GLM still proves necessary does hardware come back on the table
— and then the first question is no longer "which box" but "can `ds4-server` drive two
machines at all".

Option C only made sense at US list prices excluding VAT; at Swedish prices it is not
close. Option D — the one that would have removed all the distributed-systems risk — no
longer exists, because Apple withdrew every Mac Studio memory configuration above 96 GB.

## Open questions

- **Would upstream accept multi-machine TP in `ds4-server`/`ds4-agent`?** This now gates
  options B and C entirely, and outranks every question below.
- Has ds4 tensor parallelism ever run on CUDA/Linux? (also blocks option B)
- Do IQ2_XXS routed experts need ownership-aware TP kernels? (likely yes — same work as #717)
- Does RoCE over ConnectX-7 satisfy ds4's RDMA expectations, or does it fall back to TCP?
- Is the 128 GB M5 Max still configurable, given Apple is culling high-memory options?
- How much does IQ2_XXS cost each model against its BF16 benchmark scores? (measurable
  locally, see step 3)
- ~~What does GLM 5.2 give us that DeepSeek V4 Flash does not?~~ **Answered 2026-08-06: on
  the available evidence, nothing we can demonstrate.** Not context — both GGUFs are 1M.
  Not efficiency — GLM costs ~4x the activated compute. Possibly maths and hard reasoning,
  where GLM reports AIME 2026 99.2 and HLE 40.5 and DeepSeek publishes no counterpart; that
  remains the one place an advantage could still be hiding.
