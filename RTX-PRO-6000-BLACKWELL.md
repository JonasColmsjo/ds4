# RTX PRO 6000 Blackwell and `ds4`

Last updated: 2026-08-10

This note answers a narrower question than the general hardware notes:

> If the GPU is **RTX PRO 6000 Blackwell**, does `ds4` run on it, and is it a
> better target than the GB10 in gpu1?

Short answer:

- **Yes**, `ds4` has repo-local evidence of running on the RTX PRO 6000
  Blackwell.
- **Yes**, it is a more promising throughput target than gpu1's GB10.
- **No**, the old "you probably need two" conclusion does **not** apply in the
  same way it does to 48 GB cards such as RTX 6000 Ada.
- For **DeepSeek V4 Flash q2 resident serving**, **one 96 GB Blackwell card is
  plausible enough to test seriously**.
- For more headroom, more sessions, or q4-class layouts, **two 96 GB Blackwell
  cards in one host** is the serious configuration.

## What is actually measured in this repo

There is one concrete repo-local performance note for this card in
[`cuda/mmq/VENDOR.md`](./cuda/mmq/VENDOR.md):

- **Host GPU**: `PRO 6000 Blackwell (sm_120)`
- **CUDA**: `13.0`
- **Model**: `DeepSeek V4 Flash IQ2_XXS` GGUF (`86.7 GB`)
- **Workload**: frontier sweep over `2k-16k` context

Recorded results:

- **Baseline prefill**: about `358-373 tok/s`
- **MMQ prefill**: about `1001-1041 tok/s`
- **Prefill speedup**: about **`2.80x`**
- **Generation**: about `37-40 tok/s`, within roughly `2.5%` of baseline

So the repo does contain evidence of an actual PRO 6000 Blackwell benchmark,
not just build support or speculation. What it does **not** yet contain is a
top-level serving/residency benchmark for our exact `ds4-server` deployment
shape.

## What upstream `ds4` says

The upstream README states:

- `ds4f-q2` is the recommended DeepSeek Flash quant for **96/128 GB RAM
  machines**.
- Blackwell CUDA devices support the MXFP4 path with native FP4 matrix
  instructions.
- CUDA multi-GPU support for DeepSeek Flash uses `--cuda-tensor-parallel`.
- This mode is **within one box**, not across hosts.
- On **48 GB** cards, the useful measured configurations are:
  - **q2 on four cards**
  - **q4 on eight cards**
  - and upstream explicitly says **two cards do not have enough memory** for
    these Flash models on that class of card.

This is the key distinction:

- the "two cards are not enough" statement is about the **48 GB class**
  (`L40S`, `RTX 6000 Ada`), not the **96 GB Blackwell** class.

## Relevant NVIDIA specs

For the **RTX PRO 6000 Blackwell Workstation Edition**, NVIDIA publishes:

- **96 GB GDDR7 ECC**
- **1792 GB/s memory bandwidth**
- **600 W max power**
- Blackwell architecture / fifth-generation Tensor Cores

That is a very different class of device from:

- **RTX 6000 Ada**: **48 GB**, **960 GB/s**

## Comparison to gpu1's GB10

gpu1's GB10 setup works today because the DeepSeek Flash q2 GGUF fits resident
on that unified-memory machine and serves at about **~20 tok/s** in the local
notes.

Why the RTX PRO 6000 Blackwell is attractive:

- It has **96 GB of dedicated high-bandwidth VRAM**, not shared unified memory.
- Its **~1.8 TB/s bandwidth** is much higher than the effective memory path of
  the current GB10 workstation setup.
- `ds4` explicitly has CUDA/Blackwell support upstream.

Expected practical outcome:

- **Throughput should be better than GB10**, especially for resident inference.
- The gain will not scale linearly with raw bandwidth, because decode speed also
  depends on kernel quality, batching, context, and grouped decode behavior.
- But this is the first workstation-class card in scope here that is credible
  as a **single-card resident DeepSeek Flash q2** target.

Evidence level:

- **Measured in-repo**: MMQ prefill/generation performance on PRO 6000
  Blackwell.
- **Supported upstream**: CUDA Blackwell build and MXFP4 support.
- **Still inferred**: exact `ds4-server` residency headroom, session count, and
  DSpark behavior for our deployment profile.

## Price and rough cost/performance

As of **2026-08-10**, NVIDIA's marketplace lists the **RTX PRO 6000 Blackwell
Workstation Edition** at **$13,250** per card.

That means:

- **1 card**: about **$13.25k**
- **2 cards**: about **$26.5k**

Using the repo-local numbers we have today:

- **GB10 local serving note**: about **~20 tok/s**
- **PRO 6000 Blackwell measured generation**:
  about **`37-40 tok/s`** in `cuda/mmq/VENDOR.md`

So the working estimate is:

- **roughly 2x generation throughput** for **roughly $13.25k per card**

This should be treated as a planning estimate, not a final benchmark verdict,
because the current evidence is not a strict apples-to-apples comparison of the
same `ds4-server` command line, context, batching, and DSpark settings.

## Do you need one or two cards?

### One RTX PRO 6000 Blackwell

This is the configuration worth testing first.

Why:

- `ds4f-q2` is upstream's "96/128 GB machine" target.
- The card has **96 GB VRAM**, which is exactly the lower bound of that sizing
  guidance.
- The current main model here is the **DeepSeek V4 Flash IQ2_XXS q2** resident
  path, not q4.

What is still uncertain:

- Whether **100k context**, `ds4-server`, and the chosen KV / scratch budget all
  fit with comfortable headroom on this exact card.
- Whether enabling **DSpark speculative decoding** still leaves enough VRAM.

So the honest answer is:

- **one card is plausible enough to test**
- **not guaranteed enough to promise blindly**

### Two RTX PRO 6000 Blackwell cards

This is the safer serious build if the goal is:

- more resident headroom
- better throughput
- more sessions / concurrency
- more freedom to use larger layouts or future checkpoints

And it matches upstream's CUDA design:

- `ds4-server` and `ds4-agent` can use **multi-GPU within one host** via
  `--cuda-tensor-parallel`
- they do **not** use multi-machine tensor parallel across separate hosts

## Practical conclusion

If the card in question is **RTX PRO 6000 Blackwell**:

- `ds4` support: **yes**
- better than GB10: **very likely yes**
- one card for resident DeepSeek Flash q2: **plausible and worth testing**
- two cards required in the same sense as 48 GB cards: **no**
- two cards as the robust long-term server build: **yes, if budget allows**

## Recommended next step

Do not guess from the spec sheet alone. The right sequence is:

1. Test **one** RTX PRO 6000 Blackwell first.
2. Launch the current DeepSeek Flash q2 server configuration.
3. Record the memory plan, free VRAM headroom, and throughput.
4. Re-test with DSpark enabled.
5. Only then decide whether a second card is needed.

## Sources

- Upstream `ds4` README:
  - <https://github.com/antirez/ds4>
- Repo-local benchmark note:
  - [`cuda/mmq/VENDOR.md`](./cuda/mmq/VENDOR.md)
- NVIDIA marketplace listing:
  - <https://marketplace.nvidia.com/en-us/enterprise/laptops-workstations/nvidia-rtx-pro-6000-blackwell-workstation-edition/>
- NVIDIA RTX PRO 6000 Blackwell Workstation Edition:
  - <https://www.nvidia.com/en-us/products/workstations/professional-desktop-gpus/rtx-pro-6000/>
  - <https://www.nvidia.com/content/dam/en-zz/Solutions/data-center/rtx-pro-6000-blackwell-workstation-edition/workstation-blackwell-rtx-pro-6000-workstation-edition-nvidia-us-3519208-web.pdf>
- NVIDIA RTX 6000 Ada specs, for contrast:
  - <https://www.nvidia.com/en-us/products/workstations/rtx-6000/>
