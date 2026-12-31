# DeepSeek-V4.1-Flash

Runs with the same command as any model: `basalt serve PACK`. What it supports next to the others: [models](index.md). Rounding and
quality: [precision](../precision/deepseek41.md).

## Pack

The 1214 pack on [Hugging Face](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1214-Basalt) is `DeepSeek-V4.1-Flash-1214-UD-IQ1_M`
(about 260 GB), with the DSpark drafter and vision. [Unsloth's 1214 GGUFs](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) convert from the first shard with
the others beside it. For UD-IQ1_M, keep all five shards, including the metadata-only first shard and the Engram table
in the last. The GGUF has the DSpark settings but no drafter weights. To include drafting and vision:

```sh
python3 tools/convert/convert.py --gguf UD-IQ1_M/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00001-of-00005.gguf \
    --dspark DeepSeek-V4.1-Flash-1214 --mmproj mmproj-BF16.gguf --out DeepSeek-V4.1-Flash-1214-UD-IQ1_M.basalt
```

Use Unsloth's projector and the [matching DeepSeek release](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
for the drafter. The directory needs only `config.json`, `model.safetensors.index.json`, `tokenizer.json`,
`tokenizer_config.json` and the shards containing `mtp.*` (44 to 46 of 48). Omit `--dspark` for plain decode or
`--mmproj` for text only. A standalone drafter GGUF also works with [`--dspark`](../model-file/deepseek.md#deepseek-pack).

1017 packs on [Hugging Face](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1017-Basalt), built from Unsloth's GGUFs:
`DeepSeek-V4.1-Flash-1017-UD-IQ1_M` (about 260 GB) and `-UD-IQ2_XXS` (about 285 GB, closer to BF16, slower when experts spill to disk). Its layout and the DSpark section: [model file](../model-file/deepseek.md#deepseek-pack).

Unsloth's `-UD-Q2_K_XL` (about 343 GB, MXFP4 and IQ3_S down experts, a Q5_K Engram table) has no published pack; it converts
from the GGUF and is the closest to BF16 ([precision](../precision/deepseek41.md#against-the-bf16-reference)):

```sh
python3 tools/convert/convert.py --gguf DeepSeek-V4.1-Flash-1017-UD-Q2_K_XL-00001-of-00007.gguf --dspark DRAFTER.gguf \
    --out DeepSeek-V4.1-Flash-1017-UD-Q2_K_XL.basalt
```

An NVFP4 pack, `DeepSeek-V4.1-Flash-1017-NVFP4` (about 428 GB, made from NVIDIA's NVFP4 checkpoint), loads too: NVFP4
routed experts, the FP8 projections as Q8_0, the MXFP4 Engram table (a UD set's Engram may be IQ4_NL, Q5_K, Q6_K, MXFP4 or
MXFP8). It is meant for
machines whose RAM holds most of its experts (about 320 GB or more); with less, most experts are read from the SSD and decode
is slow (2.8 tok/s with 172.8 GiB of experts on the SSD, 121 GiB of RAM, 400 W + 180 W).

A native pack is built from DeepSeek's release itself (`deepseek-ai/DeepSeek-V4.1-Flash-1214` or `-1017`, about 476 GiB):
MXFP4 routed experts bit for bit, the FP8 projections as MXFP8 with their own codes and scales, the FP8 Engram table, the
BF16 embedding and head, and the release's drafter and vision tower ([how](../model-file/deepseek.md#deepseek-native-pack)):

```sh
python3 tools/convert/convert.py --checkpoint DeepSeek-V4.1-Flash-1214 --stream-shards --out DeepSeek-V4.1-Flash-1214.basalt
```

### Community STQ packs

STQ-Trellis (`PAIR1`, `experts.layout` v8) packs quantize each routed expert individually between 1.50 and 4.00 bpw while keeping a Q8_0 trunk, Q6_K output head, Q5_K Engram table (read from disk), Q8_0 DSpark drafter and vision projector. Published on [Hugging Face](https://huggingface.co/florian862-art/DeepSeek-V4.1-Flash-1017-STQ-Basalt) ([precision](../precision/deepseek41.md#where-each-stage-rounds)):

| Pack | Routed experts avg bpw | Disk | Loaded (RAM + VRAM) | System RAM |
|---|---:|---:|---:|---|
| `DeepSeek-V4.1-Flash-1017-STQ-1.75bpw-Q8Trunk.basalt` | 1.75 | 254.1 GiB | 121.0 GiB | 128 to 192 GB |
| `DeepSeek-V4.1-Flash-1017-STQ-FullLoopCoda.basalt` | 2.14 | 278.7 GiB | 145.6 GiB | 192 GB |
| [`DeepSeek-V4.1-Flash-1214-STQ-2.7bpw-Basalt.basalt`](https://huggingface.co/aesoteric/DeepSeek-V4.1-Flash-1214-Uncensored-STQ-2.7bpw-Basalt) (`MXFP8` Engram) | 2.724 | 379.08 GiB | 183.3 GiB | 192 to 256 GB (or multi-GPU) |

Run on one GPU, two GPUs in `split` mode (matched pairs), or two or more GPUs in `peer` mode (asymmetric pairs or 3+ cards):

```sh
bin/basalt serve DeepSeek-V4.1-Flash-1017-STQ-1.75bpw-Q8Trunk.basalt
bin/basalt serve DeepSeek-V4.1-Flash-1017-STQ-1.75bpw-Q8Trunk.basalt --gpu 0,1 --gpu-mode split
bin/basalt serve DeepSeek-V4.1-Flash-1017-STQ-1.75bpw-Q8Trunk.basalt --gpu 0,1 --gpu-mode peer
```

## Memory

- **Start:** experts are dealt out in routing order and loaded once per start, the same way on one card and two. A peer card
  ([cards](#cards)) holds experts nowhere else has. When RAM cannot take the rest, the main
  card holds the most routed ones too (homes, sized to stay through a prompt at the full context); then RAM, most routed first; the
  rest are read from the pack by the CPU. When RAM takes them all, the main card's slots copy the RAM tier's head instead. Either way
  the main card fills the rest of its memory with copies, down to what a short prompt needs. The start line
  `expert homes of 384 per layer: ...` gives the split.
- **RAM:** the checkpoint blocks (`--prompt-cache` + 1 per slot, about 3 MB each) are allocated page-locked at start, with a
  spare VRAM buffer of the same size, before the RAM tier is sized. The prompt path's host buffers are allocated at
  start, before the RAM tier: the pinned ring of file
  reads (only when experts may stay in the file, at most 240 experts), the staging of a short read, a peer card's prompt
  rows, and a chunk's Engram reads. A picture's decoded pixels and patch rows are ordinary memory that grows while a request's pictures are read and
  is freed after them (the largest picture takes a few hundred MiB); with `--vision dynamic` nothing is held for pictures at rest — the
  plan still charges the vision room, because a request's pictures can open the encoder, while `--vision off` takes it back (see
  **VRAM** below). The tier then leaves `--ram-reserve-mib` free beside the driver's tracking of its
  pinned pages (`RAM floor X GiB of N GiB free`). In a split each card's tier reads the free RAM less what the tiers
  before it planned, so the two share one machine's RAM: the second sizes itself against what is left, and what still
  falls short goes to the file. N places short puts N experts of every layer in the file, with a warning naming
  the RAM to free.
- **Engram table:** read by row from the pack by default (`--ple-io direct`), so it takes no RAM of its own; `--ple-io ram`
  reserves its RAM before the expert tier is sized, then stages the table sequentially into 2 MiB-aligned anonymous memory
  (hugetlb / transparent huge pages via `MADV_HUGEPAGE`, reading unbuffered where supported) and locks it in RAM once the
  experts load, falling back to a read-only file mapping if anonymous allocation fails.
- **Slots follow routing:** an expert that keeps missing takes the slot used longest ago, on either card.
- **Experts in the file:** with experts left in the file, the RAM tier is also a cache of it. A decode step that routes to a file
  expert reads it whole into the place of the layer's pinned expert used longest ago, around the OS file cache, while the CPU
  computes the experts already in RAM; the CPU then computes the ones read. A pinned expert the CPU keeps computing takes a VRAM
  slot. `TIER final: N experts read into the RAM tier` counts the reads at exit.
- **Context:** `--max-context` from 1,024 up to the pack's 1,048,576, default 8,192. Caches grow with position (a short chat maps
  a few MiB, a 1M context about 0.97 GiB) into the memory the tier leaves free. A value past the maximum, or whose caches need more
  than half the free memory, is refused; a quarter or more gives a warning.
- **VRAM:** the tier is sized once, at the start, and its size does not change while serving: a prompt borrows slots inside that
  total and gives the same number back. `--expert-cache` is a count per all layers (divided by the layer count): honoured exactly,
  or the start is refused with one line (what fits, the free VRAM, the reserve); `auto` takes what fits. `--vram-reserve-mib` or
  `POST /v1/vram` sets what stays free and plans the size again once, from the free memory then. The caches, prompts and images
  take the tier's copies first (homes stay) and halve their chunks to fit above the reserve.
  `--vision dynamic` has no card memory at rest: a request's pictures borrow the encoder's weights and work buffers from the tier's copies
  beside the homes (all the copies when those do not hold them), and the tier takes them back and refills them when the pictures are read.
  The homes keep 1.5 GiB free beside them when the pack carries a projector and vision is on — `dynamic` counts as on, since a
  request's pictures can open the encoder at any time. `--vision off` reclaims that room: the homes keep shrinks by it, so where
  homes are live an off start plans more homes per layer than a dynamic one, and in copies-only regimes both flags plan alike.
  Packs with a `Q8_0` output head at a supported width (`2048`, `2560`, or `5120`) pack `output.weight` in place into bit planes (`q80p_vhead_cert`, 0 MiB extra proxy VRAM, ~266 KiB scratch), keeping full `VheadColCert` top-p/min-p certification and DSpark `VheadCandOut` candidate narrowing active even on tight cards. Packs with a `Q6_K` output head (or unsupported `Q8_0` width) reserve an optional external 2-bit verify-head proxy (`q6k_vhead` / `q80_vhead`, about 197 MiB at `5120 x 129280`) before sizing the KV pool and expert tier when the head card has at least 50x the proxy size in expert VRAM headroom (at most 2% of head-card expert VRAM), or fall back to post-tier zero-slot-loss allocation when all experts fit on GPU or the tier is explicitly capped; tight single-GPU cards stay at 0 bytes and 0 displaced slots on exact `native_mmvq`.
- **Cache precision:** `--kv fp8` (default) stores the caches as the model's reference rounds them, 920 bytes per position;
  `--kv fp16` keeps the unrounded values, 3,200 bytes per position (a 1M context about 3.2 GiB). [precision](../precision/deepseek41.md#where-each-stage-rounds)
- **Refused flags:** `--rope-*`, `--yarn-*` (YaRN is part of the model).

## Cards

`gpu` names the cards and `gpu-mode` what they do ([GPUs](../configuration/gpus.md)); `"gpu": "0,1", "gpu-mode": "peer"`, or `"gpu":
"all"`. The model runs `peer` on up to five cards (the main card and four peers) and `split` on up to six (two to four compute
stages plus optional trailing peer cards); `tensor` is refused with the modes it runs.

- **Peer:** each card after the main one holds the second-card experts of one contiguous block of layers, the blocks sized to each
  card's free memory (or by `gpu-share`) so that every layer keeps the same number of peer slots. A peer that would hold nothing is
  refused. The peer computes its experts in every decode window and its share of each prompt chunk. An sm_89 peer is taken in a
  `-DPEER_ADA=ON` build, an sm_86 or sm_80 peer in a `-DPEER_AMPERE=ON` build, and an sm_75 peer
  in a `-DPEER_TURING=ON` build ([older peer card](../configuration/gpus.md#an-older-peer-card)). Best for strongly asymmetric pairs (such as a large main card with a smaller/slower peer) or
  three to five cards.
- **Split:** a two- to four-card layer split (with optional trailing peer cards at `idx >= 2`, including older Ada, Ampere, or
  Turing peers): the first card runs embeddings, vision, and the early layers, the last compute stage runs the final
  layers with the output head and sampling; with `-DPEER_TURING=ON`, interior non-head compute stages can run on sm_75 cards
  while keeping the head, drafter, and vision strictly on main-arch cards. Each compute card runs its own expert tier over one
  shared CPU expert pool (plus any trailing peer cards as shared expert stores), and the DSpark drafter is
  placed dynamically on whichever main-arch card balances memory better (streaming target features asynchronously across the cut). The cut is
  chosen automatically from live free VRAM and stage bandwidth on cache/index layer boundaries. Best for symmetric or near-symmetric cards, where splitting dense
  weights and KV caches raises per-layer VRAM residency on every stage; on strongly asymmetric pairs,
  `peer` stays faster because the slower card paces its layers.
- **Quality:** against one card a peer differs at CPU-against-GPU expert rounding (KLD 0.01 on the reference's own picks, BF16 KLD gate
  0.2805 against 0.2794); the same text with the tier frozen.
- **STQ (`v8`) packs:** supported on single GPU, multi-GPU `split` (including trailing peer cards), and multi-GPU `peer` (including `-DPEER_ADA=ON` for sm_89, `-DPEER_AMPERE=ON` for sm_86 / sm_80, and `-DPEER_TURING=ON` for sm_75 peer cards). When host RAM holds the remaining experts with zero file spill, peer slots pack to each expert's exact 256-byte-aligned blob size; prompts >= 64 tokens split peer-homed and rate-balanced RAM experts across the cards in parallel (`StqPeerPrefill`), falling back to single-card staging if peer VRAM is tight.
- **Ampere (`sm_86`), Hopper (`sm_90a`), and Blackwell (`sm_100a`) builds:** in this fork, `deepseek41` also builds for `sm_86` (e.g. RTX A6000 / RTX 3090, `-DBASALT_MODELS=deepseek41 -DCMAKE_CUDA_ARCHITECTURES=86`), `sm_90a` (`90`), and `sm_100a` (`100`) across single GPU, `split`, and `peer` modes.

## Long prompts

- Chunks are 16,384 tokens, halved down to 256 to fit memory.
- A read of more than 2,048 tokens gives back the copies the main card holds beside the short-prompt workspaces; from 4,096 tokens,
  a main card without homes gives back all its slots. Afterwards the same number of slots reopens, empty, and refills from routing
  order; if the card can no longer hold them, that is an error, not a smaller tier.
- With a peer card, each layer of a chunk splits its experts: the card holding that layer computes its own and a share of the
  RAM ones, read over its own PCIe link, while the main card computes the rest; the share is priced from each card's link and SM
  clock. Each peer card's prompt buffers come out of its own memory before its slots are sized.
- Under `--gpu A,B --gpu-mode split`, prompts of at least 128 tokens automatically open temporary split-mode `PeerShare` helpers
  borrowing the idle partner GPU (`2048`-row / 3-buf, falling back to `1024`-row / 2-buf or off when free VRAM is tight) and close
  them at prompt end so decode retains full VRAM. No extra flag is required. Prefill gains scale with host DRAM and PCIe
  bandwidth: largest on multi-channel workstations (quad- or octa-channel DDR5 with dual x16 PCIe links and ample VRAM headroom),
  and smaller on dual-channel desktop systems or x8+x8 split topologies where host RAM or shared PCIe root bandwidth caps
  concurrent expert streaming.
- On one discrete card, prompt chunks of at least 128 tokens below the read-ahead threshold can split pinned RAM
  experts between the GPU and CPU. The planner measures CPU costs once per format during model attach (and again only
  if the active worker count changes), so the first eligible prompt incurs no calibration latency. It considers experts
  with fewer rows first, copies only distinct input tokens and charges for each returned output row. Peer or split
  configurations, packs containing any STQ/EXL3 layer, single-worker pools and `--reproducible` keep the fixed
  small-row rule. Read-ahead and decode use their own schedules.
- Short prompts and chunk tails under 48 tokens run through batched decode windows beside the hot VRAM expert tier without
  lending it (`lends=0`), avoiding tier eviction and refill overhead on short multi-turn or agentic follow-ups.
- `--no-prompt-skip` runs every row through every layer, the last one up to its attention (nothing reads its experts' output in a prompt). Without it, rows further than 2,668 positions from the read's end stop
  at layer 20 (the math is the same; rounding differs; [precision](../precision/deepseek41.md#prompt-skip)).
- A next turn that starts with the held tokens (or the checkpoint) reads only the new tail. `pp=N/Mc` in the `done` line shows how many
  tokens were kept.

## Drafting

On when the pack has the DSpark drafter. One block pass drafts up to 5 tokens and states each one's chance of acceptance. Under
unseeded stochastic sampling (`temperature > 0`, `top_k <= 64`), the drafter draws drafts stochastically from its own proposal
distribution and verifies them with lossless rejection sampling against the target logits, raising acceptance on sampled prose
and conversation without changing the output distribution; seeded and greedy runs use deterministic argmax drafting. Each
window takes the drafts that pay: of the windows of 1 to 6 rows, the one with the most expected tokens per millisecond, from those
chances (calibrated by how often drafts of that chance were accepted) and the round times this machine measured for each window
size (`include/basalt/spec/draft_policy.hpp`). The block drafts at most one token more than the last window used, and at least 2.
`--spec N` caps the window (default 6: the last accepted token plus the whole block; at most 8). `--spec 0` turns it off.
`--draft-experts` sets per-stage GPU expert residency: `-1` (default, auto) sizes a lossless GPU LRU cache from free VRAM
(mapped host fallback for misses) and on multi-GPU split stages promotes up to all 128 experts plus VRAM Markov tables when
the drafter card keeps at least 60% of its local main-model experts resident plus 2 GiB headroom; `0` pins all 128 experts
in VRAM; `1..128` sets an explicit per-stage LRU cap, seeded from `data/profiles/deepseek41-dspark-3x128.prof`. The start line:

```
basalt deepseek41: drafter on GPU 0: 2.41 GiB, 32 of 128 experts per stage, windows of at most 6 tokens (--spec 0: off)
```

### What it costs

Measured on the UD-IQ1_M pack, 400 W + 180 W, 121 GiB of RAM, `--pool-workers 8`:

- The drafter takes 2.41 GiB of the main card with 32 experts per stage, 7.47 GiB with all 128 (which leaves 28 to 29 experts per
  layer in the file). A block takes 1.4 ms. On `Q8_0`-head packs, the drafter uses in-place bit-planed `q80p_vhead_cert` (0 MiB extra proxy VRAM, ~266 KiB scratch) with `VheadCandOut` candidate narrowing both on the head card and on its own `output.weight` copy off the head card in `split` mode. On `Q6_K`-head packs, the drafter reuses the main model's ~197 MiB `q6k_vhead` proxy in place when on the head card, or packs its own copy after expert-tier attachment off the head card when spare headroom fits (0 bytes and 0 displaced slots on tight cards).
- Greedy, 800 tokens, cold, tok/s (tokens per window):

| | Code | Conversation | Prose |
|---|---|---|---|
| Plain | 62.2 | 64.7 | 65.2 |
| `--spec 3`, 32 experts | 82.6 (2.64) | 78.1 (2.26) | 69.6 (1.96) |
| `--spec 3`, all 128 | 56.4 (2.69) | | 51.8 (1.89) |

- Long conversation (125 to 141K tokens, thinking and tools, temperature 1, turns after the first): plain 62.15 tok/s, `--spec 3` with
  32 experts 63.15.
- **Where it pays:** code and structured output. On long prose at temperature 1 it is about even.

## Parallel slots

Slots share one decode stream through the shared batch driver ([batching](../architecture/batching.md)), as on every model: a round
runs the busy slots' windows as one batch of 8 rows a slot up to 64 (sized for `--max-running` at start), each slot's window at most 8. The attention's projections (window latent,
query path, grouped output) run once over every row, each slot's ring, compressor, indexer and sparse attention on its own
conversation; the routed experts of the batch are one lookup, each distinct expert computed once over the rows that routed to it.
The lossy routing flags route a batch's rows as they route a solo window. Each slot drafts as a single stream does, from the
drafter's window rows of its own conversation, and a calibrated window cost model (`measured_rounds` + `routed_experts`) prices
each draft row by its acceptance chance against the round's measured cost, pruning low-value drafts down to one row per slot while
keeping high-confidence drafts in one unsplit batch window. The slots share one drafter.

One request runs at a time unless `--max-running N` asks for up to 64 slots, on one card or two alike. A slot costs nothing idle: its
rings, compressor state, logits and drafter rows are one region of the card's KV pool, mapped with its first position, and its
compressed caches come from the same pool as the conversation grows; the expert tier is sized beside one conversation of the whole
context, as with one slot. A slot's prompt reads in 4,096-token chunks of the canonical grid with the other slots' windows between
them ([continuous batching](../architecture/continuous.md#experts-in-ram)); with `--prefill-gap-ms` or `--prefill-min-chunk`,
STQ/EXL3 packs with bounded tier lending may expand concurrent chunks up to 8,192 tokens and advance full-width chunks directly
from the current position to avoid leading alignment slivers. With experts in RAM a batch's rows reach other experts
than one slot's window, so a request's tokens are not the same alone and batched.

## Runtime edits and weight overrides

Two flags modify `deepseek41` dense outputs or weights without mutating the `.basalt` pack on disk (both change model output and default to off):

- **`--proj-edit FILE`:** loads a rank-r output-projection edit from an uncompressed `.npz` or `.safetensors` file and applies `y' = y - s B (B^T y)` live in FP32 after `attn_output_b` and `ffn_down_shexp` across prefill, decode, and single/`peer`/`split` GPU modes. Avoids dequantizing and re-quantizing dense projections.
- **`--weight-override PATH`:** loads full-rank dense tensor overrides from a `.safetensors` file or sorted directory of `.safetensors` files (`F32`, `F16`, `BF16`, or `F8_E4M3` with block scales targeting `Q8_0`, `Q6_K`, `BF16`, `F16`, or `F32` dense tensors) directly into VRAM at load time with zero inference overhead.

## Lossy flags

Off by default. `--route-prior` and `--route-tail-skip` change output, and each is named in one start warning. What they do on
every MoE model: [quality](../precision/quality.md#lossy-routing-flags); what they cost and gain here:
[precision](../precision/deepseek41.md#lossy-routing-flags). Without them, output still depends on which experts are resident, so a
different RAM tier size can change the text ([precision](../precision/deepseek41.md#experts-and-placement)).

## Limits

- **Two-card idle sleep** (peer mode) happens only when the GPU state fits in free RAM with 8 GiB to spare. On 121 GiB of RAM, two cards held
  38 GiB of GPU state against 21 GiB free, so the model stayed awake. One card slept in 1.9 s.
- **Not measured:** restore drift from the disk tier, and second-card sleep on a larger machine.
