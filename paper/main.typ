#import "template.typ": *

#show: proposal.with(
  title: [Looping, Fast and Slow],
  subtitle: [Turning a Looped MoE into an Elastic-Speed Decision Engine],
  authors: (
    (
      name: "Loopwork Research Team",
      affiliation: "White Circle Halo Competition · Track ft-inkling (Inkling-2-Mini) & Partner Tracks (Modal, Baseten, White Circle)",
    ),
  ),
  venue: [Research & Engineering Proposal],
  date: [December 8, 2026],
  tracks: (
    ("FT-INKLING TRACK", c-teal-bg, c-teal),
    ("MODAL · BASETEN", c-indigo-bg, c-indigo),
    ("DEAD-FISH TESTED", c-crimson-bg, c-crimson),
  ),
  tldr: [
    When today's language models need to "think harder," they talk out loud—writing hundreds of chain-of-thought tokens even when the real job is picking one tool, dodging one attack, or flagging one unsafe prompt. *Looped transformers* offer a much quieter alternative: instead of printing words, they re-run their middle layers $k$ times silently inside a single forward pass. In this project, we use *White Circle's Halo 1.3.0* framework to post-train *Inkling-2-Mini* (a 26.4B-parameter open-weights model whose middle 12 layers loop $3$ times by default) so that *one checkpoint* works cleanly at *1, 2, 3, or 4+ loops*. Easy decisions exit after 1 loop (*50% less core compute*); tricky decisions take extra loops; and lightweight *Contrastive Decision Heads* let the model score candidate actions in milliseconds without generating a single word.
  ],
  highlights: (
    [*Why we cannot just change the loop count out of the box:* Across 63 local GPU runs, a model trained only at $k=3$ loops peaks at 3 loops, but crashes by *-45 to -49 points* at 1 loop and *-32 to -35 points* at 6–8 loops.],
    [*Elastic training + cheap 1-GPU Loop-GRPO in concert:* Dense all-pass distillation aligns $k in \{1..8\}$ (`78.4%` at $k=1$, `+14.1` pts over dedicated 1-loop training), and following it with critic-free *Compute-Aware Loop-GRPO* lifts 1-loop 2-hop reasoning to *69.8%* (vs. *19.7%* for traditional $k=3$ RL and *63.3%* for cold-start RL) while curbing forgetting.],
    [*5.3× faster data shaping without forgetting:* To prevent fine-tuning from erasing general knowledge, we replace slow Metropolis-Hastings MCMC sampling with *Entropy-Gated Loop-Speculative SMC*, verified $5.28 times$ faster on GPU.],
    [*Every claim has a "dead fish" trap test:* Shuffled labels, frozen random cores, coin-flip RL rewards, and exact analytical checks already caught five subtle bugs and shortcuts before spending cloud GPU budget.],
  ),
)

= Background: Why Do AI Models Write an Essay Just to Flip a Switch?

Imagine playing a fast-paced game—or running a live safety firewall in front of a customer chatbot—where a decision has to happen in *30 milliseconds*. If you ask a standard reasoning LLM what to do next, it begins writing a paragraph: _"First, let us consider the projectile on the left; on the other hand..."_ By the time token 80 arrives, your character has already been hit, or your user has already waited three seconds for a simple routing check.

Psychologists often split thinking into two modes:
- *System 2 (slow, verbal deliberation):* writing out step-by-step proofs, code, or essays token by token.
- *System 1 (fast, intuitive judgment):* sizing up a situation and choosing an action, a score, or a yes/no gate in a single glance.

Most post-training research over the past two years has poured compute into System 2. This proposal explores what happens when we give *System 1* its own native way to think harder—without emitting extra words—by combining three recent breakthroughs inside *White Circle's Halo* framework.

== Breakthrough 1: Decision Models That Write Nothing

A wave of late-2026 models asked a radical question: _if an agent only needs to pick an option from a list, why generate text at all?_

- *Typed Decision Models & the Doom Demo:* TypeSafe AI's *Jev* @typesafe2026jev famously demonstrated this by playing *Doom* in real time at roughly 10 decisions per second. Instead of streaming text, the game state (health, ammo, enemy angles, cover) was fed into the model, which output clean typed probabilities—`Choice` (pick one action), `Score` (rate threat from 1 to 10), and `Noul` (probability a statement is true)—fast enough to dodge fireballs live on screen. Subquadratic's *SubQ Snap* @subq2026snap pushed the same `/v1/systemone` decision pattern up to 384,000 tokens of context, and Baseten now serves dedicated decision models (`mammoth-27b`, `elephant-9b`) that score every option from a single prefill.
- *Contrastive Language Models (CLMs):* Introduced on `contrastive-lm.notion.site` @contrastivelm2026, a CLM splits decision-making into *two* lightweight encoders on top of a language model: a *state encoder* (what is happening right now?) and an *action encoder* (what are my candidate choices?). Because the candidate actions—tool definitions, routing queues, Wikipedia links, or game moves—can be *embedded once in advance and cached as vectors*, picking the best action at runtime reduces to one state forward pass followed by a fast dot product (up to $9 times$ faster than autoregressive scoring).

== Breakthrough 2: Looped Transformers & Inkling-2-Mini

Standard transformers have a rigid compute budget: a 48-layer model runs all 48 layers on `"2 + 2 ="` just like it runs all 48 layers on a subtle multi-hop riddle.

*Looped transformers* @dehghani2019universal @giannou2023looped @geiping2025scaling break that rigidity. Instead of storing 48 distinct layers in memory, a looped model stores fewer layers and *runs its middle block repeatedly in a loop*, refining its internal hidden state on each pass before producing an answer.

#plain-words[
  Think of a looped transformer like reading a tricky sentence twice before answering. No words come out of your mouth during the first pass—your brain just updates its internal picture and runs the same neural circuits a second or third time.
]

Crucially for this competition, Thinking Machines Lab recently released *Inkling-2-Mini* (`thinkingmachines/Inkling-2-Mini`) @thinkingmachines2026inkling2 under Apache-2.0, and *Halo 1.3.0 already supports it natively*. Inside Inkling-2-Mini ($26.4$ billion total parameters, Mixture-of-Experts with 128 experts and top-8 routing):
1. *Prelude (Layers 0–5):* 6 opening layers digest the raw input tokens once.
2. *Looped Core (Layers 6–17):* 12 middle layers run `loop_num_passes` $= k$ times (pretrained at *$k^star = 3$ passes*). On pass 2 and pass 3, the core restarts from the clean prelude state while reading four compact `fp32` "messages" summarizing what the previous pass figured out.
3. *Coda (Layers 18–23):* 6 closing layers turn the final loop state into predictions.

At its default $k^star = 3$ loops, Mini executes $6 + 3(12) + 6 = 48$ layer calls per token. Because `loop_num_passes` is a live runtime knob, dropping to *$k = 1$ loop* runs only $24$ layer calls (*cutting layer compute in half*), *$k = 2$ loops* runs $36$ calls (*$-25\%$*), and raising to *$k = 4$ or $6$ loops* buys extra latent reasoning on hard inputs.

== How White Circle & Halo Fit Naturally Into This Picture

This project aligns with *White Circle* on two levels—both as a showcase of the *Halo* framework and as an architecture built for real-world *AI control and guardrails*:

#grid(
  columns: (1fr, 1fr),
  column-gutter: 12pt,
  block(width: 100%, fill: c-teal-bg, stroke: 0.6pt + c-teal.transparentize(40%), radius: 4pt, inset: 10pt)[
    #text(font: font-sans, size: 9pt, weight: "bold", fill: c-teal)[1. Built 100% on Halo 1.3.0 Primitives]
    #v(3pt)
    #set text(size: 8.9pt)
    Halo is the only open post-training framework that ships native support for `inkling2_loop` (dequantized `bf16` LoRA on one GPU or frozen quantized experts under Expert Parallelism), alongside chunked self-distillation (`self_distill.py`) and contrastive InfoNCE (`EmbeddingTrainer`). Every experiment we run executes inside Halo's official `1.3.0` container.
  ],
  block(width: 100%, fill: c-verm-bg, stroke: 0.6pt + c-verm.transparentize(40%), radius: 4pt, inset: 10pt)[
    #text(font: font-sans, size: 9pt, weight: "bold", fill: c-verm)[2. Elastic System-1 Control Layers]
    #v(3pt)
    #set text(size: 8.9pt)
    White Circle builds real-time control layers that grade agent trajectories and stop prompt injection or reward hacking. Control layers sit on the latency path of _every_ turn: an *elastic looped judge* clears 90% of routine turns in 1 fast loop ($-50\%$ compute) and spends 3–4 loops only when ambiguity or attack risk spikes.
  ],
)

= Pilot Discovery: Why You Cannot Just Turn Down the Loop Knob

Our first question was simple: _what happens if you take a looped transformer trained at $k = 3$ passes and simply ask it to answer after $k = 1$ or $k = 2$ passes—or give it $k = 6$ passes on a hard problem?_

Before spending cloud H200 credits, we built a local looped-transformer testbed (`loopwork.lab`) on an AMD Radeon RX 6950 XT GPU and ran *45 controlled experiments* ($0.23"M"$ to $11.1"M"$ parameters) across five System-1 tasks that must be answered in a single forward pass: modular arithmetic (`modadd`), 2-hop pointer chasing (`khop2`), bitstring parity (`parity`), key-value associative recall (`assoc`), and symbolic pattern completion (`pattern`).

#figure(
  kind: image,
  image("figures/fig1_elastic_frontier.svg", width: 100%),
  caption: [
    *Pilot Experiment E0 (15 multi-seed runs + negative controls on local GPU).* *(A)* A model trained only at $k=3$ loops (orange-red) peaks at $83.4\%$ at 3 loops, but collapses to $34.8\%$ at 1 loop and $48.4\%$ at 6 loops. Training all loop depths $k in \{1..4\}$ together (`elastic_deepsup`, teal) creates a flat, reliable accuracy curve from 1 loop ($78.4\%$) all the way out to 8 unseen loops ($78.6\%$). *(B)* At single-pass ($k=1$) speed, elastic training even beats a model trained _exclusively_ for 1 loop (`fixed_k1`, gold) on 4 of 5 tasks.
  ],
) <fig:e0-frontier>

The pilot runs uncovered three practical lessons that shape our entire Inkling-2-Mini run:

1. *Pretrained loops are brittle outside their native depth.* As shown in @fig:e0-frontier and @tab:e0-results, `fixed_k3` drops by *-48.6 percentage points* when asked to exit at $k = 1$ ($83.4\% arrow.r 34.8\%$) and drops by *-35.0 points* at $k = 6$ ($48.4\%$). Measuring the KL divergence between passes (@fig:e0-scaling, Panel B) shows why: when the loss only ever looks at pass 3, passes 1 and 2 use the hidden state as a private scratchpad that the output layers don't know how to read yet.
2. *Supervising every pass makes even the 1-loop pass 14 points smarter.* Sampling one random depth per step (`elastic_u14`) stops the crash ($approx 70\%$), but supervising passes $1, 2, 3, 4$ together (`elastic_deepsup`) jumps to *$78.4\%$ at $k=1$* and *$79.4\%$ at $k=4$*, holding steady at *$78.6\%$ at $k=8$* (twice the deepest loop seen in training). Better yet, at $k=1$ it beats `fixed_k1` ($64.3\%$)—an identical network trained _only_ on $k=1$—by *+14.1 points* while cutting seed-to-seed variance $7 times$. Teaching weights to work iteratively makes their very first pass cleaner.
3. *Recurrent message gates must stay in `fp32`.* Scaling width from $0.23"M"$ up to $3.64"M"$ parameters (@fig:e0-scaling, Panel A) let the elastic looped model beat both a same-size shallow model and a $1.9 times$-larger 8-layer non-looped model. At $11.1"M"$, switching recurrent gates to `fp16` mixed precision caused an immediate loss spike—independently confirming why Inkling-2-Mini and Halo keep inter-pass message gates in full `fp32`.

#figure(
  [
    #set text(size: 8.7pt)
    #table(
      columns: (1.75fr, 0.9fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr),
      align: (left, center, center, center, center, center, center, center),
      stroke: none,
      table.hline(stroke: 1.0pt + c-ink),
      table.header(
        [*Training Setup* ($3$ seeds)],
        [*Loops Trained*],
        [*$k=1$* \ #text(size: 7.4pt, fill: c-muted)[$-50\%$ core]],
        [*$k=2$* \ #text(size: 7.4pt, fill: c-muted)[$-25\%$ core]],
        [*$k=3$* \ #text(size: 7.4pt, fill: c-muted)[native]],
        [*$k=4$* \ #text(size: 7.4pt, fill: c-muted)[$+25\%$ core]],
        [*$k=6$* \ #text(size: 7.4pt, fill: c-muted)[unseen]],
        [*$k=8$* \ #text(size: 7.4pt, fill: c-muted)[unseen]],
      ),
      table.hline(stroke: 0.5pt + c-rule),
      [Fixed 3-Loop Baseline (`fixed_k3`)], [$3$ only], [$34.8 plus.minus 5.2$], [$58.9 plus.minus 15.5$], [*$83.4 plus.minus 5.8$*], [$62.1 plus.minus 14.5$], [$48.4 plus.minus 8.4$], [$43.4 plus.minus 4.3$],
      [Fixed 1-Loop Baseline (`fixed_k1`)], [$1$ only], [$64.3 plus.minus 16.0$], [$52.6 plus.minus 8.7$], [$46.8 plus.minus 5.7$], [$44.8 plus.minus 4.6$], [$42.9 plus.minus 3.6$], [$41.9 plus.minus 3.3$],
      [Random 1-of-4 Loop (`elastic_u14`)], [$U\{1..4\}$], [$69.2 plus.minus 1.9$], [$70.9 plus.minus 2.0$], [$71.3 plus.minus 1.7$], [$71.0 plus.minus 1.6$], [$70.4 plus.minus 1.6$], [$69.9 plus.minus 2.1$],
      [3-Loop Anchored (`elastic_w14`)], [40% at $3$], [$71.4 plus.minus 5.1$], [$71.9 plus.minus 5.3$], [$71.9 plus.minus 5.4$], [$71.9 plus.minus 5.5$], [$71.5 plus.minus 5.1$], [$70.7 plus.minus 4.7$],
      table.hline(stroke: 0.45pt + c-rule),
      [*All-Pass Elastic (`elastic_deepsup`)*], [*All $1..4$*], [*$78.4 plus.minus 2.3$*], [*$79.1 plus.minus 2.1$*], [$79.3 plus.minus 2.4$], [*$79.4 plus.minus 2.6$*], [*$79.2 plus.minus 2.5$*], [*$78.6 plus.minus 2.4$*],
      table.hline(stroke: 0.45pt + c-rule),
      [#text(fill: c-muted)[Control: Frozen Untrained Core]], [#text(fill: c-muted)[$U\{1..4\}$]], [#text(fill: c-muted)[$65.2$]], [#text(fill: c-muted)[$65.7$]], [#text(fill: c-muted)[$65.7$]], [#text(fill: c-muted)[$65.7$]], [#text(fill: c-muted)[$65.7$]], [#text(fill: c-muted)[$65.7$]],
      [#text(fill: c-crimson)[Dead-Fish: Shuffled Labels]], [#text(fill: c-crimson)[$U\{1..4\}$]], [#text(fill: c-crimson)[$15.8$]], [#text(fill: c-crimson)[$14.9$]], [#text(fill: c-crimson)[$15.1$]], [#text(fill: c-crimson)[$15.2$]], [#text(fill: c-crimson)[$15.2$]], [#text(fill: c-crimson)[$15.1$]],
      table.hline(stroke: 1.0pt + c-ink),
    )
  ],
  caption: [
    *Pilot System-1 accuracy (% $plus.minus$ 1 SD across 3 seeds, 3,000 fresh items per cell).* All-pass elastic training recovers $+43.6$ points at $k=1$ compared with fixed 3-loop training, while shuffled-label and frozen-core controls confirm zero spurious loop gains.
  ],
) <tab:e0-results>

#figure(
  kind: image,
  image("figures/fig2_scaling_and_kl.svg", width: 100%),
  caption: [
    *Parameter scaling crossover and internal pass convergence.* *(A)* At $3.64"M"$ parameters, the elastic looped model achieves lower test loss ($0.552$) than both a same-size 4-layer model ($0.674$) and a $6.92"M"$-parameter 8-layer non-looped model ($0.967$). *(B–C)* KL divergence between passes shrinks from $> 2.0$ nats (`fixed_k3`) to near zero (`elastic_deepsup`), showing that elastic passes settle cleanly onto a shared prediction space.
  ],
) <fig:e0-scaling>

= Our Four-Stage Post-Training Plan on Inkling-2-Mini

Armed with these pilot findings, we post-train *Inkling-2-Mini* on Halo 1.3.0 in five gated experiments (`E1` through `E5`), starting with a zero-training diagnostic sweep (`E1`) across $k in \{1..8\}$ on MMLU, ARC, HellaSwag, LAMBADA, arithmetic, and WikiText-103.

// Clean horizontal pipeline diagram
#figure(
  kind: image,
  block(
    width: 100%,
    fill: c-surface,
    stroke: 0.65pt + c-rule,
    radius: 4.5pt,
    inset: (x: 10pt, y: 9pt),
  )[
    #set text(font: font-sans, size: 7.9pt)
    #grid(
      columns: (1fr, auto, 1.05fr, auto, 1.05fr, auto, 1fr),
      align: horizon + center,
      column-gutter: 5pt,
      block(width: 100%, fill: white, stroke: 0.7pt + c-indigo, radius: 3.5pt, inset: 7pt)[
        #text(weight: "bold", fill: c-indigo, size: 8.3pt)[1 · On-Policy SMC (E3)] \
        #v(2pt)
        #text(size: 7.7pt, fill: c-body)[Rewrite expert traces into Mini's own voice via *Loop-Speculative SMC* ($5.3 times$ faster than MCMC).]
      ],
      text(size: 11pt, fill: c-muted)[$arrow.r$],
      block(width: 100%, fill: c-teal-bg, stroke: 0.9pt + c-teal, radius: 3.5pt, inset: 7pt)[
        #text(weight: "bold", fill: c-teal, size: 8.3pt)[2 · Elastic Distill (E2)] \
        #v(2pt)
        #text(size: 7.7pt, fill: c-body)[Align attention LoRA ($r=16$) across *$k in \{1..4\}$* using `disable_adapter()` teacher (*0 GB extra VRAM*).]
      ],
      text(size: 11pt, fill: c-muted)[$arrow.r$],
      block(width: 100%, fill: white, stroke: 0.8pt + c-teal, radius: 3.5pt, inset: 7pt)[
        #text(weight: "bold", fill: c-teal, size: 8.3pt)[3 · Loop-GRPO (E5)] \
        #v(2pt)
        #text(size: 7.7pt, fill: c-body)[1-GPU critic-free *Offline GRPO* with loop-latency tax $-lambda(k-1)$ & White Circle safety rewards.]
      ],
      text(size: 11pt, fill: c-muted)[$arrow.r$],
      block(width: 100%, fill: c-verm-bg, stroke: 0.7pt + c-verm, radius: 3.5pt, inset: 7pt)[
        #text(weight: "bold", fill: c-verm, size: 8.3pt)[4 · CLM Heads (E4)] \
        #v(2pt)
        #text(size: 7.7pt, fill: c-body)[Dual-encoder heads ($4.7"M"$ params) for zero-token `Choice`, `Noul`, and `Score` decisions.]
      ],
    )
  ],
  caption: [
    *Overview of the four-stage post-training pipeline on Halo 1.3.0.* Stage 1 prevents off-policy forgetting, Stage 2 aligns intermediate loop passes onto a shared manifold, Stage 3 sharpens fast early-exit wins with ultra-cheap 1-GPU RL, and Stage 4 removes token generation for typed System-1 decisions.
  ],
) <fig:arch>

== Stage 1 (E3): Teaching New Skills Without Forgetting via Fast Particle Sampling

#plain-words[
  If you force-feed a model answers written by a very different AI, it memorizes the new style and forgets old skills—which Halo judges explicitly penalize in their General Check. Instead, we translate expert answers into phrasings Inkling-2-Mini _already finds natural_ before we train on them.
]

Karan, Chen, and Du's _Finetuning with Sampling_ (FwS) @karan2026fws showed that supervised fine-tuning rivals reinforcement learning—without catastrophic forgetting—when off-policy expert demonstrations $tau$ are rewritten to follow the base model's own probability distribution $p_(theta_0)$ subject to keeping the final answer right ($x in cal(C)(tau)$):
$
  q^star (x | q, tau) prop p_(theta_0)^((3))(x | q)^beta dot bb(1)[x in cal(C)(tau)].
$

The catch is speed. The paper's original Metropolis-Hastings MCMC sampler proposes random edits one after another and rejects most of them. When we benchmarked vanilla FwS MCMC on an 81-state off-policy shock test (@fig:fws-gate), it remained stuck far from the target ($"TV" = 0.45$) even after 180 sequential forward passes.

We designed and proved two much faster, mathematically exact replacements in `loopwork.fws`:
1. *Entropy-Gated Sequential Monte Carlo (`project_smc`):* Instead of one serial chain, we advance $K = 8$–$16$ candidate phrasings in parallel in a single GPU batch. At each word, we compare the base model's uncertainty $H(p_"base")$ against the expert-hinted uncertainty $H(kappa_cal(C))$. When Mini is already confident about grammar or style ($Delta H = H(p_"base") - H(kappa_cal(C)) <= 0$), the gate ignores the expert's phrasing; when Mini is genuinely unsure about a fact that the expert knows ($Delta H > 0$), the gate blends the expert in and corrects any bias with exact importance weights.
2. *Loop-Speculative Drafting ($k=1 arrow.r k=3$):* Because 1 loop of Mini costs half the layer compute of 3 loops, SMC drafts 8-token chunks rapidly at $k=1$ and verifies the whole chunk in *one parallel $k=3$ pass*—running *$5.28 times$ faster* on GPU than vanilla MCMC ($1.57$ s vs. $8.31$ s per trace).

#figure(
  kind: image,
  image("figures/fig3_fws_verification.svg", width: 96%),
  caption: [
    *Replacing slow MCMC with parallel Entropy-Gated SMC.* *(A)* Mathematical sanity check confirming our sampler hits the exact analytical target distribution even when the proposal is heavily skewed. *(B)* Across our 81-state off-policy shock benchmark, Entropy-Gated SMC ($K=16$) reaches $"TV" = 0.048$ ($0.038$ across the weighted particle cloud) in *4 batched forward passes*, beating 180 sequential steps of vanilla FwS MCMC by nearly $10 times$ in accuracy.
  ],
) <fig:fws-gate>

== Stage 2 (E2): Zero-Extra-VRAM Elastic Loop Self-Distillation

#plain-words[
  Inkling-2-Mini in `bf16` already takes \~53 GB of GPU memory on a single card, leaving no room to load a second 53 GB teacher model. We get a free teacher by simply switching our LoRA adapter _off_ for one no-grad pass at $k=3$ loops, then switching it _on_ at $k in \{1, 2, 3, 4\}$ loops to match it.
]

Inside Halo's `DistributedSFTTrainer`, we train rank-16 LoRA adapters ($Delta theta$, $7.72"M"$ parameters) on Mini's text attention layers while keeping the 128 routed experts frozen. On each step, every GPU rank picks the same loop count $k$ from a deterministic step hash (needing zero extra cross-GPU communication) and minimizes a blend of answer accuracy and fp32 reverse-KL alignment to the frozen 3-loop base model:
$
  cal(L)_"elastic" (Delta theta) = bb(E)_(k tilde.op p(k)) [
    (1 - alpha) cal(L)_"CE" (p_(theta_0 + Delta theta)^((k)), y)
    + frac(alpha T^2, |cal(S)|) sum_(t in cal(S)) D_"KL" ( p_(theta_0 + Delta theta)^((k))(dot | x_(<t)) || p_(theta_0)^((3))(dot | x_(<t)) )
  ].
$

#hypothesis("H1", "Same Quality at Lower Depth, Higher Quality When Looping Longer")[
  Our elastic LoRA checkpoint evaluated at $k=2$ ($-25\%$ layer calls) and $k=1$ ($-50\%$ layer calls) will beat a compute-matched fixed-$k=3$ LoRA SFT control evaluated at the same depths, while maintaining general capabilities on Halo's retention checks.
]

== Stage 3 (E5): Comparing to Traditional RL—and Using Cheap 1-GPU Loop-GRPO in Concert

#plain-words[
  Self-distillation teaches 1-loop and 2-loop passes to _imitate_ the 3-loop teacher, which aligns their hidden states fast—but imitation alone cannot beat the teacher or reward finishing in fewer loops. Conversely, running traditional RL _before_ distillation gives passes 1 and 2 only a sparse pass/fail signal when they can barely speak yet. So we test traditional RL head-to-head _and_ run a cheap 1-GPU RL sharpening pass _after_ elastic distillation ("distill to align, RL to sharpen").
]

*Choosing an RL strategy that fits 1 GPU and Inkling-2-Mini.* Standard PPO requires a second 53 GB value/critic model in memory, and online GRPO requires a multi-GPU vLLM rollout cluster (plus Halo 1.3.0 explicitly refuses live `adapter_sync` on `inkling2_loop`). Instead, we build on Halo's native *`OfflineGRPOTrainer`* @shao2024deepseekmath @ahmadian2024back (`halo launch grpo/offline`), which needs *zero rollout server, zero critic, and zero extra reference-model VRAM*:
- *Group-relative baseline ($G = 8$):* For each prompt $q$, we group rollouts across loop counts $k in \{1, 2, 3, 4\}$ and score them with a *compute-penalized verifiable reward* (plus Halo's native `whitecircle` policy score via `halo run score-offline-grpo`):
  $
    R(y, k | q) = r_"accuracy" (y, q) + gamma_"WC" r_"whitecircle" (y, q) - lambda_"loop" (k - 1).
  $
  When an easy problem is solved at every depth, $k=1$ earns the highest group advantage; when only $k >= 3$ solves a multi-hop problem, positive advantage concentrates on deeper loops.
- *1-GPU chunked fp32 scoring (\~\$12 / 2.5 H200-hrs):* Setting `use_chunked_grpo_logprobs: true` avoids materializing `[B, T, 201024]` full-vocab logits, while PEFT computes Schulman's $k_3$ KL reference anchor ($e^Delta - Delta - 1$) live by toggling `disable_adapter()`.

#figure(
  kind: image,
  image("figures/fig4_rl_concert.svg", width: 100%),
  caption: [
    *17-run, 3-seed local GPU benchmark (`E5`) comparing Traditional GRPO vs. Elastic Self-Distillation vs. Both in Concert under an identical 750-step post-training budget from the same pretrained $k=3$ base.* *(A)* Single-depth `Fixed-k=3 GRPO` sharpens $k=3$ ($76.9\% arrow.r 80.2\%$) but leaves $k=1$ broken ($33.1\%$). `Cold-Start Multi-k GRPO` (RL alone across $k=1..4$) recovers $k=1$ ($78.0\%$) but degrades on unseen $k=8$ loops ($72.6\%$). *(B)* Running *Elastic Distillation followed by Loop-GRPO* achieves the highest 1-loop 2-hop accuracy (*$69.8\%$*), preserves flat $k=8$ extrapolation (*$78.5\%$*), and reduces forgetting on a held-out unrewarded task (`assoc`, $+1.9$ pts vs. Elastic alone).
  ],
) <fig:e5-rl>

== Stage 4 (E4): Looped Contrastive Heads for Instant Typed Decisions

#plain-words[
  Once Mini's internal loops are aligned across $k=1..4$, we add two tiny 2-layer projection heads ($4.7"M"$ parameters) so the model can pick actions, rate rubrics, and flag risks by vector similarity—zero text generation required.
]

Following Contrastive-LM @contrastivelm2026, candidate actions $\{a_1, dots, a_C\}$ are embedded once offline at full depth $k^star = 3$ into unit vectors $phi_a (h_(a_j)^((3)))$. At live decision time, only the current state $s$ runs through $k$ loops to produce $phi_s (h_s^((k)))$, yielding calibrated probabilities in one dot-product sweep:
$
  P_"CLM" (a_i | s; k) = frac(exp(e^lambda chevron.l phi_s (h_s^((k))), phi_a (h_(a_i)^((3))) chevron.r), sum_(j=1)^C exp(e^lambda chevron.l phi_s (h_s^((k))), phi_a (h_(a_j)^((3))) chevron.r)).
$
We train the heads with symmetric InfoNCE (`mnrl`) plus soft probability distillation from *SubQ Snap* (`/v1/systemone`) and *Baseten Decision Models* (`mammoth-27b`), exposing the three typed primitives popularized by Jev and CLMs: `Choice` (best option), `Noul` (truth/risk gate), and `Score` (expected rubric rating).

= Testing the "Dead Fish" in Every Idea

In 2009, neuroscientists put a *dead Atlantic salmon* into an MRI scanner, showed it photographs of human emotions, and ran a standard statistical pipeline @bennett2009salmon. Because they skipped proper controls, the software lit up with "statistically significant brain activity" inside a dead fish.

Fast ML competitions carry the exact same risk: a chart can look exciting because of prompt leakage, memorizing a tiny benchmark, or simply training for more steps. Every stage of our project must beat an explicit negative control (@tab:deadfish)—and our live dashboard highlights any treatment whose 95% confidence interval overlaps its control in bright red.

#deadfish-box("Five Real Bugs & Shortcuts Our Dead-Fish Tests Already Caught")[
  1. *Shuffled-label & frozen-core checks passed on GPU:* Training our pilot model on shuffled labels stayed dead flat at $15.1\%$ chance across $k = 1..8$; freezing a random core gave $+0.5\%$ loop gain vs. $+43.6\%$ recovery for real elastic training.
  2. *A subtle temperature bug in MCMC:* Dividing `log_softmax(logits)` by temperature $T$ is _not_ equal to `log_softmax(logits / T)` because the normalizing constant changes with $T$. Our exact stationary-distribution test caught and fixed this before any training data was generated.
  3. *Why naive KL-gating fails on style clashes:* When an external teacher uses an unusual word where the base model is already sure of its own grammar, KL divergence spikes—tricking a naive KL gate into copying the unnatural word! Our 81-state shock test exposed this and led directly to our *entropy-reduction gate* ($Delta H$).
  4. *A "Clever Hans" 1-layer table shortcut:* Testing a 1-layer model on fixed-order 8-node pointer chasing (`khop2`) revealed it scored $100\%$ at $k=1$ by packing all 8 fixed slots ($24$ bits) across 6 attention heads into one MLP lookup—teaching us to randomize key-value order for our Mini depth evals.
  5. *Asymmetric RL collapse under noisy rewards (`reinforce` vs. Halo's `prob_weighted`):* Feeding coin-flip `Bernoulli(0.5)` rewards into unweighted `reinforce` ($-log pi dot A$) with negative-advantage `min_log_prob` clamping caused rare garbage tokens to ratchet upward one-way (crashing true-token probability from $85\% arrow.r 13.9\%$), whereas Halo's default `prob_weighted` objective ($-pi dot A$) weights rare-token noise by $pi approx 0$ and held $72.5\%$ even under pure random noise.
]

#figure(
  [
    #set text(size: 8.4pt)
    #table(
      columns: (0.45fr, 1.25fr, 1.5fr, 1.55fr),
      align: (center, left, left, left),
      stroke: none,
      table.hline(stroke: 1.0pt + c-ink),
      table.header(
        [*Stage*],
        [*What We Claim*],
        [*Dead-Fish / Baseline Control*],
        [*When We Stop or Pivot*],
      ),
      table.hline(stroke: 0.5pt + c-rule),
      [*E0*],
      [Elastic loops scale System-1 accuracy cleanly],
      [Shuffled labels; frozen random core; 128-item memorization pool vs. fresh generator],
      [Reject pipeline if shuffled labels move above chance CI or frozen core scales with $k$. *(Passed)*],
      [*E1*],
      [Unmodified Inkling-2-Mini relies on its 3 loops],
      [Shuffled answer-key grading on all MC tasks; batch-padding invariance test ($< 3 times 10^(-7)$)],
      [If $k=3$ never beats $k=1$ on base Mini, pivot main story to Contrastive Heads (E4).],
      [*E2*],
      [Elastic self-distillation unlocks fast $k=1, 2$],
      [*Compute-matched fixed-$k=3$ LoRA SFT* trained on identical data and steps],
      [Must beat fixed-$k=3$ SFT at $k in \{1, 2\}$ with non-overlapping paired 95% bootstrap CI.],
      [*E3*],
      [Entropy-Gated SMC prevents forgetting],
      [Standard LoRA SFT on raw off-policy `gpt-oss-120b` traces; particle $"ESS"/K$ monitor],
      [Flag chain if $"ESS"/K < 0.12$ or answer verifier $< 95\%$; must beat raw SFT on General Check.],
      [*E5*],
      [Elastic + 1-GPU Loop-GRPO beats RL or Distill alone],
      [Traditional fixed-$k=3$ GRPO; cold-start multi-$k$ GRPO; coin-flip `Bernoulli(0.5)` reward control],
      [Keep post-elastic GRPO stage only if it improves fast-$k$ accuracy or retention over Elastic alone.],
      [*E4*],
      [Looped CLM trades loop latency for judge IQ],
      [Shuffled state-action pairs; $k=1$ CLM; log-prob baseline; SubQ Snap & Baseten baselines],
      [Only merge E4 into headline checkpoint if it beats token log-prob speed-accuracy frontier.],
      [*E7*],
      [Zero-shot OOD & `itch.io` novel-rule transfer],
      [Neutral action keys (zero `criteria` hints); 4 unseen MIT `itch.io` jam games; shuffled-rule control],
      [Must beat $k=1$ and 2B System-1 on novel `itch.io` mechanics without any game training data.],
      table.hline(stroke: 1.0pt + c-ink),
    )
  ],
  caption: [
    *Falsification gates across all five stages*, mirroring Halo's 7-step judging pipeline (3-seed rerun, fresh unseen items, contamination check, general-capability regression check, and top-5 retraining).
  ],
) <tab:deadfish>

= Out-of-Distribution & Novel Game Evaluation: Quake, DOOM, and Open-Source `itch.io` Games

Standard benchmarks like MMLU or GSM8K live squarely inside every modern model's pretraining distribution: a shallow single-pass network can often score well by recalling familiar textbook templates rather than tracing multi-step consequences. To test whether *Looping, Fast and Slow* produces a genuinely general decision engine, we evaluate *strictly out-of-distribution (OOD)*—with *zero game trajectories* in SFT, SMC, or Loop-GRPO—across *two escalating tiers of novelty* (`loopwork.arena.ood_itch`), all playable and recordable to 1280×720 WebM/MP4 video inside our HuggingFace Space (`space/`):

#plain-words[
  *Why combine 1990s classics (DOOM & Quake) with obscure `itch.io` indie games?* Famous classics like *DOOM* and *Quake* are unbeatable tests of *real-time physics + latency coupling* (if a model takes 1.1 seconds to write a chain-of-thought paragraph, it gets hit by a Railgun slug before acting). However, a skeptic could argue that large models have read Wikipedia pages and strategy guides about DOOM and Quake during pretraining. Pairing them with *fresh, open-source indie and game-jam releases from `itch.io`*—where *zero strategy guides exist* and the model sees the rules for the first time in the prompt—closes the memorization loophole completely.
]

- *Tier 1 — Nostalgic Real-Time Physics OOD (4-Model Quake Deathmatch & Real 1993 DOOM WASM):* In *Quake Arena (`DM4: The Bad Place`)*, four distinct models (`Loopwork Auto-k`, `Baseten Mammoth-27B` @baseten2026systemone, `SubQ Snap` @subq2026snap, `TypeSafe Jev` @typesafe2026jev, `Joey-2B`, or `gpt-oss-120b` CoT) fight simultaneously with *Railgun*, *Rocket Launcher*, *Lightning Gun*, and *3× Quad Damage*, where each provider's measured `ms` latency physically lags its target perception. Alongside it, id Software's actual GPLv2 *`linuxdoom-1.10` WASM* (`doom1.wad` _E1M1 Hangar_) tests 12 Hz zero-token hardware control from live C `players[0]` RAM, complemented by *1989 Versus Tetris*, *1980 Pac-Man*, and *5.0s Hyperbullet Chess*.
- *Tier 2 — Contamination-Free `itch.io` Indie & Game-Jam Novelty (`E7`):* We vendor and benchmark four MIT-licensed indie/jam games from `itch.io` whose rulesets must be composed on the fly from neutral controller/coordinate actions (`criteria` stripped of all evaluative hints):
  1. *`UNDERRUN` (`phoboslab`, js13k / `itch.io` MIT, live 3D WebGL in `space/`)* @szablewski2018underrun: Twin-stick cyber-dungeon where `entity_sentry_t` fires plasma _only_ when $"dist" < 48$ while player plasma reaches $62$, and 2.0s post-hit `_last_damage` i-frames enable last-CPU level warps.
  2. *`MAGNET BLOCKS` (`abagames.itch.io`, Kenta Cho MIT)* @cho2023crispgamelib: Novel $N times N$ magnetic-bar placement (`[N, .., S]`, length $>= 2$) forbidding orthogonal `N-N` or `S-S` adjacency while avoiding unsolvable $1 times 1$ orphan cells.
  3. *`POCKET DIMENSIONS RL` (`laurheth.itch.io`, 7DRL Challenge MIT)*: Non-combat Portal Wizard roguelike (melee is fatal; max 1 held portal; _Hot Coffee_ melts blocking _Glacier_ tiles; closing an adjacent portal severs monster pursuit across pocket realities).
  4. *`CARD Q` (`abagames.itch.io`, Kenta Cho MIT)* @cho2023crispgamelib: Real-time 5-column queue race where pulling a front-row card $plus.minus 1 mod 13$ onto a center pile shifts its column down to unlock multi-card combos before an AI timer steals the pile.

#deadfish-box[Action-Description Hint Leakage (`E6` Annotated vs. `E7` Neutral Schemas)][
  Comparing our annotated tactical suite (`E6`) against strict neutral-action OOD (`E7`) exposed a critical evaluation trap for decision models. When `criteria` descriptions explain consequences (e.g., _"switch to zero-self-damage beam"_), tiny single-pass `baseten-joey-2b` (`2B`) scores *91.7%*. Stripping `criteria` to raw neutral keys/coordinates (`CMD_WEAPON_2`, `BAR_N(1,1)_S(0,1)`, `PULL_COL_0`) causes `joey-2b` to drop to *43.8%* (*25.0%* captured by 1-hop greedy traps), while `gpt-oss-120b` CoT drops to *43.8% at 1,188 ms* (about $14 times$ over the 83 ms 12 Hz DOOM budget). Larger `/v1/systemone` models hold up (`75.0%` on `elephant-9b`, `87.5%` on `mammoth-27b`, `bison-31b` and `groundhog-26b`). Our zero-shot abstract-graph looped model (`Loopwork Auto-k`, trained with *zero* game vocabulary) reaches *75.0% at 2.62 average passes* with no trap captures in a clean-checkout rerun (Baseten Sandbox, CPU), against *25.0%* for the shuffled-rule dead-fish control. Across machines the same code gives 75.0–93.8% for Loopwork and 18.8–25.0% for the control: CPU and GPU numerics move individual items on a 16-scenario suite, but never close the gap.
]

#figure(
  image("figures/fig5_ood_novel_games.svg", width: 100%),
  caption: [
    *Live Zero-Shot Out-of-Distribution & `itch.io` Novelty Benchmark (`E7`, neutral action keys, zero game training).* *(A)* Removing `criteria` hints separates model sizes: `Joey-2B` (`43.8%`, `25%` trap capture) versus `Mammoth-27B`, `Bison-31B` and `Groundhog-26B` (`87.5%`). *(B)* Verbal CoT (`gpt-oss-120b`, `1,188 ms`) misses real-time game budgets by about $14 times$; zero-token `/v1/systemone` models answer in under 130 ms, and zero-shot *Elastic Auto-$k$* (`75.0%`, `2.6` passes) in single-digit milliseconds. Clean-checkout rerun in a Baseten Sandbox.
  ],
) <fig:ood-games>

= Scaling Beyond One GPU: Cost Sweet Spot & Post-Test Adaptations

#plain-words[
  Running on a single GPU (`EP1`) is great for fast smoke checks, _but over-optimizing our plan for 1 GPU leaves both accuracy and money on the table_. On one card, `53 GB` of static weights crowds out cheaper `80 GB H100s`, forces all 128 experts and the router to stay frozen, and limits us to training one sampled loop depth per step. Sharding the 128 experts across *4× 80 GB H100s (`bf16 EP4`)* drops weights to *`16 GB/GPU`*—finishing *3.8× faster at lower total dollar cost* on an identical run, or unlocking full *Expert LoRA + Router + All-Pass Deep Supervision* in under 95 minutes.
]

*How Inkling-2-Mini parallelizes in Halo 1.3.0.* Because Mini uses short causal convolutions on K/V, relative-flex attention biases, and loop restarts from prelude block states, Halo refuses Tensor (`TP`), Pipeline (`PP`), and Context Parallelism (`CP`) by name. *Expert Parallelism (`EP` $in \{2, 4, 8\}$) + FSDP2 ZeRO-2* is Mini's native multi-GPU axis: each rank holds $128 / "EP"$ routed experts while FSDP2 shards non-expert layers and preserves `fp32` inter-pass messages (`_fp32_interlayer_residual`). Crucially, while Halo's `frozen_quantized_experts: true` keeps packed `NVFP4`/`MXFP8` banks tiny for fast attention-only sweeps, `merge_peft_adapters.py` cannot fold expert LoRA into packed 4-bit tensors. Our production multi-GPU config (`configs/inkling2-mini-ep4-expert-lora.yaml`) therefore runs *`bf16` sharded `EP4`* with `merge_expert_lora_on_save: true`, exporting a standalone merged `bf16` HuggingFace checkpoint that Halo's judging suite loads directly.

#figure(
  [
    #set text(size: 8.3pt)
    #table(
      columns: (1.58fr, 0.85fr, 1.12fr, 1.45fr, 0.72fr, 0.72fr, 0.75fr),
      align: (left, center, center, left, center, center, center),
      stroke: none,
      table.hline(stroke: 1.0pt + c-ink),
      table.header(
        [*Cluster Topology*],
        [*Weights/GPU*],
        [*Peak / Cap*],
        [*What Trains (8k Packed)*],
        [*Merged HF?*],
        [*300-St Time*],
        [*Run Cost*],
      ),
      table.hline(stroke: 0.5pt + c-rule),
      [#text(fill: c-crimson)[1× H100 80GB (`EP1`)]], [#text(fill: c-crimson)[53.5 GiB]], [#text(fill: c-crimson)[86.7 / 77 GiB]], [#text(fill: c-crimson)[OOM inside expert GLU]], [—], [—], [#text(fill: c-crimson)[OOM]],
      [1× H200 141GB (`EP1`)], [53.5 GiB], [86.7 / 135 GiB], [Attn LoRA · `sampled_k`], [Yes], [4.17 h], [\$18.92],
      [2× H200 (`NVFP4 EP2`)], [10.9 GiB], [42.1 / 135 GiB], [Attn LoRA · `all_passes`], [Attn only], [2.40 h], [\$21.83],
      [*4× H100 80GB (`bf16 EP4`)*], [*16.0 GiB*], [*40.6 / 77 GiB*], [*Attn LoRA · `sampled_k` (iso)*], [*Yes*], [*1.10 h*], [*\$17.45*],
      [*4× H100 80GB (`bf16 EP4`)*], [*16.0 GiB*], [*43.4 / 77 GiB*], [*Attn + Expert LoRA + Router + `all_passes`*], [*Yes*], [*1.58 h*], [*\$24.96*],
      [8× H200 (`bf16 EP8`)], [9.1 GiB], [34.5 / 135 GiB], [Attn + Expert + `all_passes` (36× all-to-all tax)], [Yes], [0.83 h], [\$30.24],
      table.hline(stroke: 1.0pt + c-ink),
    )
  ],
  caption: [
    *1-GPU vs. Multi-GPU cost & capability comparison (`loopwork plan-multigpu`, calibrated to Halo's 50 s/step `1× H200` measurement at 16 packed 8k windows/step).* `4× H100 (EP4)` unlocks standard 80 GB H100 pools, cuts iso-run wall-clock from $4.17"h" arrow.r 1.10"h"$ at lower total USD ($\$17.45$ vs. $\$18.92$), and for $+\$6$ unlocks full 128-expert + router + simultaneous 4-pass training, whereas `EP8` hits diminishing all-to-all dispatch returns on 16 local experts/GPU.
  ],
) <tab:multigpu-cost>

*What changes after our initial diagnostic tests (`E1` & 10-step `E2` smoke).* Rather than locking into one rigid recipe before seeing Mini's live measurements, our multi-GPU production run adapts automatically along four concrete test triggers (implemented in `loopwork.multigpu`):
1. *Unfreezing the 128 experts & router when attention-only LoRA leaves a $> 3\%$ gap:* If the 1-GPU attention-only smoke ($7.72"M"$ params) leaves a $> 3.0\%$ accuracy gap between $k=1$ and $k=3$ on factual or math tasks, `EP4` turns on Halo's *native grouped Expert LoRA* (`gate_up_proj`, `down_proj` at `lora_r: 16`, 16-byte stride aligned) plus *`lora_modules_to_save: [router]`* (using Halo's DP-averaged router gradient hook so pass-1 token routing adapts alongside attention).
2. *Upgrading from `sampled_k` to simultaneous `all_passes` deep supervision:* In Pilot `E0`, supervising passes $1..4$ together (`elastic_deepsup`) beat 1-sampled-pass-per-step (`elastic_u14`) by *+9.2 points at $k=1$*. `EP4`'s `33+ GiB/GPU` free VRAM paired with our token-chunked `fp32` KL loss (`divergence_chunk_tokens: 512`, preventing `26 GiB` `[N, 200058]` float32 spikes) unlocks full `all_passes` supervision at 8k context.
3. *Unfreezing `fp32` inter-pass message gates if Pass $1 arrow.r 2$ KL exceeds $0.35$ nats:* If `E1`'s inter-pass KL heatmap pinpoints an early-exit bottleneck in layers 6–17's recurrent bridge, we add the 12 looped layers' rank-64 `fp32` message gates (`q/k/v/mlp_message_gate`, $approx 7.1"M"$ params) to `lora_modules_to_save`.
4. *Distributed `DeepEP` collective-symmetry guard:* Under `EP4`, every rank _must_ run the exact same loop count $k$ and execute the frozen $k=3$ teacher pass even if one rank's truncated micro-batch holds zero supervised labels—otherwise `DeepEP` all-to-all dispatches deadlock across ranks. Both invariants are enforced and unit-tested in `loopwork.elastic`.

= Repository Workflow, Compute Budget & Schedule to Dec 13

*How competition publishing works (private now, public at cutoff).* Per White Circle's competition rules, all active development happens inside a *private* GitHub copy (`halo-private`, created from Halo's `competition` branch by `setup.sh`) with the `halo-competition` GitHub App installed. Every \~30 minutes, the App silently snapshots our pushed branches to establish priority timestamps while keeping our methods private. Only when we are ready for final judging—before *Saturday, December 13 at 11:59 PM PT*—do we push the matching branch + `competition/submission.yaml` (`final_review: true`) to our public `halo` fork, flip our HuggingFace model, datasets, and Space to public, and link our announcement post.

*Hybrid 1-GPU + 4-GPU compute budget (\~\$195 across partner credits, $> 40\%$ safety buffer):*
- *Cached & API-offloaded ($0$ GPU-hrs):* Inkling-2-Mini weights ($52.8$ GB) and 6 eval suites are already cached on our Modal volume; expert trace generation and baseline decision scores use Baseten Model APIs (`gpt-oss-120b`, `mammoth-27b`) and SubQ Snap.
- *E1 Diagnostic Sweep & 10-Step Smokes (`1× H200 EP1`, $approx 2.5$ GPU-hrs, \~\$11):* Zero-NCCL single-card $k=1..8$ baseline sweep + inter-pass KL & expert-routing audit to trigger our multi-GPU adaptation rules.
- *E3 Parallel Loop-Speculative SMC Data Projection (`2× H200` data-parallel, $approx 8$ GPU-hrs / $4$ wall-hrs, \~\$36):* Embarrassingly parallel 2-worker SMC trace generation (zero cross-GPU communication tax) + retention audit.
- *E2 Adapted Multi-GPU Elastic Run + Fixed-$k=3$ Control (`4× H100 bf16 EP4`, $approx 16$ GPU-hrs / $4$ wall-hrs, \~\$63):* Full Attention + Grouped Expert LoRA + Router with `all_passes` supervision and merged `bf16` HF export.
- *E5 Multi-GPU Offline Loop-GRPO Baseline & Concert Sharpening (`4× H100 EP4`, $approx 7$ GPU-hrs / $1.8$ wall-hrs, \~\$28):* Wider $G=16$ multi-depth groups (`accuracy` + `whitecircle` rewards, chunked fp32 log-probs).
- *E4 Contrastive Decision Head + 3-Seed Fresh-Item Reruns (`4× H100 EP4`, $approx 14$ GPU-hrs / $3.5$ wall-hrs, \~\$55):* Dual-encoder training + final 3-seed verification.

*Day-by-day schedule:* *Dec 8* — push codebase & Typst proposal to `halo-private`, run `1× H200` E1 sweep & run `loopwork plan-multigpu` on measured E1 gaps; *Dec 9* — launch adapted `4× H100 EP4` E2 elastic run vs. fixed-$k=3$ control (\~1.6 wall-hrs each); *Dec 10* — `2× H200` E3 SMC projection & `4× H100 EP4` E5 Loop-GRPO concert sharpening; *Dec 11* — E4 Contrastive Decision Head & 3-seed fresh-item evaluations; *Dec 12* — wire merged checkpoints into the HuggingFace Space Arena & finalize model/dataset cards; *Dec 13 (by 3:00 PM PT, 9-hour safety buffer)* — clean-checkout reproduce test, `trufflehog` secret scan, and final public push.

#bibliography("refs.bib", title: [References], style: "ieee")
