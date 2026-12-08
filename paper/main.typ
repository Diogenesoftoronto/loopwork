#import "template.typ": *

#show: proposal.with(
  title: [How Many Loops Does a Thought Need?],
  subtitle: [Turning a Looped Transformer into an Elastic-Speed Decision Engine on White Circle's Halo],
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
    [*Why we cannot just change the loop count out of the box:* Across 45 local GPU pilot runs, a model trained only at $k=3$ loops scores *83.4%* at 3 loops, but crashes to *34.8%* at 1 loop and *48.4%* at 6 loops.],
    [*Elastic training fixes the crash—and makes 1 loop smarter:* Training all loop depths $k in \{1..4\}$ together lifts 1-loop accuracy to *78.4%* (beating a model trained _only_ for 1 loop by *+14.1 points*) and stays stable out to 8 loops (*78.6%*).],
    [*5.3× faster data shaping without forgetting:* To prevent fine-tuning from erasing general knowledge, we replace slow Metropolis-Hastings MCMC sampling with *Entropy-Gated Loop-Speculative SMC*, verified $5.28 times$ faster on GPU.],
    [*Every claim has a "dead fish" trap test:* Shuffled labels, frozen random cores, and exact mathematical checks already caught four subtle bugs and shortcuts before we spent a dollar of cloud GPU budget.],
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

= Our Three-Stage Post-Training Plan on Inkling-2-Mini

Armed with these pilot findings, we post-train *Inkling-2-Mini* on Halo 1.3.0 in four gated steps (`E1` through `E4`), starting with a zero-training diagnostic sweep (`E1`) across $k in \{1..8\}$ on MMLU, ARC, HellaSwag, LAMBADA, arithmetic, and WikiText-103.

// Clean horizontal pipeline diagram
#figure(
  kind: image,
  block(
    width: 100%,
    fill: c-surface,
    stroke: 0.65pt + c-rule,
    radius: 4.5pt,
    inset: (x: 12pt, y: 10pt),
  )[
    #set text(font: font-sans, size: 8.3pt)
    #grid(
      columns: (1fr, auto, 1.15fr, auto, 1.1fr),
      align: horizon + center,
      column-gutter: 7pt,
      block(width: 100%, fill: white, stroke: 0.7pt + c-indigo, radius: 3.5pt, inset: 8pt)[
        #text(weight: "bold", fill: c-indigo, size: 8.8pt)[Stage 1 · On-Policy Data (E3)] \
        #v(3pt)
        #text(size: 8.0pt, fill: c-body)[Rewrite expert answers into Mini's own voice using *Entropy-Gated Loop-Speculative SMC* ($5.3 times$ faster than MCMC) so fine-tuning doesn't erase prior skills.]
      ],
      text(size: 13pt, fill: c-muted)[$arrow.r$],
      block(width: 100%, fill: c-teal-bg, stroke: 0.9pt + c-teal, radius: 3.5pt, inset: 8pt)[
        #text(weight: "bold", fill: c-teal, size: 8.8pt)[Stage 2 · Elastic Loops (E2)] \
        #v(3pt)
        #text(size: 8.0pt, fill: c-body)[Train attention LoRA ($r=16$) across *$k in \{1, 2, 3, 4\}$ loops*. Temporarily turn off LoRA (`disable_adapter()`) at $k=3$ to get an exact base teacher for *0 GB extra VRAM*.]
      ],
      text(size: 13pt, fill: c-muted)[$arrow.r$],
      block(width: 100%, fill: c-verm-bg, stroke: 0.7pt + c-verm, radius: 3.5pt, inset: 8pt)[
        #text(weight: "bold", fill: c-verm, size: 8.8pt)[Stage 3 · Contrastive Heads (E4)] \
        #v(3pt)
        #text(size: 8.0pt, fill: c-body)[Attach small state & action projection heads ($4.7"M"$ params) distilled from *SubQ Snap* & *Baseten* for instant `Choice`, `Noul`, and `Score` decisions.]
      ],
    )
  ],
  caption: [
    *Overview of the three-stage post-training pipeline.* Each stage solves one concrete failure mode: Stage 1 prevents catastrophic forgetting, Stage 2 unlocks 1-to-4+ loop elasticity on a single GPU, and Stage 3 removes token generation entirely for structured System-1 decisions.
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

== Stage 3 (E4): Looped Contrastive Heads for Instant Typed Decisions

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

#deadfish-box("Four Real Bugs & Shortcuts Our Dead-Fish Tests Already Caught")[
  1. *Shuffled-label & frozen-core checks passed on GPU:* Training our pilot model on shuffled labels stayed dead flat at $15.1\%$ chance across $k = 1..8$; freezing a random core gave $+0.5\%$ loop gain vs. $+43.6\%$ recovery for real elastic training.
  2. *A subtle temperature bug in MCMC:* Dividing `log_softmax(logits)` by temperature $T$ is _not_ equal to `log_softmax(logits / T)` because the normalizing constant changes with $T$. Our exact stationary-distribution test caught and fixed this before any training data was generated.
  3. *Why naive KL-gating fails on style clashes:* When an external teacher uses an unusual word where the base model is already sure of its own grammar, KL divergence spikes—tricking a naive KL gate into copying the unnatural word! Our 81-state shock test exposed this and led directly to our *entropy-reduction gate* ($Delta H$).
  4. *A "Clever Hans" 1-layer table shortcut:* Testing a 1-layer model on fixed-order 8-node pointer chasing (`khop2`) revealed it scored $100\%$ at $k=1$ by packing all 8 fixed slots ($24$ bits) across 6 attention heads into one MLP lookup—teaching us to randomize key-value order for our Mini depth evals.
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
      [*E4*],
      [Looped CLM trades loop latency for judge IQ],
      [Shuffled state-action pairs; $k=1$ CLM; log-prob baseline; SubQ Snap & Baseten baselines],
      [Only merge E4 into headline checkpoint if it beats token log-prob speed-accuracy frontier.],
      table.hline(stroke: 1.0pt + c-ink),
    )
  ],
  caption: [
    *Falsification gates across all five stages*, mirroring Halo's 7-step judging pipeline (3-seed rerun, fresh unseen items, contamination check, general-capability regression check, and top-5 retraining).
  ],
) <tab:deadfish>

= The Interactive HuggingFace Space: Watching Loops Fight Latency Live

Numbers in a table tell you accuracy, but they don't let you _feel_ why trading 20 milliseconds of loop time for a smarter decision matters. Taking inspiration from TypeSafe's real-time *Jev Doom Demo* @typesafe2026jev, we built an interactive *Loopwork Arena HuggingFace Space* (`space/`) with four visual environments specifically designed to put *thinking depth ($k$) vs. wall-clock reaction latency* to the test:

#grid(
  columns: (1fr, 1fr),
  column-gutter: 11pt,
  row-gutter: 10pt,
  block(width: 100%, fill: c-surface, stroke: 0.6pt + c-teal, radius: 4pt, inset: 9.5pt)[
    #text(font: font-sans, size: 9.1pt, weight: "bold", fill: c-teal)[1. LoopFighter: Latency vs. Depth Duel]
    #v(3pt)
    #set text(size: 8.7pt)
    Pit *$k=1$ Reflex* (18 ms cooldown), *$k=4$ Deep Taktik* (48 ms cooldown), *Elastic Auto-$k$*, or a human player against each other in a live 2D tactical fighting game. At point-blank range, $k=4$ gets jabbed _while still looping_; against 2-step feints and traps, $k=1$ bites on the fake. Elastic Auto-$k$ exits at $k=1$ on obvious jabs and loops to $k=4$ on feints—winning the matchup.
  ],
  block(width: 100%, fill: c-surface, stroke: 0.6pt + c-verm, radius: 4pt, inset: 9.5pt)[
    #text(font: font-sans, size: 9.1pt, weight: "bold", fill: c-verm)[2. System-1 Corridor ("Doom" Telemetry HUD)]
    #v(3pt)
    #set text(size: 8.7pt)
    A pseudo-3D raycasted corridor & tactical radar running at 10+ Hz. Structured state (projectiles, cover, ammo, line-of-sight) feeds the Contrastive Head, driving live `Choice` action bars, a `Noul` ambush detector, and a `Score` threat meter—zero text tokens generated.
  ],
  block(width: 100%, fill: c-surface, stroke: 0.6pt + c-indigo, radius: 4pt, inset: 9.5pt)[
    #text(font: font-sans, size: 9.1pt, weight: "bold", fill: c-indigo)[3. WikiHop Speedrun (Six Degrees of Wikipedia)]
    #v(3pt)
    #set text(size: 8.7pt)
    Race $k=1$ vs. $k=3$ vs. Elastic from a start Wikipedia article to a distant target concept against a live wall-clock timer. Outgoing links are pre-embedded as contrastive actions; $k=1$ clicks fast on surface word overlap and hits dead ends, while extra loops spot 2-hop conceptual bridges.
  ],
  block(width: 100%, fill: c-surface, stroke: 0.6pt + c-crimson, radius: 4pt, inset: 9.5pt)[
    #text(font: font-sans, size: 9.1pt, weight: "bold", fill: c-crimson)[4. Web Search & White Circle Guardrail Router]
    #v(3pt)
    #set text(size: 8.7pt)
    Streams live web-research tool calls alongside subtle indirect prompt injections retrieved from scraped pages. Shows how a White Circle-style guardrail using Elastic Mini clears clean search results in 1 fast loop while escalating suspicious multi-hop payloads to 4 loops.
  ],
)

= Repository Workflow, Compute Budget & Schedule to Dec 13

*How competition publishing works (private now, public at cutoff).* Per White Circle's competition rules, all active development happens inside a *private* GitHub copy (`halo-private`, created from Halo's `competition` branch by `setup.sh`) with the `halo-competition` GitHub App installed. Every \~30 minutes, the App silently snapshots our pushed branches to establish priority timestamps while keeping our methods private. Only when we are ready for final judging—before *Saturday, December 13 at 11:59 PM PT*—do we push the matching branch + `competition/submission.yaml` (`final_review: true`) to our public `halo` fork, flip our HuggingFace model, datasets, and Space to public, and link our announcement post.

*Compute budget (\~90 Hopper GPU-hours across partner credits):*
- *Cached & API-offloaded ($0$ GPU-hrs):* Inkling-2-Mini weights ($52.8$ GB) and 6 eval suites are already cached on our Modal volume; expert trace generation and baseline decision scores use Baseten Model APIs (`gpt-oss-120b`, `mammoth-27b`) and SubQ Snap.
- *E1 Base Mini Loop Sweep ($approx 2$ H200-hrs, \~\$9):* Full $k=1..8$ benchmark + inter-pass KL heatmaps.
- *E2 Elastic vs. Fixed-$k=3$ Control LoRA ($approx 14$ H200-hrs, \~\$64):* 1-GPU EP1 attention LoRA + ablations.
- *E3 Entropy-Gated SMC Data + Retention Run ($approx 10$ H200-hrs, \~\$45):* 4,000 projected traces + General Check comparison against raw off-policy SFT.
- *E4 Contrastive Decision Head + 3-Seed Fresh-Item Reruns ($approx 12$ H200-hrs, \~\$55):* Dual-encoder training + final 3-seed verification, leaving $> 45\%$ compute buffer for clean-checkout reproduction.

*Day-by-day schedule:* *Dec 8* — push initial codebase & Typst proposal to `halo-private`, run E1 sweep on Mini; *Dec 9* — E2 elastic vs. fixed-$k=3$ control LoRA; *Dec 10* — E3 SMC projection & forgetting audit; *Dec 11* — E4 Contrastive Decision Head & 3-seed fresh-item evaluations; *Dec 12* — wire trained checkpoints into the HuggingFace Space Arena & finalize model/dataset cards; *Dec 13 (by 3:00 PM PT, 9-hour safety buffer)* — clean-checkout reproduce test, `trufflehog` secret scan on trajectories, and final public push.

#bibliography("refs.bib", title: [References], style: "ieee")
