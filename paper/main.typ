#import "template.typ": *

#show: proposal.with(
  title: [How Many Loops Does a Thought Need?],
  subtitle: [Elastic-Depth Self-Distillation, Projection-Sampled Midtraining, and Contrastive Decision Heads for Looped Transformers on Halo],
  authors: (
    (
      name: "Loopwork Research Team",
      affiliation: "White Circle Halo Competition · Track ft-inkling (Inkling-2-Mini) & Partner Tracks (Modal, Baseten)",
    ),
  ),
  venue: [Halo Post-Training Proposal],
  date: [December 8, 2026],
  tracks: (
    ("TRACK: FT-INKLING", c-teal-bg, c-teal),
    ("PARTNER: MODAL & BASETEN", c-indigo-bg, c-indigo),
    ("DEAD-FISH VERIFIED", c-crimson-bg, c-crimson),
  ),
  abstract: [
    Autoregressive chain-of-thought scales test-time compute by emitting sequential tokens, incurring high latency on _System-1_ decisions—routing, verification, retrieval, and rapid arithmetic—where an answer is needed in a single forward pass. *Looped transformers* offer an orthogonal axis: scaling _latent recurrent depth_ $D_"eff" = P + k L + C$ by iterating a shared parameter core $k$ times per token. Yet pretrained looped models such as *Inkling-2-Mini* (26.4B parameters; layers 6–17 looped $k^star = 3$ times for 48 layer calls) are brittle outside their pretraining depth. We propose a three-stage post-training stack on *Halo 1.3.0* that turns Inkling-2-Mini into an _elastic-depth System-1 engine and contrastive judge_: *(1) Projection-Sampled Midtraining* via blockwise Metropolis-Hastings (_Finetuning with Sampling_), rewriting off-policy demonstrations onto Mini's native $k^star=3$ manifold to prevent catastrophic forgetting; *(2) Zero-Extra-VRAM Elastic Loop-Depth Self-Distillation*, aligning LoRA student passes $k in \{1, 2, 3, 4\}$ against the in-place frozen base teacher ($k^star=3$, adapter disabled); and *(3) Looped Contrastive Language Model (CLM) Heads*, pairing variable-$k$ state embeddings with pre-embedded candidate actions under InfoNCE and soft decision-teacher distillation from *SubQ Snap* and *Baseten* decision models. Every stage is gated by pre-registered _"dead salmon"_ falsification controls.
  ],
  highlights: (
    [*Off-depth collapse measured (E0, 41 GPU runs):* Fixed-$k=3$ training peaks at *83.4%* ($k=3$) but collapses to *34.8%* at $k=1$ ($-48.6$ pts) and *48.4%* at $k=6$.],
    [*Elastic deep-supervision upgrade:* Multi-pass supervision reaches *78.4%* at $k=1$ ($-50\%$ core compute), extrapolates flat to $k=8$ (*78.6%*), and beats dedicated $k=1$ training (*64.3%*) by *+14.1 pts*.],
    [*Zero-extra-VRAM Halo recipe:* Disabling LoRA adapters in `eval()`/`no_grad()` recovers the exact 52.8 GB bf16 base teacher at $k^star=3$ on a single H200/H100.],
    [*Exact MCMC & dead-fish gates:* Analytical detailed-balance gate ($"TV" < 0.04$ at $T=1.5, beta=2.0$), shuffled-label/key controls, and iso-compute SFT baselines.],
  ),
)

= Motivation & Architectural Opportunity

Modern post-training equates "thinking harder" almost exclusively with generating longer verbal chains of thought. For _System-1_ workloads—agentic tool routing, guardrail scoring, candidate patch ranking, and single-step symbolic lookup—emitting dozens of reasoning tokens defeats the latency budget. Two recent lines of work suggest a sharper design:
1. *Latent recurrent depth* @dehghani2019universal @giannou2023looped @geiping2025scaling, where a transformer iterates a weight-tied block $k$ times before projecting to logits, scaling compute continuously per token without growing parameter memory.
2. *Contrastive & typed decision models* @contrastivelm2026 @subq2026snap, which emit calibrated probabilities over discrete candidate actions in one forward pass rather than generating strings token by token.

The *White Circle Halo Competition* @whitecircle2026halo provides a rare opportunity to unite both ideas at frontier open-weights scale. Halo 1.3.0 natively supports *Inkling-2-Mini* (`thinkingmachines/Inkling-2-Mini`) @thinkingmachines2026inkling2, an Apache-2.0 looped Mixture-of-Experts model ($26.39"B"$ total parameters, hidden size $2304$, $128$ routed experts with top-$8$ routing). Unlike standard 24-layer decoders, Inkling-2-Mini partitions its text tower into three regimes:
- *Pre-loop prelude* (layers $0"–"5$, $P=6$): encodes token representations $h_"pre"$ and attention-residual block states $B_"pre"$.
- *Looped core* (layers $6"–"17$, $L=12$): executed `loop_num_passes` $= k$ times (pretrained at $k^star = 3$). Crucially, pass $m >= 2$ _restarts_ from $(h_"pre", B_"pre")$ while reading four learned-query messages (`message_input`) from pass $(m-1)$ through rank-64 `fp32` gates (`q/k/v/mlp_message_gate`).
- *Post-loop coda* (layers $18"–"23$, $C=6$): maps the final core state to output hidden states and softcapped logits ($V = 200,058$ unpadded).

At its released $k^star = 3$, Mini executes $D_"eff" (3) = 6 + 3(12) + 6 = 48$ decoder-layer calls per token. Because `loop_num_passes` is read dynamically on every forward call, evaluating Mini at $k=1$ ($24$ calls) or $k=2$ ($36$ calls) cuts layer compute by *50%* and *25%* respectively—_provided_ the representations remain aligned across pass counts, and extra passes $k in \{4, 5, 6\}$ refine harder System-1 queries rather than drifting off-manifold.

// Native Typst vector schematic of the proposed architecture
#figure(
  kind: image,
  placement: top,
  scope: "parent",
  block(
    width: 100%,
    fill: c-surface,
    stroke: 0.6pt + c-rule,
    radius: 4pt,
    inset: (x: 10pt, y: 9pt),
  )[
    #set text(font: font-sans, size: 7.7pt)
    #grid(
      columns: (1.05fr, auto, 1.55fr, auto, 1.0fr, auto, 1.65fr),
      align: horizon + center,
      column-gutter: 5pt,
      // Stage 1: Prelude & FwS Data
      block(width: 100%, fill: white, stroke: 0.6pt + c-indigo, radius: 3pt, inset: 6pt)[
        #text(weight: "bold", fill: c-indigo)[1. FwS Midtrain Data] \
        #v(2pt)
        #text(size: 7.1pt, fill: c-muted)[Blockwise MH Projection \ $q^star (x) prop p_(theta_0)^((3))(x)^beta bb(1)[x in cal(C)]$] \
        #line(length: 100%, stroke: 0.4pt + c-rule)
        #text(weight: "bold", fill: c-ink)[Prelude (Layers 0–5)] \
        #text(size: 7.0pt, fill: c-muted)[Outputs $(h_"pre", B_"pre")$]
      ],
      text(size: 11pt, fill: c-muted)[$arrow.r$],
      // Stage 2: Elastic Looped Core
      block(width: 100%, fill: c-teal-bg, stroke: 0.9pt + c-teal, radius: 3pt, inset: 6.5pt)[
        #text(weight: "bold", fill: c-teal)[2. Elastic Looped Core (Layers 6–17)] \
        #v(2pt)
        #text(size: 7.1pt, fill: c-ink)[128 Routed Experts (Top-8) + Attention LoRA $r=16$] \
        #v(3pt)
        #block(width: 100%, fill: white, stroke: 0.5pt + c-teal.transparentize(35%), radius: 2.5pt, inset: 4.5pt)[
          #text(size: 7.0pt)[*Pass $m = 1 dots k$* ($k$ sampled or chosen at test time): \
          Restart from $(h_"pre", B_"pre")$ $+$ `fp32` rank-64 `message_input` from pass $m-1$]
        ]
        #v(2pt)
        #text(size: 6.9pt, fill: c-teal, weight: "bold")[$k=1$: 24 calls ($-50\%$) · $k=2$: 36 ($-25\%$) · $k=3$: 48 · $k=4$: 60]
      ],
      text(size: 11pt, fill: c-muted)[$arrow.r$],
      // Stage 3: Coda
      block(width: 100%, fill: white, stroke: 0.6pt + c-muted, radius: 3pt, inset: 6pt)[
        #text(weight: "bold", fill: c-ink)[Coda (18–23)] \
        #v(2pt)
        #text(size: 7.1pt, fill: c-muted)[6 post-loop layers \ Weighted RMSNorm \ Final hidden $h_T^((k))$]
      ],
      text(size: 11pt, fill: c-muted)[$arrow.r$],
      // Stage 4: Dual Heads
      stack(
        dir: ttb,
        spacing: 5pt,
        block(width: 100%, fill: c-verm-bg, stroke: 0.6pt + c-verm, radius: 3pt, inset: 5.5pt)[
          #text(weight: "bold", fill: c-verm)[3a. Elastic Causal Head (E2)] \
          #text(size: 6.9pt, fill: c-ink)[Softcapped LM head ($V=200"k"$). Distilled in-place against `disable_adapter()` base teacher at $k^star=3$ (*0 GB extra VRAM*).]
        ],
        block(width: 100%, fill: c-indigo-bg, stroke: 0.6pt + c-indigo, radius: 3pt, inset: 5.5pt)[
          #text(weight: "bold", fill: c-indigo)[3b. Contrastive Judge Head (E4)] \
          #text(size: 6.9pt, fill: c-ink)[State MLP $phi_s (h_T^((k)))$ vs. cached action vectors $phi_a (a_i)$: typed `Choice`, `Noul`, `Score` + SubQ/Baseten soft-KL.]
        ],
      ),
    )
  ],
  caption: [
    *Proposed Loopwork post-training architecture on Halo 1.3.0 and Inkling-2-Mini.* Off-policy expert traces are first projected onto Mini's native $k^star=3$ distribution via blockwise Metropolis-Hastings (Stage 1). LoRA adapters on text-tower attention are then trained with elastic loop-depth self-distillation across $k in \{1..4\}$ using the adapter-disabled base model as a zero-memory teacher (Stages 2–3a), and equipped with dual-encoder contrastive projection heads for ultra-fast typed System-1 decisions (Stage 3b).
  ],
) <fig:arch>

#hypothesis("H1", "Elastic Compute Dominance on System-1 Tasks")[
  Post-training Inkling-2-Mini with multi-pass self-distillation yields a single LoRA checkpoint whose $k=2$ ($36$ layer calls, $-25\%$ depth) and $k=1$ ($24$ calls, $-50\%$ depth) forward passes match or approach the base model's $k^star=3$ System-1 accuracy while strictly outperforming a compute-matched fixed-$k=3$ SFT control evaluated at $k in \{1, 2\}$.
]

= Proposed Post-Training Stack on Halo

Every component is implemented inside a single typed package (`loopwork`) running inside Halo's official `hopper-1.3.0` / `blackwell-1.3.0` containers so judge reproduction requires zero custom kernels or image rebuilds.

== Pillar I (E1 & E2): Zero-Extra-VRAM Elastic Depth Self-Distillation

Before training, *Experiment E1* profiles unmodified Inkling-2-Mini across $k in \{1, 2, 3, 4, 5, 6, 8\}$ on a single-forward-pass System-1 battery (MMLU, ARC-Easy/Challenge, HellaSwag, LAMBADA, seeded multi-digit arithmetic, and held-out WikiText-103 NLL), logging top-64 inter-pass $"KL"(p^((k_1)) || p^((k_2)))$ and top-1 agreement heatmaps. E1 serves as a hard go/no-go gate: it quantifies how much of Mini's capability resides in passes $2$ and $3$ versus pass $1$, and how severely unmodified weights degrade when $k != 3$.

To remove off-depth brittleness without paying for a second 52.8 GB reference model in GPU memory, *Experiment E2* introduces `DistributedElasticLoopTrainer` (subclassing Halo's `DistributedSFTTrainer`). Let $theta_0$ denote Mini's frozen dequantized `bf16` weights (with frozen experts) and $Delta theta$ denote rank-16 LoRA adapters on text attention (`q/k/v_proj`, `relative_position_bias`, `o_proj.linear`, $7.72"M"$ trainable parameters). Within each step, toggling PEFT's `disable_adapter()` under `eval()` and `torch.no_grad()` at $k^star = 3$ recovers the exact base teacher distribution $p_(theta_0)^((3))(dot | x)$ _in-place_ with *0 bytes of extra weight VRAM*.

For supervised response positions $cal(S)$ and temperature $T$, our elastic objective combines hard-label cross-entropy with fp32 token-level reverse KL (preventing `bf16` log-ratio sign flips, matching Halo's `divergences.py`):
$
  cal(L)_"elastic" (Delta theta) &= bb(E)_(k tilde.op p(k)) [
    (1 - alpha) cal(L)_"CE" (p_(theta_0 + Delta theta)^((k)), y) \
    &quad + frac(alpha T^2, |cal(S)|) sum_(t in cal(S)) D_"KL" ( p_(theta_0 + Delta theta)^((k))(dot | x_(<t)) || p_(theta_0)^((3))(dot | x_(<t)) )
  ].
$
In multi-GPU FSDP2 or Expert-Parallel (EP) runs, every rank must execute the identical number of loop passes $k$ per micro-step so all-to-all expert dispatches stay synchronized. Our `PassSchedule` hashes `(seed, global_step, micro_step)` deterministically, guaranteeing rank consensus with zero extra NCCL collectives. Guided by our E0 pilot (§3), we compare stochastic pass sampling against _multi-pass deep supervision_ over $k in \{1, 2, 3, 4\}$.

== Pillar II (E3): Projection-Sampled Midtraining (FwS)

A central danger in the Halo post-training rubric is *catastrophic forgetting*: judges explicitly run a hidden _General Check_ across instruction following, general knowledge, math, and tool use, docking or disqualifying models that regress. Karan, Chen, and Du @karan2026fws show that standard SFT forgets primarily because expert demonstrations $tau$ (e.g., synthetic traces from `gpt-oss-120b` or `DeepSeek-V4-Flash`) lie far off-policy relative to the learner $p_(theta_0)$.

Rather than switching to expensive online RL (which Halo refuses for full-weight sync on Inkling-2-Mini), we shape the _training distribution_ prior to LoRA SFT using *Projection Sampling* (@karan2026fws, Algorithm 1). Given query $q$ and expert demonstration $tau$, we target the information projection onto the constraint set $cal(C)(tau)$ of answer-consistent trajectories:
$
  q^star (x | q, tau) prop p_(theta_0)^((3))(x | q)^beta dot bb(1)[x in cal(C)(tau)].
$
Using an in-context proposal distribution $kappa_cal(C) (x_(m:) | c_m)$ that conditions $p_(theta_0)^((3))$ on context $c_m = (q, tau, x_(<m))$ with randomly truncated prefix $x_(<m)$ ($m tilde.op "Uniform"\{0, dots, |x|-1\}$), each block stage runs $N_"MCMC"$ Metropolis-Hastings updates with exact temperature-calibrated acceptance probability:
$
  A(x', x) = min { 1, ( frac(p_(theta_0)^((3))(x' | q), p_(theta_0)^((3))(x | q)) )^beta dot frac(kappa_(cal(C), T)(x_(m:) | c_m), kappa_(cal(C), T)(x'_(m:) | c_m)) }.
$
Because vanilla uniform MH suffers serial rejection bursts when $kappa_cal(C)$ clashes stylistically with $p_(theta_0)$, we upgrade E3 with two exact samplers (@fig:fws-gate (B)): *(i) Surprise-PoE MH*, targeting cuts $q_"cut" (m | x) prop exp(-eta log p_(theta_0)(x_m | x_(<m)))$ with Product-of-Experts proposals and exact Hastings correction ($17 times$ lower TV error at $N=40$); and *(ii) Entropy-Gated PoE-SMC*, advancing $K=16$ batched particles with gate $gamma_t = sigma(alpha [H(p_"base") - H(kappa_cal(C)) - delta])$—preserving base phrasing when $H(p_"base")$ is low while injecting expert facts when $Delta H > 0$—plus optional *Loop-Speculative drafting* ($k=1$ draft $arrow.r$ $k=3$ block verification), reaching $"TV" = 0.048$ in *4 batched forwards* ($45 times$ fewer sequential steps than $N=40$ MH).

#hypothesis("H2", "On-Manifold Retention Under General Checks")[
  Training elastic LoRA adapters on FwS-projected traces ($beta = 1$) achieves System-1 task gains comparable to raw off-policy expert SFT while significantly reducing perplexity drift and general-capability degradation on held-out MMLU, WikiText-103, and instruction benchmarks.
]

== Pillar III (E4): Looped Contrastive LM & Decision Distillation

To push System-1 inference to its speed limit, *Experiment E4* explores how *Contrastive Language Models (CLMs)* @contrastivelm2026 interact with looped transformers. A CLM generates zero tokens; instead, it maps a situation state $s$ and candidate actions $\{a_1, dots, a_C\}$ into a shared unit sphere via lightweight 2-layer MLP projection heads ($phi_s, phi_a : bb(R)^(2304) arrow.r bb(S)^(d-1)$, $d = 512$, $approx 4.7"M"$ parameters) with learnable inverse temperature $e^lambda$:
$
  P_"CLM" (a_i | s; k) = frac(exp(e^lambda chevron.l phi_s (h_s^((k))), phi_a (h_(a_i)^((3))) chevron.r), sum_(j=1)^C exp(e^lambda chevron.l phi_s (h_s^((k))), phi_a (h_(a_j)^((3))) chevron.r)).
$
Notice the asymmetric synergy with looping: candidate tool schemas, routing destinations, or rubric levels $\{a_j\}$ are *pre-embedded once offline* at full depth $k^star=3$. At serving time, only the incoming state $s$ runs a single forward pass at loop depth $k in \{1, 2, 3, 4\}$, exposing three typed interfaces (`Choice` over $C$ actions, `Noul` binary hypothesis probability, and `Score` expected rubric value $sum_ell v_ell P(r_ell | s; k)$). We train $(phi_s, phi_a, lambda)$ on Halo using symmetric in-batch InfoNCE (`mnrl` in Halo's `EmbeddingTrainer`) combined with soft forward-KL distillation $D_"KL" (p_"teacher" (dot | s) || P_"CLM" (dot | s; k))$ from external System-1 decision teachers (*SubQ Snap 1.3* `/v1/systemone` @subq2026snap and *Baseten Decision Models* `mammoth-27b` / `elephant-9b`).

= Pilot Empirical Evidence & Scaling Laws (E0)

Before spending cloud H200 credits, we built a local looped-transformer laboratory (`loopwork.lab`) on an AMD Radeon RX 6950 XT (16 GB, ROCm 6.4) and executed *41 controlled training runs* ($0.23"M""–"11.1"M"$ parameters) mirroring Inkling-2-Mini's architecture: prelude ($P=1$), looped core ($L=2$, restarting each pass from normalized prelude state plus projected previous-pass message), and coda ($C=1$). Models were evaluated in a single forward pass (no CoT) on fresh generator draws across five System-1 tasks: modular addition (`modadd`, mod 17), 2-hop cycle pointer chasing (`khop2`), 10-bit parity (`parity`), key-value associative recall (`assoc`), and symbolic pattern completion (`pattern`).

#figure(
  kind: image,
  placement: top,
  scope: "parent",
  image("figures/fig1_elastic_frontier.svg", width: 100%),
  caption: [
    *Experiment E0 empirical loop-scaling results (15 multi-seed runs + dead-fish controls on RX 6950 XT).* *(A)* Models trained at fixed $k=3$ (`fixed_k3`) achieve $83.4\%$ at $k=3$ but suffer severe off-depth collapse ($34.8\%$ at $k=1$, $48.4\%$ at $k=6$). Simultaneous multi-pass supervision (`elastic_deepsup`, $k in \{1..4\}$) yields a flat, high-accuracy compute frontier from $k=1$ ($78.4\%$) through zero-shot depth extrapolation at $k=8$ ($78.6\%$), while the frozen-core control ($65.7\%$, $Delta_(k=3 - k=1) = +0.5\%$) and shuffled-label dead-fish control ($15.1\%$, 95% CI on $Delta$ spans $0$) show zero loop gain. *(B)* Per-task single-pass ($k=1$) accuracy showing `elastic_deepsup` outperforming both `fixed_k3 @ k=1` and dedicated `fixed_k1`.
  ],
) <fig:e0-frontier>

=== Finding 1: Fixed-pass pretraining creates acute off-depth fragility.
As shown in @fig:e0-frontier and @tab:e0-results, `fixed_k3` peaks at *$83.4\% plus.minus 5.8\%$* at its native depth $k=3$ ($D_"eff"=8$), but plunges by *-48.6 points* when evaluated at $k=1$ ($34.8\%$) and by *-35.0 points* when extrapolated to $k=6$ ($48.4\%$). Inspecting the inter-pass KL divergence matrix (@fig:e0-scaling (B)) reveals the mechanism: under fixed-$k=3$ training, passes $1$ and $2$ learn intermediate scratchpad representations that are unaligned with the coda's readout head ($"KL" > 2.0" nats"$), and passes $k > 3$ overshoot the unregularized attractor.

#figure(
  placement: bottom,
  scope: "parent",
  [
    #set text(size: 8.1pt)
    #table(
      columns: (1.55fr, 0.9fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr),
      align: (left, center, center, center, center, center, center, center),
      stroke: none,
      table.hline(stroke: 0.9pt + c-ink),
      table.header(
        [*Training Regime* ($3$ seeds)],
        [*Train $k$*],
        [*$k=1$* \ #text(size: 7pt, fill: c-muted)[$D_"eff"=4$]],
        [*$k=2$* \ #text(size: 7pt, fill: c-muted)[$D_"eff"=6$]],
        [*$k=3$* \ #text(size: 7pt, fill: c-muted)[$D_"eff"=8$]],
        [*$k=4$* \ #text(size: 7pt, fill: c-muted)[$D_"eff"=10$]],
        [*$k=6$* \ #text(size: 7pt, fill: c-muted)[OOD]],
        [*$k=8$* \ #text(size: 7pt, fill: c-muted)[OOD]],
      ),
      table.hline(stroke: 0.5pt + c-rule),
      [Fixed Pretrain Baseline (`fixed_k3`)], [$3$], [$34.8 plus.minus 5.2$], [$58.9 plus.minus 15.5$], [*$83.4 plus.minus 5.8$*], [$62.1 plus.minus 14.5$], [$48.4 plus.minus 8.4$], [$43.4 plus.minus 4.3$],
      [Shallow Iso-Param (`fixed_k1`)], [$1$], [$64.3 plus.minus 16.0$], [$52.6 plus.minus 8.7$], [$46.8 plus.minus 5.7$], [$44.8 plus.minus 4.6$], [$42.9 plus.minus 3.6$], [$41.9 plus.minus 3.3$],
      [Elastic Uniform (`elastic_u14`)], [$U\{1..4\}$], [$69.2 plus.minus 1.9$], [$70.9 plus.minus 2.0$], [$71.3 plus.minus 1.7$], [$71.0 plus.minus 1.6$], [$70.4 plus.minus 1.6$], [$69.9 plus.minus 2.1$],
      [Elastic Anchored (`elastic_w14`)], [$w(3)=0.4$], [$71.4 plus.minus 5.1$], [$71.9 plus.minus 5.3$], [$71.9 plus.minus 5.4$], [$71.9 plus.minus 5.5$], [$71.5 plus.minus 5.1$], [$70.7 plus.minus 4.7$],
      table.hline(stroke: 0.4pt + c-rule),
      [*Elastic Deep-Sup (`elastic_deepsup`)*], [*All $1..4$*], [*$78.4 plus.minus 2.3$*], [*$79.1 plus.minus 2.1$*], [$79.3 plus.minus 2.4$], [*$79.4 plus.minus 2.6$*], [*$79.2 plus.minus 2.5$*], [*$78.6 plus.minus 2.4$*],
      table.hline(stroke: 0.4pt + c-rule),
      [#text(fill: c-muted)[Control: Frozen Random Core]], [#text(fill: c-muted)[$U\{1..4\}$]], [#text(fill: c-muted)[$65.2$]], [#text(fill: c-muted)[$65.7$]], [#text(fill: c-muted)[$65.7$]], [#text(fill: c-muted)[$65.7$]], [#text(fill: c-muted)[$65.7$]], [#text(fill: c-muted)[$65.7$]],
      [#text(fill: c-crimson)[Dead-Fish: Shuffled Labels]], [#text(fill: c-crimson)[$U\{1..4\}$]], [#text(fill: c-crimson)[$15.8$]], [#text(fill: c-crimson)[$14.9$]], [#text(fill: c-crimson)[$15.1$]], [#text(fill: c-crimson)[$15.2$]], [#text(fill: c-crimson)[$15.2$]], [#text(fill: c-crimson)[$15.1$]],
      table.hline(stroke: 0.9pt + c-ink),
    )
  ],
  caption: [
    *Multi-seed System-1 macro accuracy (% $plus.minus$ 1 SD across seeds 42, 43, 44; 3,000 fresh test items per point).* `elastic_deepsup` recovers $+43.6$ points at $k=1$ over `fixed_k3`, outperforms dedicated `fixed_k1` at $k=1$ by $+14.1$ points, and maintains zero collapse out to $k=8$ ($2 times$ max training pass depth).
  ],
) <tab:e0-results>

=== Finding 2: Multi-pass supervision upgrades even the single-pass ($k=1$) network.
While uniform stochastic pass sampling (`elastic_u14`) eliminates off-depth collapse ($69.2\%"–"71.3\%$), supervising all passes $k in \{1..4\}$ jointly (`elastic_deepsup`) lifts every depth by $+7"–"9$ points (*$78.4\%$* at $k=1$ to *$79.4\%$* at $k=4$) and contracts inter-pass KL divergence across $k in [2, 8]$ (@fig:e0-scaling (C)), indicating an emergent contracting fixed point. Most strikingly, at $k=1$, `elastic_deepsup` (*$78.4\% plus.minus 2.3\%$*) beats `fixed_k1` (*$64.3\% plus.minus 16.0\%$*)—a model with identical parameters trained _solely_ to optimize $k=1$—by *+14.1 percentage points* while cutting seed variance $7 times$. Weight-tied recurrence acts as an iterative representation regularizer during training whose benefits persist even when the loop is run only once at inference.

#figure(
  kind: image,
  placement: top,
  scope: "parent",
  image("figures/fig2_scaling_and_kl.svg", width: 100%),
  caption: [
    *System-1 scaling crossover and inter-pass latent dynamics (26 scaling runs + KL probes).* *(A)* Held-out macro cross-entropy loss vs. unique parameters $N$ at fixed $2.05"M"$-example budget: at $d=256$ ($3.64"M"$ params), the elastic looped model ($L=0.552$, acc $73.0\%$) outperforms both iso-parameter shallow ($3.51"M"$, $L=0.674$) and $1.9 times$-larger iso-FLOP deep non-looped ($6.92"M"$, $L=0.967$) baselines. At $11.1"M"$, switching recurrent gates to `fp16` AMP + fixed-step token starvation triggers a diagnostic bounce ($L=1.063$), directly motivating `fp32` gate preservation on Inkling-2-Mini. *(B–C)* Inter-pass KL divergence heatmaps showing fixed-$k=3$ off-depth divergence vs. elastic fixed-point contraction.
  ],
) <fig:e0-scaling>

=== Finding 3: Scaling crossover & the `fp32` recurrent-gate precision lesson.
Across our parameter ladder (`xs` $0.23"M"$, `sm` $0.92"M"$, `md` $3.64"M"$; @fig:e0-scaling (A)), elastic looped loss scales cleanly down to $0.552$ ($73.0\%$ accuracy) at $3.64"M"$ unique parameters, decisively beating both the iso-parameter 4-layer model ($0.674$ loss, $68.3\%$) and the $6.92"M"$-parameter 8-layer iso-FLOP model ($0.967$ loss, $57.9\%$) under identical token budgets. Equally valuable is what *broke* at `lg` ($11.1"M"$): enabling `fp16` mixed precision on recurrent message gates combined with fixed-step token under-training degraded loss to $1.063$. Rather than hiding this point, our dead-fish protocol flagged it immediately—confirming why Inkling-2-Mini's upstream implementation and Halo's FSDP2 wrapper (`_fp32_interlayer_residual`) explicitly keep inter-pass message gates in *`fp32`*.

= The "Dead Salmon" Falsification Protocol

In Bennett et al.'s classic neuroimaging demonstration @bennett2009salmon, an uncorrected analysis pipeline detected statistically significant BOLD signal inside a dead Atlantic salmon. In rapid competition post-training, it is alarmingly easy to mistake prompt leakage, benchmark overfitting, degenerate MCMC chains, or "more SFT steps" for architectural breakthroughs. Every claim in our project must clear a pre-registered negative and positive control (@tab:deadfish), tracked live in a dedicated *Dead-Fish Audit* view of our zero-build `uPlot` dashboard and reactive `marimo` notebooks.

#figure(
  kind: image,
  placement: top,
  scope: "parent",
  image("figures/fig3_fws_verification.svg", width: 96%),
  caption: [
    *Analytical verification and 3-way E3 projection sampler Pareto frontier (`tests/test_fws.py`, `runs/*-e3-sampler-bench`).* *(A)* Detailed-balance verification under non-unit proposal temperature $T=1.5$, $beta=2.0$, and adversarial proposal skew ($"TV" < 0.03$). *(B)* On an 81-state sequence benchmark with an off-policy stylistic shock at $t=1$ and task constraint at $t=3$, vanilla uniform FwS MH remains trapped at $"TV" = 0.45$ after $180$ sequential forwards ($N=40$), whereas *Surprise-PoE MH* reaches $"TV" = 0.027$ and *Entropy-Gated PoE-SMC* ($K=16$) reaches $"TV" = 0.048$ ($"TV" = 0.038$ Rao-Blackwellized cloud) in *4 batched forwards*—and runs *$5.28 times$ faster* on `Inkling2Loop` GPU with loop-speculative ($k=1 arrow.r k=3$) drafting ($1.57$ s vs. $8.31$ s per 32-token trace).
  ],
) <fig:fws-gate>

Already, our controls exposed three real traps before any cloud GPU spend: *(1) MCMC detailed-balance temperature scaling*—dividing unscaled `log_softmax(logits)` by $T$ does _not_ equal `log_softmax(logits / T)` because $log Z(T)$ varies with $T$; our analytical stationary-distribution gate (@fig:fws-gate) verifies exact convergence ($"TV" < 0.03$) and revealed under-mixing ($N_"MCMC"=25$) under adversarial proposal skew. *(2) Memorization vs. generalization*—our finite-pool memorization control achieved $100.0\%$ on its 128-item training pool while dropping sharply on fresh generator draws, validating Halo-style unseen-item evaluation. *(3) Parallel table-gather shortcut*—testing a pure 1-layer core (`P=0, L=1, C=0`) on fixed-position 8-node `khop2` revealed that 6 heads at $d=192$ can pack all $8 log_2 8 = 24" bits"$ of a small fixed-index permutation into one residual vector and solve 2-hop inside a single FFN ($100\%$ at $k=1$), motivating unordered key-value indirection over large symbol spaces in E1/E2. Similarly, `tests/test_tiny_inkling.py` verified on `Inkling2LoopForCausalLM` that right-padding alters causal logits by $< 2.4 times 10^(-7)$.

#figure(
  placement: bottom,
  scope: "parent",
  [
    #set text(size: 7.9pt)
    #table(
      columns: (0.48fr, 1.25fr, 1.55fr, 1.55fr),
      align: (center, left, left, left),
      stroke: none,
      table.hline(stroke: 0.9pt + c-ink),
      table.header(
        [*Stage*],
        [*Claim Under Test*],
        [*Mandatory Dead-Fish / Baseline Control*],
        [*Falsification (Stop / Pivot) Criterion*],
      ),
      table.hline(stroke: 0.5pt + c-rule),
      [*E0*],
      [Loop recurrence improves System-1 depth scaling],
      [Shuffled training labels; frozen random core; finite-pool memorization vs. fresh generator; planted 2-hop on $L=1$ core],
      [Pipeline rejected if shuffled control departs from chance CI or if planted 2-hop fails to jump from $k=1$ to $k >= 2$.],
      [*E1*],
      [Inkling-2-Mini uses its 3 passes meaningfully],
      [Shuffled answer-key grading across all MC benchmarks; batch-padding invariance check; paired 2,000-draw bootstrap vs. $k^star=3$],
      [If $k^star=3$ fails to beat $k=1$ on any System-1 task, pivot primary pitch from adaptive compute to CLM decision routing (E4).],
      [*E2*],
      [Elastic self-distillation unlocks $k in \{1, 2\}$ & $k >= 4$],
      [*Compute-matched fixed-$k=3$ LoRA SFT* on identical data/steps, evaluated across $k=1..6$],
      [Elastic treatment must beat fixed-$k=3$ SFT at $k in \{1, 2\}$ with non-overlapping paired 95% bootstrap CI.],
      [*E3*],
      [FwS MCMC projection mitigates forgetting],
      [Standard SFT on raw off-policy expert traces (`gpt-oss-120b`); MCMC chain health monitors],
      [Reject FwS chain if acceptance rate $in.not [0.05, 0.98]$ or verifier preservation $< 95\%$; must beat raw SFT on General Check.],
      [*E4*],
      [Looped CLM scales judge accuracy with $k$],
      [Shuffled state-action pairs; $k=1$ non-looped CLM head; token log-prob MC baseline; SubQ Snap & Baseten decision baselines],
      [Drop E4 from main checkpoint if dual-encoder head fails to exceed log-prob speed-accuracy Pareto curve.],
      table.hline(stroke: 0.9pt + c-ink),
    )
  ],
  caption: [
    *Pre-registered falsification matrix across all five experimental stages.* Controls carry explicit `control:*` tags in `meta.json`; our dashboard automatically flags red whenever a treatment 95% CI overlaps its control.
  ],
) <tab:deadfish>

#deadfish-box("Alignment with Halo's 7-Step Judge Protocol")[
  Halo judges score post-training entries out of 100 points (*35* objective eval & fresh unseen items across 3 seeds, *20* usefulness, *20* data & eval validity, *25* clean writeup) plus a *contamination audit*, a *general-capability regression check*, and *full retraining of the top 5*. By building seeded procedural generators for every synthetic System-1 eval, auditing exact/near-duplicate n-gram overlap before training, anchoring LoRA updates to $p_(theta_0)^((3))$ via FwS + reverse-KL self-distillation, and packaging a single deterministic Halo config + seed, our methodology mirrors the judging pipeline step for step.
]

= Compute Budget, Tooling & 6-Day Schedule

*Budget & hardware discipline.* Halo 1.3.0 requires Hopper (`H100`/`H200`) or Blackwell (`B200`/`RTX 6000 PRO`) GPUs. Across partner allocations ($approx$ \$200 Modal $approx 44$ H200-hrs, $150$ HuggingFace compute credits $approx 30$ H200-hrs, \$100 NVIDIA Brev, plus \$200 Baseten API/sandbox credits), our envelope is *$approx 85$–$95$ Hopper GPU-hours*:
- *CPU / API offload ($0$ GPU-hrs):* Weights ($52.8$ GB) and 6 benchmark suites are already cached on our Modal v2 volume; synthetic expert traces and baseline decision labels run via Baseten Model APIs (`openai/gpt-oss-120b`, `baseten-mammoth-27b`) and SubQ Snap.
- *E1 Zero-Training Loop Sweep ($approx 2$ H200-hrs, $approx$ \$9):* Full $k in \{1..8\}$ frontier + inter-pass KL/agreement probes on 400 items/task.
- *E2 Elastic vs. Fixed-$k=3$ Control LoRA SFT ($approx 14$ H200-hrs, $approx$ \$64):* 1-GPU EP1 LoRA $r=16$ (`max_length: 2048`), treatment + compute-matched control + multi-pass supervision ablation.
- *E3 FwS Projection + LoRA Run ($approx 12$ H200-hrs, $approx$ \$55):* Blockwise MH projection over $4,000$ System-1 traces ($B=24, N_"MCMC"=4$) + SFT comparison against raw expert SFT on general-capability retention.
- *E4 Looped CLM Head + 3-Seed Final Verification ($approx 12$ H200-hrs, $approx$ \$55):* Dual-encoder head training + 3-seed fresh-item reruns, leaving $>40\%$ buffer for top-configuration scaling and clean-checkout reproduction.

*Visual inspection & reproducibility stack.* All runs emit a single append-only schema (`meta.json`, `metrics.jsonl` with `@k<n>` pass suffixes, `evals/*.json`, `probes/*.json`, `samples.jsonl`), inspected through (1) our pure-stdlib live web dashboard (`just dash`, vendored `uPlot` + static HTML snapshot exporter for the public HuggingFace Space / Lovable writeup) and (2) reactive `marimo` notebooks (`just nb`), gated by `uv`, `ruff`, `ty`, and 23 deterministic `pytest` invariants (`just check`).

*Timeline to cutoff (Sat Dec 13, 11:59 PM PT):* *Dec 8* — finalize E0 controls & execute E1 sweep on Mini; *Dec 9* — run E2 elastic vs. fixed-$k=3$ LoRA SFT; *Dec 10* — run E3 FwS projection midtraining & retention audit; *Dec 11* — run E4 looped CLM head & 3-seed fresh-item evaluations; *Dec 12* — publish interactive writeup, Gradio demo Space, and model/dataset cards; *Dec 13 (by 3:00 PM PT, 9-hour buffer)* — clean-checkout reproduction test, `trufflehog` trajectory scan, and final push to the public Halo fork.

#bibliography("refs.bib", title: [References], style: "ieee")
