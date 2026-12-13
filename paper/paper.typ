#import "template.typ": *
#let results = json("results.json")
#let order = results.order_eval
#let pct(x) = str(calc.round(x, digits: 2)) + "%"
#let pp(x) = str(calc.round(x, digits: 2))
#show: proposal.with(
  title: [Looping, Fast and Slow],
  subtitle: [Making Inkling-2-Mini less sensitive to loop depth with elastic post-training],
  authors: ((name: "Keith Noel", affiliation: "Not Organic  ·  Canada  ·  Team lead: @Diogenesoftoronto"),),
  venue: [White Circle Halo Competition],
  date: [December 13, 2026],
  doc-kind: "Research Report",
  tracks: (("POST-TRAINING", c-teal-bg, c-teal), ("FT-INKLING", c-indigo-bg, c-indigo)),
  tldr: [
    Inkling-2-Mini runs its shared block of layers three times, and *changing that count breaks it*: at one pass MMLU falls by 37.5 points and three-digit addition drops to zero, yet six passes recover almost everything. We turn depth from a cliff into a dial. A *7.7M-parameter elastic LoRA trained inside Halo* samples one to four passes and distils from the frozen three-pass model. On 400 questions from eight held-out Python repositories, accuracy averaged over four depths and three answer orders rose from *#pct(order.mean.base_pct) to #pct(order.mean.elastic_pct)* (+#pp(order.mean.delta_pp) pp, 95% interval 15.1 to 19.4), and every repository improved at one, two and four passes. *Training the same-size adapter directly on decisions* goes further: one-pass accuracy climbs from 28.5% to 77.8% (+49 pp), two passes come within 1.75 points of three while making 25% fewer layer calls, and it matches unfreezing 323M core weights with 42× fewer trainable parameters. At the native depth the chat adapter scores #pct(order.at("3").elastic_pct) against #pct(order.at("3").base_pct), an interval that includes zero.
  ],
  highlights-title: [WHAT IS NEW],
  highlights: (
    [*Elastic-depth post-training of a production looped MoE.* A Halo SFT subclass with depth sampling and reverse-KL self-distillation from the frozen native model, with no second model copy. One-pass held-out loss falls by *0.482 nats/token*; the best-to-worst depth spread shrinks *7×* (0.640 → 0.088).],
    [*Two passes are nearly as good as three.* The decision LoRA answers *89.25%* of held-out code questions at two passes and *91.0%* at three, so 36 layer calls per token instead of 48 cost 1.75 points.],
    [*A small adapter matches the full core.* Rank-16 LoRA (7.7M weights) scores 91.0% at three passes on public code against 90.0% for unfreezing all attention in the shared core (323M), and lifts five of the author’s own projects, never seen in training, from 70.2% to 90.4%.],
    [*Supervising every pass removes depth sensitivity* in small looped models: *84.9% at one pass and 83.3% at eight*, where fixed-depth training loses 40 points. Open problem: our learned router still picked one depth for every input.],
  ),
)
#set document(author: "Keith Noel", title: "Looping, Fast and Slow — Elastic post-training of Inkling-2-Mini")
#show table: set text(font: font-sans, size: 8.6pt)
#set table(inset: (x: 4.3pt, y: 3.1pt), fill: (x, y) => if y == 0 { c-teal-bg } else if calc.odd(y) { c-surface })
#set figure(gap: 3pt)
#set par(justify: false)

#figure(
  image("figures/depth.svg",width:100%,alt:"UltraChat loss and code accuracy plotted against the number of passes. Depth sensitivity falls after training."),
  caption: [*Changing depth at inference.* The horizontal axis counts passes through the shared block. A compares the elastic adapter with a fixed-depth dialogue adapter on held-out UltraChat. B compares it with the unmodified model on public code. Each point in B averages the same three answer orders. Both models select answer letters directly.],
) <fig:depth>

= What changes when we change depth?

A tutor might need to choose among giving a hint, asking a question and opening a tool. A model can score these choices in a single forward pass without generating a reasoning trace. The open question is how much computation to spend _inside_ that pass. Recurrent transformers reuse a block of layers, so the number of applications can change while the weights stay fixed @dehghani2019universal @geiping2025scaling.

Inkling-2-Mini @thinkingmachines2026inkling2 has six initial layers, twelve shared layers and six final layers. At depth $k$ it makes $12 + 12k$ layer calls per token. Two passes use 36 calls, compared with 48 at the native three. That count excludes routing, memory traffic and other runtime costs. We distinguish *robustness*, retaining quality across depths, from *scaling*, gaining quality by spending extra passes. Even a flat average can hide individual examples that benefit from another pass.

#callout(title: [Contributions], accent: c-teal, bg: c-teal-bg)[
  + *A measurement of how a production looped model fails off its native depth* (E1): Inkling-2-Mini collapses at one, two and four passes and recovers at six, a three-pass rhythm (@fig:frozen).
  + *Elastic-depth post-training inside Halo* (E2): depth sampling plus reverse-KL distillation from the frozen model itself, which flattens the loss across depths and transfers to code without any code training (@fig:repos).
  + *A decision-training recipe* (E9): exact-answer questions with a letter-plus-span scoring head, comparing a frozen backbone, LoRA and an unfrozen core under one optimizer (@fig:decision).
  + *Controlled small-model evidence* (E0, E5) that supervising every pass gives depth-invariant accuracy (@fig:small), plus negative results on learned routing that define the next experiment.
]

== Frozen model on one H200 (E1)

We used 200 items per task, sampling with seed 0. We ranked MMLU answer letters and ARC and HellaSwag continuations by summed conditional log probability. LAMBADA requires the final word. Arithmetic uses three worked examples. For both exact-match tasks, every target token must be the top prediction given the preceding gold tokens. These are our prompt-specific measurements.

#include "tables/e1_sweep.typ"

At one pass MMLU falls from 75.0% to 37.5% (paired difference −37.5 points, 95% interval −46.5 to −29.0). Three-digit addition falls to zero, while multiplication retains 90.5%. A fourth pass loses 25.5 points on LAMBADA relative to three. At six passes, seven of eight paired intervals include zero, including three ceiling ties. MMLU remains lower by 6.0 points (−11.0 to −1.0). A recurrence with a three-pass cycle could produce this pattern. We did not probe the hidden states or test enough multiples to identify a cycle.

#figure(
  image("figures/frozen.svg", width: 100%, alt: "Frozen Inkling accuracy against the number of passes for three-digit addition, MMLU and LAMBADA. All peak at three, dip at four and recover at six."),
  caption: [*Frozen Inkling has a three-pass rhythm.* Accuracy collapses at one and two passes, dips at four and recovers at six. Values from @tab:e1-sweep (200 items per task).],
) <fig:frozen>

*Control and uncertainty.* We resampled matched questions 2,000 times per contrast, with no adjustment for multiple comparisons. Across 24 random-key checks, scores ranged from 23% to 34%. HellaSwag at eight passes reached 34% (27.5–40.5%), the only interval excluding 25%. We treat isolated small contrasts as exploratory.

*Measured throughput.* On 48 WikiText chunks of 512 tokens, the evaluation harness processed 17,677, 11,550 and 8,496 input tokens/s at one, two and three passes. The corresponding losses were 3.014, 2.697 and 2.123 nats/token. This single batched run includes log-probability and top-64 extraction. It gives no per-request serving latency.

#finding([−37.5], [MMLU points])[At one pass, frozen Inkling-2-Mini loses half its MMLU accuracy and all of its three-digit addition. Depth is not a free knob on a pretrained looped model: it has to be trained in.]

= Elastic post-training in Halo (E2)

== One adapter, four depths

We inserted low-rank updates @hu2021lora into the attention projections of all 24 layers (rank 16, scale parameter 32, 7,716,864 trainable weights). On each micro-batch we drew $k$ uniformly from 1 through 4. With the adapter disabled, frozen Inkling at three passes supplied the teacher distribution $q_3$. The student $p_k$ optimized the following loss on supervised response tokens.

$ cal(L) = 1/2 "CE"(y, p_k) + 1/2 D_"KL"(p_k space || space q_3) $

The reverse KL uses temperature 1. Reusing frozen weights avoids a second model copy. Teacher inference still costs time and temporary memory. Our subclass of Halo’s distributed SFT trainer @whitecircle2026halo computes the divergence in 512-token chunks and evaluates each saved adapter at all four depths.

*Matched control.* We trained a second adapter at three passes using cross-entropy alone. Both used the same UltraChat training split, seed 42, 2,048-token cap, batch of two with eight gradient accumulation steps, and 300 optimizer updates (4,800 sequences). The learning rate warmed up over 20 steps to $10^(-4)$ and followed a cosine schedule. The pass sampler used seed 0. Both runs logged 4,055,682 unmasked output tokens. The comparison changes depth sampling and distillation together, so it measures their combined effect.

#include "tables/e2_depth.typ"

We report supervised cross-entropy alone, averaged from batch token means weighted by batch size. We reserved 0.1% of the dialogue split for evaluation. We reloaded both final checkpoints to measure all depths. The spread from best to worst depth fell from 0.640 to 0.088 nats/token. At three passes the fixed adapter retained the lower loss. Trainer-reported runtime including evaluation rose from 52.4 to 67.8 minutes on one H200. Each configuration was trained once. The fixed-depth adapter was evaluated on dialogue only. The code comparison on the next page uses the original base model as its reference.

== Four H100s and all-pass supervision

The expert-parallel run (EP4) partitioned 128 experts across four H100s, added expert adapters and trained the router. Keeping four backward graphs in memory failed. We instead accumulated four quarter-weighted losses in sequence, reusing one teacher pass. With 75 steps at global batch 64, the final run took 64.6 minutes of trainer time and used roughly four GPU-hours. Its held-out losses differed from sampled-depth training by at most 0.013 nats/token. This run changes hardware, batch size, updated weights and supervision together. It cannot isolate the effect of expert adaptation.

#finding([7×], [flatter])[One adapter now serves four depths. Depth sampling with self-distillation cuts one-pass loss by *0.482 nats/token* and shrinks the best-to-worst depth spread from *0.640 to 0.088*, for 0.070 nats/token at the native depth.]

= Does dialogue training transfer to code?

The competition checkpoint is the *single-H200 Halo adapter* from E2. We tested it against the released base model on exactly the same public-code items, using the model’s own answer letters. Neither model received decision examples in this training comparison. The separate decision-specific experiments begin in the next section.

== Evaluation protocol

We generated 400 questions from fixed revisions of requests, click, Flask, HTTPX, attrs, Rich, more-itertools and jsonschema. Between 41 and 58 questions came from each repository. The seven tasks cover commit-to-file matching, masked lines, docstrings, exception handling, call reachability by name, structural clones and renamed functions. The keys come from source text, syntax trees and commit history. A syntactic call path can differ from what Python executes at runtime.

We appended lettered choices and read the highest logit among the permitted letters at the answer position. Prompts were capped at 2,048 tokens, preserving the question end and trimming long options when necessary. An item has two to twelve choices. Uniform guessing averages 27.3% across items.

For each of seeds 42, 43 and 44 we independently permuted the choices within each question, then kept the same permutation across models and depths. We ran both models in one H200 job. Each seed changes option placement only. We selected the equal-weight mean across depths before this rerun, after seeing the original-order results. A deployment that always uses three passes should compare the three-pass row.

#include "tables/order_eval.typ"

#figure(
  image("figures/repos.svg", width: 100%, alt: "Per-repository change in accuracy from the Halo adapter at each depth. All eight repositories gain 9 to 36 points at one, two and four passes; native depth changes are within a few points of zero."),
  caption: [*The dialogue-trained adapter transfers to code in every repository.* Change in accuracy against the base model at each depth, averaged over three answer orders. Gains away from the native depth are 9 to 36 points; at the native depth the change is within ±5 points.],
) <fig:repos>

#finding([+#pp(order.mean.delta_pp)], [points, mean over depths])[The competition adapter saw no code and no decision examples, yet it raised depth-averaged accuracy on held-out repositories from #pct(order.mean.base_pct) to #pct(order.mean.elastic_pct). Questions answered correctly at every depth and order rose from #order.mean.base_always_correct to #order.mean.elastic_always_correct of 400.]

#let native = order.at("3")
*What the average hides.* At one pass the adapter raises accuracy by #pp(order.at("1").delta_pp) points. At three, it scores #pct(native.elastic_pct) against #pct(native.base_pct) for the base model. The three-pass interval includes zero. The base model does best at three passes even if we allow the adapter to use four. The uniform-depth comparison measures how well a single checkpoint tolerates a change of depth.

*Consistency across conditions.* As an exploratory check, we counted questions answered correctly in all twelve combinations of depth and order. The count rose from #order.mean.base_always_correct to #order.mean.elastic_always_correct of 400. Restricting the check to all three answer orders at the native depth, the counts were nearly identical (#native.base_always_correct and #native.elastic_always_correct). These are repeated measurements of the same questions.

*Sampling uncertainty.* We averaged repeated orders within each item, then drew eight entire repositories with replacement 10,000 times (seed 0). The table gives the 2.5th and 97.5th percentiles of the paired, question-weighted differences. Only eight repositories contribute. These intervals describe sensitivity to repository composition and omit variation across training seeds.

*Overlap check.* We compared each question’s context and instruction with every turn in the UltraChat training split after lowercasing and extracting word tokens. No complete prompt matched. One shared sequence of 13 tokens lists consecutive primes. This screen cannot detect paraphrases or establish which repositories Inkling saw during pretraining.

= Training directly on decisions (E9)

== What we trained

We asked how much more the model could learn from task supervision. This study used a custom PyTorch loop in the Halo image. Both trainable backbones started from the original Inkling weights. The chat adapter served as a separate comparison.

- *Frozen features.* For base Inkling and the E2 adapter we trained a shared head on cached features across depths. A four-setting validation search chose the learning rate and weight decay. We also fit depth-specific heads and temperatures.
- *Decision LoRA.* We trained a fresh attention adapter of the same size as E2 and a shared scoring head. Each micro-batch sampled one of the four depths uniformly.
- *Core attention.* We replaced the adapter with updates to the attention and normalization weights of the twelve shared layers (323,403,264 parameters). Expert weights stayed frozen.

For option $i$, the head reads the final hidden state $f$, the mean state $o_i$ of that option’s tokens and their elementwise product. A 512-unit hidden layer maps these features to a scalar. We add a learned multiple of the letter log probability. The final projection starts at zero and the multiplier starts at one, reproducing the original ranking. Joint training minimizes head cross-entropy plus half the letter cross-entropy. Targets are generator probabilities where available and one-hot labels elsewhere. Tables report accuracy and multiclass Brier score, $sum_i (p_i - y_i)^2$, against the observed one-hot answer.

== Selection and evaluation

Training used 3,799 questions, including 263 shuffled variants of earlier training scenarios and 373 questions from public datasets. Validation used 292 questions separated by source group. We used AdamW, three epochs, 4,096 tokens per micro-batch and eight micro-batches per update. The head rate was $10^(-3)$. Backbone updates began after 20 steps. Both rates used a 20-step warm-up and cosine decay. Every 20 steps we evaluated a fixed 160-question validation subset at depths one and four. Three consecutive misses triggered a return to the best weights and a halved learning rate.

#include "tables/e9_lr_sweep.typ"

Each learning rate has one run. We selected the lowest validation loss within each method. All subsequent E9 comparisons use the original answer order. The three shuffled-order measurements in the preceding section apply only to the base and Halo adapter.

= What improved on the eight repositories?

#figure(
  image("figures/decision.svg", width: 100%, alt: "Accuracy against passes on 400 held-out code questions. Frozen Inkling spikes at three passes; the decision LoRA and unfrozen core stay near 90% from two to four passes and near 77% at one."),
  caption: [*From a spike to a plateau.* Letter accuracy of each backbone on the eight held-out repositories (original answer order, no scoring head). Numbers in @tab:e9-test-real.],
) <fig:decision>

#finding([+49], [points at one pass])[Decision LoRA lifts one-pass accuracy from 28.5% to 77.8% and holds 89–91% from two to four passes. A rank-16 adapter with 7.7M weights does as well as unfreezing 323M core attention weights, 42× more.]

#include "tables/e9_test_real.typ"

*Two passes are competitive on this set.* With its head, decision LoRA answers 357 of 400 questions correctly at two passes and 364 at three. The base model answers 191 and 341. At four passes the trained model answers 359. Most of the gain over frozen Inkling comes from preventing failures away from the native depth. One pass still costs 13 points relative to three for decision LoRA.

#include "tables/e9_paired.typ"

*Where the native-depth gain comes from.* Masked-line recovery accounts for ten of the 23 net additional answers. Commit-to-file matching stays at 53 of 73 and docstring matching starts just one error from ceiling. At three passes the trained model improves in six repositories and loses one correct answer each in Flask and jsonschema. At other depths all eight improve.

#include "tables/e9_tasks.typ"

*Can we omit the head at inference?* Plain letters from decision LoRA score 365/400 at three passes, one more than the head. Both paths were optimized together. This supports using plain letters for inference here. Whether the head contributes useful supervision during training would require a letter-only training control.

= Beyond the public repositories

== New generated questions and public datasets

The generated test set contains 927 questions drawn from 900 examples. Tasks include Python execution, search with distractors, structural matching, deductive logic, probability, diagnosis, forecasting, arithmetic and masked text. The generators use source-group splits. Structure and text tasks can draw on existing Python sources. “Generated” describes how the questions were constructed. No public test repository appears as a training source.

#include "tables/e9_test_synth.typ"

The 400 public-dataset questions include 239 ProofWriter items, 133 table items, 14 ARC-Challenge questions, 11 GSM8K problems and three FOLIO examples. These weights describe the sampled mix. They give ProofWriter far more influence than FOLIO. Training includes other splits of ProofWriter, GSM8K and FOLIO. ARC and the held-out table sources occur only in testing here. Exact matches of context, question and ordered options with training were zero across all three test sets.

#include "tables/e9_test_hf.typ"

*What to update.* At three passes, unfreezing the core’s attention and norms increases the synthetic score by 1.94 points relative to decision LoRA with a head. It trails by 1.00 point on public code and 2.75 on public datasets. The two methods differ by about 42× in trainable backbone weights. LoRA is the smaller option with similar observed scores. One training run per setting cannot establish equivalence.

= Where supervision helps and where it stalls

#include "tables/e9_families.typ"

On search with distractors (hay), both trained backbones reach 99%. On forecasting, accuracy barely changes with decision LoRA even as Brier improves from 0.73 to 0.59. When labels are stochastic a well-calibrated distribution still incurs errors. For diagnosis, the generator supplies the posterior, which minimizes expected Brier loss under its own process. A model can beat that reference on a finite sample.

#include "tables/e9_growing_state.typ"

In the longest diagnosis bucket, decision LoRA answers 12 of 15 correctly while the base model misses all 15. Its Brier score of 0.42 still trails the posterior’s 0.16. Questions can share a latent scenario, and bucket sizes vary. The difference across buckets cannot establish how the same model updates on a fixed set of cases.

== Retention on general text

#include "tables/e9_wikitext.typ"

At three passes the decision adapter adds 0.022 nats/token relative to the base and core training adds 0.050. Both reduce loss at the other three depths. The chat adapter gives the lowest one-pass loss here. The chat adapter adds 0.038 nats/token at three passes. These runs use longer chunks than E1. We compare models within each protocol. WikiText is one retention check and gives limited evidence about changes in other skills.

= A second sample of code

To examine transfer beyond popular packages, we ran the saved checkpoints on a filtered set of 322 questions drawn from five of the author’s projects. The tasks follow the public-code procedure. These are supplementary measurements on a convenience sample. Only aggregate results are provided, and no question from this sample enters the competition metric.

#include "tables/e9_local.typ"

The base model’s native-depth score is lower than on public code. Decision LoRA with a head reaches 90.4% at three passes and 90.7% at four. Differences in projects, task frequency, and item difficulty could explain the larger gain here. This comparison cannot diagnose memorization.

#include "tables/e9_local_task.typ"

Identifying a renamed function (alpha) improves from 40% to 100% with decision LoRA. Structural clone detection remains close to a coin flip. Docstring matching is saturated across scorers, and only seven commit-to-file examples qualify. A single correct answer moves that last score by more than 14 points.

#include "tables/e9_local_repo.typ"

The gain at three passes appears in all five projects. The sample includes Loopwork itself, so familiarity with the task design remains a limitation. The public evaluation is the reproducible test of the claim.

= Can a small head choose when to spend more?

== Scoring actions with frozen features (E4)

We trained separate dual-encoder and joint cross-attention heads at each depth for 300 updates on 56 hand-written items. The dual encoder projects a state and candidate actions separately. The joint head can condition on both. We compared three head seeds (0, 1, 2) with a random-label control. E6 has 24 tactical and guardrail decisions. E7 changes both the game domains and action labels on 16 questions. E8 has 16 single-turn tool and long-context choices. Every item has four options.

#include "tables/e4_clm.typ"

On E6, going from one to two passes raises dual-encoder accuracy from 80.6% to 90.3%. On E7 it ranges from 20.8% to 29.2%. The joint head scores 62.5% at three passes but loses much of that advantage elsewhere. On E8 the dual encoder peaks at 70.8% at two passes. Its binary Brier score for top-choice confidence ranges from 0.137 to 0.214 across depths. E9 instead scores the full probability vector.

*Why random labels?* Training on shuffled labels tests how much accuracy the scoring procedure alone can produce. Four equally likely answers would give 25% on average. On the small E7 and E8 suites, one example shifts accuracy by 6.25 points in a single run. The observed variation makes it hard to separate transfer from noise.

The next comparison asks what happens when we show the model the alternatives together, so it can use its existing ability to select a letter.

= Scoring choices changes the baseline

== A stronger prompt on the same scenarios

E4’s zero-shot baseline scores the mean log probability of the words in each candidate action. E9 instead places all options in the prompt and scores their letters. At three passes the latter gives frozen Inkling 24/24 on E6, 12/16 on E7 and 16/16 on E8. The E6 gain previously attributed to adding a head depends on the baseline. Prompt and scoring procedure both change in this comparison.

#include "tables/e9_bench.typ"

== The learned policy chose a constant depth

We trained a router on first-pass features from the seed-0 joint head. It could choose any of four depths. We supplied 24, 36, 48 and 60 as relative costs, proportional to layer calls. The logged latency field contains this proxy. We did not measure milliseconds.

#callout(title:[Routing outcome on the 56 evaluation scenarios])[
  With zero cost penalty, the router chose *three passes for every item* and got 39/56 correct. With penalties of 0.05, 0.15, 0.30 or 0.60 it always chose *one pass*, scoring 32/56. A shuffled-reward control at 0.15 made the same choice. The sweep found no input-dependent policy.
]

The E8 multi-step episodes were run only with the separate arena engine. None of its four settings completed an episode. These results say nothing about the post-trained Inkling adapters in a live application.

= Hosted comparisons (E6 and E7)

All external rows below use live calls. We kept the same scenario sets, although the endpoints use different interfaces. Latency includes the external request. The local harness recorded no corresponding Inkling latency. The intervals are descriptive bootstrap ranges. They collapse at a perfect sample score, and the CLM ranges pool seed–item outcomes that share questions. They should not be read as independent-sample population intervals.

#include "tables/e6_providers.typ"

#include "tables/e7_providers.typ"

*The second suite separates the endpoints.* Four of the five hosted decision models answer every E6 question correctly. On E7 their best score is 14/16. SubQ Snap answers all 16 correctly. The reasoning endpoint has a median time above one second on both sets. Network conditions and the different output formats make this a comparison of observed requests. We cannot infer a speedup for an Inkling deployment.

= Controlled experiments on small models (E0)

For a more controlled test we trained a 2.06M-parameter transformer with one initial layer, two shared layers and one final layer. Later passes restart from the initial state and receive messages from the previous pass. The model width is 192, with six attention heads. The main comparison uses 3,600 updates at batch size 256. We averaged accuracy over modular addition, two-hop pointer chasing, parity, associative recall and pattern completion, each with 600 evaluation items. Tables give mean ± sample standard deviation over seeds 42, 43 and 44 unless indicated.

#figure(
  image("figures/small.svg", width: 100%, alt: "Small looped model accuracy against test-time passes for five training regimes. Every-pass supervision stays near 85% from one to eight passes; fixed-depth training peaks at its own depth."),
  caption: [*Every-pass supervision gives a depth-invariant model.* Mean accuracy over five synthetic tasks, three seeds. Fixed-depth models peak at their training depth; elastic models stay flat even beyond the training range (k > 4).],
) <fig:small>

#finding([84.9%], [at one pass])[With a loss on every pass, a 2M-parameter looped model scores 84.9% at one pass and 83.3% at eight, above the 69.3% of a model trained only for one pass. Fixed three-pass training loses 39.7 points at one pass.]

#include "tables/e0_loop.typ"

Fixed training at three passes loses 39.7 points at one pass. Uniform sampling chooses each depth with equal probability. Weighted sampling uses 0.15, 0.20, 0.40 and 0.25. Deep supervision averages the cross-entropies from all four passes on every update. That model reaches 84.9% at one pass, compared with 69.3% for dedicated one-pass training. The largest changes are on pointer chasing (47.9 to 93.3%) and parity (59.9 to 92.7%). Deep supervision uses more training compute per step.

#include "tables/e0_paired.typ"

The uniform model gains 1.0 point on average from one to four passes. For the deeply supervised model the gap is only 0.3 points. The seed-level intervals in the table resample matched items. They are exploratory across tasks.

#include "tables/e0_controls.typ"

A frozen random core still permits substantial learning. A one-layer variant trained only on pointer chasing, without initial or final layers, improves sharply with depth. Its task, architecture and training budget all differ from the main comparison. One seed cannot attribute the gain to the restart mechanism.

= Scale and reinforcement learning

== Matched baselines (E0)

#include "tables/e0_scale.typ"

At medium size, four passes beat both the shallow and deep alternatives. The smaller looped models trail the shallow baseline, and the largest looped model has high seed variance. No matched large baselines are available. Matching layer counts does not equalize wall time.

== Post-training the same small model (E5)

For each seed, we pretrained at three passes for 3,200 steps and copied those weights into every treatment. The post-training budget was 750 steps. We compared fixed and multi-depth group relative policy optimization (GRPO) @shao2024deepseekmath, all-pass distillation, and 500 distillation steps followed by 250 multi-depth GRPO steps. “Cold-start” means starting RL directly from the pretrained model. We reserved associative recall as an unrewarded retention task. The control replaces the last stage’s rewards with independent coin flips.

#include "tables/e5_rl.typ"

Fixed-depth GRPO raises three-pass accuracy from 75.8% to 80.0% while one-pass accuracy stays at 37.6%. Direct multi-depth GRPO has the highest one-pass mean, 77.1%, and drops to 59.7% at eight passes. The combined method reaches 76.9% at one pass and 77.4% at eight.

The combined method improves over distillation alone by 2.5 points at one pass and 2.4 at three. These differences are small relative to the observed across-seed spread. Random rewards yield 65.4% at one pass in a single run. On associative recall at three passes, the pretrained model scores 40.7%. The four true-reward or distillation treatments score 36.1–37.6%. Adding RL after distillation does little for this retention measure.

#callout(title:[Implication for the larger model])[
  These controlled runs justify testing multiple depths during training. They give little evidence for spending more passes after accuracy saturates. E5 is confined to small models. The Halo adapter uses supervised training and distillation.
]

= Sampling study and conclusions

== Sampling from a constrained distribution (E3)

We also tested a possible way to rewrite demonstrations before training, motivated by Finetuning with Sampling @karan2026fws. The target weights an allowed trace by its base probability raised to a power. We compared uniform Metropolis–Hastings (MH), MH with a surprise-weighted product-of-experts proposal, and entropy-gated sequential Monte Carlo (SMC). The first test uses an enumerable 81-state target, exponent 1.2 and 1,000 draws per cell.

#include "tables/e3_pareto.typ"

The surprise-weighted proposal reaches a total variation distance of 0.027 at the largest budget. SMC reaches 0.040 with 32 particles. Its parallel particles reduce the number of sequential calls while consuming extra work per call.

#include "tables/e3_gpu.typ"

On a *tiny random-weight model*, drafting at one pass and scoring at three took 1.50 s per trial, against 14.10 s for MH. These trials repeated one arithmetic prompt and accepted any nonempty trace. Similar mean base log probabilities do not establish equal sample quality. We did not use the sampler to produce E2 or E9 training data.

== Conclusions

#callout(title: [In one paragraph], accent: c-indigo, bg: c-indigo-bg)[
  Pretrained looped models are brittle off their native depth, and that brittleness is cheap to fix. Sampling depth during post-training with self-distillation makes one checkpoint usable at one to four passes; adding decision supervision makes two passes almost as good as three. What we have not shown is a router that picks depth per input better than the best fixed depth.
]

The most reliable use of a variable loop count in these experiments is to choose a fixed operating point for a particular workload. At two passes the decision adapter with its head stays within 1.75 points of its native-depth accuracy on public code, while removing twelve layer calls per token. The gap on the mixed public datasets is 7.75 points. Which trade is acceptable depends on the task.

The Halo experiment shows that dialogue training alone can change how well a model tolerates different depths. The adapter’s native-depth accuracy was slightly lower in this sample, with an interval spanning zero. Training on decisions further improves code scores, but E9 lacks a fixed-depth decision-training control. It cannot isolate how much improvement comes from the decision data, the dual loss or depth sampling.

A useful next experiment would train a fixed-depth decision adapter with the same data and optimizer budget. A routing test would then compare against the best fixed depth at matched measured latency on fresh repositories, counting both the errors that another pass fixes and the ones it introduces.

#pagebreak()
= Reproduction and materials

== Platforms used

- *White Circle.* Halo 1.3.0 (Hopper image, Transformers 5.24.1) supplied the SFT trainer for the two single-GPU runs and the expert-parallel comparison. Loopwork subclasses the trainer at runtime. Other Inkling experiments use the image’s libraries.
- *Modal.* One H200 per E1, single-GPU E2 and E9 run, including two frozen comparisons and six decision-training runs. Four H100s for EP4. One H100 for E4 and the small-model experiments. The paired order evaluation used one H200. The volume cached weights and stored run outputs.
- *Baseten.* Five decision endpoints and one reasoning endpoint on 24 E6 and 16 E7 scenarios each. These gave independent hosted comparisons. SubQ Snap ran on both suites. Endpoint IDs appear in the tables. Provider weight revisions were unavailable.

== Reproducing the measurements

The report and tables build from the included numerical snapshot with `just paper`. The public-code evaluation records one correctness bit per item, seed, model and depth in `paper/order_eval.json`. The companion file `paper/results.json` includes run identifiers, repository groups, original-order outcomes and per-depth metrics. The code for the analysis is in `paper/evidence.py`. The numerical training and evaluation logs for E2 are in `paper/metrics/`. Full reaggregation requires the original run directories and filtered evaluation inputs. The author’s supplementary code is excluded from distribution.

From the Halo fork root, in the Hopper 1.3.0 image, use the following commands for training and paired evaluation. The evaluator uses the released adapter and questions by default. Local copies can be supplied with `--adapter` and `--items`. Training and scoring are independent when using the saved adapter.

```sh
cd experiments/loopwork
python scripts/elastic_sft.py configs/inkling2-mini-elastic-lora.yaml --max_steps=300
python scripts/eval_inkling.py
```

*Checking the result.* The public rerun uses a 24,576-token batch budget and bfloat16 model weights. It checks the input file’s SHA-256 before scoring and returns a JSON object. Divide the sum of the twelve correct counts for each model by 4,800. The 400 questions enter with equal weight. The bootstrap groups them by repository.

#include "tables/order_counts.typ"

The evaluator took 884.12 s with cached weights. Base Inkling made 2,425 correct decisions and the Halo adapter made 3,253. The overall gain appeared in each answer order. At the native depth the sign changed across orders.

*Scope of replication.* Only the order experiment repeats the two full-size models on identical permutations. The decision-trained models each use a single training run per configuration. Initialization in E9 can precede explicit seeding. A new run can therefore differ even when the data order is fixed.

= Third-party materials

The base model is `thinkingmachines/Inkling-2-Mini` (revision `fcd43a42`). Dialogue training uses `HuggingFaceH4/ultrachat_200k`, split `train_sft` (`8049631c`). The public-code generator records all eight Git revisions in `src/loopwork/data/realcode.py`. The project README gives input preparation commands and settings for the supporting experiments. The 56 action scenarios use the project’s own annotations. Their small size and shared authorship with the training examples limit claims about generalization.

#figure(
  kind: table,
  table(columns: (auto, auto, auto), stroke: none,
    table.hline(),
    [*Dataset on Hugging Face*], [*Revision*], [*Selection*],
    table.hline(stroke: 0.5pt),
    [cais/mmlu], [`c30699e8`], [all, test],
    [allenai/ai2_arc], [`210d026f`], [Easy and Challenge, test],
    [Rowan/hellaswag], [`218ec52e`], [validation],
    [EleutherAI/lambada_openai], [`900124bf`], [en, test],
    [Salesforce/wikitext], [`b08601e0`], [103 raw, test],
    [openai/gsm8k], [`740312ad`], [main, train and test],
    [tasksource/proofwriter], [`ee4d22d4`], [train and test],
    [tasksource/folio], [`04c74061`], [train and validation],
    [inria-soda/tabular-benchmark], [`8d0ff910`], [nine configurations],
    table.hline(),
  ),
  caption: [Dataset snapshots for the frozen-model sweep and decision study. Only UltraChat enters the Halo adapter’s training.],
)

#bibliography("refs.bib", title:[References],style:"ieee")
