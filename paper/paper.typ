#import "template.typ": *
#let results = json("results.json")
#let order = results.order_eval
#let pct(x) = str(calc.round(x, digits: 2)) + "%"
#let pp(x) = str(calc.round(x, digits: 2))

// Compare separately scored depths with exactly the same item and option order.
#let paired = json("order_eval.json")
#let hits(model, k) = paired.seeds.map(seed => paired.scores.at(model).at(str(seed)).at(str(k)).hits)
#let flips(before, after) = {
  let pairs = before.clusters().zip(after.clusters())
  (
    fixed: pairs.filter(p => p == ("0", "1")).len(),
    lost: pairs.filter(p => p == ("1", "0")).len(),
    right: pairs.filter(p => p == ("1", "1")).len(),
    wrong: pairs.filter(p => p == ("0", "0")).len(),
  )
}
#let fourth(model) = flips(hits(model, 3).join(), hits(model, 4).join())
#let base-four = fourth("base")
#let halo-four = fourth("elastic")
#let decision = results.audit.sets.test_real.hits
#let third = flips(decision.at("lora.head_elastic.k2"), decision.at("lora.head_elastic.k3"))

#show: proposal.with(
  title: [Looping, Fast and Slow],
  subtitle: [Teaching Inkling-2-Mini to make decisions at more than one depth],
  authors: ((name: "Keith Noel", affiliation: "Not Organic  ·  Canada  ·  Team lead: @Diogenesoftoronto"),),
  venue: [White Circle Halo Competition],
  date: [December 13, 2026],
  doc-kind: "Research Report",
  tracks: (("POST-TRAINING", c-teal-bg, c-teal), ("FT-INKLING", c-indigo-bg, c-indigo)),
  tldr: [
    *One extra pass through Inkling-2-Mini corrected #base-four.fixed mistakes and introduced #base-four.lost.* We ran its middle layers four times instead of the usual three on 400 code questions from eight Python repositories. Across three answer orders per question (1,200 paired decisions), accuracy fell from #pct(order.at("3").base_pct) to #pct(order.at("4").base_pct). Can a model trained at one depth learn to answer reliably at several?

    We froze Inkling and trained a 7.7-million-parameter adapter on dialogue in Halo. We sampled one to four passes per micro-batch, supervising the adapter with both the written responses and Inkling’s three-pass predictions. On the same code questions, a fourth pass now fixed #halo-four.fixed errors and introduced #halo-four.lost.

    Mean accuracy across four equally weighted depths rose from *#pct(order.mean.base_pct) to #pct(order.mean.elastic_pct)* (+#pp(order.mean.delta_pp) points, 95% repository bootstrap interval +15.1 to +19.4). Accuracy improved in all eight repositories at one, two and four passes. Both models peaked at three, where the original led by 1.58 points. In a separate trial, a learned router chose the same depth for every input at a given cost. Predicting which decisions deserve another pass remains open.
  ],
  highlights-title: [WHAT IS NEW],
  highlights: (
    [*One adapter for four depths.* The spread in dialogue loss across depths shrank *sevenfold*, from 0.640 to 0.088 nats per token, relative to training only at three passes.],
    [*Two passes for a code decision.* A separate adapter and scoring head trained on decisions reached *89.25%* at two passes and *91.00%* at three in the original answer order. Two passes use *25% fewer layer calls*.],
    [*How much to update.* Updating 323M weights in the shared block gave *90%* at three passes with the same head design. That is *42×* as many trainable backbone weights as the decision adapter.],
    [*Where supervision matters.* A small model trained to answer after each of its first four passes scored *84.9%* at one pass and *83.3%* at eight on five synthetic tasks.],
  ),
)
#set document(author: "Keith Noel", title: "Looping, Fast and Slow — Elastic post-training of Inkling-2-Mini")
#show table: set text(font: font-sans, size: 8.6pt)
#set table(inset: (x: 4.3pt, y: 3.1pt), fill: (x, y) => if y == 0 { c-teal-bg } else if calc.odd(y) { c-surface })
#set figure(gap: 3pt)
#set par(justify: false)

// Public evaluation file, line 251 (one-based), id 326f986396b8b903.
#let example-row(model) = range(1, 5).map(k => {
  let correct = hits(model, k).filter(s => s.at(250) == "1").len()
  table.cell(fill: if correct == 3 { c-teal-bg } else { c-verm-bg })[
    #text(fill: if correct == 3 { c-teal } else { c-verm }, weight: "bold")[#correct / 3]
  ]
})
#block(breakable: false, above: 8pt)[
  #text(font: font-sans, size: 11.2pt, fill: c-ink, weight: "bold")[The file named in the question]
  #v(-1pt)
  A commit in Requests has the message “Update `models.py`”. Which of ten files changed? Only one has that name. The original model picks `src/requests/models.py` in all three trials at its usual depth. One pass earlier or later, it misses every time.
  #table(
    columns: (1.65fr, 1fr, 1fr, 1.25fr, 1fr),
    inset: (x: 5pt, y: 4pt), align: (left, center, center, center, center),
    stroke: 1pt + white, fill: (x, y) => if y == 0 { c-ink } else { c-surface },
    table.header(..([Correct choices], [1 pass], [2 passes], [3 passes · native], [4 passes]).map(
      label => text(fill: white, weight: "bold", label),
    )),
    [Base Inkling], ..example-row("base"),
    [Dialogue adapter], ..example-row("elastic"),
  )
  #text(size: 8.4pt, fill: c-muted)[Correct answers across three orderings of the same ten files. We selected item 251 in the #link("https://huggingface.co/datasets/diogenesoftoronto/loopwork-code-eval")[public evaluation set] after scoring. Only two of 400 questions showed this exact pattern across both models.]
]

#pagebreak()
= How much work should one decision take?

A student writes $3(x + 2) = 3x + 2$. A tutor could ask what the 3 multiplies, offer a hint, or wait. Now suppose the next line reads $3x + 6$. A perfectly good hint has just become an interruption.

In building Keating, an AI tutor, we kept coming back to a question that precedes every explanation. _Should the tutor say anything yet?_ While the model deliberates, the student keeps working. The longer the decision takes, the more likely it is to arrive too late.

A coding assistant has to choose which file to open before it can inspect the code. Sometimes the request names the file. Sometimes finding it means following a call through several modules. In either case the assistant can return one letter from a list of options. The length of the answer tells us almost nothing about the work behind it.

== Where can a model spend the extra time?

Chain-of-thought prompting gives a language model room to write intermediate steps and can improve arithmetic and symbolic reasoning @wei2022chain. Each step, however, adds tokens that must be generated in sequence. Our first game demos made that cost easy to see. The game keeps moving while the model decides what to do next.

We began with contrastive language models @contrastivelm2026, which encode the situation and the possible actions separately, then score how well each action fits. If the moves stay the same, their representations can be reused as the situation changes. That gives the application a way to choose without generating a trace. It leaves open how much computation to spend interpreting the situation.

A looped transformer offers a way to vary that work. The Universal Transformer repeatedly applies the same transformation to a sequence @dehghani2019universal. Geiping et al. showed that a language model could improve on reasoning tasks by repeating a block of layers before emitting a token @geiping2025scaling. We wanted to put those ideas together. Could one set of weights handle a routine choice in a single pass and use more passes when the evidence is harder to piece together?

== What we can change after training

Thinking Machines Lab released two looped models with different training histories @tml2026loops. Inkling-2-Mini uses a fixed three passes. The lab exposed `TML-d24-varloop-research` to one to five passes during midtraining. On a task that required following a chain of lookups, this second model continued to improve out to ten passes.

We started with the *fixed-depth* checkpoint and one GPU. How much flexibility could we recover with a short round of post-training? We asked Inkling-2-Mini to answer early, at its usual depth and a pass later. We kept the question and answer format fixed so that extra work could happen only inside the model.

You et al. learn how many iterations to spend on each token of a generated solution @you2026adaptive. Our decision fits in a single token. As Popescu et al. observe, a model must learn to produce useful intermediate states, and a policy must learn when to read them @popescu2026adaptive. We can test those abilities separately.

#callout(title: [Three questions about the same curve], accent: c-teal, bg: c-teal-bg)[
  *Robustness.* Can we change the number of passes and keep accuracy high?

  *Scaling.* Does spending more improve accuracy? A high, flat curve shows robustness but little scaling.

  *Routing.* Can we predict which decisions will benefit? An average can hide just as many new errors as corrections. We have to follow individual answers.
]

#pagebreak()
= What does a fourth pass do?

We first built a transformer small enough to train from scratch. Grading it only at pass three leaves passes one and two free for intermediate work. It also gives the model no incentive to preserve its answer through pass four. In our three-seed study, that model scored *74.2% at three passes and 34.5% at one*. Grading every pass brought one-pass accuracy to *84.9%* (@fig:small). Would a model with 26.4 billion parameters show the same sensitivity?

Inkling-2-Mini @thinkingmachines2026inkling2 has six opening layers, twelve shared layers and six closing layers. Each pass starts from the opening layers’ output. Later passes also read a message from the previous pass @tml2026loops. At depth $k$ we run the shared layers $k$ times, then apply the closing layers once. Each depth is a separate evaluation. The model never sees the answer it gave at another depth.

#callout(title: [Counting the work inside one decision], accent: c-indigo, bg: c-indigo-bg)[
  The model stores *24 layers*. It applies $6 + 12k + 6$ layers per token, giving *24, 36, 48 and 60* layer calls at one through four passes. These counts omit memory traffic and expert routing. Measuring serving latency requires a separate test.
]

== Frozen model on one H200 (E1)

We used 200 items per task, sampling with seed 0. We ranked MMLU answer letters and ARC and HellaSwag continuations by summed conditional log probability. LAMBADA requires the final word. Arithmetic uses three worked examples. For both exact-match tasks, every target token must be the top prediction given the preceding gold tokens. These are our prompt-specific measurements.

#include "tables/e1_sweep.typ"

At one pass MMLU falls from 75.0% to 37.5% (paired difference −37.5 points, 95% interval −46.5 to −29.0). Three-digit addition falls to zero, while multiplication retains 90.5%. A fourth pass loses 25.5 points on LAMBADA relative to three. At six passes, seven of eight paired intervals include zero, including three ceiling ties. MMLU remains lower by 6.0 points (−11.0 to −1.0). A recurrence with a three-pass cycle could produce this pattern. We did not probe the hidden states or test enough multiples to identify a cycle.

*Control and uncertainty.* We resampled matched questions 2,000 times per contrast, with no adjustment for multiple comparisons. Across 24 random-key checks, scores ranged from 23% to 34%. HellaSwag at eight passes reached 34% (27.5–40.5%), the only interval excluding 25%. We treat isolated small contrasts as exploratory.

*Measured throughput.* On 48 WikiText chunks of 512 tokens, the evaluation harness processed 17,677, 11,550 and 8,496 input tokens/s at one, two and three passes. The corresponding losses were 3.014, 2.697 and 2.123 nats/token. This single batched run includes log-probability and top-64 extraction. It gives no per-request serving latency.

#figure(
  image("figures/frozen.svg", width: 100%, alt: "Frozen Inkling accuracy against the number of passes for three-digit addition, MMLU and LAMBADA. All peak at three, dip at four and recover at six."),
  caption: [*A fourth pass hurts all three tasks.* At six passes, addition returns to 100% while MMLU and LAMBADA recover part of the loss. Values from @tab:e1-sweep (200 items per task).],
) <fig:frozen>

#finding([−37.5], [MMLU points])[Stopping after one pass halves MMLU accuracy. On the same budget, Inkling gets none of the 200 three-digit sums right but still answers 90.5% of multiplication questions correctly.]

= Can the three-pass model teach the other depths? (E2)

The model already makes good predictions at three passes. We used those predictions as a second source of supervision. For each dialogue we asked the original model what it would predict next. Then we gave the same conversation to a version with a trainable adapter, sometimes with fewer passes and sometimes with more. We call this *elastic post-training* because one adapter learns to work across that range.

== One adapter, four depths

We inserted low-rank updates (LoRA) @hu2021lora into the attention projections of all 24 layers (rank 16, scale parameter 32, 7,716,864 trainable weights). On each micro-batch we drew $k$ uniformly from 1 through 4. With the adapter disabled, frozen Inkling at three passes supplied the teacher distribution $q_3$. The student $p_k$ optimized the following loss on supervised response tokens.

$ cal(L) = 1/2 "CE"(y, p_k) + 1/2 D_"KL"(p_k space || space q_3) $

The reverse KL uses temperature 1. Reusing frozen weights avoids a second model copy. Teacher inference still costs time and temporary memory. Our subclass of Halo’s distributed SFT trainer @whitecircle2026halo computes the divergence in 512-token chunks and evaluates each saved adapter at all four depths.

*Matched control.* We trained a second adapter at three passes using cross-entropy alone. Both used the same UltraChat training split, seed 42, 2,048-token cap, batch of two with eight gradient accumulation steps, and 300 optimizer updates (4,800 sequences). The learning rate warmed up over 20 steps to $10^(-4)$ and followed a cosine schedule. The pass sampler used seed 0. Both runs logged 4,055,682 unmasked output tokens. The comparison changes depth sampling and distillation together, so it measures their combined effect.

#include "tables/e2_depth.typ"

We report supervised cross-entropy alone, averaged from batch token means weighted by batch size. We reserved 0.1% of the dialogue split for evaluation. We reloaded both final checkpoints to measure all depths. The spread from best to worst depth fell from 0.640 to 0.088 nats/token. At three passes the fixed adapter retained the lower loss. Trainer-reported runtime including evaluation rose from 52.4 to 67.8 minutes on one H200. Each configuration was trained once. We evaluated the fixed-depth adapter on dialogue only. The code comparison uses the original base model as its reference.

== Four H100s and all-pass supervision

The expert-parallel run (EP4) partitioned 128 experts across four H100s, added expert adapters and trained the router. Keeping four backward graphs in memory failed. We instead accumulated four quarter-weighted losses in sequence, reusing one teacher pass. With 75 steps at global batch 64, the final run took 64.6 minutes of trainer time and used roughly four GPU-hours. Its held-out losses differed from sampled-depth training by at most 0.013 nats/token. This run changes hardware, batch size, updated weights and supervision together. It cannot isolate the effect of expert adaptation.

#finding([7×], [flatter])[The single-H200 adapter cuts one-pass loss by *0.482 nats/token* relative to the fixed-depth adapter. At three passes it costs 0.070 nats/token. The spread across depths falls from *0.640 to 0.088*.]

= Does dialogue training transfer to code? <sec:transfer>

A lower loss on dialogue left our original question unanswered. Would the model actually choose a better action? Our early game and tool scenarios made that difficult to judge. On the first 24 scenarios, a learned scoring head looked promising until we showed frozen Inkling all the options together and asked for a letter. At three passes it got 24 out of 24 right (@sec:scoring).

We wanted questions whose answers we could check independently of another model. A repository supplies both the question and the key. Remove a line and the source tells us what belonged there. Hide a filename and a commit tells us which file changed. Holding out entire projects lets us test the same kinds of decisions in unfamiliar code, subject to what the model may have seen in pretraining.

We compared the *single-H200 Halo adapter* from E2 with the released base model. Both ranked answer letters directly. The only post-training data for this adapter came from UltraChat.

#figure(
  image("figures/depth.svg",width:100%,alt:"UltraChat loss and code accuracy plotted against the number of passes. Depth sensitivity falls after training."),
  caption: [*Changing depth at inference.* The horizontal axis counts passes through the shared block. A compares the elastic adapter with a fixed-depth dialogue adapter on held-out UltraChat. B compares it with the unmodified model on public code. Each point in B averages the same three answer orders. Both models select answer letters directly.],
) <fig:depth>

== Evaluation protocol

We generated 400 questions from fixed revisions of requests, click, Flask, HTTPX, attrs, Rich, more-itertools and jsonschema. Between 41 and 58 questions came from each repository. The seven tasks cover commit-to-file matching, masked lines, docstrings, exception handling, call reachability by name, structural clones and renamed functions. The keys come from source text, syntax trees and commit history. A syntactic call path can differ from what Python executes at runtime.

We appended lettered choices and read the highest logit among the permitted letters at the answer position. Prompts were capped at 2,048 tokens, preserving the question end and trimming long options when necessary. An item has two to twelve choices. Uniform guessing averages 27.3% across items.

For each of seeds 42, 43 and 44 we independently permuted the choices within each question, then kept the same permutation across models and depths. We ran both models in one H200 job. Each seed changes option placement only. We selected the equal-weight mean across depths before this rerun, after seeing the original-order results. A deployment that always uses three passes should compare the three-pass row.

#include "tables/order_eval.typ"

#finding([+#pp(order.mean.delta_pp)], [points, mean over depths])[The dialogue adapter raised mean accuracy from #pct(order.mean.base_pct) to #pct(order.mean.elastic_pct). At four passes alone, it closed most of the gap with three. The original model still had the best three-pass score.]

*What happened on the fourth pass?* We paired each question at three passes with the same question in the same order at four. In this exploratory count, a correction means a wrong answer became right. A new error means the reverse. The three orders give 1,200 comparisons on 400 distinct questions.

#align(center)[
  #table(
    columns: 5, align: (left, right, right, right, right), stroke: none,
    table.hline(),
    table.header([*Three to four passes*], [*Correct at both*], [*Corrected*], [*New errors*], [*Wrong at both*]),
    [Base Inkling], [#base-four.right], [#text(fill: c-teal, weight: "bold")[#base-four.fixed]], [#text(fill: c-verm, weight: "bold")[#base-four.lost]], [#base-four.wrong],
    [Dialogue adapter], [#halo-four.right], [#text(fill: c-teal, weight: "bold")[#halo-four.fixed]], [#text(fill: c-verm, weight: "bold")[#halo-four.lost]], [#halo-four.wrong],
    table.hline(),
  )
]

#figure(
  image("figures/repos.svg", width: 100%, alt: "Per-repository change in accuracy from the Halo adapter at each depth. All eight repositories gain 9 to 36 points at one, two and four passes; native depth changes are within a few points of zero."),
  caption: [*The dialogue-trained adapter transfers to code in every repository.* Change in accuracy against the base model at each depth, averaged over three answer orders. Gains away from the native depth are 9 to 36 points; at the native depth the change is within ±5 points.],
) <fig:repos>

#let native = order.at("3")
*What changed.* The striking difference is how many right answers survive the extra pass. The original model kept #base-four.right of #(base-four.right + base-four.lost). The adapter kept #halo-four.right of #(halo-four.right + halo-four.lost). At three passes the adapter scored #pct(native.elastic_pct) against #pct(native.base_pct) for the base model. The interval for that difference includes zero.

*Which answers survived every change?* The adapter got #order.mean.elastic_always_correct questions right in all twelve combinations of depth and order, up from #order.mean.base_always_correct for the base model. Restricting this exploratory check to the three orders at native depth gives nearly identical counts (#native.base_always_correct base, #native.elastic_always_correct adapted).

*Sampling uncertainty.* We averaged repeated orders within each item, then drew eight entire repositories with replacement 10,000 times (seed 0). @tab:order-eval gives the 2.5th and 97.5th percentiles of the paired, question-weighted differences. Only eight repositories contribute. These intervals describe sensitivity to repository composition and omit variation across training seeds.

*Overlap check.* We compared each question’s context and instruction with every turn in the UltraChat training split after lowercasing and extracting word tokens. No complete prompt matched. One shared sequence of 13 tokens lists consecutive primes. This screen cannot detect paraphrases or establish which repositories Inkling saw during pretraining.

= What if we train on decisions directly? (E9)

At two passes, the dialogue adapter still missed almost a third of the questions. Could we close that gap by teaching the model to choose between alternatives? We started again from base Inkling, using a custom PyTorch loop in the Halo image. The dialogue adapter appears here as a comparison.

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

#finding([+49], [points at one pass])[With plain letter scoring, decision LoRA lifts one-pass accuracy from 28.5% to 77.8%. At three passes it scores 91.25% against 90.00% for updating 42× as many backbone parameters.]

#include "tables/e9_test_real.typ"

*Two passes are competitive on this set.* With its head, decision LoRA answers 357 of 400 questions correctly at two passes and 364 at three. The base model answers 191 and 341. At four passes the trained model answers 359. Most of the gain over frozen Inkling comes from preventing failures away from the native depth. One pass still costs 13 points relative to three for decision LoRA.

#include "tables/e9_paired.typ"

*Where the native-depth gain comes from.* Masked-line recovery accounts for ten of the 23 net additional answers. Commit-to-file matching stays at 53 of 73 and docstring matching starts just one error from ceiling. At three passes the trained model improves in six repositories and loses one correct answer each in Flask and jsonschema. At other depths all eight improve.

#include "tables/e9_tasks.typ"

*Can we omit the head at inference?* Plain letters from decision LoRA score 365/400 at three passes, one more than the head. Both paths were optimized together. This supports using plain letters for inference here. Whether the head contributes useful supervision during training would require a letter-only training control.

= Who benefits from another pass? <sec:routing>

The third pass bought seven more correct answers overall. That sounds like seven hard problems solved. Consider two of the commits behind that number.

#callout(title: [Two commits, one more pass], accent: c-indigo, bg: c-indigo-bg)[
  *A correction.* The Rich commit “New environment var” changed `rich/console.py`. The model missed it at two passes and found it at three.

  *A new error.* In Click, a commit about missing backticks in the documentation for `format_filename` changed `src/click/utils.py`. The model found it at two passes and missed it at three.

  #text(size: 8.4pt, fill: c-muted)[Items 122 and 91 in the public set, selected after scoring. Both use the E9 decision adapter and head in the original answer order.]
]

Across 400 questions, the third pass *corrected #third.fixed mistakes and introduced #third.lost new errors*. Another #third.right stayed right and #third.wrong stayed wrong. An effective router would have to tell a likely correction from a likely new error using only what it knows at the earlier depth.

== What our router actually learned

Our early prototype tested routing on 56 game, guardrail and tool scenarios (@sec:scoring). It used first-pass features from the seed-0 joint scoring head on frozen Inkling, before we trained the decision adapter. The router chose among four depths. Its logged latency field held 24, 36, 48 or 60 layer calls as a proxy for cost. We did not measure milliseconds.

#callout(title:[Routing outcome on the 56 evaluation scenarios])[
  With zero cost penalty, the router chose *three passes for every item* and got 39/56 correct. With penalties of 0.05, 0.15, 0.30 or 0.60 it always chose *one pass*, scoring 32/56. A shuffled-reward control at 0.15 made the same choice. The sweep found no input-dependent policy.
]

= What we learned

We wanted a model that could spend one pass on an obvious choice. The commit that named `models.py` showed why even that modest goal required training. Of the four depths we tested, base Inkling found the file only at three. After dialogue training it found the file in all twelve trials.

If every request can use three passes, the base model had a small lead over the dialogue adapter on public code. If the budget varies, the adapter improved accuracy in every repository at each of the other three depths. A single average would obscure one of those results.

Training directly on decisions made two passes a plausible fixed choice for code. The price of saving twelve layer calls per token was 1.75 points on public code and 7.75 points on the mixed public datasets (@tab:e9-test-hf). We trained each configuration once and lack a fixed-depth decision-training control. A matched run would help separate the effect of sampling depths from the effects of the data and scoring head.

#callout(title: [The next experiment], accent: c-teal, bg: c-teal-bg)[
  Freeze the decision adapter. Train a router on separate projects to predict which errors another pass will correct and which correct answers it will put at risk. Compare it on fresh repositories with the best fixed depth at the same measured latency, including the time the router itself takes.
]

Return to the student who just wrote $3x + 6$. We have yet to test these models in a classroom, but the example captures what makes the remaining problem hard. A tutor must decide whether a hint will help _before_ giving it. A model must decide whether another pass will help _before_ taking it.

#pagebreak(weak: true)
= Further tests of the decision adapter

How far does the two-pass result travel? We changed the source of the questions, checked whether confidence tracked accuracy and measured what happened to ordinary language modeling. These comparisons use E9 checkpoints in the original answer order. The Halo submission score still comes from the paired dialogue-adapter experiment in @sec:transfer.

== New generated questions and public datasets

The generated test set contains 927 questions drawn from 900 examples. Tasks include Python execution, search with distractors, structural matching, deductive logic, probability, diagnosis, forecasting, arithmetic and masked text. The generators use source-group splits. Structure and text tasks can draw on existing Python sources. “Generated” describes how the questions were constructed. No public test repository appears as a training source.

#include "tables/e9_test_synth.typ"

The 400 public-dataset questions include 239 ProofWriter items, 133 table items, 14 ARC-Challenge questions, 11 GSM8K problems and three FOLIO examples. These weights describe the sampled mix. They give ProofWriter far more influence than FOLIO. Training includes other splits of ProofWriter, GSM8K and FOLIO. ARC and the held-out table sources occur only in testing here. Exact matches of context, question and ordered options with training were zero across all three test sets.

#include "tables/e9_test_hf.typ"

*What to update.* At three passes, unfreezing the core’s attention and norms increases the synthetic score by 1.94 points relative to decision LoRA with a head. It trails by 1.00 point on public code and 2.75 on public datasets. The two methods differ by about 42× in trainable backbone weights. LoRA is the smaller option with similar observed scores. One training run per setting cannot establish equivalence.

== Where supervision helps and where it stalls

#include "tables/e9_families.typ"

On search with distractors (hay), both trained backbones reach 99%. On forecasting, accuracy barely changes with decision LoRA even as Brier improves from 0.73 to 0.59. When labels are stochastic a well-calibrated distribution still incurs errors. For diagnosis, the generator supplies the posterior, which minimizes expected Brier loss under its own process. A model can beat that reference on a finite sample.

#include "tables/e9_growing_state.typ"

In the longest diagnosis bucket, decision LoRA answers 12 of 15 correctly while the base model misses all 15. Its Brier score of 0.42 still trails the posterior’s 0.16. Questions can share a latent scenario, and bucket sizes vary. The difference across buckets cannot establish how the same model updates on a fixed set of cases.

== Retention on general text

#include "tables/e9_wikitext.typ"

At three passes the decision adapter adds 0.022 nats/token relative to the base and core training adds 0.050. Both reduce loss at the other three depths. The chat adapter gives the lowest one-pass loss here. The chat adapter adds 0.038 nats/token at three passes. These runs use longer chunks than E1. We compare models within each protocol. WikiText is one retention check and gives limited evidence about changes in other skills.

== A second sample of code

To examine transfer beyond popular packages, we ran the saved checkpoints on a filtered set of 322 questions drawn from five of the author’s projects. The tasks follow the public-code procedure. These are supplementary measurements on a convenience sample. Only aggregate results are provided, and no question from this sample enters the competition metric.

#include "tables/e9_local.typ"

The base model’s native-depth score is lower than on public code. Decision LoRA with a head reaches 90.4% at three passes and 90.7% at four. Differences in projects, task frequency, and item difficulty could explain the larger gain here. This comparison cannot diagnose memorization.

#include "tables/e9_local_task.typ"

Identifying a renamed function (alpha) improves from 40% to 100% with decision LoRA. Structural clone detection remains close to a coin flip. Docstring matching is saturated across scorers, and only seven commit-to-file examples qualify. A single correct answer moves that last score by more than 14 points.

#include "tables/e9_local_repo.typ"

The gain at three passes appears in all five projects. The sample includes Loopwork itself, so familiarity with the task design remains a limitation. The public evaluation is the reproducible test of the claim.

= What the early benchmarks measured <sec:scoring>

== Scoring actions with frozen features (E4)

We trained separate dual-encoder and joint cross-attention heads at each depth for 300 updates on 56 hand-written items. The dual encoder projects a state and candidate actions separately. The joint head can condition on both. We compared three head seeds (0, 1, 2) with a random-label control. E6 has 24 tactical and guardrail decisions. E7 changes both the game domains and action labels on 16 questions. E8 has 16 single-turn tool and long-context choices. Every item has four options.

#include "tables/e4_clm.typ"

On E6, going from one to two passes raises dual-encoder accuracy from 80.6% to 90.3%. On E7 it ranges from 20.8% to 29.2%. The joint head scores 62.5% at three passes but loses much of that advantage elsewhere. On E8 the dual encoder peaks at 70.8% at two passes. Its binary Brier score for top-choice confidence ranges from 0.137 to 0.214 across depths. E9 instead scores the full probability vector.

*Why random labels?* Training on shuffled labels tests how much accuracy the scoring procedure alone can produce. Four equally likely answers would give 25% on average. On the small E7 and E8 suites, one example shifts accuracy by 6.25 points in a single run. The observed variation makes it hard to separate transfer from noise.

We ran E8’s multi-step episodes only with the separate arena engine. None of its four settings completed an episode. Those episodes give no measure of live performance for the post-trained Inkling adapters.

== A stronger prompt on the same scenarios

E4’s zero-shot baseline scores the mean log probability of the words in each candidate action. E9 instead places all options in the prompt and scores their letters. At three passes the latter gives frozen Inkling 24/24 on E6, 12/16 on E7 and 16/16 on E8. The E6 gain previously attributed to adding a head depends on the baseline. Prompt and scoring procedure both change in this comparison.

#include "tables/e9_bench.typ"

== Hosted comparisons (E6 and E7)

All external rows below use live calls. We kept the same scenario sets, although the endpoints use different interfaces. Latency includes the external request. The local harness recorded no corresponding Inkling latency. The intervals are descriptive bootstrap ranges. They collapse at a perfect sample score, and the CLM ranges pool seed–item outcomes that share questions. They should not be read as independent-sample population intervals.

#include "tables/e6_providers.typ"

#include "tables/e7_providers.typ"

*The second suite separates the endpoints.* Four of the five hosted decision models answer every E6 question correctly. On E7 their best score is 14/16. SubQ Snap answers all 16 correctly. The reasoning endpoint has a median time above one second on both sets. Network conditions and the different output formats make this a comparison of observed requests. We cannot infer a speedup for an Inkling deployment.

= Which parts of training matter in a small model?

Our first experiments addressed a choice we could test cheaply. Should a model practice at a different depth on each update, or answer after every pass? In E0 we trained a 2.06M-parameter transformer with one initial layer, two shared layers and one final layer. Later passes restart from the initial state and receive messages from the previous pass. The model width is 192, with six attention heads. The main comparison uses 3,600 updates at batch size 256. We averaged accuracy over modular addition, two-hop pointer chasing, parity, associative recall and pattern completion, each with 600 evaluation items. Tables give mean ± sample standard deviation over seeds 42, 43 and 44 unless indicated.

#figure(
  image("figures/small.svg", width: 100%, alt: "Small looped model accuracy against test-time passes for five training regimes. Every-pass supervision stays near 85% from one to eight passes; fixed-depth training peaks at its own depth."),
  caption: [*Supervising every pass keeps accuracy nearly flat.* Mean accuracy over five synthetic tasks and three seeds. Fixed-depth models peak at their training depth. The elastic models retain most of their accuracy beyond the training range (k > 4).],
) <fig:small>

#finding([84.9%], [at one pass])[With a loss on every pass, a 2M-parameter looped model scores 84.9% at one pass and 83.3% at eight, above the 69.3% of a model trained only for one pass. Fixed three-pass training loses 39.7 points at one pass.]

#include "tables/e0_loop.typ"

Fixed training at three passes loses 39.7 points at one pass. Uniform sampling chooses each depth with equal probability. Weighted sampling uses 0.15, 0.20, 0.40 and 0.25. Deep supervision averages the cross-entropies from all four passes on every update. That model reaches 84.9% at one pass, compared with 69.3% for dedicated one-pass training. The largest changes are on pointer chasing (47.9 to 93.3%) and parity (59.9 to 92.7%). Deep supervision uses more training compute per step.

#include "tables/e0_paired.typ"

The uniform model gains 1.0 point on average from one to four passes. For the deeply supervised model the gap is only 0.3 points. The seed-level intervals in the table resample matched items. They are exploratory across tasks.

#include "tables/e0_controls.typ"

A frozen random core still permits substantial learning. A one-layer variant trained only on pointer chasing, without initial or final layers, improves sharply with depth. Its task, architecture and training budget all differ from the main comparison. One seed cannot attribute the gain to the restart mechanism.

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

== Could better sampling help? (E3)

We initially considered changing the training examples as well as the depth schedule. Finetuning with Sampling @karan2026fws suggests rewriting demonstrations to bring them closer to what the model itself would produce. We tested three ways to sample those rewrites on problems where we could check the distribution or the cost. The target weights an allowed trace by its base probability raised to a power. We compared uniform Metropolis–Hastings (MH), MH with a surprise-weighted product-of-experts proposal, and entropy-gated sequential Monte Carlo (SMC). The first test uses an enumerable 81-state target, exponent 1.2 and 1,000 draws per cell.

#include "tables/e3_pareto.typ"

The surprise-weighted proposal reaches a total variation distance of 0.027 at the largest budget. SMC reaches 0.040 with 32 particles. Its parallel particles reduce the number of sequential calls while consuming extra work per call.

#include "tables/e3_gpu.typ"

On a *tiny random-weight model*, drafting at one pass and scoring at three took 1.50 s per trial, against 14.10 s for MH. These trials repeated one arithmetic prompt and accepted any nonempty trace. Similar mean base log probabilities do not establish equal sample quality. We did not use the sampler to produce E2 or E9 training data.

#pagebreak(weak: true)
= Reproduction and materials

== Platforms used

- *White Circle.* Halo 1.3.0 (Hopper image, Transformers 5.24.1) supplied the SFT trainer for the two single-GPU runs and the expert-parallel comparison. Loopwork subclasses the trainer at runtime. Other Inkling experiments use the image’s libraries.
- *Modal.* One H200 per E1, single-GPU E2 and E9 run, including two frozen comparisons and six decision-training runs. Four H100s for EP4. One H100 for E4 and the small-model experiments. The paired order evaluation used one H200. The volume cached weights and stored run outputs.
- *Baseten.* Five decision endpoints and one reasoning endpoint on 24 E6 and 16 E7 scenarios each. These gave independent hosted comparisons. SubQ Snap ran on both suites. Endpoint IDs appear in the tables. Provider weight revisions were unavailable.

== Reproducing the measurements

The report and tables build from the included numerical snapshot with `just paper`. The public-code evaluation records one correctness bit per item, seed, model and depth in `paper/order_eval.json`. The companion file `paper/results.json` includes run identifiers, repository groups, original-order outcomes and per-depth metrics. `paper/evidence.py` checks the paired scores. The `flips` function in `paper/paper.typ` counts changes in correctness at matching item positions. Example numbers are one-based line numbers in `items_test_real.jsonl`. The numerical training and evaluation logs for E2 are in `paper/metrics/`. Full reaggregation requires the original run directories and filtered evaluation inputs. The author’s supplementary code is excluded from distribution.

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

#show bibliography: set text(size: 9.1pt)
#show bibliography: set par(leading: 0.56em, spacing: 0.75em)
#bibliography("refs.bib", title:[References],style:"ieee")
