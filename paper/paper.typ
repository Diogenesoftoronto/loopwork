#import "report.typ": *
#let results = json("results.json")
#let order = results.order_eval
#let followup = json("controls.json")
#let first = followup.first
#let digits(x, places: 2) = {
  let n = calc.round(calc.abs(x)*calc.pow(10,places))
  let unit = int(calc.pow(10,places))
  (if x < 0 { "−" } else { "" }) + str(calc.quo(int(n),unit)) + "." + str(unit + calc.rem(int(n),unit)).slice(1)
}
#let interval(c) = [#digits(c.cluster_interval_pp.first()) to #digits(c.cluster_interval_pp.last())]
#let accuracy-row(m) = (m.pct + (m.mean,)).map(x => [#digits(x)])
#let score-table(rows) = table(
  columns: (2.6fr, 1fr, 1fr, 1.25fr, 1fr, 1fr),
  align: (left,right,right,right,right,right), stroke: none,
  inset: (x: 6pt, y: 4.5pt),
  table.hline(),
  table.header([*Training*],[*1 pass*],[*2 passes*],[*3 · native*],[*4 passes*],[*Mean*]),
  table.hline(stroke: 0.5pt),
  ..rows.map(((name,m)) => ([#name], ..accuracy-row(m))).flatten(),
  table.hline(),
)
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

// Which option each model chose (0 = listed first), one character per question.
#let bench = results.audit.sets.bench
#let code = results.audit.sets.test_real
#let picks(src, model, k) = src.choices.at(model + ".k" + str(k)).clusters()
#let first-picks(src, model, k) = picks(src, model, k).filter(c => c == "0").len()
#let n-right(src, model, k) = picks(src, model, k).zip(src.gold.clusters()).filter(p => p.at(0) == p.at(1)).len()
#let suite-right(model, k, suite) = picks(bench, model, k).zip(bench.gold.clusters(), bench.suites).filter(t => t.at(2) == suite and t.at(0) == t.at(1)).len()
#let acc(model, k) = calc.round(results.e9.test_real.at(model).at(str(k)).acc * 100)

#show: report
#set document(author: "Keith Noel · Not Organic Research", date: datetime(year: 2026, month: 12, day: 13), title: "Looping, Fast and Slow — Elastic post-training of Inkling-2-Mini")
#show table: set text(font: font-sans, size: 9.2pt)
#set table(inset: (x: 4.3pt, y: 3.1pt), fill: (x, y) => if y == 0 { c-teal-bg } else if calc.odd(y) { c-surface })
#set figure(gap: 3pt)

// Pseudocode. Each line is (indent, statement) or (indent, statement, comment).
#let kw(body) = text(font: font-sans, size: 8.5pt, weight: "bold", fill: c-ink)[#body]
#let algorithm(title, needs: none, gives: none, ..lines) = figure(
  kind: "algorithm",
  supplement: [Algorithm],
  block(width: 100%, breakable: false, stroke: (top: 1.1pt + c-ink, bottom: 1.1pt + c-ink), inset: (x: 0pt, y: 0pt))[
    #set align(left)
    #set text(size: 9.2pt)
    #set par(leading: 0.5em, justify: false)
    #block(width: 100%, inset: (x: 7pt, y: 5.5pt), stroke: (bottom: 0.5pt + c-ink), below: 0pt)[
      #text(font: font-sans, size: 9.2pt, weight: "bold", fill: c-teal)[Algorithm #context counter(figure.where(kind: "algorithm")).display()]
      #h(5pt)
      #text(font: font-sans, size: 9.2pt, weight: "bold", fill: c-ink)[#title]
    ]
    #block(width: 100%, inset: (x: 7pt, top: 6pt, bottom: 7pt), above: 0pt)[
      #if needs != none [#kw[Input] #h(3pt) #needs #v(-2pt)]
      #grid(
        columns: (11pt, auto, 1fr), row-gutter: 5.6pt, column-gutter: (5pt, 12pt),
        ..lines.pos().enumerate().map(((i, l)) => (
          (align(right + top, text(size: 7.4pt, fill: c-subtle, font: font-sans)[#(i + 1)]),)
            + if l.len() > 2 {
              (
                pad(left: l.at(0) * 13pt, l.at(1)),
                align(right + top, text(size: 8.5pt, fill: c-teal, style: "italic")[#sym.triangle.stroked.r #l.at(2)]),
              )
            } else {
              (grid.cell(colspan: 2, pad(left: l.at(0) * 13pt, l.at(1))),)
            }
        )).flatten()
      )
      #if gives != none [#v(-2pt) #kw[Output] #h(3pt) #gives]
    ]
  ],
)
#set par(justify: false)

#let scenario-row(id, model, labels) = {
  let i = bench.ids.position(x => x == id)
  let gold = bench.gold.clusters().at(i)
  range(1, 5).map(k => {
    let c = picks(bench, model, k).at(i)
    table.cell(fill: if c == gold { c-teal-bg } else { c-verm-bg })[
      #text(fill: if c == gold { c-teal } else { c-verm }, weight: "bold")[#labels.at(int(c))]
    ]
  })
}
#let glance(model) = range(1, 5).map(k => {
  let n = n-right(code, model, k)
  let t = calc.max(0, calc.min(1, (n / 400 - 0.2) / 0.75))
  table.cell(fill: color.mix((white, (1 - t) * 100% + 0.001%), (rgb("#7fcfbf"), t * 100% + 0.001%)))[#n]
})

// Public evaluation file, line 251 (one-based), id 326f986396b8b903.
#let example-row(model) = range(1, 5).map(k => {
  let correct = hits(model, k).filter(s => s.at(250) == "1").len()
  table.cell(fill: if correct == 3 { c-teal-bg } else { c-verm-bg })[
    #text(fill: if correct == 3 { c-teal } else { c-verm }, weight: "bold")[#correct / 3]
  ]
})
#let file-example = block(breakable: false, above: 8pt)[
  #text(font: font-sans, size: 11.2pt, fill: c-ink, weight: "bold")[The file named in the question]
  #v(-1pt)
  A commit in Requests has the message “Update `models.py`”. Which of ten files changed? Only one has that name. The original model picks `src/requests/models.py` in all three trials at its usual depth. One pass earlier or later, it misses every time.
  #table(
    columns: (1.65fr, 1fr, 1fr, 1.25fr, 1fr),
    inset: (x: 5pt, y: 5pt), align: (left, center, center, center, center),
    stroke: 1pt + white, fill: (x, y) => if y == 0 { c-ink } else { c-surface },
    table.header(..([Correct choices], [1 pass], [2 passes], [3 passes · native], [4 passes]).map(
      label => text(fill: white, weight: "bold", label),
    )),
    [Base Inkling], ..example-row("base"),
    [Dialogue adapter], ..example-row("elastic"),
  )
  #text(size: 8.4pt, fill: c-muted)[Correct answers across three orderings of the same ten files. We selected item 251 in the #link("https://huggingface.co/datasets/diogenesoftoronto/loopwork-code-eval")[public evaluation set] after scoring. Only two of 400 questions showed this exact pattern across both models.]
]

#let door = "doom_02_hangar_door_switch"
#let door-labels = ([Shoots door], [Opens door], [Turns left], [Waits])

#grid(columns: (1fr, 100pt), align: horizon, gutter: 8pt, [
  #stamp[White Circle Halo Competition  /  ft-inkling]
  #v(12pt)
  #text(font: font-sans, weight: 700, size: 33pt, tracking: -0.025em, fill: c-ink)[Looping, Fast and Slow] <cover>
  #v(8pt)
  #ui([Elastic post-training for decisions on a deadline], size: 15pt, color: c-teal)
], align(right, knot(96pt)))
#v(4pt)
#ui([Keith Noel], size: 10.8pt, weight: 700) #h(7pt) #ui([Not Organic  ·  Canada  ·  Team lead: \@Diogenesoftoronto], size: 9.8pt, color: c-muted, weight: 400)
#h(1fr)#ui([13 December 2026], size: 9.8pt, color: c-muted, weight: 400)
#v(4pt)
#hairline
#v(6pt)
#stamp[Abstract]
#v(4pt)
#block[
  #set text(size: 11.3pt)
  #set par(leading: 0.56em, spacing: 1em)
  *Base Inkling reached the goal in all nine DOOM trials and missed every decision deadline.* We cut it from three passes to two. It now met every deadline and failed every trial. After dialogue training, two passes were enough to finish all nine on the game host with all 451 choices ready within *83⅓ ms*. Over a network it finished seven.

  A decision model can choose an action without writing a word. How much time should it spend on that one choice? Inkling-2-Mini repeats twelve layers three times. At one pass it chose the first option on 351 of 400 code questions. We taught it to answer at one to four passes by updating 0.03% of its weights.

  *Our Halo entry* learned from dialogue and frozen three-pass Inkling. On eight Python repositories, mean accuracy across four depths and three answer orders rose from *#pct(order.mean.base_pct) to #pct(order.mean.elastic_pct)* (+17.25 points, 95% repository interval +15.1 to +19.4). In a smaller three-seed comparison, varying depth added 539 correct answers out of 3,600. The teacher added three more.

  *A separate decision adapter* scored #digits(first.decision.pct.at(1))% at two passes versus #digits(first.base.pct.at(2))% for base Inkling at three. We let it stop at two when confident. On 400 questions in one order, it matched the three-pass total of *361 correct* and cut mean caller time from *305.3 to 253.9 ms*. The same rule slowed Halo.
]

#finding([#order.mean.base_always_correct → #order.mean.elastic_always_correct], [out of 400])[
  *Right every time.* For each question we tried four depths and three answer orders. Base Inkling got #order.mean.base_always_correct questions right in all twelve trials. The Halo dialogue adapter did so on #order.mean.elastic_always_correct, the decision adapter on #first.decision.all.
]

#include "coverplay.typ"

#v(1fr)
#hairline
#v(3pt)
#grid(columns: (1fr, 1fr, 1fr, auto), gutter: 5pt,
  ..((<sec:games>, [Decision models]), (<sec:transfer>, [Halo results]), (<sec:live>, [Live play]), (<sec:reproduce>, [Reproduction])).map(((dest, label)) =>
    link(dest, ui([#label  #context padded(locate(dest).page()) →], size: 9.6pt, weight: 600, color: c-teal))))
#pagebreak()
= How long can a decision wait?

A student writes $3(x + 2) = 3x + 2$. A tutor could ask what the 3 multiplies, offer a hint, or wait. Now suppose the next line reads $3x + 6$. A perfectly good hint has just become an interruption.

In building Keating, an AI tutor, we kept coming back to a question that precedes every explanation. _Should the tutor say anything yet?_ While the model deliberates, the student keeps working. The longer the decision takes, the more likely it is to arrive too late.

Psychologists describe two ways of thinking. One sizes up a situation at a glance. The other works through it step by step @kahneman2011thinking. Language models have mostly been given the second. When they need to think harder, they write. Chain-of-thought prompting gives a model room to set down intermediate steps and improves arithmetic and symbolic reasoning @wei2022chain. Each step is a token that must be generated in sequence.

Much of what applications ask of a model is a choice from a short list. Which tool should the agent call? Is this message an attack? Which file should the assistant open? Should the tutor speak? Each answer can fit in a single letter. Its length tells us almost nothing about the work behind it.

== Decision models

A *decision model* takes a situation and a list of options and returns a probability for each option from a single forward pass. It generates no text. Jev returns typed outputs, such as a choice, a score or the probability that a statement is true, and its showcase plays Doom at ten decisions a second @typesafe2026jev. Baseten serves a family of decision models behind one endpoint @baseten2026systemone, and SubQ Snap applies the same interface to long contexts @subq2026snap. Contrastive language models encode the situation and the candidate actions separately, so the actions can be embedded once and reused as the situation changes @contrastivelm2026.

#callout(title: [Why a decision model is worth building], accent: c-indigo, bg: c-indigo-bg)[
  *It can answer quickly.* Choosing a letter avoids generating a sequence of output tokens. We can measure the time to a complete action, including the cost of asking for it (@fig:games).

  *Its answer is a number.* Every option gets a probability. An application can set a threshold, abstain or escalate, and we can check how closely confidence tracks accuracy.

  *Its menu is closed.* The application can restrict choices to available actions and include an option to abstain. It must still check that a chosen action is authorized.
]

== What the game clock changes <sec:games>

A classroom is a slow place to find out that a decision came too late. A game tells you at once. We built an arena with DOOM, Quake III, Tetris, Pac-Man, bullet chess and four independent games. Our DOOM controller requests up to twelve actions a second. That gives the model 83⅓ milliseconds, even when it has a difficult choice.

We wrote 56 fixed scenarios. Fourteen gave hints about the purpose of each move in Quake or DOOM. Sixteen gave bare commands in those games and in UNDERRUN @szablewski2018underrun, Magnet Blocks, Card Q @cho2023crispgamelib and Pocket Dimensions RL. The remaining 26 tested tools and policy decisions. We used the 16 bare commands to ask which hosted models could supply a useful move within a tick.

#include "deadlines.typ"

#block(breakable: false)[
  #ui([One closed door, four chances to get it right], size: 14pt, weight: 700)
  #v(2pt)
  In a DOOM scenario, the next room is behind a closed hangar door. Nothing else needs attention. The second option opens it. What does the model choose?
  #table(
    columns: (1.7fr, 1fr, 1fr, 1.2fr, 1fr),
    inset: (x: 5pt, y: 5pt), align: (left, center, center, center, center),
    stroke: 1pt + white, fill: (x, y) => if y == 0 { c-ink } else { c-surface },
    table.header(..([Action chosen], [1 pass], [2 passes], [3 passes · native], [4 passes]).map(
      label => text(fill: white, weight: "bold", label),
    )),
    [Base Inkling], ..scenario-row(door, "base.bare", door-labels),
    [Dialogue adapter · Halo], ..scenario-row(door, "e2lora.bare", door-labels),
    [Decision adapter], ..scenario-row(door, "lora.bare", door-labels),
  )
  #set par(leading: 0.34em)
  #ui([Scenario 10 of 56, selected after scoring. The choices included hints. The 16 timed scenarios above used bare commands. All Inkling rows here use answer letters.], size: 9.4pt, color: c-muted, weight: 400)
]

Across the 16 scenarios the six hosted decision endpoints took 74 to 100 ms at the median. GPT-OSS-120B, asked to return a compact JSON decision, took 1.19 s and got 7 of 16 right, the same score as the smallest decision model (@fig:games). The services differ in hardware, model size and interface. The timing gap cannot be attributed to the output format alone.

*Two kinds of prompts.* A 2-billion-parameter decision model got 22 of 24 right on the 14 games with hints and ten guardrail questions. It got 7 of 16 right on the bare commands. The scenarios changed along with the labels, so the difference cannot isolate the effect of hints.

*Inkling has one working depth.* Reading Inkling’s answer letters on all 56 scenarios, we counted #n-right(bench, "base.bare", 3) correct at three passes and #n-right(bench, "base.bare", 1) at one (@fig:games B). After elastic post-training, the dialogue adapter got #n-right(bench, "e2lora.bare", 1) right at one pass without ever seeing a decision. The decision adapter got #n-right(bench, "lora.bare", 1). On the 30 game scenarios alone, the same three models got 10, 17 and 22 right at one pass.

#figure(
  image("figures/games.svg", width: 100%, alt: "Left: accuracy against median latency for seven hosted endpoints on 16 game scenarios. Six decision models answer in about 0.1 seconds; a reasoning endpoint takes 1.2 seconds and scores 44%. Right: correct answers out of 56 scenarios against passes for frozen Inkling, the dialogue adapter and the decision adapter."),
  caption: [*What the game scenarios showed.* A plots live calls on the 16 bare-command scenarios from DOOM, Quake and four jam games (@tab:e7-providers). B counts correct answers on all 56 scenarios when we read Inkling’s answer letters at each depth (@tab:e9-bench).],
) <fig:games>

*What the fixed scenarios left open.* Fifty-six scenarios written by one author are a small sample. On a 16-question suite a single answer moves the score by 6.25 points. In our tool suite the best action is always listed second, so a model that always answers “A” scores zero there and one that always answers “B” would be perfect. The decision adapter also trained on 263 reshuffled variants of our earlier hand-written scenarios. We needed hundreds of questions, with answers we did not write and options we could reorder. Code supplied them (@sec:transfer).

== The missing dial

A fixed-depth decision model runs every question through the same stack of layers. With no explanation to extend, where could it spend extra effort on a hard choice?

A looped transformer offers a place. The Universal Transformer repeatedly applies the same transformation to a sequence @dehghani2019universal. Geiping et al. showed that a language model could improve on reasoning tasks by repeating a block of layers before emitting a token @geiping2025scaling. Inkling-2-Mini stores 24 layers and runs the middle twelve three times @thinkingmachines2026inkling2. The number of passes is a setting. One pass costs 24 layer calls per token, three cost 48 and four cost 60.

Our goal was a decision model that could take a budget as an input. An application might specify two passes before it sends a request. It might also ask for an early answer, inspect the probabilities and decide whether to continue. The second approach only pays if reading the answer costs less than the work it saves.

Thinking Machines Lab released two looped models with different training histories @tml2026loops. Inkling-2-Mini uses a fixed three passes. The lab exposed `TML-d24-varloop-research` to one to five passes during midtraining, and on a task that required following a chain of lookups that model kept improving out to ten passes. We started with the *fixed-depth* checkpoint on one GPU. How much of that flexibility could a short round of post-training recover?

*Related work.* DeeBERT lets confident examples leave a transformer early @xin2020deebert. FastBERT trains intermediate classifiers by self-distillation @liu2020fastbert. Once-for-All trains a network that can be specialized for different hardware budgets @cai2019once. Inkling gives us a different experiment. The twelve shared layers already exist and the model already knows how to read the result. We freeze its weights, change the number of repetitions and ask whether a single adapter can preserve the decision. Reading early still requires running all six closing layers.

Two studies are particularly relevant. Piterbarg et al. varied depth late in training and recovered much of the benefit of varying it throughout @piterbarg2026finishing. Chen et al. used continuations from deeper passes to train a shared block at one pass @chen2026recurrence. Here the starting point is a released, fixed-depth model. The teacher supplies a distribution over the next token at each reply position. We test whether dialogue supervision changes the answer to a different kind of question, and whether it helps once we shuffle the alternatives.

You et al. learn how many iterations to spend on each token of a generated solution @you2026adaptive. Our decision fits in a single token. As Popescu et al. observe, a model must learn to produce useful intermediate states, and a policy must learn when to read them @popescu2026adaptive. We can test those abilities separately.

#callout(title: [Three questions about the same dial], accent: c-teal, bg: c-teal-bg)[
  *Robustness.* Can we change the number of passes and keep accuracy high?

  *Scaling.* Does spending more improve accuracy? A high, flat curve shows robustness but little scaling.

  *Routing.* Can we predict which decisions will benefit? An average can hide just as many new errors as corrections. We have to follow individual answers.
]

== Elastic post-training

Training at one depth gives no direct feedback about the others. Nobody graded its first two passes, and nothing asked it to keep an answer through a fourth. *Elastic post-training* grades the other depths, so that one set of weights stretches across the dial.

#let step(n, title, body) = grid.cell(align: top, fill: c-teal-bg, stroke: 0.6pt + c-teal.transparentize(50%), inset: (x: 9pt, y: 8pt))[
  #text(font: font-sans, size: 14pt, weight: "bold", fill: c-teal)[#n]
  #h(3pt)
  #text(font: font-sans, size: 9.2pt, weight: "bold", fill: c-ink)[#title]
  #v(-4pt)
  #set text(size: 8.9pt)
  #set par(leading: 0.55em, justify: false)
  #body
]
#grid(
  columns: (1fr, auto, 1fr, auto, 1fr), column-gutter: 6pt, align: horizon,
  step([1], [Draw a depth], [We draw a number of passes from one to four for each micro-batch.]),
  text(fill: c-teal, size: 13pt)[#sym.arrow.r],
  step([2], [Answer at that depth], [Frozen Inkling runs its shared layers that many times. Only a rank-16 adapter learns.]),
  text(fill: c-teal, size: 13pt)[#sym.arrow.r],
  step([3], [Grade the answer], [Dialogue: the written reply and what frozen Inkling predicts at three passes. Decisions: the answer key.]),
)

#algorithm(
  [Elastic post-training with the model as its own teacher],
  needs: [frozen looped model $f_theta$, adapter $Delta$, depths $K = {1, 2, 3, 4}$, teacher depth $k_T = 3$, mix $alpha = 1\/2$],
  (0, [#kw[for] each update $t$ #kw[do]]),
  (1, [#kw[for] each micro-batch $j$ with dialogue $x$ and reply tokens $y$ #kw[do]]),
  (2, [$k <-$ uniform draw from $K$, seeded by $(t, j)$], [a new depth for every micro-batch]),
  (2, [$q <- f_theta (x; k_T)$ with the adapter off and no gradient], [the teacher is the same weights]),
  (2, [$p <- f_(theta + Delta) (x; k)$], [shared layers run $k$ times]),
  (2, [$cal(L) <- (1 - alpha) "CE"(y, p) + alpha D_"KL" (p space || space q)$], [on reply tokens]),
  (2, [accumulate $nabla_Delta cal(L)$]),
  (1, [update $Delta$], [$theta$ never changes]),
  gives: [one adapter $Delta$, used at every depth],
) <alg:elastic>

We used the recipe twice. *The dialogue adapter* is our Halo entry (@alg:elastic). It trains in a subclass of Halo’s SFT trainer on UltraChat, and frozen three-pass Inkling is its teacher. The teacher is the same set of weights with the adapter switched off, so no second model is loaded. *The decision adapter* (@alg:decision) trains on multiple-choice questions whose answers come from a key, with a small head that scores each option. Both use an adapter of 7.7 million weights on a model of 26.4 billion. A third variant grades every pass on every update (@alg:everypass). In a 2-million-parameter model it held accuracy nearly flat from one pass to eight (@fig:small), and we ran it once on Inkling across four H100s.

== A test we can check against the source

#figure(
  kind: table,
  table(
    columns: 6, align: (left, left, right, right, right, right), stroke: none,
    table.hline(),
    table.header([*Model*], [*Post-training data*], [*1 pass*], [*2 passes*], [*3 (native)*], [*4 passes*]),
    table.hline(stroke: 0.5pt),
    [Base Inkling], [none], ..glance("base.bare"),
    [Dialogue adapter (Halo entry)], [UltraChat dialogue], ..glance("e2lora.bare"),
    [*Decision adapter*], [3,799 decisions], ..glance("lora.bare"),
    table.hline(),
  ),
  caption: [Correct answers out of 400 code questions from eight held-out repositories, reading answer letters in the original option order. Both adapters have 7.7M trainable weights. Darker shading means higher accuracy. @tab:order-eval repeats the first two rows over three answer orders.],
) <tab:glance>

*Position predicts the answer.* Away from three passes, base Inkling strongly favours particular letters. At one pass it picks the first-listed option on #first-picks(code, "base.bare", 1) of 400 code questions, where the first option is correct #code.gold.clusters().filter(c => c == "0").len() times. At four passes it picks the second option #picks(code, "base.bare", 4).filter(c => c == "1").len() times (@fig:position).

*Elastic post-training frees it.* Sampling the depth during training brings the answers back to the content of the question. Dialogue alone weakens the habit and recovers much of the lost accuracy (@sec:transfer). Decision training gives a model that holds 89 to 91% from two to four passes (@fig:decision).

*When to stop.* At three passes the decision adapter fixes some of its two-pass mistakes and makes new ones. We test whether its confidence can help choose which decisions deserve more work (@sec:routing).

#figure(
  image("figures/position.svg", width: 100%, alt: "Share of answers that pick the first-listed option against passes on 400 code questions. Frozen Inkling picks it 88% of the time at one pass and 61% at two. The decision adapter stays near 27% at every depth, close to the 25% of questions whose first option is correct."),
  caption: [*Answering by position.* Share of the 400 code answers that choose the first-listed option, in the original option order. The dotted line gives the fraction of questions whose first option is correct. Matching that fraction alone would not imply accuracy.],
) <fig:position>

= What does a fourth pass do?

We first built a transformer small enough to train from scratch. Grading it only at pass three leaves passes one and two free for intermediate work. It also gives the model no incentive to preserve its answer through pass four. In our three-seed study, that model scored *74.2% at three passes and 34.5% at one*. Grading every pass brought one-pass accuracy to *84.9%* (@fig:small). Would a model with 26.4 billion parameters show the same sensitivity?

Inkling-2-Mini @thinkingmachines2026inkling2 has six opening layers, twelve shared layers and six closing layers. Each pass starts from the opening layers’ output. Later passes also read a message from the previous pass @tml2026loops. At depth $k$ we run the shared layers $k$ times, then apply the closing layers once. Each depth is a separate evaluation. The model never sees the answer it gave at another depth.

#callout(title: [Counting the work inside one decision], accent: c-indigo, bg: c-indigo-bg)[
  The model stores *24 layers*. It applies $6 + 12k + 6$ layers per token, giving *24, 36, 48 and 60* layer calls at one through four passes. These counts omit memory traffic and expert routing. We measure elapsed time separately in @sec:routing.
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

The model already makes good predictions at three passes. We used those predictions as a second source of supervision. For each dialogue we asked the original model what it would predict next. Then we gave the same conversation to a version with a trainable adapter, sometimes with fewer passes and sometimes with more. This is elastic post-training with the model as its own teacher.

== One adapter, four depths

We inserted low-rank updates (LoRA) @hu2021lora into the attention projections of all 24 layers (rank 16, scale parameter 32, 7,716,864 trainable weights). On each micro-batch we drew $k$ uniformly from 1 through 4. With the adapter disabled, frozen Inkling at three passes supplied the teacher distribution $q_3$. The student $p_k$ optimized the following loss on supervised response tokens.

$ cal(L) = 1/2 "CE"(y, p_k) + 1/2 D_"KL"(p_k space || space q_3) $

The reverse KL uses temperature 1. Reusing frozen weights avoids a second model copy. Teacher inference still costs time and temporary memory. Our subclass of Halo’s distributed SFT trainer @whitecircle2026halo computes the divergence in 512-token chunks and evaluates each saved adapter at all four depths.

*Matched control.* We trained a second adapter at three passes using cross-entropy alone. Both used the same UltraChat training split, seed 42, 2,048-token cap, batch of two with eight gradient accumulation steps, and 300 optimizer updates (4,800 sequences). The learning rate warmed up over 20 steps to $10^(-4)$ and followed a cosine schedule. The pass sampler used seed 0. Both runs logged 4,055,682 unmasked output tokens. The comparison changes depth sampling and distillation together, so it measures their combined effect.

#include "tables/e2_depth.typ"

We report supervised cross-entropy alone, averaged from batch token means weighted by batch size. We reserved 0.1% of the dialogue split for evaluation. We reloaded both final checkpoints to measure all depths. The spread from best to worst depth fell from 0.640 to 0.088 nats/token. At three passes the fixed adapter retained the lower loss. Trainer-reported runtime including evaluation rose from 52.4 to 67.8 minutes on one H200. These runs use training seed 42. We subsequently evaluated both checkpoints on code, added an adapter trained at sampled depths without a teacher and repeated the three recipes with two more training seeds (@sec:transfer).

== Four H100s and all-pass supervision

The expert-parallel run (EP4) partitioned 128 experts across four H100s, added expert adapters and trained the router. Keeping four backward graphs in memory failed. We instead accumulated four quarter-weighted losses in sequence, reusing one teacher pass. With 75 steps at global batch 64, the final run took 64.6 minutes of trainer time and used roughly four GPU-hours. Its held-out losses differed from sampled-depth training by at most 0.013 nats/token. This run changes hardware, batch size, updated weights and supervision together. It cannot isolate the effect of expert adaptation.

#algorithm(
  [Grading every pass with one backward graph in memory],
  needs: [one micro-batch $(x, y)$ and the setup of @alg:elastic. Here $Delta$ also holds the expert adapters and router weights.],
  (0, [$q <- f_theta (x; k_T)$ with the adapter off and no gradient], [one teacher pass, reused four times]),
  (0, [#kw[for] $k$ #kw[in] $K$ #kw[do]], [the same order on every GPU]),
  (1, [$p <- f_(theta + Delta) (x; k)$]),
  (1, [$cal(L)_k <- 1\/4 [(1 - alpha) "CE"(y, p) + alpha D_"KL" (p space || space q)]$]),
  (1, [backpropagate $cal(L)_k$, then free its graph], [gradients add up across depths]),
  (0, [update $Delta$ at the end of the accumulation window]),
) <alg:everypass>

#finding([7×], [flatter])[The single-H200 adapter cuts one-pass loss by *0.482 nats/token* relative to the fixed-depth adapter. At three passes it costs 0.070 nats/token. The spread across depths falls from *0.640 to 0.088*.]

= Does dialogue training transfer to code? <sec:transfer>

A lower loss on dialogue left our original question unanswered. Would the model actually choose a better action? Our early game and tool scenarios made that difficult to judge. On the first 24 scenarios, a learned scoring head looked promising until we showed frozen Inkling all the options together and asked for a letter. At three passes it got 24 out of 24 right (@sec:scoring).

We wanted questions whose answers we could check independently of another model. A repository supplies both the question and the key. Remove a line and the source tells us what belonged there. Hide a filename and a commit tells us which file changed. Holding out entire projects lets us test the same kinds of decisions in unfamiliar code, subject to what the model may have seen in pretraining.

#file-example

We compared the *single-H200 Halo adapter* from E2 with the released base model. Both ranked answer letters directly. The only post-training data for this adapter came from UltraChat.

#figure(
  image("figures/depth.svg",width:100%,alt:"UltraChat loss and code accuracy plotted against the number of passes. Depth sensitivity falls after training."),
  caption: [*Changing depth at inference.* The horizontal axis counts passes through the shared block. A compares the elastic adapter with a fixed-depth dialogue adapter on held-out UltraChat. B shows the same two adapters and unmodified Inkling on public code. Each point in B averages three answer orders. All three models select letters directly.],
) <fig:depth>

== Evaluation protocol

We generated 400 questions from fixed revisions of requests, click, Flask, HTTPX, attrs, Rich, more-itertools and jsonschema. Between 41 and 58 questions came from each repository. The seven tasks cover commit-to-file matching, masked lines, docstrings, exception handling, call reachability by name, structural clones and renamed functions. The keys come from source text, syntax trees and commit history. A syntactic call path can differ from what Python executes at runtime.

We appended lettered choices and read the highest logit among the permitted letters at the answer position. Prompts were capped at 2,048 tokens, preserving the question end and trimming long options when necessary. An item has two to twelve choices. Uniform guessing averages 27.3% across items.

For each of seeds 42, 43 and 44 we independently permuted the choices within each question, then kept the same permutation across models and depths. We ran base Inkling and the Halo adapter in one H200 job, then evaluated the fixed-depth adapter in a separate job. These three seeds change option placement only. We vary the training seed in a separate comparison. We selected the equal-weight mean across depths before this rerun, after seeing the original-order results. A deployment that always uses three passes should compare the three-pass row.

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

*Sampling uncertainty.* We averaged repeated orders within each item, then drew eight entire repositories with replacement 10,000 times (seed 0). @tab:order-eval gives the 2.5th and 97.5th percentiles of the paired, question-weighted differences. Only eight repositories contribute. These intervals describe sensitivity to repository composition and omit variation across training seeds. @alg:paired states the procedure.

#algorithm(
  [Paired comparison across depths, answer orders and repositories],
  needs: [400 questions from 8 repositories, base model $A$, adapter $B$, depths 1 to 4, seeds 42, 43 and 44],
  (0, [#kw[for] each seed $s$ #kw[do] permute the options of every question], [same order for both models, all depths]),
  (0, [$c^m_(i,k,s) <- 1$ if model $m$ at depth $k$ ranks the key first on question $i$, else $0$]),
  (0, [$d_i <- "mean"_(k,s) (c^B_(i,k,s) - c^A_(i,k,s))$], [one paired difference per question]),
  (0, [#kw[repeat] 10,000 times #kw[do]]),
  (1, [draw 8 repositories with replacement and record the mean of $d_i$ over all their questions]),
  (0, [report $"mean"_i d_i$ with the 2.5th and 97.5th percentiles of the recorded means]),
  gives: [the mean row of @tab:order-eval. A per-depth row fixes $k$ in line 3.],
) <alg:paired>

*Overlap check.* We compared each question’s context and instruction with every turn in the UltraChat training split after lowercasing and extracting word tokens. No complete prompt matched. One shared sequence of 13 tokens lists consecutive primes. This screen cannot detect paraphrases or establish which repositories Inkling saw during pretraining.

== Would any dialogue fine-tune have worked? <sec:controls>

We went back to the adapter trained only at three passes and ran it through exactly the same 400 questions, permutations, depths and letter scorer. The original two adapters saw the same number of UltraChat sequences in the same order. The fixed adapter learned from the written replies, always using three passes during training.

#figure(kind: table, score-table((
  ([Base Inkling],first.base),
  ([Fixed at three passes],first.fixed),
  ([*Elastic with teacher · Halo*],first.elastic),
)), caption: [*Code accuracy (%) at training seed 42.* Each depth pools 1,200 answers. The fixed adapter ran in a separate H200 job. The base and Halo checkpoints are the same ones as in @tab:order-eval.]) <tab:fixed-code>

#let matched = first.elastic_over_fixed
#finding([+#digits(matched.delta_pp)], [points vs fixed])[
  The Halo adapter beat the fixed adapter on average in every repository (95% paired interval #interval(matched) points). At three passes the ordering reversed. The fixed adapter got #first.fixed.correct.at(2) right against #first.elastic.correct.at(2) for Halo.
]

*The control changes the interpretation.* The fixed adapter gained #digits(first.fixed_over_base.delta_pp) points over base on average (interval #interval(first.fixed_over_base)). This comparison alone cannot tell us how much practicing at different depths contributed and how much came from imitating the teacher.

== How often must a request stop early?

Suppose a service can keep one adapter loaded. Some requests have a budget of two passes and the rest have three. Suppose the budget is independent of the question. Both adapters do best by using all available passes. *At what fraction of short requests does the elastic adapter pay off?*

#let mix = first.mixed_budget
The fixed adapter leads by #digits(first.fixed.pct.at(2) - first.elastic.pct.at(2)) points at three passes. The elastic adapter leads by #digits(first.elastic.pct.at(1) - first.fixed.pct.at(1)) at two. Weight the two differences by their shares of traffic and the lead switches at *#digits(mix.crossing_pct,places:1)% short requests*.

#callout(title:[If one in five requests has to stop at two passes])[
  Expected accuracy is *#digits(mix.elastic_pct)%* with the Halo adapter and *#digits(mix.fixed_pct)%* with the fixed adapter. The gap is #digits(mix.difference.delta_pp) points (95% repository interval #interval(mix.difference)). The other four requests get three passes.
]

This is an illustration chosen after scoring, using the original checkpoints. The interval includes zero. Traffic in a real service could correlate with question difficulty. With two adapters and advance notice of the budget, a server could choose a different adapter for each depth.

== What does the teacher add?

We trained three recipes with three seeds apiece. The fixed and sampled-only adapters learned from the written answers. The Halo recipe also imitated the model at its usual three passes. At each of the 300 updates within each seed we verified the same cumulative counts of input and reply tokens and the same learning rate across the three recipes.

*What we could compare.* The compute workspace stopped during scoring. All nine training runs finished. All nine checkpoints had completed the same 400 code questions in order 42 at depths one, two and three. We compare that intersection, chosen by availability. The full four-depth, three-order comparison of the original checkpoints above is unaffected.

#include "repeats.typ"

#finding([3 / 3,600], [extra correct])[
  *Changing the depth schedule added 539 correct answers.* The fixed recipe got 1,851 right. Sampling alone got 2,390 and sampling with the teacher got 2,393. Each recipe faced the same questions, repeated across depths and training seeds.
]

Sampling alone beat fixed-depth training on each seed. Adding the teacher helped on one seed out of three. It added 24 correct decisions at one pass, lost one at two and lost 20 at three. It also took 20.3 more minutes per run on average. For these questions, the simplest useful intervention was to practice at different depths.

The follow-up logs for interrupted runs retain cell totals only. They support no paired interval or claim that the two sampled recipes are equivalent. A fourth depth, other permutations and more training seeds could change this comparison.

= What if we train on decisions directly? (E9)

At two passes, the dialogue adapter still missed almost a third of the questions. Could we close that gap by teaching the model to choose between alternatives? We started again from base Inkling, using a custom PyTorch loop in the Halo image. The dialogue adapter appears here as a comparison.

- *Frozen features.* For base Inkling and the E2 adapter we trained a shared head on cached features across depths. A four-setting validation search chose the learning rate and weight decay. We also fit depth-specific heads and temperatures.
- *Decision LoRA.* We trained a fresh attention adapter of the same size as E2 and a shared scoring head. Each micro-batch sampled one of the four depths uniformly.
- *Core attention.* We replaced the adapter with updates to the attention and normalization weights of the twelve shared layers (323,403,264 parameters). Expert weights stayed frozen.

For option $i$, the head reads the final hidden state $f$, the mean state $o_i$ of that option’s tokens and their elementwise product. A 512-unit hidden layer maps these features to a scalar. We add a learned multiple of the letter log probability. The final projection starts at zero and the multiplier starts at one, reproducing the original ranking. Joint training minimizes head cross-entropy plus half the letter cross-entropy. Targets are generator probabilities where available and one-hot labels elsewhere. Tables report accuracy and multiclass Brier score, $sum_i (p_i - y_i)^2$, against the observed one-hot answer.

#algorithm(
  [Decision training with a scoring head],
  needs: [questions $x$ with options $1, dots, C$ and target distribution $tau$, adapter $Delta$, head $g$, prior weight $w$],
  (0, [#kw[for] each micro-batch #kw[do]]),
  (1, [$k <-$ uniform draw from ${1, 2, 3, 4}$]),
  (1, [$H <- "trunk"_(theta + Delta) (x; k)$], [one forward pass, nothing generated]),
  (1, [$f <- H_"last"$ and $o_i <- "mean"(H_("option" i))$], [states of the option’s own tokens]),
  (1, [$ell_i <-$ logit of option $i$’s letter at the last position], [Inkling’s own answer]),
  (1, [$s_i <- g(f, o_i, f dot.o o_i) + w log "softmax"(ell)_i$], [starts as Inkling’s ranking: $g = 0$, $w = 1$]),
  (1, [$cal(L) <- "CE"(tau, "softmax"(s)) + 1\/2 "CE"(tau, "softmax"(ell))$]),
  (1, [accumulate $nabla cal(L)$, and every eight micro-batches update $Delta$, $g$ and $w$]),
  (0, [keep the weights with the lowest validation loss, averaged over $k = 1$ and $k = 4$]),
  gives: [at any depth $k$, lines 3 to 6 return $"softmax"(s)$ in one pass],
) <alg:decision>

== Selection and evaluation

Training used 3,799 questions, including 263 shuffled variants of earlier training scenarios and 373 questions from public datasets. Validation used 292 questions separated by source group. We used AdamW, three epochs, 4,096 tokens per micro-batch and eight micro-batches per update. The head rate was $10^(-3)$. Backbone updates began after 20 steps. Both rates used a 20-step warm-up and cosine decay. Every 20 steps we evaluated a fixed 160-question validation subset at depths one and four. Three consecutive misses triggered a return to the best weights and a halved learning rate.

#include "tables/e9_lr_sweep.typ"

We ran each learning rate once and selected the lowest validation loss within each method. The sweep and initial E9 tables use the original answer order. We later evaluated the selected decision adapter and two new controls on the same three permutations used for the Halo result.

= Can two passes beat three? <sec:budget>

We gave the decision adapter a smaller budget than unmodified Inkling. Both read letters directly. Across three answer orders, the adapter got *#first.decision.correct.at(1) of 1,200* right in 36 layer calls per token. The base model got *#first.base.correct.at(2)* right in 48. Each question appears three times.

#figure(kind: table, score-table((
  ([Base Inkling],first.base),
  ([Dialogue · Halo],first.elastic),
  ([*Decision · letters*],first.decision),
  ([Decision · scoring head],first.head),
)), caption: [*Code accuracy (%) after reshuffling.* The decision rows use one custom PyTorch checkpoint. We selected it on validation loss before these runs. All rows use identical permutations, with the decision rows measured in a separate H200 job.]) <tab:reshuffle>

#let budget = first.two_over_native
#finding([+#digits(budget.delta_pp)], [25% fewer layer calls])[
  The two-pass decision adapter corrected #budget.gains of the base model’s three-pass errors and introduced #budget.losses. The gain held in #budget.positive_repos of eight projects (paired repository interval #interval(budget) points). Flask was the exception. Cost here counts layer calls.
]

*What did we give up?* Letting the same adapter take a third pass gained #digits(first.third_pass.delta_pp) points with letters (interval #interval(first.third_pass)). With the head, the gap was #digits(first.third_head.delta_pp) points. The original order gave a larger gap of 1.75 points with the head. On a different mix of public datasets that gap grew to 7.75 points (@tab:e9-test-hf). The best budget depends on the task.

== What changed in the original answer order

#figure(
  image("figures/decision.svg", width: 100%, alt: "Accuracy against passes on 400 held-out code questions. Frozen Inkling spikes at three passes; the decision LoRA and unfrozen core stay near 90% from two to four passes and near 77% at one."),
  caption: [*From a spike to a plateau.* Letter accuracy of each backbone on the eight held-out repositories (original answer order, no scoring head). Numbers in @tab:e9-test-real.],
) <fig:decision>

*How many weights need to change?* With plain letters, decision LoRA lifts one-pass accuracy from 28.50% to 77.75%. At three passes it scores 91.25% against 90.00% for updating 42 times as many backbone parameters (@tab:e9-test-real).

*Two passes are competitive on this set.* With its head, decision LoRA answers 357 of 400 questions correctly at two passes and 364 at three. The base model answers 191 and 341. At four passes the trained model answers 359. Most of the gain over frozen Inkling comes from preventing failures away from the native depth. One pass still costs 13 points relative to three for decision LoRA.

#include "tables/e9_paired.typ"

*Where the native-depth gain comes from.* Masked-line recovery accounts for ten of the 23 net additional answers. Commit-to-file matching stays at 53 of 73 and docstring matching starts just one error from ceiling. At three passes the trained model improves in six repositories and loses one correct answer each in Flask and jsonschema. At other depths all eight improve.

#include "tables/e9_tasks.typ"

*Can we omit the head at inference?* Plain letters from decision LoRA score 365/400 at three passes, one more than the head. Both paths were optimized together. This supports using plain letters for inference here. Whether the head contributes useful supervision during training would require a letter-only training control.

== Did the decision data alone account for the gain?

We trained a new pair of decision adapters, identical except for the training depth. One always made three passes. The other sampled one through four. Both started from seed 0 before initializing the adapter and head. Both used the learning rate selected in the original sweep, the same ordered batches and the same validation rule. We did not tune the fixed arm separately. Selecting on passes one and four tests flexibility and may disadvantage a model intended only for three.

The fixed run selected step 200 and halved its learning rate once. The sampled run selected step 220 without a halving. The corresponding best validation losses were 0.942 and 0.764 nats per example. Both runs reached step 240.

#let dc = followup.matched.decision.first()
*The only common test cell* was one pass in order 42. Fixed training got #dc.fixed.letters of 400 correct with letters and #dc.fixed.head with the head. Sampled training got #dc.sampled.letters with both. This comparison supports training at multiple depths when the model must answer at one pass. The interrupted evaluation leaves the matched two-pass question open.

= Who benefits from another pass? <sec:routing>

With the decision head in the original answer order, the third pass bought seven more correct answers overall. That sounds like seven hard problems solved. Consider two of the commits behind that number.

#callout(title: [Two commits, one more pass], accent: c-indigo, bg: c-indigo-bg)[
  *A correction.* The Rich commit “New environment var” changed `rich/console.py`. The model missed it at two passes and found it at three.

  *A new error.* In Click, a commit about missing backticks in the documentation for `format_filename` changed `src/click/utils.py`. The model found it at two passes and missed it at three.

  #text(size: 8.4pt, fill: c-muted)[Items 122 and 91 in the public set, selected after scoring. Both use the E9 decision adapter and head in the original answer order.]
]

Across 400 questions, the third pass *corrected #third.fixed mistakes and introduced #third.lost new errors*. Another #third.right stayed right and #third.wrong stayed wrong. An effective router would have to tell a likely correction from a likely new error using only what it knows at the earlier depth.

Our first router learned to pick a depth using features from the first pass of frozen Inkling. On 56 game, guardrail and tool prompts, it chose three passes for every item when computation was free. At every positive cost penalty it chose one pass for every item. The training procedure and shuffled-reward control are in @sec:oldrouter.

== Can we use an answer before committing to it?

We tried a simpler rule on the trained adapters. *If the leading letter has at least 90% of the probability mass over the allowed choices, return it. Otherwise take three passes.* We fixed this threshold before timing either adapter. We tested two versions, reading first after one pass or after two. Neither version trains a gate or uses the answer key.

The read itself costs something. We save the output of the six opening layers, run the shared block and keep its state. To see the answer we have to run the six closing layers. If we continue, the shared block reads the saved state from before that read. Opening the prompt again would waste the work already done. A request that continues costs 54 layer calls in total, six more than going straight to three passes.

#algorithm(
  [Confidence exit with a reusable loop state],
  needs: [question and choices $x$, first read $r in {1, 2}$, threshold $tau = 0.90$],
  (0, [$a <- "open"(x)$, $m <- emptyset$], [run the six opening layers once]),
  (0, [#kw[for] $k$ #kw[in] $1, 2, 3$ #kw[do]]),
  (1, [$m <- "loop"(a, m)$], [twelve shared layers, carrying messages forward]),
  (1, [#kw[if] $k = r$ #kw[or] $k = 3$ #kw[then]]),
  (2, [$p <- "softmax"("letters"("close"(m)))$], [six closing layers leave the loop state intact]),
  (2, [#kw[if] $k=3$ #kw[or] $max(p) >= tau$ #kw[then return] $arg max(p)$]),
) <alg:exit>

*Where the saving can come from.* Reading after two passes costs 36 calls if we stop and 54 if we continue. We break even against 48 calls when one third of requests exit early. For a first read after one pass, the break-even fraction is one fifth. These thresholds count layers. The time saved depends on the hardware and the prompt.

== Measuring one request at a time

We timed unmodified Inkling and both unmerged adapters in sequence on one H200, with the letter scorer and no key/value cache. For each checkpoint we warmed every path on a short game prompt and the longest code prompt. We then ran each of the 400 questions once per policy using answer order 42, randomizing policy order within questions. The clock starts before tokenization and stops after the answer has returned to the CPU and the GPU has synchronized. It includes data transfer and both reads when needed. It excludes model loading, network transit and queueing.

We scored the timed requests themselves. Padding and batch size can change a close choice, so these single-request results are separate from the three-order batched comparisons. No examples were removed on the basis of timing or accuracy.

#include "routing.typ"

#let routed = followup.timing.decision.code.at("2-3")
#let fixed3 = followup.timing.decision.code.at("3")
#let eroute = followup.timing.elastic.code.at("2-3")
#finding([#digits(routed.saving_pct, places: 1)%], [less time per choice])[
  *The decision adapter stopped at two on #routed.exits questions and continued on #(400 - routed.exits).* Both this policy and three fixed passes got #routed.correct right. They disagreed on which answers were right, trading one correction for one new error. The difference was zero points with a paired repository interval of #interval(routed.vs_three).
]

*Did it spend time on the right questions?* Of the #routed.exits early exits, #routed.exit_correct were correct. Among the #(400 - routed.exits) questions sent on, the third pass fixed #routed.vs_early.gains answers and broke #routed.vs_early.losses. The net gain over stopping at two was #digits(routed.vs_early.delta_pp) points (interval #interval(routed.vs_early)) for an extra #digits(routed.mean - followup.timing.decision.code.at("2").mean, places: 1) ms on average.

*What could a coin flip buy?* For each possible pair of fixed depths, we computed the best expected accuracy from choosing between them at random under the same mean time budget. A random choice has no early read to pay for. With #digits(routed.mean, places:1) ms available, the strongest mixture chooses three passes #digits(100*routed.blind.fraction_at_second, places:1)% of the time and two otherwise. It scores #digits(routed.blind.pct)% in expectation. The confidence rule scored #digits(routed.pct)%, a #digits(routed.over_blind_pp)-point advantage. This comparison uses the observed times and scores on this set.

*Why it failed on dialogue.* All #eroute.exits early answers from the Halo adapter at two passes were right. Too few requests stopped to cover the extra read. Mean time rose from #digits(followup.timing.elastic.code.at("3").mean, places:1) to #digits(eroute.mean, places:1) ms. Reading after one pass never met the confidence threshold. For both adapters, every adaptive choice matched the independent fixed-depth choice at the depth it used.

== Back to the game clock

Can an answer fit inside one 12 Hz tick? First we replayed the same 16 bare-command scenarios we sent to the hosted endpoints. Each prompt arrives as text with four actions already listed. We timed the choice locally before adding a network connection and a running game.

In ordinary inference the CPU dispatches a sequence of GPU operations on each request. For a second implementation we recorded that sequence once per depth as a CUDA graph. For each new request we copied in the new tokens, replayed the operations and read the letter at the last real token. Right padding let every prompt use the same shape. We included tokenization, the copy and synchronization in the clock. Capturing the graph and warming the model happened before measurement.

#include "clock.typ"

#let g2 = followup.graphs.elastic.scores.at("2")
#let g3 = followup.graphs.elastic.scores.at("3")
#finding([#g2.both / 80], [right and on time])[
  *The Halo adapter at two passes* returned every answer within one tick, getting 11 of the 16 decisions right on each replay. The third pass raised that to 13, but every answer arrived late. Base Inkling got only six right per replay at two passes.
]

A 512-token graph gave the two-pass Halo adapter a median time of #digits(g2.median,places:1) ms, leaving *#digits(1000/12 - g2.median,places:1) ms* for everything outside the model call. At three passes the median was #digits(g3.median,places:1) ms. All 960 graph replays matched the 192 corresponding ordinary predictions at the same padded length. Using each prompt’s natural length instead (@tab:clock) changed 11 of those 192 choices, including one extra miss by two-pass Halo. Speed comparisons across these implementations include the change in padding.

= What changes in a live game? <sec:live>

== From the caller’s side

The previous clock stops when the answer reaches the host CPU. A player somewhere else cannot act on it yet. We hosted Inkling on a private Modal worker and timed each call twice. A timer on the worker covers tokenization, the model and the synchronized return of the chosen letter. A second timer on the client runs from the call to the receipt of the answer. The difference includes transport, serialization, scheduling and any queueing. We also sent the same input to the same worker with inference disabled immediately after each decision.

We used one client, one request in flight, and a warm model. Each worker loaded its weights and warmed the fixed depths before returning its identity. We excluded setup and GPU allocation. For code we ran 400 questions in answer order 42 with ordinary inference, including the two-or-three rule. For the game prompts we used the 512-token graphs at each depth, three times per prompt. We randomized the order of policies within each question. The remote base-model code sweep stopped before it had a complete record. We omit that sweep.

#include "remote.typ"

#let rpc = json("serving.json")
#let exit = rpc.code.decision.at("2-3")
#finding([#digits(exit.saved_ms,places:1) ms], [saved per request])[
  *The saving survived the network trip.* For the decision adapter, reading early brought the answer back sooner on #exit.faster_count of 400 questions. It returned #exit.right correct answers, the same count as three fixed passes. The 95% repository interval on the mean saving was #digits(exit.repo_interval_ms.first(),places:1) to #digits(exit.repo_interval_ms.last(),places:1) ms.
]

This is a second timing of the same questions and answer order. The interval varies the repository mix while holding observed times fixed. It cannot predict a different client location, load or network route. Two fixed passes were faster still, at a cost of nine correct answers. Early exit lowered the 95th percentile from 441.9 to 370.3 ms.

*The same test with the Halo adapter* returned 319 correct answers with either policy, but mean wait rose from 304.1 to 312.4 ms with early exit. The remote and local runs agreed on correctness and stopping depth on every code request. Network costs varied across workers and sessions. We compare policies interleaved on one worker, and avoid attributing differences between workers to the adapter.

*Where did the game budget go?* On the 48 two-pass game calls to the Halo adapter, 33 choices were correct and ready in time at the worker. *None made it back in time.* Median time was 71.4 ms on the worker and 117.3 ms at the client. The median paired difference was 45.9 ms. Even a request that skipped the model took 52.9 ms at the median. A service can spend most of a tick simply getting a request there and back.

== Let the game keep moving

A fixed prompt can tell us an answer arrived late. It cannot tell us what the player did while waiting. We put each model in control of movement in *DOOM E1M1* and *Quake III Arena Q3DM1*. The previous key stayed down until the next answer came back. Turn left for too long and the next observation describes an entirely different heading.

Each trial starts at a fixed position and heading with a target straight ahead, to the left or to the right. We give the model the target’s distance and relative bearing in words. The four choices are forward, left turn, right turn and backward. The model gets no pixels, path planner or suggested move. A trial succeeds if the player enters a circle of radius 56 map units within eight seconds. We stop on the first observed arrival. We test navigation only, with no other players.

*What counts as on time?* We allowed at most twelve requests per second. We started the timer once the description was available, before shuffling the menu, and stopped when the controller knew which key to press. The 83⅓ ms budget is a target for that response. A late answer can still control the player. An answer that outlives a trial counts toward latency but cannot change its outcome.

The DOOM WebAssembly engine advanced at 35 ticks per second. We logged its coordinates and the first tick under each new input. In native ioquake3, we sampled position throughout play and logged input acknowledgements on the host clock. We checked for arrival while a call was in flight. The engine can reach the goal under the previous input.

At each depth we ran three targets with three sequences of shuffled action menus. The same seeds determine menu order by decision index for every model. Delays change the number of decisions, so the trajectories can diverge immediately. Each cell describes nine short trials from one start on one map. In one condition the game ran on the H200 host and called the model directly. In the other, the game ran on the client and called the H200 worker remotely. Both used 512-token CUDA graphs. The runs used different workers and host CPUs, so the comparison includes machine differences as well as transport. We retained 576 complete trials across both maps, including the controls. We excluded two interrupted same-host Quake sweeps.

#include "play.typ"

== A faster response can still make a slower trip

In DOOM, *base Inkling met the deadline on all 846 two-pass choices and reached no target*. At three passes the opposite happened. Every one of its 342 choices took over 83⅓ ms, yet it succeeded in all nine trials. Both counts come from games running on the model host.

*The first-option habit followed it into the game.* We reshuffled the menu at every decision. At two passes base Inkling picked the first move 774 times in 846 calls. All 72 remaining choices were the third move. The Halo adapter picked the first move just 9 times in 451 calls. It still favoured the second, picking it 253 times. These are choices along different paths, so they describe behaviour without isolating the effect of letter position.

The Halo adapter completed all nine trials at both depths. With two passes, all 451 choices were ready within budget. Three arrived after the player had reached the goal. The median trip took 4.37 seconds. With three passes it exceeded the budget on all 200 choices and the median trip took just 2.23 seconds. Three passes finished sooner in all nine matched pairs.

On the straight route, three-pass Halo held forward all the way, finishing in 2.14 seconds in each trial. With two passes it changed keys 9 to 39 times and needed 2.57 to 4.71 seconds. Because the controller held a key between replies, each delay also changed how far the player moved or turned.

*Across the network*, two-pass Halo failed twice in DOOM, both times on the straight route. In Quake III it completed eight trials on the model host and all nine remotely. Every one of its 174 remote choices in Quake III took longer than 83⅓ ms. With three targets and three menu sequences, a change of one or two outcomes cannot establish that delay helped or hurt.

#figure(
  image("figures/routes.svg",width:100%,alt:"Measured paths for the two-pass Halo adapter in DOOM and Quake III. Each panel shows three target circles and three trials per target. Columns compare a game on the worker host with a remote client."),
  caption:[*One adapter, two maps and two connections.* All 36 two-pass Halo trials. Lines join observed positions, with line style indicating the menu shuffle and colour indicating the target. They show sampled paths, omitting intermediate engine frames. Axes match within each map.],
) <fig:routes>

== When does the game see the key?

#include "input.typ"

In the two-pass DOOM run on the model host, the median choice took 69.7 ms. The 448 accepted commands first applied three simulation ticks after the observed frame. That is 85.7 ms on the 35 Hz game clock. From the slightly later host observation timestamp to the scheduled tick, the median was 84.5 ms. Only 4 of 448 fell within 83⅓ ms by this measure. Repeating a held key counts as a command.

In Quake III the engine echoed each command to the console. All 276 accepted two-pass Halo commands on the same host were acknowledged within budget. An acknowledgement can precede the next sampled position. Neither engine measurement tells us when the player would first see a change on screen.

== What do the controls tell us?

#include "game_controls.typ"

At two passes the fixed-depth dialogue adapter completed no DOOM trials. The sampled-only checkpoint completed seven, and the Halo checkpoint nine. Median response times were within a millisecond of one another. In Quake III the fixed adapter completed five trials and Halo eight. We lack the sampled-only comparison there.

*How hard were the routes?* A controller that simply went forward succeeded in three of nine trials in each game. Uniform random moves reached none. A hand-written rule that turned toward the target whenever it was at least 15 degrees off course succeeded in all nine trials in both games. We then made that rule wait for a remote call that skipped inference on every turn. Median waits were 49.6 ms in DOOM and 49.8 ms in Quake III. The rule still completed all nine trials on each map.

*Does code accuracy travel?* The decision adapter was our strongest code model. In DOOM at three passes on the model host it went forward only 23 times in 630 calls, chose a turn 599 times and completed no trial. These routes test whether a model can turn a short description into a usable stream of actions. They provide no evidence about how it would play from pixels or handle unfamiliar maps.

#pagebreak()
== From a waypoint to the exit <sec:level>

Reaching a nearby circle is different from completing a level. Can a controller carry what it learned from the short runs all the way to the exit? We tried two harder tasks. *These are demonstrations of small policies trained on Inkling’s choices.* They have a different input and a different clock from the live Inkling trials above.

We fitted a decision tree with one split to each of four sets of recorded moves. We pooled both games’ remote trials with menu seeds 42 and 43, reflected left and right to a common orientation, and split on the absolute target bearing, rounded to degrees. Each side of the split predicts the most frequent move there. The fitting criterion was agreement with Inkling. The learner never saw a reward, map coordinate or successful route label.

All four trees learned to go forward below a threshold and turn toward the target above it. On the third menu seed, agreement with the original decisions ranged from 50% to 71%. The tree discards menu order, distance and much of its teacher’s behaviour.

#figure(kind:table,table(
  columns:(2.6fr,.86fr,1.16fr,1.32fr,1.32fr),align:(left,right,right,right,right),
  stroke:none,inset:(x:5pt,y:4pt),
  table.hline(),
  table.header([*Steering teacher*],[*Turn if*],[*Matched*],[*3 ticks*],[*1 tick*]),
  table.hline(stroke:.6pt+c-rule),
  [Base · three passes],[> 3°],[101 / 148],[Stop 16],[Stop 16],
  [Halo · three passes],[> 9°],[66 / 93],[Stop 15],[*36.77 s*],
  [Halo · two passes],[> 21°],[88 / 177],[*36.91 s*],[Stop 2],
  [Decision · two passes],[> 1°],[92 / 151],[Stop 3],[Stop 4],
  [Hand-written rule],[≥ 15°],[—],[36.63 s],[37.94 s],
  table.hline(),
),caption:[*DOOM E1M1.* Matched counts agreement on held-out moves. The two right columns give game time to activate the exit or the waypoint where the 200-tick allowance expired. One deterministic run per setting. A three-tick hold lasts up to 85.7 ms, a one-tick hold up to 28.6 ms.]) <tab:level>

The route had 18 hand-placed waypoints. The student steered between them. A script aligned the player, pressed the use key and waited at three doors and the exit switch. The student trained on two-pass Halo made *385 decisions*, crossed the three doors and activated the switch after *36.91 seconds*. We verified the game’s own level-complete screen. A hand-written rule was 0.29 seconds faster. Changing how long a key stayed down switched which student finished.

== Two players, one pickup

In Quake III, two local clients raced to collect the same item on the central ramp of Q3DM1. Both ran at once. We recorded the server’s pickup event and switched sides and connection order between rounds. The winner needed three pickups. The students saw only the bearing, with no knowledge of the other player. They could take the item away from a rival, but could not plan a response to that rival.

From about 815 units away, at a target of 30 decisions per second, the three-pass Halo student beat the three-pass base student 3–0 (3.15–3.36 s per win). The two-pass decision student beat the two-pass Halo student 3–0 (3.47–3.81 s). The latter result reversed both shorter trials at 12 Hz. Initial heading, distance and update frequency changed together. These few starts do not identify a generally better controller.

== What if Inkling decides when to open the door?

We kept the two-pass Halo student for movement and replaced the script’s decision to press the use key. At each waypoint a local, quantized copy of base Inkling received the name of the landmark, such as “East bend” or “First door”, and three choices. This was a *paused simulation*. Each model call took seconds on the CPU. The game clock stopped for the call, and a script still handled turning the player toward the landmark and executing the selected interaction.

*Asking for the next action* made the model try to use every landmark, including the lobby and the walkway. It did so on all 45 calls across three shuffled menus. Each attempt changed where the player stopped and faced. All three runs timed out before reaching the third door.

*Asking for a category* was a change we made after watching those failures. Was the label a place on the route, an object to activate, or a result screen? The controller mapped those categories to continue, use or stop. The answer order still mattered. One run stalled at waypoint 13, another stopped at the lobby, and one finished the level.

#include "landmarks.typ"

#finding([1 / 3], [finished])[
  *The successful classification run* activated all three doors and the exit switch. It also tried to use the lobby, the entry and the exit room. Its 401 steering decisions took the player to the switch in 41.77 seconds of simulated play. Eighteen Inkling calls added 66.86 seconds of CPU time outside the game clock.
]

This is a selected demonstration on a supplied route, with the two failed attempts shown alongside it. The hand-written interaction schedule was more reliable. For a turn-based game the classification result might be useful. It would be too slow for the live control loop in @tab:input.

== Who won the deathmatch?

Three points to two sounds like evidence for adaptive depth. The decision log gives a different reading. On Arena Gate the adaptive player used four passes *every time*. It chose the same one of six options on all 450 calls. Its one-pass rival made that same choice on all 454 calls. The two players could still take different paths because the game state changed how a shared script executed their decisions.

We ran two one-minute free-for-alls in Quake III, four local clients on one server. Each ran the same small Loopwork transformer with a different depth setting. The players received text from the engine. A common controller translated each choice into game inputs. This is a separate test of the arena model. All four players ran local inference on the smaller model.

#include "matches.typ"

Across all four players on Arena Gate, *1,799 of 1,812 calls* selected the fourth option. We kept the six options in fixed order, so these observations cannot distinguish preference for the action from preference for its position. The matches show why a scoreboard alone is a poor measure of how much the model contributes. Spawn locations, controller logic and the other players can all change the score.

== Can a simple rule do the same job?

For two games from our itch.io scenario set we could put that question to the original game engines. We kept the first board or level fixed. We ran each policy with menu seeds 42, 43 and 44. The seed changed the order of the choices and, in Magnet Blocks, which drags appeared. We used the same local base Inkling as at the DOOM doors. The game paused while it read the text and chose a letter.

*UNDERRUN.* Reboot the nearest offline computer. From coordinates and up to three open paths, Inkling went north, then west. The first run brought one of nine systems online in 365 ticks (6.08 s) plus 12.07 s of CPU inference. Two runs reached the computer. In the third the player reached a corner with too few paths for a three-choice menu. Choosing the endpoint closest to the computer by grid distance worked in all three runs.

*Magnet Blocks.* Fill the first board by dragging magnets across empty cells. An aid filtered out moves that would leave a blank outside every remaining disjoint drag. We sampled at most three moves, filling empty slots with undo or stop when available. Inkling solved the board in four drags (38.01 s of CPU time). In the second run it stopped one move early. In the third the interface ran out of candidates. Taking the first offered drag solved two runs.

#finding([3 / 6], [objectives])[
  *The simple rules completed five of six runs.* The games confirmed three successes for Inkling. These are repeated menus on two starting states. The demonstrations show what the controller supplied and where it failed, with too few states to estimate general game skill.
]

= What we learned

Start with a response budget and an outcome. Two passes let the Halo adapter return every choice within 83⅓ ms on the game host, yet three passes took the DOOM player to the goal sooner in every paired trial. Moving inference to a remote host exhausted the time budget on both maps. A hand-written steering rule was sufficient once we supplied a bearing. Simple rules also finished more of the two indie games’ objectives. On Arena Gate the two leaders chose the same option every time, yet one outscored the other.

The cost of stopping early depends on how the model was trained. For the original Halo adapter, changing from three passes to two costs 11.75 points on code. Training directly on decisions cuts the observed gap to #digits(first.third_pass.delta_pp) points with letter scoring. Using only two passes, that second model beat three-pass base Inkling on seven of eight repositories. Letting it spend a third pass on uncertain questions preserved the three-pass total on one answer order while saving 51.4 ms per remote request. Applying that policy to Halo cost an extra 8.3 ms. The larger gap on other public datasets cautions against transferring that budget to a new task.

The Halo comparison answers a different question. A fixed-depth dialogue adapter did best among the dialogue models at three passes in the original training runs. But across all depths and orders the Halo adapter beat it by #digits(first.elastic_over_fixed.delta_pp) points. In the three-seed comparison, practicing at different depths accounts for almost all the improvement over the fixed adapter. The teacher’s small net gain hides a shift toward one-pass accuracy.

== What we still need to test

*Choose a stopping rule on fresh projects.* A confident answer can still be wrong. Use separate projects to choose a threshold, freeze it and test it on new repositories with balanced answer positions. Add programming languages, independent scenario authors and a guardrail suite scored at every depth. An application needs to know what its cheapest setting will miss.

*Go beyond a bearing.* Our controllers receive a target direction from the game. Reading the screen, navigating a route with occlusions and recovering after an unexpected interruption would test forms of perception and planning that these short trials leave out.

*Find out why position wins.* Following the option logits from pass to pass would show where the content of the question is lost. A simpler baseline would estimate each depth’s preference for each letter on empty prompts and subtract it @zhao2021calibrate. We have yet to measure how much that correction recovers without training.

*Go beyond four passes and one letter.* Small models retained much of their accuracy at depths they never trained on. Training Inkling at one to eight passes with every pass graded (@alg:everypass) could test whether deeper computation can add accuracy. Generating text would also let the model choose a depth for each token @you2026adaptive.

Return to the student who just wrote $3x + 6$. The tutor could give a perfectly correct hint and still be wrong to interrupt. We have yet to test that choice in a classroom. The lesson from the game clock is that an evaluation needs to record two things together. What did the model choose, and was the choice still useful when it arrived?

#pagebreak()
#counter(heading).update(0)
#set heading(numbering: "A.1")
= Further tests of the decision adapter

How far does the two-pass result travel? We changed the source of the questions, checked whether confidence tracked accuracy and measured what happened to ordinary language modeling. These comparisons use E9 checkpoints in the original answer order. The Halo submission score still comes from the paired dialogue-adapter experiment in @sec:transfer.

== Public code with every scorer

#include "tables/e9_test_real.typ"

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

E4’s zero-shot baseline scores the mean log probability of the words in each candidate action. E9 instead places all options in the prompt and scores their letters. At three passes the latter gives frozen Inkling 24/24 on E6, 12/16 on E7 and 16/16 on E8. Away from three passes the same letters collapse onto a position. At one pass frozen Inkling picks the first option in all #first-picks(bench, "base.bare", 1) scenarios and scores #suite-right("base.bare", 1, "e6")/24, #suite-right("base.bare", 1, "e7")/16 and #suite-right("base.bare", 1, "e8")/16. E6 rotates the position of the best action evenly. In E8 the best action is always listed second, so that suite cannot separate a model that reads the tools from one that always answers “B”. The decision adapter scores #suite-right("lora.bare", 1, "e6")/24 on E6 at one pass and #suite-right("lora.bare", 2, "e6")/24 at two. The E6 gain previously attributed to adding a head depends on the baseline. Prompt and scoring procedure both change in this comparison.

#include "tables/e9_bench.typ"

== The original four-way router (E4) <sec:oldrouter>

Our early prototype tested routing on 56 game, guardrail and tool scenarios (@sec:scoring). It used first-pass features from the seed-0 joint scoring head on frozen Inkling, before we trained the decision adapter. The router chose among four depths. Its logged latency field held 24, 36, 48 or 60 layer calls as a proxy for cost. @alg:router gives the original procedure.

#algorithm(
  [The depth router we tried],
  needs: [for each item $i$, the one-pass probabilities $p_i$ and pooled state $h_i$, a quality score $u_(i,k)$ that is higher when the answer at depth $k$ is right and well calibrated, costs $c_k = 24, 36, 48, 60$ layer calls, penalty $lambda$],
  (0, [$phi_i <-$ six statistics of $p_i$ (top probability, margin, entropy and three more) and normalized $h_i$]),
  (0, [$r_(i,k) <- u_(i,k) - lambda c_k \/ c_4$], [reward for answering at depth $k$, given only $phi_i$]),
  (0, [train a small network $pi(k | phi_i)$ to maximize $sum_k pi(k | phi_i) r_(i,k)$ plus a small entropy bonus]),
  (0, [#kw[route] a new item to $arg max_k pi(k | phi)$]),
) <alg:router>

#callout(title:[Routing outcome on the 56 evaluation scenarios])[
  With zero cost penalty, the router chose *three passes for every item* and got 39/56 correct. With penalties of 0.05, 0.15, 0.30 or 0.60 it always chose *one pass*, scoring 32/56. A shuffled-reward control at 0.15 made the same choice. The sweep found no input-dependent policy.
]

== Hosted comparisons (E6 and E7)

All external rows below use live calls. We kept the same scenario sets, although the endpoints use different interfaces. Latency includes the external request. The original local harness recorded no Inkling latency. We timed the checkpoints separately in @sec:routing. The intervals are descriptive bootstrap ranges. They collapse at a perfect sample score, and the CLM ranges pool seed–item outcomes that share questions. They should not be read as independent-sample population intervals.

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

= Reproduction and materials <sec:reproduce>

== Platforms used

- *White Circle.* Halo 1.3.0 (Hopper image, Transformers 5.24.1) supplied the SFT trainer for nine single-GPU dialogue runs and the expert-parallel comparison. Loopwork subclasses the trainer at runtime. Other Inkling experiments use the image’s libraries.
- *Modal.* One H200 per E1, single-GPU E2 and E9 run, including two frozen comparisons, six decision-training sweep runs and two matched decision controls. Four H100s for EP4. One H100 for E4 and the small-model experiments. The primary rerun, each follow-up evaluation and each timing experiment used one H200 apiece. The volume cached weights and stored run outputs.
- *Baseten.* Five decision endpoints and one reasoning endpoint on 24 E6 and 16 E7 scenarios each. These gave independent hosted comparisons. SubQ Snap ran on both suites. Endpoint IDs appear in the tables. Provider weight revisions were unavailable.

== Reproducing the measurements

The report and tables build from the included numerical snapshot with `just paper`. The primary public-code evaluation records one correctness bit per item, seed, model and depth in `paper/order_eval.json`. The companion file `paper/results.json` includes run identifiers, repository groups, original-order outcomes and per-depth metrics. `paper/evidence.py` checks the paired scores. The `flips` function in `paper/paper.typ` counts changes in correctness at matching item positions. Example numbers are one-based line numbers in `items_test_real.jsonl`. The numerical training and evaluation logs for E2 are in `paper/metrics/`. Full reaggregation requires the original run directories and filtered evaluation inputs. The author’s supplementary code is excluded from distribution.

From the Halo fork root, in the Hopper 1.3.0 image, use the following commands for training and paired evaluation. The evaluator uses the released adapter and questions by default. Local copies can be supplied with `--adapter` and `--items`. Training and scoring are independent when using the saved adapter.

```sh
cd experiments/loopwork
python scripts/elastic_sft.py configs/inkling2-mini-elastic-lora.yaml --max_steps=300
python scripts/eval_inkling.py
```

*Checking the result.* The public rerun uses a 24,576-token batch budget and bfloat16 model weights. It checks the input file’s SHA-256 before scoring and returns a JSON object. Divide the sum of the twelve correct counts for each model by 4,800. The 400 questions enter with equal weight. The bootstrap groups them by repository.

#include "tables/order_counts.typ"

The evaluator took 884.12 s with cached weights. Base Inkling made 2,425 correct decisions and the Halo adapter made 3,253. The overall gain appeared in each answer order. At the native depth the sign changed across orders.

*Scope of replication.* The primary result uses a single published adapter. We kept its original scores separate from later controls and changes in training seed. The original E9 sweep seeded the training loop after initialization. The matched follow-up seeded both arms before initialization.

== Follow-up measurements

*Training.* The two original dialogue recipes used Halo seed 42 and depth seed 0. For the sampled-only control, pass `--elastic_distill_alpha=0.0` with the elastic YAML. Use a fresh output directory for each run. `scripts/dialogue_repeats.py` specifies the two further seed pairs. The decision controls use `scripts/decision_control.py` with or without `--sampled`. The original decision sweep uses the Loopwork training command in the README. The model revisions in the training logs differ in their README alone. We checked weight and tokenizer hashes in `paper/controls/revisions.json`.

*Scoring.* `scripts/control_eval.py` accepts the pinned public items and either a PEFT directory or a decision checkpoint. `scripts/time_inkling.py` and `scripts/game_graphs.py` run the two clocks on a local GPU. `paper/controls/` contains the corresponding item outcomes and raw times. Rebuild the summaries with `python paper/controls.py`. For five interrupted evaluations, `partial.json` contains the individual 400-item totals printed before interruption. `paper/partial_scores.py` identifies the common cells. The E7 hosted-call records are in `paper/deadlines.json`. Verify those with `python paper/deadlines.py`. Only the primary dialogue adapter is distributed as part of the submission.

*Serving and play.* Run `python paper/serving.py` to verify the compressed request and position records under `paper/serving/`. The files store coordinates, keys, choice probabilities, response times and engine timestamps. For the race videos we used menu seed 42 and two passes for every arm. DOOM replays the logged inputs and matches every sampled pose. The Quake video renders the remote trajectories from sampled positions and headings, interpolating the camera and estimating elevation from map geometry. The models received text only. The README documents the local dependencies and GPU commands. The live tests use the supplied DOOM WebAssembly build under Node and native ioquake3 1.36 (commit `ab18167a`) with the demo maps, software rendering and no other players. The CPU game and model share a worker in the same-host trials. Remote trials use a client calling a private H200 worker over Modal’s authenticated RPC interface.

The question about action timing came after the original hosted runs. We scored the recorded answers against the deadline retrospectively and set the same deadline before the local and remote Inkling measurements. For gameplay we fixed the poses, movement choices, 56-unit radius, eight-second limit and trial count before running the model. A simple bearing controller established that each target was reachable. We added same-host tests of the fixed and sampled-only dialogue checkpoints after seeing the first DOOM results. Those comparisons are exploratory.

*Level demonstrations.* `python paper/levels.py` verifies the recorded steering decisions, game events and model calls. The students come from `scripts/steering_student.py`. The DOOM and Quake runners are `scripts/level_doom.py` and `scripts/pickup/series.py`. Each movement policy is a small imitation model. The full-model and student trials use separate archives. For landmark choices we ran the native three-pass base model in llama.cpp build 13146 on CPU, using Unsloth’s `Inkling-2-Mini-UD-Q4_K_XL.gguf` (snapshot `8078d149`). Calls start with an empty cache. `scripts/level_inkling.py` contains both prompts and the shuffling code. Presentation videos play the shared Quake races at half speed, holding the most recent image across capture gaps (maximum 463 ms in the first three-pass race). Timing uses the server log and host clocks.

*Game records.* The file `paper/episodes.json.gz` contains the two matches’ score changes, pass counts and per-call elapsed times in microseconds. Match timings include concurrent local inference on a shared device. Each score change agrees with the native server log. Only Arena Gate includes the selected menu slots. The same archive records the indie games’ menus, logits, inputs and outcomes. `scripts/itch/replay.py` checks the recorded positions and puzzle frames against the engines. CPU measurements exclude loading and include contention from other local work. These runs use Dominic Szablewski’s #link("https://github.com/phoboslab/underrun")[UNDERRUN] and Kenta Cho’s #link("https://github.com/abagames/crisp-game-lib-11-games/blob/6fea4eefe2deaa42706051d96a04ec9e36104696/docs/magnetblocks/main.js")[Magnet Blocks] with crisp-game-lib 1.1.1. The latter requires a magnet at least three cells long. Our earlier written scenarios allowed two. We report them separately.

= Third-party materials

All code evaluations use `thinkingmachines/Inkling-2-Mini` at revision `fcd43a42`. The original two dialogue runs used that revision. The seven follow-up dialogue runs resolved `5703cc20` in the training cache. We checked the file identifiers for both snapshots. Only the model card changed. All fourteen other files, including weights, configuration and tokenizer, are identical (`paper/controls/revisions.json`). Dialogue training uses `HuggingFaceH4/ultrachat_200k`, split `train_sft` (`8049631c`). The public-code generator records all eight Git revisions in `src/loopwork/data/realcode.py`. The project README gives input preparation commands and settings for the supporting experiments. The 56 action scenarios use the project’s own annotations. Their small size and shared authorship with the training examples limit claims about generalization.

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

#pagebreak(weak: true)
#show bibliography: set text(size: 9.6pt)
#show bibliography: set par(leading: 0.56em, spacing: 0.75em)
#bibliography("refs.bib", title:[References],style:"ieee")
