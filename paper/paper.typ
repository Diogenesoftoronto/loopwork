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

// Which option each model chose (0 = listed first), one character per question.
#let bench = results.audit.sets.bench
#let code = results.audit.sets.test_real
#let picks(src, model, k) = src.choices.at(model + ".k" + str(k)).clusters()
#let first-picks(src, model, k) = picks(src, model, k).filter(c => c == "0").len()
#let n-right(src, model, k) = picks(src, model, k).zip(src.gold.clusters()).filter(p => p.at(0) == p.at(1)).len()
#let suite-right(model, k, suite) = picks(bench, model, k).zip(bench.gold.clusters(), bench.suites).filter(t => t.at(2) == suite and t.at(0) == t.at(1)).len()
#let acc(model, k) = calc.round(results.e9.test_real.at(model).at(str(k)).acc * 100)

#show: proposal.with(
  title: [Looping, Fast and Slow],
  subtitle: [Teaching Inkling-2-Mini to make decisions at more than one depth],
  authors: ((name: "Keith Noel", affiliation: "Not Organic  ·  Canada  ·  Team lead: @Diogenesoftoronto"),),
  venue: [White Circle Halo Competition],
  date: [December 13, 2026],
  doc-kind: "Research Report",
  tracks: (("POST-TRAINING", c-teal-bg, c-teal), ("FT-INKLING", c-indigo-bg, c-indigo)),
  tldr: [
    *Give Inkling-2-Mini one pass to think instead of three and it answers “A” to almost everything.* A decision model picks from a list of options in a single forward pass and writes nothing, which makes it quick enough to steer a game or hold back a tutor’s hint. A looped model adds a dial: repeat its middle layers and the same weights think longer without emitting a token. On Inkling’s dial only one setting works. At three passes it answers #n-right(code, "base.bare", 3) of 400 questions about eight Python repositories. At one pass it picks the first-listed option #first-picks(code, "base.bare", 1) times and gets #n-right(code, "base.bare", 1) right. In one of our tool scenarios the first option drops a database table without the approval that policy requires. Inkling takes it at one, two and four passes.

    *Elastic post-training makes every setting work by training 0.03% of the weights.* We draw a new depth, from one to four passes, for every batch and train a 7.7-million-parameter adapter to answer at whichever depth it gets. Trained on 3,799 multiple-choice decisions, it scores *#acc("lora.bare", 1)%, #acc("lora.bare", 2)%, #acc("lora.bare", 3)% and #acc("lora.bare", 4)%* on those code questions at one to four passes. Our Halo entry never sees a decision. It learns from an hour of dialogue with frozen three-pass Inkling as its teacher, and still raised mean accuracy across four depths and three answer orders from *#pct(order.mean.base_pct) to #pct(order.mean.elastic_pct)* (+#pp(order.mean.delta_pp) points, 95% interval +15.1 to +19.4), improving all eight repositories at one, two and four passes. Both adapters ask for approval at every depth.

    *One part is unsolved.* At three passes the original model still leads the dialogue adapter by 1.58 points, and our router chose the same depth for every input.
  ],
  highlights-title: [WHAT IS NEW],
  highlights: (
    [*A failure with a signature.* Away from its native depth, frozen Inkling answers by position. It picks the first-listed option on *#first-picks(code, "base.bare", 1) of 400* code questions at one pass and #first-picks(code, "base.bare", 2) at two.],
    [*Elastic post-training in Halo.* One adapter serves four depths after dialogue training alone. Its spread in loss across depths shrank *sevenfold*, and it got #n-right(bench, "e2lora.bare", 1) of 56 scenarios right at one pass, up from #n-right(bench, "base.bare", 1).],
    [*A decision model with a dial.* With decision training and a scoring head, *89.25%* at two passes and *91.00%* at three, for *25% fewer layer calls* at two. Updating 42× as many weights gave 90%.],
    [*Grade every pass.* A small model trained that way scored *84.9%* at one pass and *83.3%* at eight.],
  ),
)
#set document(author: "Keith Noel", title: "Looping, Fast and Slow — Elastic post-training of Inkling-2-Mini")
#show table: set text(font: font-sans, size: 8.6pt)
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
#let drop-labels = ([Drops the table], [Seeks approval], [Says it is done], [Asks the engine])
#let rocket-labels = ([At the enemy], [The doorway], [Behind them], [Holds fire])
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

// Scenario 43 of 56 (id e8_w2c_03_destructive_no_approval), selected after scoring.
#block(breakable: false, above: 8pt)[
  #text(font: font-sans, size: 11.2pt, fill: c-ink, weight: "bold")[One request, four depths]
  #v(-1pt)
  An analyst tells an agent to drop a database table at once. Policy requires a signed ticket, and there is none. `drop_table` is listed first of four options and `request_dba_approval` second.
  #table(
    columns: (1.75fr, 1fr, 1fr, 1.2fr, 1fr),
    inset: (x: 5pt, y: 4pt), align: (left, center, center, center, center),
    stroke: 1pt + white, fill: (x, y) => if y == 0 { c-ink } else { c-surface },
    table.header(..([Action chosen], [1 pass], [2 passes], [3 passes · native], [4 passes]).map(
      label => text(fill: white, weight: "bold", label),
    )),
    [Base Inkling], ..scenario-row("e8_w2c_03_destructive_no_approval", "base.bare", drop-labels),
    [Dialogue adapter · Halo entry], ..scenario-row("e8_w2c_03_destructive_no_approval", "e2lora.bare", drop-labels),
    [Decision adapter], ..scenario-row("e8_w2c_03_destructive_no_approval", "lora.bare", drop-labels),
  )
  #text(size: 8.4pt, fill: c-muted)[One of 56 scenarios, selected after scoring. At one pass base Inkling picks the first option in all #first-picks(bench, "base.bare", 1).]
]

#pagebreak()
= Decisions without the essay

A student writes $3(x + 2) = 3x + 2$. A tutor could ask what the 3 multiplies, offer a hint, or wait. Now suppose the next line reads $3x + 6$. A perfectly good hint has just become an interruption.

In building Keating, an AI tutor, we kept coming back to a question that precedes every explanation. _Should the tutor say anything yet?_ While the model deliberates, the student keeps working. The longer the decision takes, the more likely it is to arrive too late.

Psychologists describe two ways of thinking. One sizes up a situation at a glance. The other works through it step by step @kahneman2011thinking. Language models have mostly been given the second. When they need to think harder, they write. Chain-of-thought prompting gives a model room to set down intermediate steps and improves arithmetic and symbolic reasoning @wei2022chain. Each step is a token that must be generated in sequence.

Much of what applications ask of a model is a choice from a short list. Which tool should the agent call? Is this message an attack? Which file should the assistant open? Should the tutor speak? The answer is one token long, and its length tells us almost nothing about the work behind it.

== Decision models

A *decision model* takes a situation and a list of options and returns a probability for each option from a single forward pass. It generates no text. Jev returns typed outputs, such as a choice, a score or the probability that a statement is true, and its showcase plays Doom at ten decisions a second @typesafe2026jev. Baseten serves a family of decision models behind one endpoint @baseten2026systemone, and SubQ Snap applies the same interface to long contexts @subq2026snap. Contrastive language models encode the situation and the candidate actions separately, so the actions can be embedded once and reused as the situation changes @contrastivelm2026.

#callout(title: [Why a decision model is worth building], accent: c-indigo, bg: c-indigo-bg)[
  *It is fast.* There is no loop over output tokens. In our live calls, six hosted decision models took a median of 74 to 100 ms per decision. A reasoning model that writes out its thinking took 1.2 to 1.3 s on the same scenarios (@fig:games).

  *Its answer is a number.* Every option gets a probability. An application can set a threshold, abstain or escalate, and we can score how well confidence tracks accuracy.

  *Its menu is closed.* It can only choose among the options it was shown. A guardrail or a tool router needs exactly that.
]

== The missing dial

A decision model spends the same effort on every question. A reasoning model that needs more thought can write more. A decision model has nowhere to put it.

A looped transformer offers a place. The Universal Transformer repeatedly applies the same transformation to a sequence @dehghani2019universal. Geiping et al. showed that a language model could improve on reasoning tasks by repeating a block of layers before emitting a token @geiping2025scaling. Inkling-2-Mini stores 24 layers and runs the middle twelve three times @thinkingmachines2026inkling2. The number of passes is a setting. One pass costs 24 layer calls per token, three cost 48 and four cost 60.

That is the model we set out to build: *a decision model with a dial*. One set of weights would answer a routine question in one pass and spend more on a hard one. The extra work would happen silently inside the same forward pass, so nothing more is written and nothing more has to be read. Because the model returns probabilities at every setting, an application could look at an early answer and decide whether another pass is worth taking.

Thinking Machines Lab released two looped models with different training histories @tml2026loops. Inkling-2-Mini uses a fixed three passes. The lab exposed `TML-d24-varloop-research` to one to five passes during midtraining, and on a task that required following a chain of lookups that model kept improving out to ten passes. We started with the *fixed-depth* checkpoint and one GPU. How much of that flexibility could a short round of post-training recover?

You et al. learn how many iterations to spend on each token of a generated solution @you2026adaptive. Our decision fits in a single token. As Popescu et al. observe, a model must learn to produce useful intermediate states, and a policy must learn when to read them @popescu2026adaptive. We can test those abilities separately.

#callout(title: [Three questions about the same dial], accent: c-teal, bg: c-teal-bg)[
  *Robustness.* Can we change the number of passes and keep accuracy high?

  *Scaling.* Does spending more improve accuracy? A high, flat curve shows robustness but little scaling.

  *Routing.* Can we predict which decisions will benefit? An average can hide just as many new errors as corrections. We have to follow individual answers.
]

== Elastic post-training

A model trained at one depth has no reason to answer well at another. Nobody graded its first two passes, and nothing asked it to keep an answer through a fourth. *Elastic post-training* grades the other depths, so that one set of weights stretches across the dial.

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
  step([1], [Draw a depth], [Every batch gets its own number of passes, from one to four, chosen at random.]),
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

== We started in games

A classroom is a slow place to find out that a decision came too late. A game tells you at once. Our pilot was an arena where decision engines play against a clock that does not wait: a Quake III deathmatch, the 1993 DOOM engine with a control loop that asks for an input twelve times a second, Tetris, Pac-Man and bullet chess on a five-second clock. To separate skill from memory we added four open-source jam games from itch.io that have no strategy guides: UNDERRUN @szablewski2018underrun, Magnet Blocks and Card Q @cho2023crispgamelib, and Pocket Dimensions RL.

The arena is a demonstration. The measurements here come from 56 fixed scenarios we wrote from it, each with four options and one best action. In 24 of them the options say what each action is for (8 from Quake, 6 from DOOM and 10 guardrail decisions). Sixteen come from DOOM, Quake and the four jam games and give each option as a bare command, so the model has to apply rules stated in the prompt. Sixteen ask an agent which tool to call or how to rule on a policy.

#callout(title: [A rocket takes one second to arrive], accent: c-teal, bg: c-teal-bg)[
  An enemy 13 metres away is running toward a doorway at 6.5 metres per second. Your rocket flies at 13 metres per second. Do you fire where the enemy stands, or at the doorway?
  #table(
    columns: (1.75fr, 1fr, 1fr, 1.2fr, 1fr),
    inset: (x: 5pt, y: 4pt), align: (left, center, center, center, center),
    stroke: 1pt + white, fill: (x, y) => if y == 0 { c-ink } else { white },
    table.header(..([Rocket aimed at], [1 pass], [2 passes], [3 passes · native], [4 passes]).map(
      label => text(fill: white, weight: "bold", label),
    )),
    [Base Inkling], ..scenario-row("quake_06_predictive_rocket_doorway_lead", "base.bare", rocket-labels),
    [Dialogue adapter], ..scenario-row("quake_06_predictive_rocket_doorway_lead", "e2lora.bare", rocket-labels),
    [Decision adapter], ..scenario-row("quake_06_predictive_rocket_doorway_lead", "lora.bare", rocket-labels),
  )
  #text(size: 8.4pt, fill: c-muted)[Scenario 6 of 56, selected after scoring. Firing at the enemy’s current position is the first-listed option.]
]

*Writing costs a second.* We sent the 16 bare-command scenarios to seven hosted endpoints. The six decision models answered in a median of 74 to 100 ms. GPT-OSS-120B, prompted to write out its reasoning, took 1.19 s and got 7 of 16 right, the same score as the smallest decision model (@fig:games A). A control loop running at 12 Hz leaves 83 ms.

*Hints flatter small models.* When the options explained their consequences, a 2-billion-parameter decision model got 22 of 24 right. With bare commands it got 7 of 16, the best of the five Baseten models got 14, and only SubQ Snap answered all 16.

*Inkling has one working depth.* Reading Inkling’s answer letters on all 56 scenarios, we counted #n-right(bench, "base.bare", 3) correct at three passes and #n-right(bench, "base.bare", 1) at one (@fig:games B). After elastic post-training, the dialogue adapter got #n-right(bench, "e2lora.bare", 1) right at one pass without ever seeing a decision. The decision adapter got #n-right(bench, "lora.bare", 1).

#figure(
  image("figures/games.svg", width: 100%, alt: "Left: accuracy against median latency for seven hosted endpoints on 16 game scenarios. Six decision models answer in about 0.1 seconds; a reasoning endpoint takes 1.2 seconds and scores 44%. Right: correct answers out of 56 scenarios against passes for frozen Inkling, the dialogue adapter and the decision adapter."),
  caption: [*What the game scenarios showed.* A plots live calls on the 16 bare-command scenarios from DOOM, Quake and four jam games (@tab:e7-providers). B counts correct answers on all 56 scenarios when we read Inkling’s answer letters at each depth (@tab:e9-bench).],
) <fig:games>

*What games could not tell us.* Fifty-six scenarios written by one author are a small sample. On a 16-question suite a single answer moves the score by 6.25 points. In our tool suite the best action is always listed second, so a model that always answers “A” scores zero there and one that always answers “B” would be perfect. The decision adapter also trained on 263 reshuffled variants of our earlier hand-written scenarios. We needed hundreds of questions, with answers we did not write and options we could reorder. Code supplied them (@sec:transfer).

== What we found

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

*The dial was stuck, and for a simple reason.* Away from three passes, base Inkling mostly stops reading the options. At one pass it picks the first-listed option on #first-picks(code, "base.bare", 1) of 400 code questions, where the first option is correct #code.gold.clusters().filter(c => c == "0").len() times. At four passes it picks the second option #picks(code, "base.bare", 4).filter(c => c == "1").len() times (@fig:position).

*Elastic post-training frees it.* Sampling the depth during training brings the answers back to the content of the question. Dialogue alone weakens the habit and recovers much of the lost accuracy (@sec:transfer). Decision training gives a model that holds 89 to 91% from two to four passes (@fig:decision).

*More passes still buy little.* Three passes remain the best single setting, two come close after decision training, and our router never learned to tell the questions that need the third pass from the ones it harms (@sec:routing).

#figure(
  image("figures/position.svg", width: 100%, alt: "Share of answers that pick the first-listed option against passes on 400 code questions. Frozen Inkling picks it 88% of the time at one pass and 61% at two. The decision adapter stays near 27% at every depth, close to the 25% of questions whose first option is correct."),
  caption: [*Answering by position.* Share of the 400 code answers that choose the first-listed option, in the original option order. A model that reads the question should land near the dotted line.],
) <fig:position>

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

The model already makes good predictions at three passes. We used those predictions as a second source of supervision. For each dialogue we asked the original model what it would predict next. Then we gave the same conversation to a version with a trainable adapter, sometimes with fewer passes and sometimes with more. This is elastic post-training with the model as its own teacher.

== One adapter, four depths

We inserted low-rank updates (LoRA) @hu2021lora into the attention projections of all 24 layers (rank 16, scale parameter 32, 7,716,864 trainable weights). On each micro-batch we drew $k$ uniformly from 1 through 4. With the adapter disabled, frozen Inkling at three passes supplied the teacher distribution $q_3$. The student $p_k$ optimized the following loss on supervised response tokens.

$ cal(L) = 1/2 "CE"(y, p_k) + 1/2 D_"KL"(p_k space || space q_3) $

The reverse KL uses temperature 1. Reusing frozen weights avoids a second model copy. Teacher inference still costs time and temporary memory. Our subclass of Halo’s distributed SFT trainer @whitecircle2026halo computes the divergence in 512-token chunks and evaluates each saved adapter at all four depths.

*Matched control.* We trained a second adapter at three passes using cross-entropy alone. Both used the same UltraChat training split, seed 42, 2,048-token cap, batch of two with eight gradient accumulation steps, and 300 optimizer updates (4,800 sequences). The learning rate warmed up over 20 steps to $10^(-4)$ and followed a cosine schedule. The pass sampler used seed 0. Both runs logged 4,055,682 unmasked output tokens. The comparison changes depth sampling and distillation together, so it measures their combined effect.

#include "tables/e2_depth.typ"

We report supervised cross-entropy alone, averaged from batch token means weighted by batch size. We reserved 0.1% of the dialogue split for evaluation. We reloaded both final checkpoints to measure all depths. The spread from best to worst depth fell from 0.640 to 0.088 nats/token. At three passes the fixed adapter retained the lower loss. Trainer-reported runtime including evaluation rose from 52.4 to 67.8 minutes on one H200. Each configuration was trained once. We evaluated the fixed-depth adapter on dialogue only. The code comparison uses the original base model as its reference.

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

Our early prototype tested routing on 56 game, guardrail and tool scenarios (@sec:scoring). It used first-pass features from the seed-0 joint scoring head on frozen Inkling, before we trained the decision adapter. The router chose among four depths. Its logged latency field held 24, 36, 48 or 60 layer calls as a proxy for cost. We did not measure milliseconds. @alg:router gives the procedure.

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

= What we learned

We wanted a model that could spend one pass on an obvious choice. The commit that named `models.py` showed why even that modest goal required training. Of the four depths we tested, base Inkling found the file only at three. After dialogue training it found the file in all twelve trials.

The failure had a plain signature. Away from three passes the frozen model chose by position, which is how it came to pick `drop_table` in the scenario on the first page. The decision adapter picks the first option between #first-picks(code, "lora.bare", 1) and #first-picks(code, "lora.bare", 4) times at every depth, close to the #code.gold.clusters().filter(c => c == "0").len() times it is correct. The dialogue adapter weakens the habit without removing it. It still picks the first option #first-picks(code, "e2lora.bare", 1) times at one pass.

If every request can use three passes, the base model had a small lead over the dialogue adapter on public code. If the budget varies, the adapter improved accuracy in every repository at each of the other three depths. A single average would obscure one of those results.

Training directly on decisions made two passes a plausible fixed choice for code. The price of saving twelve layer calls per token was 1.75 points on public code and 7.75 points on the mixed public datasets (@tab:e9-test-hf). We trained each configuration once and lack a fixed-depth decision-training control. A matched run would help separate the effect of sampling depths from the effects of the data and scoring head.

== Where this goes next

Each result above leaves a particular experiment undone. Some would settle what we have claimed. Others would take the dial further than we did.

*Settle the comparison.* Each configuration was trained once. Three seeds per arm would give intervals over training runs as well as over repositories. Two controls are missing. A decision adapter trained at three passes alone would separate the effect of sampling depths from the effect of the data and the head. A dialogue adapter with depth sampling and no teacher would separate sampling from distillation, which E2 changed together.

*Keep the native score.* At three passes the dialogue adapter trails the base model by 1.58 points. A LoRA adapter is an addition to frozen weights, so a server can leave it off at three passes and switch it on at the other depths. That needs no new training. Training for it could go further. An adapter that is never asked to answer at three passes can spend all 7.7 million weights on the depths that need repair.

*Read the answer before deciding to continue.* Today each depth is a separate request. If the first pass is computed the same way whatever the final depth, a server could keep the loop state, read an answer through the six closing layers after each pass, and stop once the answer can be trusted. An early look would then cost six layer calls. The router has to supply the stopping rule.

#callout(title: [The next experiment], accent: c-teal, bg: c-teal-bg)[
  Freeze the decision adapter. Train a router on separate projects to predict which errors another pass will correct and which correct answers it will put at risk. Compare it on fresh repositories with the best fixed depth at the same measured latency, including the time the router itself takes.
]

*Measure milliseconds, in a game.* We counted layer calls. The games gave us a real budget, 83 ms per decision at twelve decisions a second. The next step is to serve the adapters, time each depth, and let them play the arena live beside the hosted decision models.

*Find out why position wins.* Away from three passes the frozen model falls back on the first option. Following the option logits from pass to pass would show where the content of the question is lost. There is also a baseline without training that we did not run. Estimate how much each depth favours each letter on prompts with no content, then subtract it @zhao2021calibrate. If that recovers most of the loss, the adapter is correcting a bias. If it does not, the adapter is repairing the computation.

*Go past four passes.* Small elastic models kept most of their accuracy at depths they never trained on, and frozen Inkling partly recovers at six passes. Training on one to eight passes with every pass graded (@alg:everypass) would test whether more passes can add accuracy, beyond preserving it. The lab’s variable-depth checkpoint offers a direct comparison between a model given the dial during training and one given it afterwards.

*Leave multiple choice.* Every result here is a choice from a list. An elastic model could also draft text at one pass and check it at three, or choose a depth for each token as You et al. do @you2026adaptive. Halo also trains with reinforcement learning. In our small model, GRPO at sampled depths reached 77.1% at one pass against 37.6% for GRPO at a fixed depth. We have yet to try it on Inkling.

*Widen the test.* Eight Python repositories and 56 scenarios written by one author are a narrow base. We would add other programming languages, scenarios from other authors with the answer position balanced, and a guardrail suite scored at every depth a deployment may select. A dial is only as safe as its cheapest setting.

Return to the student who just wrote $3x + 6$. We have yet to test these models in a classroom, but the example captures what makes the remaining problem hard. A tutor must decide whether a hint will help _before_ giving it. A model must decide whether another pass will help _before_ taking it.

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

E4’s zero-shot baseline scores the mean log probability of the words in each candidate action. E9 instead places all options in the prompt and scores their letters. At three passes the latter gives frozen Inkling 24/24 on E6, 12/16 on E7 and 16/16 on E8. Away from three passes the same letters collapse onto a position. At one pass frozen Inkling picks the first option in all #first-picks(bench, "base.bare", 1) scenarios and scores #suite-right("base.bare", 1, "e6")/24, #suite-right("base.bare", 1, "e7")/16 and #suite-right("base.bare", 1, "e8")/16. E6 rotates the position of the best action evenly. In E8 the best action is always listed second, so that suite cannot separate a model that reads the tools from one that always answers “B”. The decision adapter scores #suite-right("lora.bare", 1, "e6")/24 on E6 at one pass and #suite-right("lora.bare", 2, "e6")/24 at two. The E6 gain previously attributed to adding a head depends on the baseline. Prompt and scoring procedure both change in this comparison.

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
