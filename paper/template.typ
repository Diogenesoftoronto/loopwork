// Clean, Accessible Editorial Proposal Template for Typst 0.15
// Wide-margin single-column narrative flow (Distill / Anthropic report readability)
// with plain-English lead-in boxes, side-by-side comparison cards, and crisp booktabs tables.

#let c-ink = rgb("#0f172a")
#let c-body = rgb("#1e293b")
#let c-muted = rgb("#475569")
#let c-subtle = rgb("#64748b")
#let c-rule = rgb("#cbd5e1")
#let c-surface = rgb("#f8fafc")
#let c-teal = rgb("#0f766e")
#let c-teal-bg = rgb("#f0fdfa")
#let c-verm = rgb("#c2410c")
#let c-verm-bg = rgb("#fff7ed")
#let c-indigo = rgb("#1e40af")
#let c-indigo-bg = rgb("#eff6ff")
#let c-crimson = rgb("#991b1b")
#let c-crimson-bg = rgb("#fef2f2")

#let font-serif = ("New Computer Modern", "Liberation Serif")
#let font-sans = "Liberation Sans"
#let font-mono = ("DejaVu Sans Mono", "Liberation Mono")

#let pill(body, fill: c-teal-bg, stroke-color: c-teal, text-color: c-teal) = box(
  baseline: 15%,
  inset: (x: 4.8pt, y: 2.0pt),
  radius: 3pt,
  fill: fill,
  stroke: 0.5pt + stroke-color.transparentize(45%),
  text(font: font-sans, size: 7.0pt, weight: "bold", fill: text-color, tracking: 0.2pt, body),
)

#let callout(title: none, accent: c-teal, bg: c-surface, body) = block(
  width: 100%,
  breakable: false,
  inset: (left: 11pt, right: 11pt, top: 8.5pt, bottom: 8.5pt),
  radius: (right: 4pt),
  fill: bg,
  stroke: (left: 2.8pt + accent, rest: 0.45pt + accent.transparentize(68%)),
  above: 10pt,
  below: 10pt,
  [
    #if title != none [
      #text(font: font-sans, size: 8.8pt, weight: "bold", fill: accent)[#title]
      #v(3pt)
    ]
    #set text(size: 9.4pt, fill: c-body)
    #set par(leading: 0.6em)
    #body
  ],
)

// A headline result: big number on the left, one-sentence claim on the right.
#let finding(stat, label, body) = block(
  width: 100%,
  breakable: false,
  above: 9pt,
  below: 9pt,
  inset: (x: 11pt, y: 8pt),
  radius: 4pt,
  fill: c-verm-bg,
  stroke: (left: 2.8pt + c-verm, rest: 0.45pt + c-verm.transparentize(70%)),
  grid(
    columns: (auto, 1fr),
    column-gutter: 12pt,
    align: (center + horizon, left + horizon),
    [
      #text(font: font-sans, size: 19pt, weight: "bold", fill: c-verm)[#stat]
      #v(-6pt)
      #text(font: font-sans, size: 6.8pt, weight: "bold", fill: c-verm, tracking: 0.4pt)[#upper(label)]
    ],
    [
      #set text(size: 9.3pt, fill: c-body)
      #set par(leading: 0.58em, justify: false)
      #text(font: font-sans, size: 7.4pt, weight: "bold", fill: c-verm, tracking: 0.5pt)[KEY FINDING]
      #v(-4pt)
      #body
    ],
  ),
)

#let plain-words(body) = callout(
  title: [In Plain Words],
  accent: c-indigo,
  bg: c-indigo-bg,
  body,
)

#let hypothesis(num, title, body) = callout(
  title: [Testable Prediction #num — #title],
  accent: c-teal,
  bg: c-teal-bg,
  body,
)

#let deadfish-box(title, body) = callout(
  title: [Dead-Fish Reality Check — #title],
  accent: c-crimson,
  bg: c-crimson-bg,
  body,
)

#let proposal(
  title: [],
  subtitle: none,
  authors: (),
  venue: [],
  date: [],
  tracks: (),
  tldr: [],
  highlights: (),
  doc-kind: "Proposal",
  highlights-title: none,
  body,
) = {
  set document(title: "Looping, Fast and Slow — Loopwork " + doc-kind)
  set page(
    paper: "us-letter",
    margin: (top: 0.85in, bottom: 0.82in, x: 0.95in),
    header: context {
      if counter(page).get().first() > 1 {
        set text(font: font-sans, size: 7.8pt, fill: c-subtle)
        grid(
          columns: (1fr, auto),
          align: (left, right),
          [#title · Loopwork],
          [#venue],
        )
        v(-3pt)
        line(length: 100%, stroke: 0.45pt + c-rule)
      }
    },
    footer: context {
      line(length: 100%, stroke: 0.45pt + c-rule)
      v(3pt)
      set text(font: font-sans, size: 7.8pt, fill: c-subtle)
      grid(
        columns: (1fr, auto, 1fr),
        align: (left, center, right),
        [Loopwork #doc-kind (`ft-inkling`)],
        [Page #counter(page).display("1 of 1", both: true)],
        [#date],
      )
    },
  )

  set text(font: font-serif, size: 10.1pt, fill: c-body, lang: "en")
  set par(justify: true, leading: 0.66em, spacing: 1.0em)
  set list(indent: 6pt, body-indent: 6pt, spacing: 0.65em)
  set enum(indent: 6pt, body-indent: 6pt, spacing: 0.65em)

  // Section Headings with generous breathing room
  set heading(numbering: "1.1")
  show heading.where(level: 1): it => block(above: 20pt, below: 9pt, sticky: true)[
    #set text(font: font-sans, size: 13.0pt, weight: "bold", fill: c-ink)
    #if it.numbering != none [
      #text(fill: c-teal)[#counter(heading).display()]
      #h(5pt)
    ]
    #it.body
    #v(-3pt)
    #line(length: 100%, stroke: 0.75pt + c-rule)
  ]
  show heading.where(level: 2): it => block(above: 14pt, below: 6pt, sticky: true)[
    #set text(font: font-sans, size: 10.8pt, weight: "bold", fill: c-ink)
    #if it.numbering != none [
      #text(fill: c-teal)[#counter(heading).display()]
      #h(4pt)
    ]
    #it.body
  ]
  show heading.where(level: 3): it => block(above: 10pt, below: 4pt, sticky: true)[
    #set text(font: font-sans, size: 9.8pt, weight: "bold", fill: c-muted)
    #it.body
  ]

  show raw: set text(font: font-mono, size: 8.6pt)
  show raw.where(block: true): block.with(
    width: 100%,
    fill: c-surface,
    stroke: 0.45pt + c-rule,
    radius: 3.5pt,
    inset: 8pt,
  )
  show link: set text(fill: c-indigo)
  show figure.caption: it => block(inset: (x: 6pt, top: 4pt))[
    #set text(size: 8.8pt, fill: c-muted)
    #set par(justify: true, leading: 0.56em)
    #text(font: font-sans, weight: "bold", fill: c-ink)[#it.supplement #context it.counter.display()#it.separator]#it.body
  ]

  // Masthead
  grid(
    columns: (1fr, auto),
    column-gutter: 12pt,
    align: (left + horizon, right + horizon),
    tracks.map(t => pill(t.at(0), fill: t.at(1), stroke-color: t.at(2), text-color: t.at(2))).join(h(5pt)),
    text(font: font-sans, size: 8.1pt, weight: "medium", fill: c-muted)[#venue · #date],
  )
  v(7pt)
  line(length: 100%, stroke: 1.4pt + c-ink)
  v(9pt)

  text(font: font-serif, size: 20pt, weight: "bold", fill: c-ink)[#title]
  if subtitle != none {
    v(4pt)
    text(font: font-sans, size: 11.2pt, fill: c-muted)[#subtitle]
  }
  v(9pt)

  for a in authors [
    #text(font: font-sans, size: 9.6pt, weight: "bold", fill: c-ink)[#a.name]
    #h(6pt)
    #text(font: font-sans, size: 8.6pt, fill: c-muted)[— #a.affiliation]
  ]
  v(9pt)
  line(length: 100%, stroke: 0.5pt + c-rule)
  v(9pt)

  // Friendly TL;DR + Key Pilot Takeaways card
  block(
    width: 100%,
    fill: c-surface,
    stroke: 0.65pt + c-rule,
    radius: 4.5pt,
    inset: (x: 13pt, y: 11pt),
  )[
    #text(font: font-sans, size: 8.6pt, weight: "bold", fill: c-teal, tracking: 0.5pt)[#if doc-kind == "Proposal" [EXECUTIVE SUMMARY (TL;DR)] else [ABSTRACT]]
    #v(4pt)
    #set text(size: 9.5pt)
    #set par(leading: 0.6em)
    #tldr
    #v(7pt)
    #line(length: 100%, stroke: 0.45pt + c-rule)
    #v(6pt)
    #text(font: font-sans, size: 8.4pt, weight: "bold", fill: c-verm, tracking: 0.5pt)[#if highlights-title == none [WHAT WE HAVE ALREADY VERIFIED BEFORE CLOUD TRAINING] else [#highlights-title]]
    #v(4pt)
    #set text(size: 9.0pt)
    #set list(marker: text(fill: c-verm)[▸], indent: 0pt, body-indent: 5pt, spacing: 5pt)
    #for h in highlights [
      - #h
    ]
  ]

  v(8pt)
  body
}
