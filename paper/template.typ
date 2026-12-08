// Editorial Research Proposal Template for Typst 0.15
// Designed for crisp two-column academic typography, booktabs tables, and vector schematics.

#let c-ink = rgb("#0f172a")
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
#let font-sans = ("New Computer Modern Sans", "Liberation Sans")
#let font-mono = ("DejaVu Sans Mono", "Liberation Mono")

#let pill(body, fill: c-teal-bg, stroke-color: c-teal, text-color: c-teal) = box(
  baseline: 15%,
  inset: (x: 4.5pt, y: 1.8pt),
  radius: 2.5pt,
  fill: fill,
  stroke: 0.5pt + stroke-color.transparentize(45%),
  text(font: font-sans, size: 7.2pt, weight: "bold", fill: text-color, tracking: 0.2pt, body),
)

#let callout(title: none, accent: c-teal, bg: c-surface, body) = block(
  width: 100%,
  breakable: false,
  inset: (left: 8.5pt, right: 8pt, top: 6.5pt, bottom: 6.5pt),
  radius: (right: 3pt),
  fill: bg,
  stroke: (left: 2.4pt + accent, rest: 0.4pt + accent.transparentize(70%)),
  above: 8pt,
  below: 8pt,
  [
    #if title != none [
      #text(font: font-sans, size: 8.2pt, weight: "bold", fill: accent)[#title]
      #v(2.5pt)
    ]
    #set text(size: 8.6pt, fill: c-ink)
    #body
  ],
)

#let hypothesis(num, title, body) = callout(
  title: [Hypothesis #num — #title],
  accent: c-teal,
  bg: c-teal-bg,
  body,
)

#let deadfish-box(title, body) = callout(
  title: [Dead-Fish Falsification Gate — #title],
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
  abstract: [],
  highlights: (),
  body,
) = {
  set document(title: "Elastic-Depth Looped Transformers — Research Proposal")
  set page(
    paper: "us-letter",
    margin: (top: 0.78in, bottom: 0.76in, x: 0.68in),
    columns: 2,
    header: context {
      if counter(page).get().first() > 1 {
        set text(font: font-sans, size: 7.5pt, fill: c-subtle)
        grid(
          columns: (1fr, auto),
          align: (left, right),
          smallcaps[Elastic-Depth Post-Training & Contrastive Heads for Looped Transformers],
          [#venue],
        )
        v(-4pt)
        line(length: 100%, stroke: 0.4pt + c-rule)
      }
    },
    footer: context {
      line(length: 100%, stroke: 0.4pt + c-rule)
      v(2pt)
      set text(font: font-sans, size: 7.5pt, fill: c-subtle)
      grid(
        columns: (1fr, auto, 1fr),
        align: (left, center, right),
        [Loopwork Research Proposal],
        [Page #counter(page).display("1 of 1", both: true)],
        [#date],
      )
    },
  )

  set columns(gutter: 0.24in)
  set text(font: font-serif, size: 9.4pt, fill: c-ink, lang: "en")
  set par(justify: true, leading: 0.56em, spacing: 0.78em)

  // Headings
  set heading(numbering: "1.1")
  show heading.where(level: 1): it => block(above: 12pt, below: 6pt, sticky: true)[
    #set text(font: font-sans, size: 10.8pt, weight: "bold", fill: c-ink)
    #if it.numbering != none [
      #text(fill: c-teal)[#counter(heading).display()]
      #h(4pt)
    ]
    #smallcaps(it.body)
    #v(-4pt)
    #line(length: 100%, stroke: 0.6pt + c-rule)
  ]
  show heading.where(level: 2): it => block(above: 9pt, below: 4.5pt, sticky: true)[
    #set text(font: font-sans, size: 9.5pt, weight: "bold", fill: c-ink)
    #if it.numbering != none [
      #text(fill: c-muted)[#counter(heading).display()]
      #h(3.5pt)
    ]
    #it.body
  ]
  show heading.where(level: 3): it => block(above: 7pt, below: 3pt, sticky: true)[
    #set text(font: font-sans, size: 8.9pt, weight: "bold", fill: c-muted)
    #it.body
  ]

  // Code, figures, tables, links
  show raw: set text(font: font-mono, size: 8.0pt)
  show raw.where(block: true): block.with(
    width: 100%,
    fill: c-surface,
    stroke: 0.4pt + c-rule,
    radius: 3pt,
    inset: 6.5pt,
  )
  show link: set text(fill: c-indigo)
  show figure.caption: it => block(inset: (x: 2pt, top: 2pt))[
    #set text(size: 8.2pt, fill: c-muted)
    #set par(justify: true, leading: 0.5em)
    #text(font: font-sans, weight: "bold", fill: c-ink)[#it.supplement #context it.counter.display()#it.separator]#it.body
  ]

  // Full-width masthead + abstract on page 1
  place(
    top,
    scope: "parent",
    float: true,
    clearance: 12pt,
    block(width: 100%)[
      // Top metadata banner
      #grid(
        columns: (1fr, auto),
        align: (left + horizon, right + horizon),
        stack(
          dir: ltr,
          spacing: 5pt,
          ..tracks.map(t => pill(t.at(0), fill: t.at(1), stroke-color: t.at(2), text-color: t.at(2))),
        ),
        text(font: font-sans, size: 8pt, weight: "medium", fill: c-muted)[#venue · #date],
      )
      #v(6pt)
      #line(length: 100%, stroke: 1.2pt + c-ink)
      #v(7pt)

      // Title & subtitle
      #text(font: font-serif, size: 17.5pt, weight: "bold", fill: c-ink)[#title]
      #if subtitle != none [
        #v(3pt)
        #text(font: font-sans, size: 10.2pt, fill: c-muted)[#subtitle]
      ]
      #v(7pt)

      // Authors row
      #grid(
        columns: authors.map(_ => 1fr),
        gutter: 10pt,
        ..authors.map(a => [
          #text(font: font-sans, size: 9.2pt, weight: "bold", fill: c-ink)[#a.name] \
          #text(font: font-sans, size: 7.9pt, fill: c-muted)[#a.affiliation]
        ])
      )
      #v(7pt)
      #line(length: 100%, stroke: 0.5pt + c-rule)
      #v(7pt)

      // Structured Abstract + Executive Highlights box
      #block(
        width: 100%,
        fill: c-surface,
        stroke: 0.6pt + c-rule,
        radius: 3.5pt,
        inset: (x: 11pt, y: 9pt),
      )[
        #grid(
          columns: (1.55fr, 1fr),
          column-gutter: 14pt,
          [
            #text(font: font-sans, size: 8.2pt, weight: "bold", fill: c-teal, tracking: 0.5pt)[ABSTRACT]
            #v(3pt)
            #set text(size: 8.7pt)
            #set par(leading: 0.52em)
            #abstract
          ],
          [
            #text(font: font-sans, size: 8.2pt, weight: "bold", fill: c-verm, tracking: 0.5pt)[KEY CONTRIBUTIONS & PILOT FINDINGS]
            #v(3pt)
            #set text(size: 8.3pt)
            #set list(marker: text(fill: c-verm)[▸], indent: 0pt, body-indent: 4pt, spacing: 4.5pt)
            #for h in highlights [
              - #h
            ]
          ],
        )
      ]
    ],
  )

  body
}
