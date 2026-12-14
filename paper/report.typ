// Not Organic Research · Loopwork edition. The original proposal still uses template.typ.
#let c-ink = rgb("#103e31")
#let c-body = rgb("#162a25")
#let c-muted = rgb("#405b55")
#let c-subtle = rgb("#506e66")
#let c-rule = rgb("#cadad3")
#let c-surface = rgb("#f0f5f2")
#let c-teal = rgb("#0b7450")
#let c-teal-bg = rgb("#e4f5e9")
#let c-verm = rgb("#a94124")
#let c-verm-bg = rgb("#fbece4")
#let c-indigo = rgb("#285398")
#let c-indigo-bg = rgb("#eaf0fc")
#let font-sans = "Source Sans 3"
#let font-mono = "DejaVu Sans Mono"
#let palette = (c-teal, c-indigo, c-verm, rgb("#6e447c"), rgb("#006a70"))
#let padded(n) = if n < 10 { "0" + str(n) } else { str(n) }
#let stamp(body, c: c-teal, size: 7.6pt) = text(font: font-mono, size: size, weight: 700, tracking: 0.04em, fill: c, upper(body))
#let ui(body, size: 10pt, weight: 600, color: c-ink) = text(font: font-sans, size: size, weight: weight, fill: color, body)
#let hairline = line(length: 100%, stroke: 0.55pt + c-rule)

// Four lobes for the four depth settings. Painter's order gives the strand its crossings.
#let knot(w) = {
  let steps = 320
  let point(i) = {
    let t = i * 2 * calc.pi / steps
    let angle = 3*t + 0.26
    let radius = 0.70 + 0.25 * calc.cos(4*t)
    let y = radius * calc.sin(angle)
    let z = 0.36 * calc.sin(4*t)
    ((0.5 + 0.45*radius*calc.cos(angle))*w, (0.5 + 0.45*(0.88*y - 0.47*z))*w, 0.47*y + 0.88*z)
  }
  let points = range(steps + 1).map(point)
  box(width: w, height: w)[
    #for i in range(steps).sorted(key: i => points.at(i).last()) {
      let (x, y, z) = points.at(i)
      let (u, v, _) = points.at(i+1)
      let hue = if z > 0 { c-ink.lighten(z*55%) } else { c-ink.darken(-z*45%) }
      for (r, c) in ((0.088, hue), (0.043, hue.lighten(16%)), (0.013, hue.lighten(27%))) {
        place(top+left, line(start: (x,y), end: (u,v), stroke: (paint: c, thickness: r*w, cap: "round")))
      }
    }
  ]
}

#let callout(title: none, accent: c-teal, bg: c-surface, body) = block(
  width: 100%, breakable: false, above: 10pt, below: 10pt, fill: bg, radius: (right: 4pt),
  stroke: (left: 2.2pt + accent), inset: (x: 12pt, y: 10pt),
)[
  #set text(size: 10.4pt)
  #set par(leading: 0.47em, spacing: 0.64em, justify: false)
  #if title != none [#ui(title, size: 11.3pt, weight: 700, color: accent) #v(2pt)]
  #body
]

#let finding(stat, label, body) = block(
  width: 100%, breakable: false, above: 10pt, below: 10pt, fill: c-teal-bg,
  radius: (right: 4pt), stroke: (left: 2.2pt + c-ink), inset: (x: 12pt, y: 9pt),
  grid(columns: (auto, 1fr), column-gutter: 14pt, align: horizon,
    stack(dir: ttb, spacing: 4pt,
      ui(stat, size: 23pt, weight: 700),
      stamp(label, size: 7pt),
    ),
    [#set text(size: 10.3pt)
     #set par(leading: 0.45em, justify: false)
     #body],
  ),
)

#let chapter() = {
  let p = here().page()
  let i = query(heading.where(level: 1, outlined: true)).filter(h => h.location().page() <= p).len()
  if i < 3 {0} else if i < 5 {1} else if i < 7 {2} else if i < 10 {3} else {4}
}

#let report(body) = {
  set page(paper: "us-letter", margin: (x: 60pt, top: 64pt, bottom: 56pt),
    header-ascent: 16pt, footer-descent: 14pt,
    header: context {
      let i = chapter()
      let color = palette.at(i)
      let label = ("Decision models", "Dialogue training", "Decision training", "Routing and live play", "Appendices").at(i)
      block(width: 100%)[
        #grid(columns: (18pt, 1fr, auto), gutter: 7pt, align: horizon,
          image("../space/assets/brand/notorganic-knot.png", width: 17pt, alt: "Not Organic"),
          link("https://research.notorganic.info/")[
            #ui([Not Organic], size: 11.4pt, weight: 700)#h(6pt)#ui([Research], size: 10.7pt, weight: 400, color: c-muted)
          ],
          stamp(if here().page()==1 [Loopwork  /  December 2026] else [#label], c: color),
        )
        #v(4.5pt)
        #grid(columns: (36pt, 1fr), line(length: 100%, stroke: 1.9pt+color), hairline)
      ]
    },
    footer: context {
      let i = chapter()
      let p = here().page()
      block(width: 100%)[
        #hairline
        #v(4pt)
        #grid(columns: (auto, 1fr, auto, auto), gutter: 13pt, align: horizon,
          grid(columns: (10pt,)*5, column-gutter: 2pt, ..range(5).map(j =>
            box(width: 10pt, height: 3.3pt, fill: if i == j or p == 1 { palette.at(j) } else { c-rule }))),
          ui([Looping, Fast and Slow], size: 9pt, color: c-muted),
          if p > 1 { link(<cover>, ui([↑  Overview], size: 9pt, color: c-teal)) },
          stamp([#padded(p) / #padded(counter(page).final().first())], c: c-ink),
        )
      ]
    },
  )
  set text(font: "Libertinus Serif", size: 11pt, fill: c-body, lang: "en", region: "CA")
  set par(leading: 0.5em, spacing: 0.82em, justify: false)
  set list(indent: 5pt, body-indent: 5pt, spacing: 0.6em)
  set enum(indent: 5pt, body-indent: 5pt, spacing: 0.6em)
  set heading(numbering: "1.1")
  show heading.where(level: 1): it => block(above: 18pt, below: 9pt, sticky: true)[
    #set par(leading: 0.26em)
    #if it.numbering != none [
      #context stamp(if chapter() == 4 [Appendix #counter(heading).display()] else [Section #counter(heading).display()], c: palette.at(chapter()))
      #v(5pt)
    ]
    #text(font: font-sans, size: 20pt, weight: 700, tracking: -0.016em, fill: c-ink, it.body)
  ]
  show heading.where(level: 2): it => block(above: 13pt, below: 6pt, sticky: true)[
    #if it.numbering != none [#ui(context counter(heading).display(), size: 11pt, color: c-teal) #h(4pt)]
    #ui(it.body, size: 13.5pt, weight: 700)
  ]
  show heading.where(level: 3): it => block(above: 10pt, below: 5pt, sticky: true, ui(it.body, size: 12pt, weight: 700))
  show raw: set text(font: font-mono, size: 8.4pt)
  show raw.where(block: true): block.with(width: 100%, fill: c-surface, radius: 4pt, inset: 8pt)
  show strong: set text(fill: c-ink)
  show link: set text(fill: c-teal)
  show cite: set text(fill: c-teal)
  show figure.caption: it => block(inset: (x: 3pt, top: 3pt))[
    #set text(font: font-sans, size: 9.3pt, fill: c-muted)
    #set par(leading: 0.35em)
    #ui([#it.supplement #context it.counter.display()#it.separator], size: 9.3pt, weight: 700)#it.body
  ]
  body
}
