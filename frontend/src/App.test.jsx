import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'

import App, { TensionChart } from './App'
import { COPY } from './i18n'

const FORBIDDEN_GLYPHS = ['✓', '✔', '✅', '√', '✗', '✘', '❌', '×']

describe('Moirai Editorial Studio UI', () => {
  it('maintains parity between English and Chinese i18n keys with zero forbidden glyphs', () => {
    const enKeys = Object.keys(COPY.en).sort()
    const zhKeys = Object.keys(COPY.zh).sort()
    expect(zhKeys).toEqual(enKeys)

    const serialized = JSON.stringify(COPY)
    for (const glyph of FORBIDDEN_GLYPHS) {
      expect(serialized).not.toContain(glyph)
    }
  })

  it('renders TensionChart SVG polyline cleanly', () => {
    const sampleChapters = [
      { chapter_num: 1, target_tension: 0.46, achieved_tension: 0.48 },
      { chapter_num: 2, target_tension: 0.68, achieved_tension: 0.71 },
      { chapter_num: 3, target_tension: 0.84, achieved_tension: 0.82 },
    ]
    const svg = renderToStaticMarkup(<TensionChart chapters={sampleChapters} lang="en" />)
    expect(svg).toContain('<svg')
    expect(svg).toContain('<polyline')
    expect(svg).toContain('Ch.1')
    expect(svg).toContain('Ch.3')
  })

  it('renders App masthead and navigation tabs without badges or forbidden symbols', () => {
    const html = renderToStaticMarkup(<App />)
    expect(html).toContain('MOIRAI')
    expect(html).toContain('tab-btn-manuscript')
    expect(html).toContain('tab-btn-epistemic')
    expect(html).toContain('tab-btn-mnemosyne')
    expect(html).toContain('tab-btn-lachesis')
    expect(html).not.toContain('badge')
    for (const glyph of FORBIDDEN_GLYPHS) {
      expect(html).not.toContain(glyph)
    }
  })
})
