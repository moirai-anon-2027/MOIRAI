import { useEffect, useMemo, useState } from 'react'
import {
  bootstrapNovel,
  fetchEpistemicAt,
  fetchHealth,
  fetchNovelDetail,
  fetchNovels,
  fetchWorldStateAt,
  getExportUrl,
  writeNextChapter,
} from './api'
import { COPY } from './i18n'
import './App.css'

export function TensionChart({ chapters, lang }) {
  if (!chapters || chapters.length === 0) return null
  const width = 680
  const height = 165
  const padX = 48
  const padY = 24
  const plotW = width - padX * 2
  const plotH = height - padY * 2

  const xFor = (idx) =>
    chapters.length === 1 ? width / 2 : padX + (idx / (chapters.length - 1)) * plotW
  const yFor = (val) => padY + (1 - Math.max(0, Math.min(1, val))) * plotH

  const targetPts = chapters.map((c, i) => `${xFor(i)},${yFor(c.target_tension)}`).join(' ')
  const actualPts = chapters.map((c, i) => `${xFor(i)},${yFor(c.achieved_tension)}`).join(' ')

  return (
    <svg
      className="tension-svg"
      viewBox={`0 0 ${width} ${height}`}
      role="img"
      aria-label="Narrative tension trajectory"
    >
      {[0.25, 0.5, 0.75, 1.0].map((tick) => (
        <g key={tick}>
          <line
            x1={padX}
            x2={width - padX}
            y1={yFor(tick)}
            y2={yFor(tick)}
            stroke="var(--hairline)"
            strokeDasharray="3 3"
          />
          <text
            x={padX - 8}
            y={yFor(tick) + 4}
            textAnchor="end"
            fontSize="10"
            fill="var(--ink-muted)"
            fontFamily="var(--font-mono)"
          >
            {tick.toFixed(2)}
          </text>
        </g>
      ))}
      <polyline
        fill="none"
        stroke="var(--ink-muted)"
        strokeWidth="1.75"
        strokeDasharray="5 4"
        points={targetPts}
      />
      <polyline
        fill="none"
        stroke="var(--accent-vermilion)"
        strokeWidth="2.4"
        points={actualPts}
      />
      {chapters.map((c, i) => (
        <g key={c.chapter_num}>
          <circle
            cx={xFor(i)}
            cy={yFor(c.achieved_tension)}
            r="4"
            fill="var(--accent-vermilion)"
          />
          <text
            x={xFor(i)}
            y={height - 5}
            textAnchor="middle"
            fontSize="10"
            fill="var(--ink-secondary)"
            fontFamily="var(--font-mono)"
          >
            {lang === 'zh' ? `第${c.chapter_num}章` : `Ch.${c.chapter_num}`}
          </text>
        </g>
      ))}
    </svg>
  )
}

export default function App() {
  const [uiLang, setUiLang] = useState('en')
  const [theme, setTheme] = useState('light')
  const [health, setHealth] = useState(null)
  const [novels, setNovels] = useState([])
  const [activeNovelId, setActiveNovelId] = useState('')
  const [detail, setDetail] = useState(null)
  const [selectedChapterNum, setSelectedChapterNum] = useState(1)
  const [activeTab, setActiveTab] = useState('manuscript')
  const [proseView, setProseView] = useState('final')

  const [scrubberChapter, setScrubberChapter] = useState(1)
  const [epistemicSnap, setEpistemicSnap] = useState(null)
  const [worldSnap, setWorldSnap] = useState(null)

  const [showComposer, setShowComposer] = useState(false)
  const [seedPremise, setSeedPremise] = useState('')
  const [seedGenre, setSeedGenre] = useState('Speculative Mystery')
  const [seedLang, setSeedLang] = useState('en')
  const [busy, setBusy] = useState(false)
  const [errorMsg, setErrorMsg] = useState('')

  const t = COPY[uiLang] || COPY.en

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme)
  }, [theme])

  useEffect(() => {
    let cancelled = false
    async function init() {
      try {
        const [h, listResp] = await Promise.all([fetchHealth(), fetchNovels()])
        if (cancelled) return
        setHealth(h)
        const items = listResp.novels || []
        setNovels(items)
        if (items.length > 0) {
          setActiveNovelId(items[0].id)
        }
      } catch (err) {
        if (!cancelled) setErrorMsg(err.message)
      }
    }
    init()
    return () => {
      cancelled = true
    }
  }, [])

  useEffect(() => {
    if (!activeNovelId) return
    let cancelled = false
    async function loadProject() {
      setErrorMsg('')
      try {
        const d = await fetchNovelDetail(activeNovelId)
        if (cancelled) return
        setDetail(d)
        const chCount = d.project?.chapters?.length || 0
        const defaultCh = chCount >= 1 ? 1 : 0
        setSelectedChapterNum(defaultCh || 1)
        setScrubberChapter(chCount)
        setEpistemicSnap(d.latest_epistemic)
        setWorldSnap(d.latest_world_state)
        setProseView('final')
      } catch (err) {
        if (!cancelled) setErrorMsg(err.message)
      }
    }
    loadProject()
    return () => {
      cancelled = true
    }
  }, [activeNovelId])

  useEffect(() => {
    if (!activeNovelId || detail === null) return
    let cancelled = false
    async function syncTimeTravel() {
      try {
        const [ep, st] = await Promise.all([
          fetchEpistemicAt(activeNovelId, scrubberChapter),
          fetchWorldStateAt(activeNovelId, scrubberChapter),
        ])
        if (cancelled) return
        setEpistemicSnap(ep)
        setWorldSnap(st)
      } catch {
        // Keep last valid snapshot if transient query fails
      }
    }
    syncTimeTravel()
    return () => {
      cancelled = true
    }
  }, [activeNovelId, scrubberChapter, detail])

  const project = detail?.project
  const chapters = project?.chapters || []
  const activeChapter = useMemo(
    () => chapters.find((c) => c.chapter_num === selectedChapterNum) || chapters[0] || null,
    [chapters, selectedChapterNum],
  )

  const charNameMap = useMemo(() => {
    const map = {}
    for (const c of project?.characters || []) map[c.id] = c.name
    return map
  }, [project])

  const locNameMap = useMemo(() => {
    const map = {}
    for (const l of project?.locations || []) map[l.id] = l.name
    return map
  }, [project])

  const hasSurgicalDiff = Boolean(
    activeChapter &&
      ((activeChapter.audit_findings && activeChapter.audit_findings.length > 0) ||
        (activeChapter.initial_draft &&
          activeChapter.initial_draft.trim() !== activeChapter.final_prose.trim())),
  )

  const winningBranch = useMemo(() => {
    if (!activeChapter?.candidate_branches?.length) return null
    return (
      activeChapter.candidate_branches.find((b) => b.selected) ||
      activeChapter.candidate_branches[0]
    )
  }, [activeChapter])

  async function handleBootstrap(e) {
    e.preventDefault()
    if (!seedPremise.trim()) return
    setBusy(true)
    setErrorMsg('')
    try {
      const resp = await bootstrapNovel({
        premise: seedPremise.trim(),
        language: seedLang,
        genre: seedGenre.trim() || 'Speculative Mystery',
        planned_chapters: 4,
      })
      const listResp = await fetchNovels()
      setNovels(listResp.novels || [])
      setActiveNovelId(resp.project.id)
      setShowComposer(false)
      setSeedPremise('')
    } catch (err) {
      setErrorMsg(err.message)
    } finally {
      setBusy(false)
    }
  }

  async function handleWriteNext() {
    if (!project) return
    setBusy(true)
    setErrorMsg('')
    try {
      const resp = await writeNextChapter(project.id, {})
      const [listResp, d] = await Promise.all([fetchNovels(), fetchNovelDetail(resp.novel_id)])
      setNovels(listResp.novels || [])
      setDetail(d)
      setSelectedChapterNum(resp.chapter.chapter_num)
      setScrubberChapter(resp.chapter.chapter_num)
    } catch (err) {
      setErrorMsg(err.message)
    } finally {
      setBusy(false)
    }
  }

  const splitParagraphs = (text) =>
    (text || '')
      .split(/\n\s*\n/)
      .map((p) => p.trim())
      .filter(Boolean)

  return (
    <div className="studio-shell">
      <header className="masthead">
        <div className="masthead-brand">
          <h1 className="brand-title" id="studio-brand-heading">
            MOIRAI
          </h1>
          <span className="brand-subtitle">{t.subtitle}</span>
        </div>

        <div className="masthead-controls">
          <div className="ledger-readout" id="ledger-readout-status">
            <span>{health?.mode === 'demo' ? t.modeDemo : t.modeLive}</span>
            {' · '}
            <strong>
              {detail?.verification?.merkle_chain_intact !== false
                ? t.chainVerified
                : t.chainDrift}
            </strong>
          </div>

          {project && (
            <a
              id="export-manuscript-link"
              className="text-action-btn"
              href={getExportUrl(project.id)}
              download={`${project.id}.md`}
            >
              {t.exportMd}
            </a>
          )}

          <button
            id="toggle-composer-btn"
            type="button"
            className="text-action-btn primary"
            onClick={() => setShowComposer((prev) => !prev)}
          >
            {showComposer ? t.hideComposer : t.newChronicle}
          </button>

          <div className="segmented-switch" role="group" aria-label="Interface language">
            <button
              id="lang-switch-en"
              type="button"
              className={uiLang === 'en' ? 'active' : ''}
              onClick={() => setUiLang('en')}
            >
              EN
            </button>
            <button
              id="lang-switch-zh"
              type="button"
              className={uiLang === 'zh' ? 'active' : ''}
              onClick={() => setUiLang('zh')}
            >
              中文
            </button>
          </div>

          <div className="segmented-switch" role="group" aria-label="Color theme">
            <button
              id="theme-switch-light"
              type="button"
              className={theme === 'light' ? 'active' : ''}
              onClick={() => setTheme('light')}
            >
              {t.themeLight}
            </button>
            <button
              id="theme-switch-dark"
              type="button"
              className={theme === 'dark' ? 'active' : ''}
              onClick={() => setTheme('dark')}
            >
              {t.themeDark}
            </button>
          </div>
        </div>
      </header>

      <div className="workbench-grid">
        <aside className="folio-rail">
          <section>
            <h2 className="rail-section-label">{t.folioHeading}</h2>
            <div className="folio-list">
              {novels.map((item) => (
                <button
                  key={item.id}
                  id={`folio-select-${item.id}`}
                  type="button"
                  className={`folio-item ${item.id === activeNovelId ? 'active' : ''}`}
                  onClick={() => setActiveNovelId(item.id)}
                >
                  <div className="folio-item-top">
                    <span className="folio-item-title">{item.title}</span>
                    <span className="folio-item-lang">{item.language.toUpperCase()}</span>
                  </div>
                  <div className="folio-item-meta">
                    {item.chapters_written}/{item.planned_chapters} ch · {item.total_length_units}{' '}
                    {item.language === 'zh' ? t.lengthChars : t.lengthWords} · {item.head_merkle.slice(0, 8)}
                  </div>
                </button>
              ))}
            </div>
          </section>

          {project && (
            <section>
              <h2 className="rail-section-label">{t.chaptersHeading}</h2>
              <div className="chapter-nav-list">
                {chapters.map((ch) => (
                  <button
                    key={ch.chapter_num}
                    id={`chapter-select-${ch.chapter_num}`}
                    type="button"
                    className={`chapter-nav-btn ${
                      ch.chapter_num === activeChapter?.chapter_num ? 'active' : ''
                    }`}
                    onClick={() => {
                      setSelectedChapterNum(ch.chapter_num)
                      setScrubberChapter(ch.chapter_num)
                    }}
                  >
                    <div className="chapter-nav-num">
                      <span>CH.{String(ch.chapter_num).padStart(2, '0')}</span>
                      {ch.audit_findings?.length > 0 && (
                        <span className="chapter-repair-tag">
                          REPAIRED ({ch.audit_rounds}R)
                        </span>
                      )}
                    </div>
                    <div className="chapter-nav-title">{ch.title}</div>
                    <div className="chapter-nav-sub">
                      POV: {charNameMap[ch.pov_character] || ch.pov_character} · T={ch.achieved_tension.toFixed(2)}
                    </div>
                  </button>
                ))}
              </div>

              {health?.mode !== 'demo' && (
                <div style={{ marginTop: '0.85rem' }}>
                  <button
                    id="weave-next-chapter-btn"
                    type="button"
                    className="text-action-btn primary"
                    style={{ width: '100%' }}
                    disabled={busy}
                    onClick={handleWriteNext}
                  >
                    {busy ? t.weavingBusy : t.writeNextBtn}
                  </button>
                </div>
              )}
            </section>
          )}

          {project && (
            <section>
              <h2 className="rail-section-label">{t.storyBibleHeading}</h2>
              <dl className="bible-summary-dl">
                <div className="bible-summary-row">
                  <dt>{t.charactersLabel}</dt>
                  <dd>{project.characters.map((c) => `${c.name} (${c.role})`).join(' · ')}</dd>
                </div>
                <div className="bible-summary-row">
                  <dt>{t.locationsLabel}</dt>
                  <dd>{project.locations.map((l) => l.name).join(' · ')}</dd>
                </div>
                <div className="bible-summary-row">
                  <dt>{t.rulesLabel}</dt>
                  <dd>{project.world_rules.map((r) => r.domain).join(' · ')}</dd>
                </div>
              </dl>
            </section>
          )}
        </aside>

        <main className="editorial-stage">
          {showComposer && (
            <section className="composer-drawer">
              <h2>{t.bootstrapTitle}</h2>
              <form className="composer-form" onSubmit={handleBootstrap}>
                <textarea
                  id="composer-premise-input"
                  className="composer-textarea"
                  placeholder={t.premisePlaceholder}
                  value={seedPremise}
                  onChange={(e) => setSeedPremise(e.target.value)}
                />
                <input
                  id="composer-genre-input"
                  className="composer-input"
                  value={seedGenre}
                  placeholder={t.genrePlaceholder}
                  onChange={(e) => setSeedGenre(e.target.value)}
                />
                <select
                  id="composer-lang-select"
                  className="composer-input"
                  value={seedLang}
                  onChange={(e) => setSeedLang(e.target.value)}
                >
                  <option value="en">English</option>
                  <option value="zh">简体中文</option>
                </select>
                <button
                  id="composer-submit-btn"
                  type="submit"
                  className="text-action-btn primary"
                  disabled={busy || health?.mode === 'demo'}
                >
                  {t.startBootstrapBtn}
                </button>
              </form>
              {health?.mode === 'demo' && <div className="demo-banner-note">{t.demoNotice}</div>}
            </section>
          )}

          <nav className="stage-tabs" aria-label="Studio inspection views">
            <button
              id="tab-btn-manuscript"
              type="button"
              className={`stage-tab ${activeTab === 'manuscript' ? 'active' : ''}`}
              onClick={() => setActiveTab('manuscript')}
            >
              {t.tabManuscript}
            </button>
            <button
              id="tab-btn-epistemic"
              type="button"
              className={`stage-tab ${activeTab === 'epistemic' ? 'active' : ''}`}
              onClick={() => setActiveTab('epistemic')}
            >
              {t.tabEpistemic}
            </button>
            <button
              id="tab-btn-mnemosyne"
              type="button"
              className={`stage-tab ${activeTab === 'mnemosyne' ? 'active' : ''}`}
              onClick={() => setActiveTab('mnemosyne')}
            >
              {t.tabMnemosyne}
            </button>
            <button
              id="tab-btn-lachesis"
              type="button"
              className={`stage-tab ${activeTab === 'lachesis' ? 'active' : ''}`}
              onClick={() => setActiveTab('lachesis')}
            >
              {t.tabLachesis}
            </button>
          </nav>

          <div className="stage-body">
            {errorMsg && <div className="error-banner">{errorMsg}</div>}

            {activeTab === 'manuscript' && activeChapter && (
              <article className="manuscript-folio">
                <header className="manuscript-header">
                  <div className="chapter-kicker">
                    {project.title} · CH.{String(activeChapter.chapter_num).padStart(2, '0')} ·{' '}
                    {activeChapter.arc_phase}
                  </div>
                  <h2 className="chapter-main-title">{activeChapter.title}</h2>
                  {activeChapter.synopsis && (
                    <p className="chapter-synopsis">{activeChapter.synopsis}</p>
                  )}

                  <div className="telemetry-strip">
                    <div className="telemetry-cell">
                      <span>{t.povLabel}</span>
                      <strong>
                        {charNameMap[activeChapter.pov_character] || activeChapter.pov_character}
                      </strong>
                    </div>
                    <div className="telemetry-cell">
                      <span>{t.locationLabel}</span>
                      <strong>
                        {locNameMap[activeChapter.location_id] || activeChapter.location_id}
                      </strong>
                    </div>
                    <div className="telemetry-cell">
                      <span>{t.tensionLabel}</span>
                      <strong>
                        {activeChapter.achieved_tension.toFixed(2)} /{' '}
                        {activeChapter.target_tension.toFixed(2)}
                      </strong>
                    </div>
                    <div className="telemetry-cell">
                      <span>{t.burstinessLabel}</span>
                      <strong>
                        {activeChapter.style_metrics?.sentence_length_cv?.toFixed(2) || '0.00'} (
                        {activeChapter.style_metrics?.length_units || 0}{' '}
                        {project.language === 'zh' ? t.lengthChars : t.lengthWords})
                      </strong>
                    </div>
                    <div className="telemetry-cell">
                      <span>{t.dialogueLabel}</span>
                      <strong>
                        {Math.round((activeChapter.style_metrics?.dialogue_ratio || 0) * 100)}%
                      </strong>
                    </div>
                    <div className="telemetry-cell">
                      <span>{t.merkleLabel}</span>
                      <strong>{activeChapter.merkle_hash.slice(0, 14)}</strong>
                    </div>
                  </div>
                </header>

                {hasSurgicalDiff && (
                  <div className="manuscript-mode-bar">
                    <div className="segmented-switch">
                      <button
                        id="prose-view-final"
                        type="button"
                        className={proseView === 'final' ? 'active' : ''}
                        onClick={() => setProseView('final')}
                      >
                        {t.viewFinalProse}
                      </button>
                      <button
                        id="prose-view-diff"
                        type="button"
                        className={proseView === 'diff' ? 'active' : ''}
                        onClick={() => setProseView('diff')}
                      >
                        {t.viewSurgicalDiff} ({activeChapter.audit_findings.length})
                      </button>
                    </div>
                  </div>
                )}

                {proseView === 'diff' && hasSurgicalDiff ? (
                  <div>
                    <div className="intercept-ledger">
                      <h3>{t.interceptedTitle}</h3>
                      {activeChapter.audit_findings.map((f) => (
                        <div key={f.finding_id} className="finding-row">
                          <div className="finding-meta">
                            [{f.category.toUpperCase()} · {f.severity.toUpperCase()} ·{' '}
                            {f.resolved ? 'RESOLVED IN ROUND 2' : 'OPEN'}] {f.title}
                          </div>
                          {f.evidence_excerpt && (
                            <div className="finding-excerpt">{f.evidence_excerpt}</div>
                          )}
                          <div>{f.surgical_directive}</div>
                        </div>
                      ))}
                    </div>

                    <div className="diff-columns">
                      <div className="diff-pane intercepted">
                        <div className="diff-pane-header">{t.round1DraftLabel}</div>
                        <div className="diff-pane-text">
                          {splitParagraphs(activeChapter.initial_draft).map((p, idx) => (
                            <p key={idx}>{p}</p>
                          ))}
                        </div>
                      </div>
                      <div className="diff-pane repaired">
                        <div className="diff-pane-header">{t.repairedProseLabel}</div>
                        <div className="diff-pane-text">
                          {splitParagraphs(activeChapter.final_prose).map((p, idx) => (
                            <p key={idx}>{p}</p>
                          ))}
                        </div>
                      </div>
                    </div>
                  </div>
                ) : (
                  <div
                    className={`manuscript-prose ${
                      project.language === 'zh' ? 'lang-zh' : 'lang-en'
                    }`}
                  >
                    {splitParagraphs(activeChapter.final_prose).map((para, idx) => (
                      <p key={idx}>{para}</p>
                    ))}
                  </div>
                )}

                {winningBranch?.scene_beats?.length > 0 && (
                  <section className="beats-section">
                    <h3 className="section-mono-title">{t.sceneBeatsHeading}</h3>
                    <div className="beats-table">
                      {winningBranch.scene_beats.map((beat) => (
                        <div key={beat.beat_index} className="beat-folio-card">
                          <div className="beat-index">BEAT 0{beat.beat_index}</div>
                          <div className="beat-heading">{beat.heading}</div>
                          <p className="beat-detail">{beat.action}</p>
                          {beat.sensory_anchor && (
                            <p className="beat-detail">
                              <strong>Anchor:</strong> {beat.sensory_anchor}
                            </p>
                          )}
                        </div>
                      ))}
                    </div>
                  </section>
                )}
              </article>
            )}

            {activeTab === 'epistemic' && epistemicSnap && (
              <div>
                <section className="panel-sheet">
                  <div className="scrubber-bar">
                    <div>
                      <div className="section-mono-title" style={{ marginBottom: '0.2rem' }}>
                        {t.epistemicScrubberLabel}
                      </div>
                      <strong>
                        {scrubberChapter === 0
                          ? t.genesisLabel
                          : `${t.chapterPrefix} ${scrubberChapter}`}
                      </strong>
                    </div>
                    <div className="chapter-step-buttons">
                      <button
                        id="scrubber-ch-0"
                        type="button"
                        className={`step-btn ${scrubberChapter === 0 ? 'active' : ''}`}
                        onClick={() => setScrubberChapter(0)}
                      >
                        Ch.0
                      </button>
                      {chapters.map((ch) => (
                        <button
                          key={ch.chapter_num}
                          id={`scrubber-ch-${ch.chapter_num}`}
                          type="button"
                          className={`step-btn ${
                            scrubberChapter === ch.chapter_num ? 'active' : ''
                          }`}
                          onClick={() => setScrubberChapter(ch.chapter_num)}
                        >
                          Ch.{ch.chapter_num}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="ledger-table-wrap">
                    <table className="ledger-table">
                      <thead>
                        <tr>
                          <th>{t.matrixFactCol}</th>
                          {epistemicSnap.rows.map((r) => (
                            <th key={r.character_id}>
                              {r.character_name}
                              <br />
                              <span style={{ color: 'var(--ink-muted)' }}>{r.role}</span>
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {epistemicSnap.facts.map((fact) => (
                          <tr key={fact.fact_id}>
                            <td>
                              <strong>{fact.title}</strong>
                              <div className="cell-note" style={{ marginTop: '0.25rem' }}>
                                {fact.ground_truth}
                              </div>
                            </td>
                            {epistemicSnap.rows.map((r) => {
                              const cell = r.cells[fact.fact_id] || { belief: 'unknown' }
                              return (
                                <td key={r.character_id}>
                                  <span className={`belief-cell-tag belief-${cell.belief}`}>
                                    {t.beliefLabels[cell.belief] || cell.belief.toUpperCase()}
                                  </span>
                                  {cell.believed_value && (
                                    <div className="cell-note">{cell.believed_value}</div>
                                  )}
                                </td>
                              )
                            })}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </section>

                <div className="two-col-panels">
                  <section className="panel-sheet">
                    <h3 className="section-mono-title">{t.ironyHeading}</h3>
                    {epistemicSnap.dramatic_irony?.length ? (
                      epistemicSnap.dramatic_irony.map((pair, idx) => (
                        <div key={idx} className="irony-entry">
                          <strong>{pair.fact_title}</strong>
                          <div className="cell-note" style={{ marginTop: '0.2rem' }}>
                            <strong>{pair.knower_name}</strong> holds ground truth while{' '}
                            <strong>{pair.unaware_name}</strong> remains{' '}
                            <span className="mono">{pair.unaware_state.toUpperCase()}</span>
                            {pair.false_belief ? ` — "${pair.false_belief}"` : '.'}
                          </div>
                        </div>
                      ))
                    ) : (
                      <p className="cell-note">{t.noIrony}</p>
                    )}
                  </section>

                  {activeChapter?.context_pack && (
                    <section className="panel-sheet">
                      <h3 className="section-mono-title">
                        {t.guardrailHeading} (CH.{activeChapter.chapter_num} · POV:{' '}
                        {charNameMap[activeChapter.pov_character] || activeChapter.pov_character})
                      </h3>
                      <div className="irony-entry">
                        <strong className="belief-witnessed">{t.authorizedFacts}</strong>
                        <div className="cell-note mono" style={{ marginTop: '0.25rem' }}>
                          {activeChapter.context_pack.authorized_fact_ids?.length
                            ? activeChapter.context_pack.authorized_fact_ids.join(', ')
                            : 'Public baseline facts only'}
                        </div>
                      </div>
                      <div className="irony-entry">
                        <strong className="belief-misbelieved">{t.maskedSecrets}</strong>
                        <div className="cell-note mono" style={{ marginTop: '0.25rem' }}>
                          {activeChapter.context_pack.masked_secret_ids?.length
                            ? activeChapter.context_pack.masked_secret_ids.join(', ')
                            : 'All secrets revealed'}
                        </div>
                      </div>
                    </section>
                  )}
                </div>
              </div>
            )}

            {activeTab === 'mnemosyne' && worldSnap && detail && (
              <div>
                <section className="panel-sheet">
                  <div className="scrubber-bar">
                    <h3 className="section-mono-title" style={{ margin: 0 }}>
                      {t.worldStateHeading} @ CH.{worldSnap.chapter} (EVENTS APPLIED:{' '}
                      {worldSnap.applied_event_count})
                    </h3>
                    <div className="chapter-step-buttons">
                      <button
                        type="button"
                        className={`step-btn ${scrubberChapter === 0 ? 'active' : ''}`}
                        onClick={() => setScrubberChapter(0)}
                      >
                        Ch.0
                      </button>
                      {chapters.map((ch) => (
                        <button
                          key={ch.chapter_num}
                          type="button"
                          className={`step-btn ${
                            scrubberChapter === ch.chapter_num ? 'active' : ''
                          }`}
                          onClick={() => setScrubberChapter(ch.chapter_num)}
                        >
                          Ch.{ch.chapter_num}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="ledger-table-wrap">
                    <table className="ledger-table">
                      <thead>
                        <tr>
                          <th>Character</th>
                          <th>Location</th>
                          <th>Status</th>
                          <th>Inventory</th>
                        </tr>
                      </thead>
                      <tbody>
                        {Object.values(worldSnap.characters || {}).map((c) => (
                          <tr key={c.id}>
                            <td>
                              <strong>{c.name}</strong>{' '}
                              <span className="mono" style={{ color: 'var(--ink-muted)' }}>
                                ({c.role})
                              </span>
                            </td>
                            <td>{locNameMap[c.location] || c.location}</td>
                            <td className="mono">{c.status}</td>
                            <td className="mono">
                              {c.inventory?.length ? c.inventory.join(', ') : 'none'}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </section>

                <section className="panel-sheet">
                  <h3 className="section-mono-title">{t.foreshadowHeading}</h3>
                  <div className="ledger-table-wrap">
                    <table className="ledger-table">
                      <thead>
                        <tr>
                          <th>Hook</th>
                          <th>Status</th>
                          <th>{t.windowLabel}</th>
                          <th>{t.urgencyLabel}</th>
                          <th>Planted Evidence &amp; Resolution</th>
                        </tr>
                      </thead>
                      <tbody>
                        {(detail.foreshadow_ledger || []).map((h) => (
                          <tr key={h.hook_id}>
                            <td>
                              <strong>{h.title}</strong>
                            </td>
                            <td className="mono">
                              {t.hookStatusLabels[h.status] || h.status.toUpperCase()}
                            </td>
                            <td className="mono">
                              Ch.{h.planted_chapter} → [{h.min_payoff_chapter}, {h.max_payoff_chapter}]
                            </td>
                            <td className="mono">
                              <span className="urgency-track">
                                <span
                                  className="urgency-fill"
                                  style={{ width: `${Math.round((h.urgency || 0) * 100)}%` }}
                                />
                              </span>
                              {(h.urgency || 0).toFixed(2)}
                            </td>
                            <td className="cell-note">
                              {h.plant_evidence}
                              {h.payoff_chapter
                                ? ` — Paid off Ch.${h.payoff_chapter}: ${h.payoff_summary}`
                                : ''}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </section>

                <section className="panel-sheet">
                  <h3 className="section-mono-title">{t.eventLogHeading}</h3>
                  {chapters.map((ch) => (
                    <div key={ch.chapter_num} className="event-entry">
                      <div className="mono" style={{ fontSize: '0.74rem' }}>
                        <strong>CH.{ch.chapter_num}</strong> · {ch.prev_merkle_hash.slice(0, 12)} →{' '}
                        <strong style={{ color: 'var(--accent-verdigris)' }}>
                          {ch.merkle_hash.slice(0, 12)}
                        </strong>
                      </div>
                      <div className="cell-note" style={{ marginTop: '0.25rem' }}>
                        {(ch.events_committed || [])
                          .map((ev) => `[${ev.kind}] ${ev.summary || ev.predicate}`)
                          .join(' · ') || ch.synopsis}
                      </div>
                    </div>
                  ))}
                </section>
              </div>
            )}

            {activeTab === 'lachesis' && activeChapter && (
              <div>
                <section className="panel-sheet">
                  <h3 className="section-mono-title">{t.tensionCurveHeading}</h3>
                  <TensionChart chapters={chapters} lang={uiLang} />
                </section>

                <section className="panel-sheet">
                  <h3 className="section-mono-title">
                    {t.branchSandboxHeading} — CH.{activeChapter.chapter_num}
                  </h3>
                  <div className="branch-grid">
                    {(activeChapter.candidate_branches || []).map((b) => (
                      <div
                        key={b.branch_id}
                        className={`branch-slate ${b.selected ? 'selected' : ''}`}
                      >
                        <div className="branch-slate-top">
                          <span>{b.branch_id}</span>
                          <strong>
                            {b.selected ? t.selectedBranchText : t.candidateBranchText} · S=
                            {b.scores?.composite?.toFixed(3)}
                          </strong>
                        </div>
                        <h4>{b.label}</h4>
                        <p className="cell-note" style={{ margin: 0 }}>
                          {b.premise}
                        </p>
                        <div className="score-bars">
                          {[
                            ['Pacing T*(c)', b.scores?.pacing_alignment || 0],
                            ['Hook Payoff', b.scores?.foreshadow_relief || 0],
                            ['Dramatic Irony', b.scores?.dramatic_irony || 0],
                            ['Arbiter Score', b.scores?.arbiter_quality || 0],
                          ].map(([label, val]) => (
                            <div key={label} className="score-bar-row">
                              <span>{label}</span>
                              <div className="score-bar-bg">
                                <div
                                  className="score-bar-fg"
                                  style={{ width: `${Math.round(val * 100)}%` }}
                                />
                              </div>
                              <span>{val.toFixed(2)}</span>
                            </div>
                          ))}
                        </div>
                        {b.arbiter_rationale && (
                          <div className="cell-note" style={{ borderTop: '1px solid var(--hairline)', paddingTop: '0.45rem' }}>
                            {b.arbiter_rationale}
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                </section>

                {activeChapter.context_pack && (
                  <div className="two-col-panels">
                    <section className="panel-sheet">
                      <h3 className="section-mono-title">
                        {t.contextPackHeading} ({activeChapter.context_pack.used_chars} /{' '}
                        {activeChapter.context_pack.budget_chars} chars · Coverage{' '}
                        {Math.round((activeChapter.context_pack.aspect_coverage || 0) * 100)}% ·
                        Redundancy {activeChapter.context_pack.pairwise_redundancy?.toFixed(3)})
                      </h3>
                      {(activeChapter.context_pack.spans || []).map((sp) => (
                        <div key={sp.span_id} className="event-entry">
                          <div className="mono" style={{ fontSize: '0.72rem' }}>
                            [{sp.source_kind}] {sp.heading} · Gain={sp.marginal_gain.toFixed(3)}
                          </div>
                          <div className="cell-note">{sp.content.slice(0, 180)}...</div>
                        </div>
                      ))}
                    </section>

                    <section className="panel-sheet">
                      <h3 className="section-mono-title">{t.tracesHeading}</h3>
                      {(activeChapter.call_traces || []).map((tr) => (
                        <div key={tr.call_id} className="event-entry mono" style={{ fontSize: '0.74rem' }}>
                          <div>
                            <strong>{tr.stage}</strong> · role={tr.agent_role} · model=
                            {tr.public_model}
                          </div>
                          <div className="cell-note mono">
                            latency={Math.round(tr.latency_ms)}ms · prompt={tr.prompt_chars}c ·
                            response={tr.response_chars}c · attempts={tr.attempts}
                          </div>
                        </div>
                      ))}
                    </section>
                  </div>
                )}
              </div>
            )}
          </div>
        </main>
      </div>
    </div>
  )
}
