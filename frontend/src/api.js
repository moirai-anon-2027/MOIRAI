export async function fetchHealth() {
  const res = await fetch('/api/health')
  if (!res.ok) throw new Error(`Health request failed (${res.status})`)
  return res.json()
}

export async function fetchNovels() {
  const res = await fetch('/api/novels')
  if (!res.ok) throw new Error(`Novels list failed (${res.status})`)
  return res.json()
}

export async function fetchNovelDetail(novelId) {
  const res = await fetch(`/api/novels/${encodeURIComponent(novelId)}`)
  if (!res.ok) throw new Error(`Failed to load novel '${novelId}'`)
  return res.json()
}

export async function fetchEpistemicAt(novelId, chapter) {
  const res = await fetch(
    `/api/novels/${encodeURIComponent(novelId)}/epistemic?chapter=${Number(chapter)}`,
  )
  if (!res.ok) throw new Error(`Failed to load epistemic matrix (${res.status})`)
  return res.json()
}

export async function fetchWorldStateAt(novelId, chapter) {
  const res = await fetch(
    `/api/novels/${encodeURIComponent(novelId)}/state?chapter=${Number(chapter)}`,
  )
  if (!res.ok) throw new Error(`Failed to load world state (${res.status})`)
  return res.json()
}

export async function bootstrapNovel(payload) {
  const res = await fetch('/api/novels/bootstrap', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
  const data = await res.json().catch(() => ({}))
  if (!res.ok) throw new Error(data.detail || `Bootstrap failed (${res.status})`)
  return data
}

export async function writeNextChapter(novelId, payload = {}) {
  const res = await fetch(`/api/novels/${encodeURIComponent(novelId)}/write`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
  const data = await res.json().catch(() => ({}))
  if (!res.ok) throw new Error(data.detail || `Chapter generation failed (${res.status})`)
  return data
}

export function getExportUrl(novelId) {
  return `/api/novels/${encodeURIComponent(novelId)}/export`
}
