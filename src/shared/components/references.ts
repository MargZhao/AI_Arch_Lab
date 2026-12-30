import { esc } from '../diagram/viewer.ts'
import type { Reference } from '../tensor/types.ts'
export function readingList(refs:Reference[]) {
  return [...new Set(refs.map(r=>r.category))].map(category=>`<div class="reading-group"><h3>${esc(category)}</h3><div>${refs.filter(r=>r.category===category).map(r=>`<article><div><a href="${esc(r.url)}" target="_blank" rel="noopener">${esc(r.title)} ↗</a><span class="pill">${esc(r.difficulty)}</span></div><p>${esc(r.why)}</p><small>优先阅读 · ${esc(r.section)}</small></article>`).join('')}</div></div>`).join('')
}

