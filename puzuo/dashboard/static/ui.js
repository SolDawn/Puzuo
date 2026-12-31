export const $ = (s, root = document) => root.querySelector(s),
  $$ = (s, root = document) => [...root.querySelectorAll(s)]
// Values are text by default, including all model names, paths and project metadata.
class Markup {
  constructor(text) {
    this.value = text
  }
  toString() {
    return this.value
  }
}
const encode = (v) =>
  v instanceof Markup
    ? v.value
    : Array.isArray(v)
      ? v.map(encode).join('')
      : v === null || v === undefined || v === false
        ? ''
        : String(v).replace(
            /[&<>"']/g,
            (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c],
          )
export const h = (parts, ...values) =>
  new Markup(parts.reduce((s, item, i) => s + encode(values[i - 1]) + item, ''))
export const state = {
  page: 'home',
  data: null,
  lang: localStorage.getItem('lang') || 'zh',
  theme: localStorage.getItem('theme') || 'light',
  metric: 'loss',
  selected: new Set(),
  gpuIndex: null,
  componentGroup: 'heads',
  status: '',
  query: '',
  sort: 'recent',
  pageSize: 12,
  offset: 0,
  device: '',
  split: 'validation',
}
export const t = (zh, en) => (state.lang === 'zh' ? zh : en)
export const actions = {},
  changes = {},
  inputs = {}
export const edit = () => state.data?.role === 'edit'
export const short = (p) => p?.replace(state.data.root + '/', '') || '—'
export const num = (v, n = 2) =>
  Number.isFinite(v) ? v.toLocaleString('en-US', { maximumFractionDigits: n }) : '—'
export const learningRate = (v) => (Number.isFinite(v) ? v.toExponential().replace('e+', 'e') : v)
export const pct = (v) => (Number.isFinite(v) ? num(100 * v, 2) + '%' : '—')
export const size = (n) =>
  Number.isFinite(n)
    ? n >= 1073741824
      ? num(n / 1073741824) + ' GiB'
      : num(n / 1048576, 1) + ' MiB'
    : '—'
export const time = (s) =>
  s
    ? new Date(s).toLocaleString(state.lang === 'zh' ? 'zh-CN' : 'en-GB', {
        month: 'short',
        day: 'numeric',
        hour: '2-digit',
        minute: '2-digit',
        hour12: false,
      })
    : '—'
export const clock = (s) =>
  !Number.isFinite(s)
    ? '—'
    : s < 60
      ? num(s, 1) + 's'
      : Math.floor(s / 60) + 'm ' + Math.round(s % 60) + 's'
export const title = (r) => r.name + ' / v' + r.version
export const pathUrl = (p) => encodeURIComponent(p)
const paths = {
  datasets: 'M3 6c0-5 18-5 18 0v12c0 5-18 5-18 0zM3 6c0 5 18 5 18 0M3 12c0 5 18 5 18 0',
  evaluations: 'M5 3h14v18H5zM8 8h8M8 14l3 3 5-5',
  analysis: 'M10 3a7 7 0 1 0 0 14 7 7 0 1 0 0-14M15 15l6 6M7 11v-1m3 1V7m3 4V9',
  storage: 'M3 5h18v6H3zM3 14h18v6H3zM7 8h2M7 17h2',
  home: 'M3 3h7v10H3zM14 3h7v6h-7zM3 17h7v4H3zM14 13h7v8h-7z',
  runs: 'M3 5h18v5H3zM3 14h18v5H3zM7 7.5h.2M7 16.5h.2',
  compare: 'M4 4h6v16H4zM14 4h6v16h-6z',
  sweep: 'M4 5h3v3H4zM4 16h3v3H4zM17 5h3v3h-3zM17 16h3v3h-3zM7 6.5h10M7 17.5h10M11 6.5v11',
  components: 'M12 2 21 7 12 12 3 7zM3 12l9 5 9-5M3 17l9 5 9-5',
  builder: 'M3 4h6v6H3zM15 14h6v6h-6zM6 10v5q0 2 2 2h7M18 14V9q0-2-2-2H9',
  play: 'M7 4l13 8-13 8Z',
  predict: 'M4 4h16v13H9l-5 4ZM8 9l2 2-2 2M13 13h3',
  jobs: 'M4 20V5M4 20h17M6 14l4-5 4 4 6-9',
  tune: 'M3 6h5m4 0h9M3 12h11m4 0h3M3 18h5m4 0h9M8 4v4h4V4zM14 10v4h4v-4zM8 16v4h4v-4z',
  plus: 'M5 12h14M12 5v14',
  x: 'M6 6l12 12M6 18 18 6',
  arrow: 'M4 12h16m-6-6 6 6-6 6',
  back: 'M20 12H4m6 6-6-6 6-6',
  chev: 'M9 6l6 6-6 6',
  menu: 'M4 6h16M4 12h16M4 18h16',
  gpu: 'M5 5h14v14H5zM9 9h6v6H9zM9 2v3M15 2v3M9 19v3M15 19v3M2 9h3M2 15h3M19 9h3M19 15h3',
  time: 'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M12 7v5l3 2',
  moon: 'M21 14A9 9 0 0 1 10 3a9 9 0 1 0 11 11Z',
  sun: 'M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0M12 2v2M12 20v2M2 12h2M20 12h2M5 5l1 1M18 18l1 1M5 19l1-1M18 6l1-1',
  check: 'M4 12l5 5L20 6',
  download: 'M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5',
  save: 'M4 4h13l3 3v13H4zM8 4v6h8V4M8 20v-6h8v6',
  tag: 'M3 3h9l9 9-9 9-9-9zM7 7h1v1H7z',
  search: 'M17 10A7 7 0 1 1 3 10a7 7 0 1 1 14 0M15 15l6 6',
  stop: 'M6 5h4v14H6zM14 5h4v14h-4z',
  folder: 'M3 5h7l2 3h9v11H3z',
  file: 'M5 3h10l4 4v14H5zM14 3v5h5M9 12h6M9 16h6',
  language: 'M2 6h12M8 3v3M11 6q-1 7-8 10M5 9q2 4 6 6M13 21l4-12 5 12M15 17h5',
  glow: 'M12 2l2.6 7.4L22 12l-7.4 2.6L12 22l-2.6-7.4L2 12l7.4-2.6z',
  export: 'M14 3h7v7M21 3 10 14M10 5H4v15h15v-6',
  swap: 'M3 8h17l-5-5M21 16H4l5 5',
  chart: 'M4 20v-7M10 20V4M16 20V9M22 20v-4',
  status: 'M2 12h5l3-8 4 16 3-8h5',
  box: 'M3 7l9-5 9 5v10l-9 5-9-5zM3 7l9 5 9-5M12 12v10',
  code: 'M7 7l-5 5 5 5M17 7l5 5-5 5M14 4l-4 16',
  logout: 'M10 4H4v16h6M10 12h12m-6-6 6 6-6 6',
}
export const icon = (name, w = 18) =>
  h`<svg class="icon" width="${w}" height="${w}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${paths[name] || paths.box}"/></svg>`
export const btn = (key, label, symbol = '', kind = '', value = '', disabled = false) =>
  h`<button type="button" data-action="${key}" data-value="${value}" class="${kind}" ${disabled ? 'disabled' : ''}>${symbol && icon(symbol, 16)}${label}</button>`
export const tool = (key, label, symbol, value = '') =>
  h`<button class="ghost square" data-action="${key}" data-value="${value}" aria-label="${label}" title="${label}">${icon(symbol)}</button>`
export const options = (items, selected) =>
  items.map((k) => {
    const [value, label] = Array.isArray(k) ? k : [k, k]
    return h`<option value="${value}" ${selected === value ? 'selected' : ''}>${label}</option>`
  })
export const select = (key, items, selected, label = key) =>
  h`<select aria-label="${label}" data-change="${key}">${options(items, selected)}</select>`
export const device = () =>
  select(
    'device',
    [['', t('自动选择设备', 'Auto device')], 'cpu', ...state.data.devices],
    state.device,
  )
changes.device = (v) => {
  state.device = v
}
export const head = (title, sub, buttons = '') =>
  h`<div class="pagehead"><div><h1>${title}</h1>${sub && h`<p>${sub}</p>`}</div><div class="row">${buttons}</div></div>`
export const empty = (message, sub = '', button = '') =>
  h`<div class="empty"><span class="symbol">${icon('components', 24)}</span><strong>${message}</strong><p>${sub}</p>${button}</div>`
export const badge = (status) => {
  let key = status.toLowerCase()
  return h`<span class="badge ${key}">${t({ completed: '已完成', failed: '失败', interrupted: '已中断', unfinished: '未完成', training: '训练中', running: '进行中', queued: '排队中', paused: '已暂停', evaluating: '评测中', stopping: '停止中', cancelled: '已取消', detached: '已分离' }[key] || status, status)}</span>`
}
export const panel = (name, body, right = '', cls = '') =>
  h`<section class="card ${cls}"><div class="section-title"><h2>${name}</h2><div class="row">${right}</div></div>${body}</section>`
export const table = (headers, rows) =>
  h`<div class="table"><table><thead><tr>${headers.map((v) => h`<th>${v}</th>`)}</tr></thead><tbody>${rows.map((row) => h`<tr>${row.map((v, i) => h`<td data-label="${typeof headers[i] === 'string' ? headers[i] : ''}">${v ?? '—'}</td>`)}</tr>`)}</tbody></table></div>`
export const download = (path, text) =>
  h`<a class="button small" href="/api/download?path=${pathUrl(path)}" download>${icon('download', 14)}${text}</a>`
export function blobDownload(name, text, mime = 'text/plain') {
  const a = document.createElement('a')
  a.href = URL.createObjectURL(new Blob([text], { type: mime + ';charset=utf-8' }))
  a.download = name
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 3000)
}
let timer
export function notify(message, error = false) {
  const node = $('#toast')
  node.textContent = message
  node.className = error ? 'error' : ''
  node.hidden = false
  clearTimeout(timer)
  timer = setTimeout(() => (node.hidden = true), error ? 8000 : 3200)
}
export async function api(url, body, asText = false) {
  const r = await fetch(
    '/api/' + url,
    body === undefined
      ? {}
      : {
          method: 'POST',
          headers: { 'content-type': 'application/json', 'x-puzuo': '1' },
          body: JSON.stringify(body),
        },
  )
  if (!r.ok) {
    const problem = await r.json().catch(() => ({}))
    const e = new Error(problem.error || problem.detail || r.statusText)
    e.status = r.status
    throw e
  }
  return asText ? r.text() : r.json()
}
export function modal(name, body, footer = '', wide = false) {
  const el = $('#modal')
  el.className = wide ? 'wide' : ''
  el.innerHTML = h`<div class="section-title"><h2>${name}</h2>${tool('close', t('关闭', 'Close'), 'x')}</div><div class="dialog-body">${body}</div>${footer && h`<footer class="row">${footer}</footer>`}`
  if (!el.open) el.showModal()
}
actions.close = () => $('#modal').close()
export function go(page, value = '') {
  const hash = page + (value ? '/' + pathUrl(value) : '')
  if (location.hash === '#' + hash) window.dispatchEvent(new Event('hashchange'))
  else location.hash = hash
}
actions.go = (page) => go(page)
