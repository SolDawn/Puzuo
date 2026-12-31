import { h, $, $$, t, num, learningRate, empty, icon } from './ui.js'
const colors = ['var(--accent)', 'var(--orange)', 'var(--purple)', 'var(--cyan)']
let count = 0
const seriesStore = new Map()
// Choose round labels without changing the extent of the plotted data.
function ticksBetween(start, end, count, steps = false) {
  if (start === end) return [start]
  const gap = (end - start) / count
  const power = 10 ** Math.floor(Math.log10(gap))
  const interval = [1, 2, 5, 10].map((n) => n * power).find((n) => n >= gap) ?? gap
  const first = Math.ceil(start / interval)
  const values = Array.from({ length: count + 1 }, (_, i) =>
    Number(((first + i) * interval).toPrecision(12)),
  )
  if (steps)
    return [
      start,
      ...values.filter(
        (n) => Number.isInteger(n) && n - start >= gap * 0.7 && end - n >= gap * 0.7,
      ),
      end,
    ]
  return values.filter((n) => n >= start && n <= end)
}
const tickLabel = (v) =>
  Math.abs(v) >= 1e6 || (v && Math.abs(v) < 0.0001) ? v.toExponential(2) : num(v, 10)

export function chart(series, { height = 217, compact = false } = {}) {
  const data = series
    .map((s, i) => ({
      ...s,
      color: s.color || colors[i % colors.length],
      points: s.points.filter((p) => Number.isFinite(p[1])),
    }))
    .filter((s) => s.points.length)
  if (!data.length)
    return empty(
      t('还没有指标', 'No metrics yet'),
      t('训练开始后，这里会自动更新。', 'Metrics appear as training progresses.'),
    )
  const id = 'plot' + ++count,
    all = data.flatMap((s) => s.points)
  const a = Math.min(...all.map((p) => p[0])),
    b = Math.max(...all.map((p) => p[0])),
    lo = Math.min(...all.map((p) => p[1])),
    hi = Math.max(...all.map((p) => p[1]))
  const pad = (hi - lo) * 0.14 || Math.abs(hi) * 0.03 || 0.01,
    min = Math.max(lo >= 0 ? 0 : -Infinity, lo - pad),
    max = hi + pad
  const x = (v) => (b === a ? 50 : (100 * (v - a)) / (b - a)),
    y = (v) => 100 * (1 - (v - min) / (max - min))
  const ticks = ticksBetween(a, b, compact ? 4 : 6, true)
  const levels = ticksBetween(min, max, 7)
  const label = data[0].rate ? learningRate : tickLabel
  seriesStore.set(id, { data, a, b })
  if (seriesStore.size > 64) seriesStore.delete(seriesStore.keys().next().value)
  return h`<div class="chart ${compact ? 'compact' : ''}">
 <div class="plot" data-plot="${id}" style="height:${height}px">
 ${levels.map((v) => h`<div class="gridline" style="top:${y(v)}%"><span>${label(v)}</span></div>`)}
 ${ticks.map((n) => h`<span class="tick" style="left:${x(n)}%">${n}</span>`)}
 <svg width="100%" height="100%" viewBox="0 0 100 100" preserveAspectRatio="none">
 ${data.map(({ color, points, dashed }, i) => {
   const line = points
     .map(([u, v], n) => (n ? 'L' : 'M') + x(u).toFixed(3) + ' ' + y(v).toFixed(3))
     .join(' ')
   return h`<defs><linearGradient id="${id}-${i}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="${color}" stop-opacity=".14"/><stop offset="100%" stop-color="${color}" stop-opacity=".01"/></linearGradient></defs>
 ${i === 0 && h`<path d="${line} L${x(points.at(-1)[0])} 100 L${x(points[0][0])} 100 Z" fill="url(#${id}-${i})"/>`}
 <path d="${line}" vector-effect="non-scaling-stroke" fill="none" stroke="${color}" stroke-width="${i ? 1.8 : 2.5}" stroke-dasharray="${dashed ? '5 5' : 'none'}" stroke-linejoin="round" stroke-linecap="round"/>`
 })}
 </svg>
 ${data.map((s) => {
   const [u, v] = s.points.at(-1)
   return h`<i class="end-dot" style="left:${x(u)}%;top:${y(v)}%;background:${s.color}"></i>`
 })}
 <div class="cross" hidden></div></div>
 <div class="legend row">${data.map((s) => h`<span><i style="border-color:${s.color};border-top-style:${s.dashed ? 'dashed' : 'solid'}"></i>${s.name}</span>`)}<small>Step</small></div></div>`
}
export function bindCharts() {
  $$('.plot').forEach((plot) => {
    const info = seriesStore.get(plot.dataset.plot)
    if (!info) return
    const cross = $('.cross', plot),
      tip = $('#tip')
    plot.onpointermove = (e) => {
      const rect = plot.getBoundingClientRect()
      const position = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width))
      const step = Math.round(info.a + (info.b - info.a) * position)
      cross.hidden = tip.hidden = false
      cross.style.left = position * 100 + '%'
      tip.innerHTML = h`<strong>Step ${step}</strong>${info.data.map((s) => {
        const [n, v] = s.points.reduce((l, r) =>
          Math.abs(l[0] - step) < Math.abs(r[0] - step) ? l : r,
        )
        return h`<div class="between"><span><i style="background:${s.color}"></i>${s.name} ${n !== step ? '· ' + n : ''}</span><b>${s.rate ? learningRate(Number(v.toPrecision(3))) : num(v, Math.abs(v) < 0.001 ? 8 : 5)}</b></div>`
      })}`
      tip.style.left =
        Math.max(4, Math.min(innerWidth - tip.offsetWidth - 12, e.clientX + 18)) + 'px'
      tip.style.top =
        Math.max(4, Math.min(innerHeight - tip.offsetHeight - 12, e.clientY - 28)) + 'px'
    }
    plot.onpointerleave = () => {
      cross.hidden = tip.hidden = true
    }
  })
}
export function lines(history, key) {
  const train = history.filter((r) => r.event === 'train'),
    valid = history.filter((r) => r.event === 'validation')
  const serie = (name, rows, f) => ({ name, points: rows.map((r) => [r.step, f(r)]) })
  if (key === 'lr')
    return Object.keys(train[0]?.learning_rates || {}).map((k) => ({
      ...serie(k, train, (r) => r.learning_rates[k]),
      rate: true,
    }))
  if (key === 'loss')
    return [
      serie('Loss', train, (r) => r.loss),
      { ...serie(t('滑动均值', 'Rolling mean'), train, (r) => r.loss_mean), dashed: true },
    ]
  if (['accuracy', 'nll', 'brier', 'expected_level_mae'].includes(key))
    return [...new Set(valid.flatMap((r) => Object.keys(r.metrics)))].map((k) =>
      serie(k, valid, (r) => r.metrics[k]?.[key]),
    )
  return [
    serie(
      {
        tokens_per_second: 'tok/s',
        questions_per_second: 'q/s',
        grad_norm: 'Grad norm',
        allocated_bytes: 'GPU · MiB',
      }[key],
      train,
      (r) =>
        key === 'allocated_bytes'
          ? r.allocated_bytes == null
            ? null
            : r.allocated_bytes / 1048576
          : r[key],
    ),
  ]
}
export function spark(values, color) {
  const data = values.filter(Number.isFinite)
  if (data.length < 3) return ''
  const lo = Math.min(...data),
    hi = Math.max(...data)
  const path = data
    .map(
      (v, i) =>
        (i ? 'L' : 'M') +
        ((i * 100) / (data.length - 1)).toFixed(1) +
        ' ' +
        (hi === lo ? 15 : 27 - (24 * (v - lo)) / (hi - lo)).toFixed(1),
    )
    .join(' ')
  return h`<svg viewBox="0 0 100 32" class="spark" style="color:${color}"><path d="${path}" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>`
}
export function kpi(label, value, foot, symbol, color, values = []) {
  return h`<div class="card metric" style="--tone:var(--${color})"><div class="klabel"><span class="symbol">${icon(symbol, 17)}</span>${label}</div><div class="between"><strong>${value}</strong>${spark(values, 'var(--tone)')}</div><small>${foot}</small></div>`
}
