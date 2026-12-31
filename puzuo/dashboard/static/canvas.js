import { diagramColor, tokenCanvas, tokenDiagram } from './network.js'
import { socketState } from './diagnostics.js'
import { h, t, icon, btn, edit, num, pct, size, state as s } from './ui.js'

export const partName = (item) => item?.name || item
export const list = (items) => (Array.isArray(items) ? items : items == null ? [] : [items])
const caption = (item) => list(item).map(partName).join(' + ')

const stages = () => s.inspection?.architecture.stages || {}
const compact = (value) =>
  Intl.NumberFormat('en', { notation: 'compact', maximumFractionDigits: 2 }).format(value)
const stats = (key) => {
  const v = stages()[key]
  return (
    v &&
    h`<span class="param-count" title="${t('可训练', 'Trainable')} ${num(v.trainable)} / ${num(v.parameters)}">${compact(v.parameters)}</span>`
  )
}
function tensor(width, hidden = false) {
  const candidate = s.form.selected.readouts === 'candidate-last'
  const joint = s.form.selected.layout === 'joint'
  const axes = hidden ? 'B × L' : candidate ? 'B × C' : joint ? 'N' : 'B'
  return h`<code class="tensor">${axes} × ${width || 'H'}</code>`
}
function widthAt(i) {
  const exact = stages()
  if (i === 0 && s.form.raw.network) {
    const id = s.form.raw.network.output
    return exact['network.' + id]?.output || s.form.matches.network_widths?.[id]
  }
  if (i === 0) return exact.fusion?.output || exact.backbone?.output || s.form.matches.widths?.[0]
  return exact['projector.' + (i - 1)]?.output || s.form.matches.widths?.[i]
}
export function inspector() {
  const info = s.inspection
  const { raw, depth, width } = s.form || {}
  const layers = list(raw?.features?.layers || [-1]).length
  if (!info)
    return h`<div class="inspect-body">
 <div class="measure-lead">${icon('analysis', 24)}<h3>${t('分析当前草稿', 'Analyze this draft')}</h3><p>${t('计算每层实际参数量，并根据训练样本估算单卡显存。无需保存或加载模型权重。', 'Count parameters and estimate per-device memory from training samples without saving or loading weights.')}</p></div>
 <div class="measure-row">${t('隐藏维度', 'Hidden width')}<b>${width || '—'}</b></div>
 ${
   raw?.network
     ? h`<div class="measure-row">${t('输入分支 / 网络节点', 'Inputs / nodes')}<b>${list(raw.network.inputs).length} / ${list(raw.network.nodes).length}</b></div>
 <div class="measure-row">${t('图输出宽度', 'Graph output width')}<b>${widthAt(0) || '—'}</b></div>`
     : h`<div class="measure-row">${t('取层 / 主干深度', 'Selected / depth')}<b>${layers} / ${depth || '—'}</b></div>`
 }
 <div class="measure-row">${t('变换层', 'Transforms')}<b>${list(raw?.projector).length}</b></div>
 <small>${t('分析会执行所选零件的 Python 代码。仅分析可信配方。', 'Analysis executes selected Python components. Only analyze trusted recipes.')}</small>
 ${btn('analyzeCanvas', t('计算参数与显存', 'Calculate estimates'), 'analysis', 'primary', '', !edit() || !s.form?.matches?.ok || !!s.parseError)}
 ${s.measureError && h`<p class="warning">${s.measureError}</p>`}</div>`
  const { architecture: a, memory_bytes: m, parallelism: p, tokens } = info
  const names = {
    weights: t('权重', 'Weights'),
    optimizer: t('优化器', 'Optimizer'),
    gradients: t('梯度', 'Gradients'),
    activations: t('激活值', 'Activations'),
    gather: t('参数聚合', 'Gather'),
  }
  const sections = Object.keys(names).filter((k) => m[k] !== undefined)
  const stageLabel = (k) =>
    k === 'backbone'
      ? t('主干', 'Backbone')
      : k === 'fusion'
        ? t('融合与对齐', 'Fusion & alignment')
        : k.startsWith('projector.')
          ? partName(raw.projector[Number(k.split('.')[1])])
          : k
  return h`<div class="inspect-body">
 <div class="measure-lead"><div class="between"><b>${t('模型参数', 'Parameters')}</b>${btn('analyzeCanvas', t('重算', 'Refresh'), 'swap', 'small ghost')}</div>
 <strong title="${num(a.parameters)}">${compact(a.parameters)}</strong>
 <div class="between"><span>${t('可训练', 'Trainable')} ${num(a.trainable)}</span><b>${pct(a.trainable_fraction)}</b></div>
 <small>${t('冻结', 'Frozen')} ${num(a.frozen)} · ${a.injections.length} ${t('处 LoRA 注入', 'LoRA sites')}</small></div>
 <div class="measure-row"><b>${t('单卡显存估算', 'Est. per GPU')}</b><b>${size(m.estimated_peak)}</b></div>
 <div class="memory-stack">${sections.map((k) => h`<i class="${k}" style="width:${(100 * m[k]) / m.estimated_peak}%"></i>`)}</div>
 ${sections.map((k) => h`<div class="measure-row"><span><i class="${k}"></i>${names[k]}</span>${size(m[k])}</div>`)}
 <small>${p.strategy} × ${p.world_size} · ${t('有效批量', 'Effective batch')} ${p.effective_batch}<br>${t('最长输入', 'Longest input')} ${tokens.maximum} tokens · ${t('不含初始化与通信缓冲', 'Excludes startup and communication buffers')}</small>
 <div class="measure-row heading"><b>${t('网络层', 'Stage')}</b><small>${t('可训练 / 总参数', 'Trainable / total')}</small></div>
 ${Object.entries(a.stages).map(([k, v]) => h`<div class="measure-row"><span>${stageLabel(k)}</span><code title="${num(v.trainable)} / ${num(v.parameters)}">${compact(v.trainable)} / ${compact(v.parameters)}</code></div>`)}
 ${info.warnings.map((v) => h`<p class="warning">${v}</p>`)}
 <details><summary>${t('逐模块查看参数形状', 'Module shapes')}</summary>${a.tree.filter((r) => Object.keys(r.shapes).length).map((r) => h`<p>${r.name} · ${r.class}</p>${Object.entries(r.shapes).map(([key, shape]) => h`<small>${key} [${shape.join(' × ')}]</small><br>`)}`)} </details></div>`
}

function slot(group, label, value, symbol, task = '') {
  const key =
    group === 'heads'
      ? task
        ? 'heads.' + task
        : 'head'
      : group === 'backbones'
        ? 'backbone'
        : group === 'fusions'
          ? 'fusion'
          : group === 'decoders'
            ? 'decoder'
            : null
  const output = key && stages()[key]?.output
  const [status, reason] = socketState(group, task)
  const active = (s.slot || 'types') === group && (s.route || '') === task
  return h`<button class="socket ${active ? 'chosen' : ''} ${status}" title="${reason || label}" data-slot="${group}" data-action="slot" data-task="${task}" data-value="${group}">
    ${icon(symbol, 16)}<span><small>${label}</small><strong>${value || '—'}</strong> ${key && stats(key)}${group === 'heads' && output && h`<small>${t('输出上限', 'Capacity')} ${output}</small>`}</span>${icon('chev', 13)}</button>`
}

function layer(item, index, length) {
  const options = item?.options || item
  const layerIssue = s.form.matches.diagnostics?.find((item) =>
    item.fields?.some((key) => key.startsWith('projector.' + index + '.')),
  )
  const setting = options?.output_size ?? options?.function ?? options?.p ?? options?.hidden_size
  const move = (delta, label) =>
    h`<button class="ghost" data-action="moveLayer" data-value="${index},${delta}" title="${label}" aria-label="${label}" ${index + delta < 0 || index + delta >= length ? 'disabled' : ''}><svg width="14" height="14" viewBox="0 0 16 16" aria-hidden="true"><path d="${delta < 0 ? 'M4 10L8 6L12 10' : 'M4 6L8 10L12 6'}" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg></button>`
  return h`<div draggable="true" data-layer="${index}" data-slot="projectors" class="transform ${layerIssue ? 'bad-width' : ''}">
    <button data-action="editLayer" data-value="${index}" class="ghost"><small>⠿ ${String(index + 1).padStart(2, '0')}</small><strong>${item?.share != null ? t('共享层', 'Shared layer') + ' ' + (item.share + 1) : partName(item)}</strong> ${setting}
    ${item?.from != null && h`<small>← ${item.from === 'input' ? 'Input' : item.from + 1}</small>`}
    ${item?.add != null && h`<small>+ ${item.add === 'input' ? 'Input' : item.add + 1}</small>`}
    ${item?.when && h`<small>${item.when.join(' · ')}</small>`}</button>
    ${stats('projector.' + index)}${tensor(widthAt(index + 1))}
    <div class="layer-actions">${move(-1, t('上移', 'Move up'))}${move(1, t('下移', 'Move down'))}
    <button class="ghost danger" data-action="removeLayer" data-value="${index}" title="${t('移除', 'Remove')}" aria-label="${t('移除第 ' + (index + 1) + ' 层', 'Remove layer ' + (index + 1))}">${icon('x', 14)}</button></div>
  </div>`
}

function stage(number, title, body, extra = '') {
  return h`${
    number > 1 &&
    h`<svg class="stage-link" aria-hidden="true" width="16" height="24" viewBox="0 0 16 24">
    <path d="M8 0V20 M4 16L8 20L12 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>
  </svg>`
  }
  <section class="stage">
    <div class="stage-title"><h3><span>0${number}</span>${title}</h3>${extra}</div>
    ${body}
  </section>`
}

function branches(raw, types, selected) {
  const shared = raw.loss || raw.losses || 'nll'
  return stage(
    4,
    t('任务分支', 'Task routes'),
    h`
    ${!raw.heads && slot('heads', t('共享评分头', 'Shared head'), selected.heads, 'chart')}
    ${types.join() === 'sequence' && slot('decoders', t('序列解码', 'Sequence decoder'), raw.decoder ? partName(raw.decoder) + ' · ' + list(raw.decoder.tags).join(' / ') : t('逐题提示', 'Per-word prompt'), 'layers')}
    <div class="routes ${raw.heads ? 'split' : ''}">${types.map(
      (task) => h`<div class="route">
      <b><span>${task}</span>${types.length > 1 && h`<button class="ghost" data-action="removeTask" data-value="${task}" title="${t('移除任务', 'Remove task')} · ${task}" aria-label="${t('移除任务', 'Remove task')} ${task}">${icon('x', 14)}</button>`}</b>
      ${raw.heads && slot('heads', t('评分头', 'Head'), partName(raw.heads[task]), 'chart', task)}
      ${icon('arrow', 16)}
      ${slot('losses', raw.task_losses?.[task] ? t('任务损失', 'Task loss') : t('继承损失', 'Inherited loss'), caption(raw.task_losses?.[task] || shared), 'status', task)}
    </div>`,
    )}</div>`,
    !raw.decoder &&
      btn(
        'toggleHeads',
        raw.heads ? t('改用共享头', 'Share head') : t('拆分评分头', 'Split heads'),
        'swap',
        'small ghost',
      ),
  )
}

export function canvas() {
  const { raw, selected } = s.form
  const types = list(selected.types)
  const layers = list(raw.features?.layers || [-1])
  const paths = [raw.backbone, ...list(raw.features?.backbones)]
    .map((v) => (v?.path || v)?.split?.('/').at(-1))
    .filter(Boolean)
  const transforms = list(raw.projector)
  return h`<div class="canvas">
    ${stage(
      1,
      t('输入配置', 'Input settings'),
      h`<div class="connections inputs">
      ${raw.decoder ? h`<div class="socket"><span><small>${t('输入', 'Input')}</small><strong>${t('分词 · 每词末位', 'Last subword')}</strong></span></div>` : slot('templates', t('提示模板', 'Template'), selected.templates, 'code')}
      ${slot('labels', t('标签', 'Labels'), selected.labels, 'tag')}
      ${slot('types', t('任务', 'Tasks'), types.join(' · '), 'file')}
    </div>`,
    )}
    ${stage(
      2,
      t('主干编码', 'Backbone'),
      h`
      <div class="connections">
        ${slot('backbones', t('主干权重', 'Backbone weights'), paths.join(' + ') || selected.backbones, 'gpu')}
        ${slot('tuners', t('微调方式', 'Tuning'), partName(raw.tuner) || raw.training?.backbone_tuning || 'lora', 'tune')}
      </div>
      ${slot('attention', t('注意力模式', 'Attention mode'), selected.attention || t('自动', 'Auto'), 'status')}
      ${!raw.network && h`<button class="taps" data-action="featureLayers">${icon('components', 16)}${t('取层', 'Layers')} ${layers.map((v) => h`<b>${v}</b>`)}${icon('plus', 14)}</button>`}
      ${tokenCanvas(raw.network)}`,
      tensor(stages().backbone?.output || s.form.width, true),
    )}
    ${stage(
      3,
      t('特征处理', 'Features'),
      h`
      <div class="connections">
        ${slot('readouts', t('特征读出', 'Readout'), selected.readouts, 'builder')}
        ${!raw.network && slot('fusions', t('特征融合', 'Fusion'), partName(raw.features?.fusion) || 'mean', 'components')}
      </div>
      <div class="transforms">
        ${transforms.map((v, i) => layer(v, i, transforms.length))}
        <button class="insert" data-slot="projectors" data-action="slot" data-value="projectors">${icon('plus', 14)}${t('添加变换层', 'Add transform')}</button>
      </div>`,
      tensor(widthAt(0)),
    )}
    ${branches(raw, types, selected)}
    <small class="tensor-key">${t('B 批量 · L 长度 · H 隐藏维度 · N 有效位置 · C 候选数', 'B batch · L length · H hidden · N active positions · C candidates')}</small>
  </div>`
}

// A self-contained vector diagram for design reviews. Project text stays escaped
// by the dashboard's HTML renderer, including when saved outside the dashboard.
export function networkDiagram({ standalone = false } = {}) {
  const paint = diagramColor(standalone)
  const { raw, selected, matches } = s.form
  if (raw.network) return tokenDiagram(raw.network, true, paint)
  const layers = list(raw.features?.layers || [-1])
  const sources = [raw.backbone, ...list(raw.features?.backbones)]
  const tasks = list(selected.types),
    chain = list(raw.projector)
  const counts = [
    sources.length,
    raw.features ? 2 : 1,
    Math.max(1, chain.length),
    raw.heads ? tasks.length : raw.decoder ? 2 : 1,
    tasks.length,
  ]
  // SVG text does not wrap automatically. Measure first, then place each column
  // and connect the centers of the actual blocks in the second pass.
  const measure = document.createElement('canvas').getContext('2d')
  function lines(text, width, font) {
    measure.font = font + 'px system-ui, sans-serif'
    const parts = ['']
    for (const ch of String(text)) {
      const last = parts.length - 1
      if (measure.measureText(parts[last] + ch).width > width) parts.push(ch)
      else parts[last] += ch
    }
    return parts
  }
  function spans(parts, left, step) {
    return parts.map((part, i) => h`<tspan x="${left}" dy="${i ? step : 0}">${part}</tspan>`)
  }
  const width = 1184
  const heading = lines(raw.name || 'model', 720, '650 21')
  const offset = 26 * (heading.length - 1)
  const links = [],
    nodes = []
  const stage = stages()
  const x = (c) => 32 + c * 232
  const columns = counts.map(() => [])
  function block(c, r, title, name, detail, key, highlight = false) {
    const count = stage[key]?.parameters
    const accent = paint(highlight ? 'purple' : 'accent')
    const top = lines(title, count ? 92 : 148, '600 11')
    const body = lines(name, 160, '600 14')
    const bottom = lines(detail, 160, '12')
    const nameY = 47 + (top.length - 1) * 15
    const detailY = nameY + 21 + (body.length - 1) * 18
    const node = { size: detailY + 16 * bottom.length }
    columns[c][r] = node
    nodes.push(
      () => h`<g transform="translate(${x(c)} ${node.y - node.size / 2})">
    <title>${title} · ${name} · ${detail} ${count ? ' · ' + num(count) + ' ' + t('参数', 'parameters') : ''}</title>
    <rect width="192" height="${node.size}" rx="10" fill="${paint('surface')}" stroke="${paint(highlight ? 'purple' : 'line')}"/>
    <circle cx="16" cy="18" r="3" fill="${accent}"/>
    <text y="22" font-size="11" fill="${accent}" font-weight="600">${spans(top, 26, 15)}</text>
    ${!!count && h`<text x="180" y="22" text-anchor="end" font-size="11" fill="${paint('purple')}">${compact(count)}</text>`}
    <text y="${nameY}" font-size="14" font-weight="600">${spans(body, 13, 18)}</text>
    <text y="${detailY}" font-size="12" fill="${paint('sub')}">${spans(bottom, 13, 16)}</text></g>`,
    )
  }
  function line(path) {
    return h`<path d="${path}" stroke="${paint('wire')}" fill="none" stroke-width="1.5" marker-end="url(#end)"/>`
  }
  // All incoming and outgoing ports share a single vertical rail in the gutter.
  function across(c, from, to) {
    links.push(() => {
      const left = x(c) + 192
      const rail = left + 20
      const sources = list(from).map((i) => columns[c][i].y)
      const targets = list(to).map((i) => columns[c + 1][i].y)
      if (!sources.length || !targets.length) return ''
      const ports = [...sources, ...targets]
      const path =
        sources.map((y) => `M${left} ${y}H${rail}`).join(' ') +
        ` M${rail} ${Math.min(...ports)}V${Math.max(...ports)}`
      return h`<path d="${path}" stroke="${paint('wire')}" stroke-width="1.5" fill="none" stroke-linecap="round"/>
        ${targets.map((y) => line(`M${rail} ${y} H${left + 38}`))}`
    })
  }
  function down(c, r) {
    links.push(() => {
      const { y, size } = columns[c][r]
      const next = columns[c][r + 1]
      return line(`M${x(c) + 96} ${y + size / 2} V${next.y - next.size / 2 - 2}`)
    })
  }
  const titles = [
    t('编码', 'ENCODE'),
    t('特征', 'FEATURES'),
    t('变换', 'TRANSFORM'),
    t('评分', 'SCORE'),
    t('任务与目标', 'TASKS'),
  ]
  sources.forEach((source, i) => {
    const key = i ? 'aux.' + (i - 1) : 'backbone'
    const name = (source?.path || source)?.split?.('/').at(-1) || selected.backbones || '—'
    block(
      0,
      i,
      i ? t('辅助主干', 'Auxiliary') : t('主干', 'Backbone'),
      name,
      'B × L × ' + (stage[key]?.output || (!i && s.form.width) || 'H'),
      key,
    )
  })
  across(
    0,
    sources.map((_, i) => i),
    0,
  )
  block(1, 0, t('读出', 'Readout'), selected.readouts, t('取层 ', 'Layers ') + layers.join(', '))
  if (raw.features) {
    down(1, 0)
    block(
      1,
      1,
      t('融合', 'Fusion'),
      partName(raw.features.fusion) || 'mean',
      t('输出维度 ', 'Width ') + (widthAt(0) || 'H'),
      'fusion',
    )
  }
  across(1, counts[1] - 1, 0)
  if (!chain.length)
    block(
      2,
      0,
      t('直连', 'Direct'),
      t('保持特征', 'Identity'),
      t('维度 ', 'Width ') + (widthAt(0) || 'H'),
    )
  chain.forEach((v, i) => {
    block(
      2,
      i,
      '#' + (i + 1),
      v?.share != null ? t('共享层 ', 'Shared layer ') + (v.share + 1) : partName(v),
      (widthAt(i) || '?') + ' → ' + (widthAt(i + 1) || '?'),
      'projector.' + i,
      true,
    )
    if (i) down(2, i - 1)
  })
  const taskRows = tasks.map((_, i) => i)
  across(2, counts[2] - 1, raw.heads ? taskRows : 0)
  if (!raw.heads) {
    across(3, counts[3] - 1, taskRows)
    block(
      3,
      0,
      t('共享头', 'Shared head'),
      selected.heads,
      (widthAt(chain.length) || '?') + ' → ' + (stage.head?.output || 'K'),
      'head',
    )
    if (raw.decoder) {
      down(3, 0)
      block(
        3,
        1,
        t('解码', 'Decoding'),
        partName(raw.decoder),
        list(raw.decoder.tags).join(' / '),
        'decoder',
        true,
      )
    }
  }
  tasks.forEach((task, i) => {
    if (raw.heads) {
      across(3, i, i)
      const key = 'heads.' + task
      block(
        3,
        i,
        task,
        partName(raw.heads[task]),
        (widthAt(chain.length) || '?') + ' → ' + (stage[key]?.output || 'K'),
        key,
      )
    }
    block(
      4,
      i,
      raw.task_losses?.[task] ? t('任务损失', 'Task loss') : t('全局损失', 'Global loss'),
      task,
      caption(raw.task_losses?.[task] || raw.loss || raw.losses || 'nll'),
      null,
      true,
    )
  })
  // Keep each task level with its head when either label spans several lines.
  if (raw.heads) {
    for (const i of taskRows) {
      const head = columns[3][i],
        task = columns[4][i]
      head.size = task.size = Math.max(head.size, task.size)
    }
  }
  const heights = columns.map((column) => column.reduce((sum, node) => sum + node.size + 32, 0))
  const tallest = Math.max(348, ...heights)
  const height = 200 + offset + tallest
  columns.forEach((column, c) => {
    let start = 160 + offset + (tallest - heights[c]) / 2
    for (const node of column) {
      node.y = start + node.size / 2
      start += node.size + 32
    }
  })
  const info = s.inspection?.architecture
  return h`<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" role="img" aria-label="${t('模型结构图', 'Network architecture')}" font-family="system-ui, sans-serif" fill="${paint('ink')}">
  <defs><marker id="end" markerWidth="5" markerHeight="6" refX="4" refY="3" orient="auto"><path d="M0 0 L5 3 L0 6Z" fill="${paint('wire')}"/></marker></defs>
  <rect width="100%" height="100%" rx="14" fill="${paint('bg')}"/>
  <text x="32" y="43" font-size="15" font-weight="700" fill="${paint('accent')}">Puzuo</text>
  <text x="106" y="44" font-size="21" font-weight="650">${spans(heading, 106, 26)}</text>
  <text text-anchor="end" x="1152" y="42" font-size="13" fill="${paint('sub')}">${!matches.ok ? t('存在冲突', 'Conflicts') : info ? t('模型分析', 'Analyzed') : t('草稿 · 静态推断', 'Draft · static')}${info ? '   /   ' + compact(info.parameters) + ' ' + t('参数', 'parameters') : ''}</text>
  <path d="M32 ${69 + offset} H1152" stroke="${paint('line')}"/>
  ${titles.map((title, i) => h`<text x="${x(i)}" y="${108 + offset}" font-size="12" font-weight="600" fill="${paint('sub')}">0${i + 1}　${title}</text>`)}
  ${links.map((draw) => draw())}${nodes.map((draw) => draw())}
  <text x="32" y="${height - 23}" font-size="12" fill="${paint('sub')}">${t('B 批量   ·   L 长度   ·   H 特征宽度   ·   K 评分头输出上限', 'B batch   ·   L length   ·   H hidden width   ·   K head capacity')}</text>
  </svg>`
}
