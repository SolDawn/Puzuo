import { networkActions } from './network.js'
import { draftReport, issueList, explainReason } from './diagnostics.js'
import { canvas, inspector, networkDiagram, list, partName } from './canvas.js'
import {
  h,
  $,
  $$,
  t,
  num,
  learningRate,
  pct,
  badge,
  title,
  short,
  btn,
  tool,
  icon,
  modal,
  head,
  empty,
  panel,
  table,
  select,
  options,
  actions,
  changes,
  inputs,
  state as s,
  edit,
  api,
  go,
  blobDownload,
  device,
  download,
  pathUrl,
  notify,
} from './ui.js'
import { modelTable } from './experiments.js'

const kinds = () =>
  Object.fromEntries(Object.entries(s.slots).map(([key, slot]) => [key, t(slot.zh, slot.en)]))
const field = (group) =>
  group === 'losses' && s.form?.raw?.losses
    ? 'losses'
    : ['blocks', 'backbones'].includes(group)
      ? null
      : s.slots[group]?.field
const words = {
  'question-mean': '将所有有效词元的隐藏状态取平均，得到整道题的表示。',
  'question-last': '读取每个独立提示词末尾的取分词元。',
  'candidate-last': '分别读取每个候选项末尾的词元。',
  'question-anchor': '在共享提示词中按题目锚点读取特征。',
  noul: '根据两个明确的标准判断是或否。',
  choice: '从命名选项中选择答案，支持多个可接受答案。',
  score: '预测有序等级及其期望值。',
  independent: '每道题渲染为独立的提示词。',
  joint: '将多道题放进同一提示词，用锚点区分。',
  linear: '对整道题或不同位置的候选项做线性评分。',
  'candidate-linear': '所有候选项共享同一组线性权重。',
  'candidate-mlp': '用同一个神经网络逐个处理候选项。',
  'candidate-set': '结合各候选项特征及其均值评分。',
  mlp: '用两层神经网络为整道题评分。',
  ordinal: '通过条件序数回归预测有序等级。',
  cosine: '使用缩放余弦相似度给答案代号打分。',
  'gated-mixture': '由门控权重融合多个专家分类器。',
  'example-tanh': '可自定义隐藏层宽度的评分头示例。',
}
const describe = (c) =>
  t(
    (c.group === 'decoders'
      ? {
          independent: '每个词独立分类，整句只编码一次。',
          crf: '学习相邻标签的转移概率，支持整句最优路径解码。',
        }[c.name]
      : words[c.name]) ||
      (c.attention_modes
        ? '支持注意力模式 ' + c.attention_modes.join('、')
        : c.counts
          ? Object.entries(c.counts)
              .map(([k, v]) => k + ' × ' + v)
              .join(' · ')
          : null),
    null,
  ) ||
  c.description ||
  c.unresolved ||
  c.error
const kindIcon = (k) =>
  ({
    types: 'file',
    heads: 'chart',
    readouts: 'builder',
    backbones: 'gpu',
    labels: 'tag',
    templates: 'code',
  })[k]
function libraryNav() {
  const groups = [
    [t('模型结构', 'Model'), 'model'],
    [t('数据与训练', 'Training'), 'training'],
    [t('评测与导出', 'Delivery'), 'delivery'],
  ].map(([label, section]) => [
    label,
    Object.keys(s.slots).filter((k) => s.slots[k].section === section),
  ])
  const names = kinds()
  return h`<nav class="card catalog-nav">${groups.map(
    ([label, keys]) => h`<div><b>${label}</b>
 ${keys.map((k) => h`<button data-action="group" data-value="${k}" aria-pressed="${String(!s.find && k === s.componentGroup)}" class="ghost">${names[k]} <small>${s.catalog.filter((c) => c.group === k).length}</small></button>`)}</div>`,
  )}</nav>`
}
// Match explicit aliases only. A project file can declare several independent adapters.
function componentCards(items) {
  const groups = new Map()
  for (const c of items) {
    const aliases =
      c.group === 'backbones' &&
      c.path &&
      Array.isArray(c.model_types) &&
      c.model_types.includes(c.name)
    const key = aliases ? JSON.stringify([c.path, c.model_types, c.attention_modes]) : c
    if (!groups.has(key)) groups.set(key, [])
    groups.get(key).push(c)
  }
  return Array.from(groups.values())
}
const partKey = (c) => [c.group, c.name, ...(c.pack ? [c.source] : [])].join('/')
const partLabel = (c) => (c.pack ? c.name + ' · ' + c.source : c.name)
const partByKey = (key) => s.catalog.find((c) => partKey(c) === key)
function selectSource(change, part) {
  if (!part) return
  const key = s.slots[part.group].group + '/' + part.name
  const origin = part.pack?.version ? part.source + '==' + part.pack.version : part.source
  if (part.pack || s.form?.raw?.sources?.[key]) change.sources = { [key]: origin }
}
// The canvas, catalog and parameter dialog all edit the same draft.
function configured(group, task = '') {
  const raw = s.form?.raw
  if (!raw) return []
  if (task) return list(group === 'heads' ? raw.heads?.[task] : raw.task_losses?.[task])
  if (group === 'types') return list(s.form.selected.types)
  return list(
    field(group)
      ?.split('.')
      .reduce((obj, key) => obj?.[key], raw),
  )
}
function matchesPart(c, item) {
  const pin = s.form?.raw?.sources?.[s.slots[c.group].group + '/' + c.name]
  return partName(item) === c.name && (pin ? pin.split('==')[0] === c.source : !c.pack)
}
function removalLabel(group, task = '') {
  if (group === 'types' && configured(group).length <= 1) return ''
  if (group === 'heads' && task) return ''
  if (group === 'losses' && task && configured(group, task).length === 1)
    return t('恢复继承', 'Inherit')
  const slot = s.slots[group]
  if (
    (!slot.multiple && slot.default) ||
    ['fusions', 'readouts', 'templates'].includes(group) ||
    (group === 'losses' && !task && configured(group).length === 1)
  )
    return t('恢复默认', 'Reset')
  return t('移除', 'Remove')
}
function chosenParts(group, task = '') {
  const items = configured(group, task)
  const label = removalLabel(group, task)
  return (
    items.length > 0 &&
    h`<div class="picked">${items.map((item, i) => {
      const name =
        item?.share != null ? t('共享层 ', 'Shared layer ') + (item.share + 1) : partName(item)
      const part = s.catalog.find((c) => c.group === group && matchesPart(c, item))
      const canEdit = part && (group === 'heads' || s.slots[group]?.extension)
      const reason = blockedReason(part, task)
      return h`<div class="${reason ? 'invalid-part' : ''}" title="${reason || ''}"><span>${group === 'projectors' && '#' + (i + 1) + ' '}${name}</span>
    ${canEdit && tool('editSelection', t('编辑参数', 'Edit parameters'), 'tune', JSON.stringify([partKey(part), i, task]))}
    ${label ? btn('unpick', label, label === t('移除', 'Remove') ? 'x' : 'back', 'ghost small', JSON.stringify([group, i, task])) : h`<small>${t('必选', 'Required')}</small>`}</div>`
    })}</div>`
  )
}
function taskChange(types) {
  const { tasks, heads, task_losses } = s.form.raw
  const change = { [tasks ? 'tasks' : 'types']: types }
  if (heads)
    change.heads = Object.fromEntries(
      Object.entries(heads).filter(([task]) => types.includes(task)),
    )
  if (task_losses) {
    const kept = Object.entries(task_losses).filter(([task]) => types.includes(task))
    change.task_losses = kept.length ? Object.fromEntries(kept) : null
  }
  return change
}
function partChange(group, task, next) {
  if (!task)
    return field(group)
      .split('.')
      .reverse()
      .reduce((acc, k) => ({ [k]: acc }), next)
  const key = group === 'heads' ? 'heads' : 'task_losses'
  const routes = { ...s.form.raw[key], [task]: next }
  if (next === null) delete routes[task]
  return { [key]: Object.keys(routes).length ? routes : null }
}
function withoutLayer(chain, index) {
  return chain
    .filter((_, i) => i !== index)
    .map((item, i) => {
      if (i < index || !item || typeof item !== 'object') return item
      const next = { ...item }
      for (const key of ['from', 'add', 'share']) {
        if (item[key] === index)
          throw Error(
            t(
              `第 ${i + 2} 层通过 ${key} 引用了此层，请先调整该连接。`,
              `Layer ${i + 2} references this layer via ${key}. Update that connection first.`,
            ),
          )
        if (Number.isInteger(item[key]) && item[key] > index) next[key]--
      }
      return next
    })
}
async function unpick(group, index, task = '') {
  const items = configured(group, task)
  if (s.parseError || s.form?.source !== s.source)
    throw Error(t('请先检查 YAML 草稿。', 'Check the YAML draft first.'))
  if (!removalLabel(group, task) || index < 0 || index >= items.length) return
  if (group === 'types') {
    const layer = configured('projectors').findIndex((part) => part?.when?.includes(items[index]))
    if (layer >= 0)
      throw Error(
        t(
          `第 ${layer + 1} 层的 when 条件依赖此任务，请先调整条件。`,
          `Layer ${layer + 1} depends on this task. Update its when condition first.`,
        ),
      )
  }
  const remaining =
    group === 'projectors' ? withoutLayer(items, index) : items.filter((_, i) => i !== index)
  const change =
    group === 'types'
      ? taskChange(remaining)
      : partChange(group, task, remaining.length ? remaining : null)
  const before = s.source
  await updateGraph(change)
  if (s.parseError) throw Error(s.parseError)
  if (before === s.source || configured(group, task).length > remaining.length)
    notify(
      t(
        '此项来自父配方。请在父配方中修改，或在当前配方中替换。',
        'Inherited from the base recipe. Edit the base or override it here.',
      ),
    )
  actions.close()
  if (s.page !== 'builder') go('builder')
}
actions.editSelection = (value) => {
  const [key, index, task] = JSON.parse(value)
  configurePart(partByKey(key), index, task)
}
actions.unpick = (value) => unpick(...JSON.parse(value))

function componentControls(c) {
  if (!field(c.group)) return ''
  const items = configured(c.group)
  const index = items.findIndex((item) => matchesPart(c, item))
  const key = partKey(c)
  if (index < 0)
    return btn('use', t('加入配方', 'Use'), 'plus', 'ghost small', key, c.error || c.unresolved)
  const label = removalLabel(c.group)
  const repeated =
    c.group === 'projectors' && items.filter((item) => matchesPart(c, item)).length > 1
  return h`<span class="picked-label">${icon('check', 14)}${t('已选', 'Selected')}</span>
    ${
      repeated
        ? btn('partForm', t('管理层', 'Manage layers'), 'tune', 'ghost small', key)
        : label && btn('unpick', label, '', 'ghost small danger', JSON.stringify([c.group, index]))
    }`
}
function componentCard(entries) {
  const c = entries[0],
    key = partKey(c)
  const origin =
    c.error || c.unresolved
      ? t('需检查', 'Check')
      : s.find
        ? kinds()[c.group]
        : c.source === 'bundled'
          ? t('内置', 'Bundled')
          : c.source || 'project'
  const identity = h`<div class="identity"><span class="symbol">${icon(kindIcon(c.group))}</span><h2>${c.name}</h2><small>${origin}</small></div>`
  if (c.group === 'backbones' && c.attention_modes) {
    const path = c.path?.replaceAll('\\', '/').split('/backbones/').at(-1)
    return h`<article class="card pad component">
 ${identity}
 ${path && h`<code title="${c.path}">${path.endsWith('.py') ? path : path + '/__init__.py'}</code>`}
 <div class="modes">${c.attention_modes.map((mode) => h`<span class="pill">${mode}</span>`)}</div>
 <div class="aliases">${entries.map((entry) => btn('component', h`${entry.name}<span>${t('查看搭配', 'Compatibility')} ${icon('chev', 13)}</span>`, '', 'alias', partKey(entry), entry.error || entry.unresolved))}</div>
 </article>`
  }
  return h`<article class="card pad component">${identity}<p>${describe(c)}</p>
 <div class="row">${btn('component', t('查看搭配', 'Compatibility'), 'components', 'small', key, c.error || c.unresolved)}
 ${componentControls(c)}</div>
 </article>`
}
function componentItems() {
  const kindsByGroup = kinds(),
    query = (s.find || '').toLowerCase()
  const items = s.catalog.filter(
    (c) =>
      (s.find || c.group === s.componentGroup) &&
      [c.name, kindsByGroup[c.group], c.group, c.description, describe(c), c.model_types]
        .join(' ')
        .toLowerCase()
        .includes(query),
  )
  if (!items.length) return empty(t('没有匹配的组件', 'No matching components'))
  const cards = componentCards(items)
  const count =
    cards.length === items.length
      ? items.length
      : t(
          cards.length + ' 个实现 · ' + items.length + ' 个注册名',
          cards.length + ' implementations · ' + items.length + ' entries',
        )
  return h`<div class="row catalog-title"><h2>${s.find ? t('搜索结果', 'Search results') : kinds()[s.componentGroup]}</h2><span class="pill">${count}</span></div><div class="component-grid">${cards.map(componentCard)}</div>`
}
export function components() {
  return h`${head(t('组件库', 'Component library'), t('查看组件用途、输入要求与兼容搭配。', 'Explore component contracts and compatible combinations.'), h`${btn('packIndex', t('零件包索引', 'Pack index'), 'components')}<label class="search">${icon('search')}<input placeholder="${t('搜索所有类别', 'Search all categories')}" data-input="component" value="${s.find || ''}"></label>`)}
 <div class="library">${libraryNav()}<div id="items">${componentItems()}</div></div>`
}
function indexedPacks(query = '') {
  const rows = s.indexedPacks.filter((row) =>
    [row.package, row.summary, ...Object.keys(row.pins), ...Object.values(row.pins)]
      .join(' ')
      .toLowerCase()
      .includes(query.toLowerCase()),
  )
  return rows.length
    ? rows.map(
        (row) => h`<article class="card pad">
    <div class="between"><b>${row.package} · ${row.version}</b>
    <span class="badge ${row.compatible ? 'completed' : 'failed'}">Puzuo ${row.requires_puzuo}</span></div>
    <p>${row.summary}</p>
    <small>${row.installed ? t('已安装 ', 'Installed ') + row.installed : t('未安装', 'Not installed')} ${row.upgrade && t(' · 可更新到 ', ' · Upgrade to ') + row.upgrade}</small>
    ${Object.entries(row.pins).map(([key, pin]) => h`<div class="measure-row"><span>${key}</span><code>${pin}</code></div>`)}
  </article>`,
      )
    : empty(t('没有匹配的零件包', 'No matching packs'))
}
actions.packIndex = async () => {
  s.indexedPacks = await api('component-index')
  modal(
    t('零件包索引', 'Pack index'),
    h`<label class="search">${icon('search')}<input data-input="packSearch" placeholder="${t('搜索名称、来源或组件', 'Search packages, sources or parts')}"></label>
  <small>${t('索引来自本地文件。用 puzuo components info 包名 查看来源和版本。', 'Local entries. Use puzuo components info NAME to review sources and releases.')}</small>
  <div id="pack-results" class="stack">${indexedPacks()}</div>`,
    '',
    true,
  )
}
inputs.packSearch = (value) => {
  $('#pack-results').innerHTML = indexedPacks(value.trim())
}
actions.group = (v) => {
  s.componentGroup = v
  s.find = ''
  s.render()
}
inputs.component = (v) => {
  s.find = v.trim()
  $('.catalog-nav').outerHTML = libraryNav()
  $('#items').innerHTML = componentItems()
}
actions.component = async (key) => {
  const [group, name] = key.split('/'),
    c = partByKey(key)
  if (group === 'blocks') {
    return modal(
      name,
      h`<p>${c.description}</p><small>${t('输入数量', 'Inputs')} · ${c.arity || 1}</small>`,
      btn('use', t('在计算图中使用', 'Use in graph'), 'plus', 'primary', key),
    )
  }
  if (s.slots[group]?.extension) return configurePart(c)
  const result = await api('discover', { [group]: group === 'types' ? [name] : name })
  modal(
    name,
    h`<p>${describe(c)}</p>
 ${result.limitations.map((m) => h`<div class="warning">${m}</div>`)}
 ${table(
   [t('接口', 'Contract'), t('能力', 'Capabilities')],
   [
     [t('提供', 'Provides'), c.provides?.join(', ') || '—'],
     [t('依赖', 'Requires'), c.requires?.join(', ') || '—'],
   ],
 )}
 <h3>${t('兼容组件', 'Compatible components')}</h3>
 ${Object.entries(result.compatible)
   .filter(([k]) => k !== group)
   .map(
     ([k, v]) =>
       h`<div class="row"><b>${kinds()[k] || k}</b>${v.map((n) => h`<span class="pill">${n}</span>`)}</div>`,
   )}
 ${Object.entries(result.unavailable || {}).map(
   ([
     key,
     options,
   ]) => h`<details><summary>${kinds()[key] || key} · ${t('不可选', 'Unavailable')} ${Object.keys(options).length}</summary>
   ${Object.entries(options).map(([name, reason]) => h`<p><b>${name}</b> · ${explainReason(reason)}</p>`)}</details>`,
 )}
 ${c.path && h`<small>${short(c.path)}</small>`}`,
    componentControls(c),
    true,
  )
}
const baseline = () => `name: my-model
backbone:
  path: ../../${s.data.weights[0] || 'weights/Qwen3-0.6B'}
  attention: causal
question_layout: independent
types: [noul, choice, score]
template: independent
readout: question-mean
head: linear
labels: standard
data:
  train: ../../${s.data.datasets.find((p) => p.endsWith('/train.jsonl')) || 'data/example/train.jsonl'}
${s.data.datasets.some((v) => v.endsWith('/validation.jsonl')) ? '  validation: ../../' + s.data.datasets.find((v) => v.endsWith('/validation.jsonl')) + '\n' : ''}training:
  epochs: 1
`
const defaultPath = 'recipes/my-model/model.yaml'
const draft = (changes) => api('draft', { path: s.recipePath, source: s.source, changes })
async function loadRecipe(path) {
  clearTimeout(timer)
  generation++
  const doc = path
    ? await api('document?path=' + pathUrl(path))
    : { source: baseline(), revision: null }
  s.undo = []
  s.slot = 'types'
  s.route = ''
  s.inspection = s.measureError = null
  s.inspectTab = false
  s.recipePath = path || defaultPath
  s.source = doc.source
  s.revision = doc.revision
  s.dirty = false
  s.form = null
  s.parseError = null
}
let generation = 0,
  timer
async function parse(changes) {
  const id = ++generation
  s.inspection = s.measureError = null
  try {
    const form = await draft(changes)
    if (id !== generation) return
    if (changes && s.source !== form.source) s.undo = [...(s.undo || []).slice(-24), s.source]
    if (!form.selected.types?.includes?.(s.route)) s.route = ''
    s.form = form
    s.source = form.source
    s.parseError = null
  } catch (e) {
    if (id !== generation) return
    s.parseError = e.message
  }
  if ($('#graph')) {
    $('#graph').innerHTML = graph()
    $('#palette').innerHTML = palette()
    $('#yaml').value = s.source
    refreshInspector()
  }
  return true
}
function refreshInspector() {
  if (!$('#inspector')) return
  $('#inspector').innerHTML = inspector()
  $('#inspector').hidden = !s.inspectTab
  $('#yaml').hidden = !!s.inspectTab
  $('.editor .filepath').hidden = !!s.inspectTab
  for (const el of $$('[data-action=inspectorTab]'))
    el.classList.toggle('chosen', (el.dataset.value === 'network') === !!s.inspectTab)
}
actions.inspectorTab = (value) => {
  s.inspectTab = value === 'network'
  refreshInspector()
}
actions.locateField = (value) => {
  actions.close()
  actions.inspectorTab('yaml')
  const editor = $('#yaml')
  if (!editor) return
  const lines = editor.value.split('\n')
  const line = Number(value) - 1
  if (!lines[line]) return
  const start = lines.slice(0, line).reduce((pos, text) => pos + text.length + 1, 0)
  editor.focus()
  editor.setSelectionRange(start, start + lines[line].length)
  editor.scrollTop = Math.max(
    0,
    line * parseFloat(getComputedStyle(editor).lineHeight) - editor.clientHeight / 2,
  )
  editor.scrollIntoView({ block: 'nearest' })
}
actions.analyzeCanvas = async (_, node) => {
  const id = generation
  node.disabled = true
  node.textContent = t('分析中…', 'Analyzing…')
  try {
    const info = await api('geometry', { path: s.recipePath, source: s.source })
    if (id !== generation) return
    s.inspection = info
    s.measureError = null
  } catch (err) {
    if (id !== generation) return
    s.inspection = null
    s.measureError = err.message
  }
  if ($('#graph')) {
    $('#graph').innerHTML = graph()
    refreshInspector()
  }
}
function blockedReason(c, task = '') {
  if (!c) return ''
  const matches = s.form?.matches
  if (c.group === 'blocks' && !s.form?.raw?.network)
    return t('先在主干编码区新建计算图', 'Create a graph in Backbone first')
  if (c.group === 'heads' && !task && s.form?.raw?.heads)
    return t('请在对应的任务分支中选择评分头', 'Choose a head in a task route.')
  const blocked = task ? matches?.route_unavailable?.[task] : matches?.unavailable
  return explainReason(c.error || c.unresolved || blocked?.[c.group]?.[c.name])
}
function palette() {
  const k = s.slot || 'types'
  const groups = [
    [t('输入定义', 'Inputs'), ['types', 'templates', 'labels', 'processors']],
    [t('主干编码', 'Backbone'), ['attention', 'tuners']],
    [t('特征处理', 'Features'), ['readouts', 'fusions', 'projectors', 'blocks']],
    [t('任务输出', 'Outputs'), ['heads', 'decoders', 'losses']],
  ]
  const names = { ...kinds(), attention: t('注意力模式', 'Attention mode') }
  const parts =
    k === 'attention'
      ? attentionModes.map((name) => ({ group: k, name }))
      : s.catalog.filter(
          (c) => c.group === k && c.name && (k !== 'types' || !configured(k).includes(c.name)),
        )
  const available = [],
    blocked = []
  for (const c of parts) {
    const reason = blockedReason(c, s.route)
    if (reason)
      blocked.push(
        h`<button disabled class="part blocked" data-value="${partKey(c)}" title="${reason}"><b>${partLabel(c)}</b><small>${reason}</small></button>`,
      )
    else available.push(c)
  }
  return h`<div class="section-title"><h2>${t('零件库', 'Parts')}</h2>${icon('components')}</div>
    <div class="stack">
      <div class="part-tabs">${groups.map(
        ([title, keys], index) => h`<div class="part-group"><small>0${index + 1} · ${title}</small>
        ${keys.map((group) => btn('slot', names[group], '', group === k ? 'slot chosen' : 'slot', group))}</div>`,
      )}</div>
      <div class="between"><b>${s.route || names[k]}</b><small>${t('可选', 'Available')} · ${available.length}</small></div>
      ${s.route && h`<small>${names[k]} · ${t('仅修改当前任务', 'This task only')}</small>`}
      ${k === 'blocks' && !s.form?.raw?.network && btn('startNetwork', t('新建计算图', 'New graph'), 'plus', 'small')}
      ${k === 'attention' ? h`<small>${t('当前', 'Current')} · ${s.form?.selected.attention || t('自动', 'Auto')}</small>` : chosenParts(k, s.route)}
      ${k === 'losses' && s.route && configured(k, s.route).length > 1 && s.form?.raw?.task_losses?.[s.route] && btn('inheritLoss', t('恢复继承', 'Use inherited loss'), 'back', 'small')}
      ${available.map((c) => h`<button draggable="true" class="part" title="${describe(c) || c.name}" data-action="use" data-value="${partKey(c)}"><span>⠿</span>${partLabel(c)}${k === 'templates' && h`<span> · ${t('布局', 'layout')} ${c.question_layout}</span>`}</button>`)}
      ${blocked.length > 0 && h`<small>${t('不可选', 'Unavailable')} · ${blocked.length}</small>${blocked}`}
    </div>`
}
const attentionModes = ['causal', 'prefix', 'blocks', 'bidirectional']
function attentionOptions(value) {
  return h`<option value="">${t('自动', 'Automatic')}</option>${attentionModes.map((name) => {
    const reason = blockedReason({ group: 'attention', name })
    return h`<option value="${name}" ${name === value && 'selected'} ${reason && 'disabled'}>${name}${reason && ' · ' + reason}</option>`
  })}`
}
function graph() {
  if (s.parseError) return h`<div class="pad"><div class="warning">${s.parseError}</div></div>`
  if (!s.form) return ''
  const { matches } = s.form
  return h`<div class="section-title"><h2>${t('拼装画布', 'Assembly')}</h2>
    <div class="row">${btn('showDiagram', t('结构图', 'Diagram'), 'components', 'small ghost')}${btn('undoGraph', t('撤销', 'Undo'), 'back', 'small ghost', '', !s.undo?.length)}
    <span class="badge ${matches.ok ? 'completed' : 'failed'}">${matches.ok ? t('静态匹配', 'Static match') : t('存在冲突', 'Conflict')}</span></div></div>
    ${issueList(matches.diagnostics || matches.conflicts.map((message) => ({ message })))}
    ${!matches.ok && h`<div class="conflict-key"><span>${t('直接冲突', 'Conflict')}</span><span>${t('受上游影响', 'Affected downstream')}</span></div>`}
    ${canvas()}
    <div class="checks">
    ${matches.ok && h`<small>${t('训练前请用完整检查验证权重和数据。', 'Run a full check to validate data and weights.')}</small>`}</div>`
}
actions.showDiagram = () => {
  modal(
    t('网络结构', 'Network architecture'),
    h`<div class="network-preview">${networkDiagram()}</div>`,
    [
      btn('zoomDiagram', t('缩放', 'Zoom'), 'search'),
      btn('saveDiagram', t('导出 SVG', 'Save SVG'), 'download', 'primary'),
    ],
    true,
  )
}
actions.zoomDiagram = () => $('.network-preview').classList.toggle('zoom')
actions.saveDiagram = () =>
  blobDownload('puzuo-network.svg', String(networkDiagram({ standalone: true })), 'image/svg+xml')
networkActions(updateGraph)
async function updateGraph(changes) {
  clearTimeout(timer)
  s.dirty = true
  await parse(changes)
}
actions.undoGraph = async () => {
  if (!s.undo?.length) return
  s.source = s.undo.pop()
  s.route = ''
  await updateGraph()
}
actions.featureLayers = () => {
  modal(
    t('主干取层', 'Backbone layers'),
    h`<label>${t('按融合顺序输入层号', 'Layer indices in fusion order')}
    <input id="layerIds" value="${list(s.form.raw.features?.layers || [-1]).join(', ')}"></label>
    <small>${t('逗号分隔。0 为第一层，-1 为最后一层。', 'Separate with commas. 0 is the first block and -1 is the last.')} ${s.form.depth && ' · ' + s.form.depth}</small>`,
    btn('setLayers', t('应用', 'Apply'), 'check', 'primary'),
  )
}
actions.setLayers = async () => {
  const text = $('#layerIds').value.trim()
  if (!/^-?\d+(\s*[,，]\s*-?\d+)*$/.test(text))
    throw Error(t('请输入整数层号', 'Use integer layer indices'))
  const layers = text.split(/[,，]/).map(Number)
  actions.close()
  await updateGraph({ features: { layers } })
}
function reorder(from, to) {
  const chain = list(s.form.raw.projector).slice()
  if (from === to || !chain[from] || to < 0 || to > chain.length) return
  chain.splice(to, 0, chain.splice(from, 1)[0])
  return updateGraph({ projector: chain })
}
actions.moveLayer = (v) => {
  const [i, delta] = v.split(',').map(Number)
  return reorder(i, i + delta)
}
actions.removeLayer = (i) => unpick('projectors', Number(i))
actions.removeTask = (task) => unpick('types', configured('types').indexOf(task))
actions.editLayer = (i) => {
  const name = partName(s.form.raw.projector[i])
  const source = s.form.raw.sources?.['projectors/' + name]?.split('==')[0]
  const part = s.catalog.find(
    (c) => c.name === name && c.group === 'projectors' && (!source || c.source === source),
  )
  if (!part) throw Error(t('请先安装对应零件', 'Install this part first'))
  configurePart(part, Number(i))
}
actions.toggleHeads = () => {
  const { raw, selected } = s.form
  s.route = ''
  if (raw.heads) {
    if (
      !confirm(
        t(
          '使用共享 linear 评分头并清除独立评分头设置？',
          'Switch to a shared linear head and clear per-task heads?',
        ),
      )
    )
      return
    return updateGraph({ heads: null, head: 'linear' })
  }
  return updateGraph({
    head: null,
    heads: Object.fromEntries(selected.types.map((task) => [task, raw.head || 'linear'])),
  })
}
actions.inheritLoss = () => {
  const terms = { ...s.form.raw.task_losses }
  delete terms[s.route]
  return updateGraph({ task_losses: Object.keys(terms).length ? terms : null })
}
const existing = () => (s.revision ? s.recipePath : '')
export async function builder() {
  if (!s.source) await loadRecipe(s.value || null)
  if (!s.form) await parse()
  const editable = edit()
  return h`${head(
    t('配方编辑器', 'Recipe builder'),
    t(
      '拖入组件或编辑 YAML，双向同步并实时检查兼容性。',
      'Drag components or edit YAML with live compatibility feedback.',
    ),
    [
      select('loadRecipe', [['', t('新配方', 'New recipe')], ...s.data.recipes], existing()),
      btn('settings', t('训练配置', 'Training settings'), 'tune'),
      btn('saveRecipe', t('保存', 'Save'), 'save', '', '', !editable),
      btn('checkRecipe', t('检查', 'Check'), 'check', '', '', !editable),
      btn('trainRecipe', t('开始训练', 'Train'), 'play', 'primary', '', !editable),
      btn('builderMore', t('更多', 'More'), '', 'ghost'),
    ],
  )}
 <div class="builder">
 <section class="card" id="palette">${palette()}</section>
 <section class="card" id="graph">${graph()}</section>
 <section class="card editor"><div class="section-title inspect-tabs">${btn('inspectorTab', 'YAML', 'code', s.inspectTab ? 'small ghost' : 'small chosen', 'yaml')}${btn('inspectorTab', t('模型分析', 'Inspect'), 'analysis', s.inspectTab ? 'small chosen' : 'small ghost', 'network')}${tool('getYaml', t('下载 YAML', 'Download YAML'), 'download')}</div>
 <div id="inspector" ${!s.inspectTab && 'hidden'}>${inspector()}</div>
 <label class="filepath" ${s.inspectTab && 'hidden'}><textarea rows="1" spellcheck="false" aria-label="Path" id="recipePath" data-input="recipePath">${s.recipePath}</textarea></label>
 <textarea class="code" id="yaml" ${s.inspectTab && 'hidden'} spellcheck="false" data-input="yaml" rows="23" aria-label="YAML">${s.source}</textarea></section>
 </div>`
}
inputs.yaml = (value) => {
  s.undo = []
  s.source = value
  s.dirty = true
  clearTimeout(timer)
  generation++
  timer = setTimeout(() => parse(), 280)
}
function singlePath(value, input) {
  if (value.includes('\n')) input.value = value.replaceAll('\n', '')
  return input.value
}
inputs.recipePath = (value, input) => {
  s.recipePath = singlePath(value, input)
  s.revision = null
  s.dirty = true
  clearTimeout(timer)
  generation++
  timer = setTimeout(() => parse(), 280)
}
changes.loadRecipe = async (value) => {
  if (s.dirty && !confirm(t('放弃未保存的修改？', 'Discard unsaved changes?'))) return s.render()
  await loadRecipe(value)
  s.render()
}
function weightPicker() {
  const raw = s.form.raw
  const prefix = '../'.repeat(s.recipePath.split('/').length - 1)
  const relative = (path) => (path?.startsWith(s.data.root + '/') ? prefix + short(path) : path)
  const current = relative(raw.backbone?.path)
  const extra = list(raw.features?.backbones).map(relative)
  const paths = [
    ...new Set([current, ...extra, ...s.data.weights.map((p) => prefix + p)].filter(Boolean)),
  ]
  const name = (p) => (p.startsWith(prefix) ? p.slice(prefix.length) : p)
  modal(
    t('主干权重', 'Backbone checkpoints'),
    h`<label>${t('主干模型', 'Primary model')}<select id="weights">${options(
      paths.map((p) => [p, name(p)]),
      current,
    )}</select></label>
    ${
      paths.length > 1 &&
      h`<h3>${t('冻结辅助主干', 'Frozen auxiliary models')}</h3>
    ${paths.map((p) => h`<label class="aux-weight"><input type="checkbox" data-aux value="${p}" ${extra.includes(p) ? 'checked' : ''}>${name(p)}</label>`)}
    <small>${t('辅助主干使用最后一层，需与主干共享词表和注意力模式。请运行完整检查。', 'Each contributes its final layer. Check that token IDs and attention modes match.')}</small>`
    }
    <small>${t('其他项目内路径可以直接编辑 YAML。', 'Edit YAML for other paths within the project.')}</small>`,
    btn('setWeights', t('选择', 'Select'), 'check', 'primary', '', !paths.length),
  )
}
actions.slot = (k, node) => {
  s.route = node?.dataset.task || ''
  if (k === 'backbones') return weightPicker()
  s.slot = k
  $('#palette').innerHTML = palette()
  $('#graph').innerHTML = graph()
}
actions.setWeights = async () => {
  const path = $('#weights').value
  const backbones = $$('[data-aux]:checked').map((node) => node.value)
  if (backbones.includes(path))
    throw Error(
      t('请取消勾选与主干相同的辅助模型', 'Deselect the primary model from the auxiliary models'),
    )
  const change = { backbone: { path } }
  if (backbones.length || s.form.raw.features?.backbones)
    change.features = { backbones: backbones.length ? backbones : null }
  actions.close()
  await updateGraph(change)
}
actions.use = async (key, node) => {
  actions.close()
  const [group, name] = key.split('/')
  if (!s.source) await loadRecipe(null)
  clearTimeout(timer)
  if (!s.form || s.form.source !== s.source) await parse()
  if (s.parseError) throw Error(s.parseError)
  const part = partByKey(key)
  const task = node?.dataset.task ?? (node?.closest('#palette') && s.slot === group ? s.route : '')
  if (group === 'blocks') {
    if (s.page !== 'builder') go('builder')
    if (!s.form?.raw.network) return actions.startNetwork()
    return actions.editStream('nodes', null, name + (part?.pack ? '@' + part.source : ''))
  }
  const reason = blockedReason(part || { group, name }, task)
  if (reason) throw Error(reason)
  if (task && ['heads', 'losses'].includes(group)) {
    return configurePart(part, undefined, task)
  }
  if (s.slots[group]?.extension) {
    if (!part) throw Error(t('请在 YAML 中调整此选项', 'Adjust this selection in YAML'))
    return configurePart(part, group === 'projectors' ? -1 : undefined)
  }
  if (group === 'heads' && s.form?.raw?.heads)
    throw Error(t('请先点选任务分支中的评分头', 'Select a head in a task route first'))
  const change = { [field(group) || group]: name }
  selectSource(change, part)
  if (group === 'templates') change.question_layout = part?.question_layout
  if (group === 'types') {
    const types = configured('types')
    if (types.includes(name)) return go('builder')
    delete change.types
    Object.assign(change, taskChange([...types, name]))
    s.route = ''
  }
  if (group === 'layout') {
    delete change.layout
    change.question_layout = name
  }
  if (group === 'attention') {
    delete change.attention
    change.backbone = { attention: name }
  }
  if (group === 'backbones') {
    change.backbone = { adapter: name }
    delete change.backbones
  }
  const steps = s.form.matches.steps || []
  const index = steps.indexOf(group)
  if (s.page === 'builder' && index >= 0 && steps[index + 1]) {
    s.slot = group === 'types' && s.form.raw.heads ? 'heads' : steps[index + 1]
    s.route =
      s.slot === 'heads' && s.form.raw.heads
        ? group === 'types'
          ? name
          : s.form.selected.types[0]
        : ''
  }
  await updateGraph(change)
  if (s.page !== 'builder') go('builder')
}
document.addEventListener('dragstart', (e) => {
  const layer = e.target.closest('[data-layer]')
  if (layer) e.dataTransfer.setData('application/x-puzuo-layer', layer.dataset.layer)
  const part = e.target.closest('.part[draggable=true]')
  if (part) e.dataTransfer.setData('application/x-puzuo', part.dataset.value)
})
document.addEventListener('dragover', (e) => {
  const node = e.target.closest('[data-slot]')
  if (node) {
    e.preventDefault()
    node.classList.add('hover')
  }
})
document.addEventListener('dragleave', (e) =>
  e.target.closest('[data-slot]')?.classList.remove('hover'),
)
document.addEventListener('drop', (e) => {
  const node = e.target.closest('[data-slot]')
  if (!node) return
  e.preventDefault()
  node.classList.remove('hover')
  const from = e.dataTransfer.getData('application/x-puzuo-layer')
  if (from !== '') {
    if (node.dataset.slot === 'projectors')
      reorder(Number(from), Number(node.dataset.layer ?? s.form.raw.projector.length))
    return
  }
  const v = e.dataTransfer.getData('application/x-puzuo')
  if (v.split('/')[0] !== node.dataset.slot) {
    notify(t('请拖入同类型组件', 'Choose the matching slot'), true)
    return
  }
  actions.use(v, node).catch((e) => notify(e.message, true))
})
actions.builderMore = () =>
  modal(
    t('更多操作', 'More actions'),
    h`<div class="row">${btn('parts', t('全部组件参数', 'All component settings'), 'components')}
  ${btn('planRecipe', t('执行计划', 'Execution plan'), 'jobs', '', '', !edit())}</div>`,
  )

async function saveDraft() {
  const { source, recipePath: path, revision } = s
  const doc = await api('save', { path, source, revision })
  if (s.recipePath !== path) return false
  s.revision = doc.revision
  s.dirty = source !== s.source
  notify(t('已保存 ', 'Saved ') + path)
  await s.refresh()
  return s.recipePath === path && s.source === source
}
actions.saveRecipe = async () => {
  clearTimeout(timer)
  if (!(await parse())) return
  if (s.parseError) throw Error(s.parseError)
  await saveDraft()
}
actions.getYaml = () => blobDownload('model.yaml', s.source)
async function inspectDraft(scope, train = false) {
  actions.close()
  clearTimeout(timer)
  if (!(await parse())) return
  if (s.parseError) throw Error(s.parseError)
  if (train && !s.form.matches.ok) {
    modal(
      t('存在冲突', 'Conflicts'),
      issueList(
        s.form.matches.diagnostics || s.form.matches.conflicts.map((message) => ({ message })),
      ),
    )
    return
  }
  const { source, recipePath: path } = s
  const id = generation
  const title = scope === 'recipe' ? t('执行计划', 'Execution plan') : t('完整检查', 'Full check')
  modal(
    title,
    h`<p data-preview="${id}">${t('正在检查当前草稿，不会保存文件…', 'Checking this draft without saving…')}</p>`,
  )
  const current = () => id === generation && $('#modal[open] [data-preview="' + id + '"]')
  let report
  try {
    report = await api('preview', { path, source, scope })
  } catch (error) {
    if (current()) modal(title, h`<p class="warning">${error.message}</p>`)
    return
  }
  if (!current()) return
  if (!report.ok || !train) {
    modal(title, draftReport(report), btn('close', t('返回编辑', 'Back to editor')), true)
    return
  }
  actions.close()
  if (s.dirty || !s.revision) {
    if (
      !confirm(
        t(
          '检查通过。保存当前草稿并进入训练配置？',
          'Checks passed. Save this draft and continue to training?',
        ) +
          '\n' +
          path,
      )
    )
      return
    if (!(await saveDraft())) return
  }
  actions.train(path)
}
actions.planRecipe = () => inspectDraft('recipe')
actions.checkRecipe = () => inspectDraft('train')
actions.trainRecipe = () => inspectDraft('train', true)

const defaultExperiment = () => `experiment:
  name: readout-study
  base: ../${s.data.recipes.find((p) => p.startsWith('recipes/')) || 'recipes/example/model.yaml'}
  combinations:
    readout: [question-mean, question-last]
    head: [linear, mlp]
    training.head_lr: [1e-4, 3e-4]
    training.best_model.metric: [nll]
  search: grid
  objective:
    metric: nll
    mode: min
  split: validation
  retries: 1
  export_best: false
`
s.sweepTable = (r) => {
  const objective = r.objective || r.options?.objective || { metric: 'accuracy' }
  const rows = r.trials.slice().sort((a, b) => (a.rank ?? Infinity) - (b.rank ?? Infinity))
  return h`${panel(
    r.name,
    h`${table(
      [
        t('名次', 'Rank'),
        'ID',
        t('状态', 'State'),
        objective.metric || 'accuracy',
        t('组合', 'Settings'),
        '',
      ],
      rows.map((v) => [
        v.rank,
        v.id,
        badge(v.status || 'queued'),
        num(v.score, 5),
        Object.entries(v.changes)
          .map(([k, v]) => k + '=' + v)
          .join(' · '),
        v.run ? btn('run', t('实验详情', 'View run'), 'arrow', 'small', v.run) : '—',
      ]),
    )}${r.best_recipe && h`<div class="row pad">${short(r.best_recipe)} ${btn('openRecipe', t('打开最佳配方', 'Open best recipe'), 'builder', 'small', short(r.best_recipe))}</div>`}
 ${r.directory && r.trials.some((v) => v.status) && h`<div class="row pad">${r.winner && btn('exportWinner', t('导出第一名', 'Export winner'), 'box', 'small', r.directory, !edit())}${r.trials.some((v) => v.status !== 'completed') && btn('resumeSweep', t('继续搜索', 'Resume sweep'), 'play', 'small', r.directory, !edit())}</div>`}
 ${r.rejected.map((v) => h`<div class="pad"><p>${JSON.stringify(v.changes)}</p><p class="warning">${v.reason}</p></div>`)}
 ${rows.filter((row) => row.error).map((row) => h`<pre>${row.error}</pre>`)}`,
    h`<small>${r.split || r.options?.split || 'validation'} · ${r.total} ${t('种组合', 'combinations')} · ${r.rejected.length} ${t('已排除', 'excluded')}</small>`,
  )}`
}
actions.openRecipe = async (path) => {
  if (discard()) {
    await loadRecipe(path)
    go('builder')
  }
}
actions.exportWinner = (path) => s.launch({ action: 'export-winner', path })
actions.resumeSweep = (path) => s.launch({ action: 'resume-sweep', path })
export function sweep() {
  if (!s.experiment)
    s.experiment = { source: defaultExperiment(), path: 'experiments/readout-study.yaml' }
  const x = s.experiment
  return h`${head(t('组合搜索', 'Sweeps'), t('使用网格或随机搜索，自动过滤无效组合并评测排名。', 'Plan a grid or random search, skip invalid combinations and rank trials.'), [btn('previewSweep', t('预检组合', 'Dry run'), 'check', '', '', !edit()), btn('startSweep', t('执行 / 恢复', 'Run / resume'), 'play', 'primary', '', !edit())])}
 <div class="overview-grid"><section class="card editor"><div class="section-title"><h2>experiment.yaml</h2>${select('experiment', [['', t('新建实验', 'New sweep')], ...s.data.experiments], x.revision ? x.path : '')}</div>
 <label class="filepath"><textarea rows="1" spellcheck="false" aria-label="Path" data-input="exPath">${x.path}</textarea></label>
 <textarea class="code" data-input="exSource" spellcheck="false" rows="17">${x.source}</textarea></section>
 ${panel(
   t('搜索参数', 'Search settings'),
   h`<div class="stack">
 <h3>search</h3><p>${t('grid 遍历全部组合。random 结合 trials 与 seed，抽取指定数量的合法组合。', 'Use grid for all combinations, or random with trials and seed to sample valid trials.')}</p>
 <h3>devices</h3><p>${t('每张 GPU 同时执行一个实验，可填写 [cuda:0, cuda:1] 或 [cpu]。', 'Run one trial per device with [cuda:0, cuda:1] or [cpu].')}</p>
 <h3>objective</h3><p>${t('支持 accuracy、nll、brier 和 score.expected_level_mae，也可按题型指定权重。', 'Use accuracy, nll, brier or score.expected_level_mae. Optional weights combine tasks.')}</p>
 <h3>export_best</h3><p>${t('启用后，所有实验成功时自动导出排名第一的模型。', 'Automatically export the winner after all trials succeed.')}</p>
 </div>`,
 )}</div>
 ${s.data.sweeps.map(s.sweepTable)}`
}
inputs.exSource = (v) => (s.experiment.source = v)
inputs.exPath = (value, input) => {
  s.experiment.path = singlePath(value, input)
  s.experiment.revision = null
}
changes.experiment = async (p) => {
  s.experiment = p ? { ...(await api('document?path=' + pathUrl(p))), path: p } : null
  s.render()
}
async function runExperiment(preview) {
  const x = s.experiment
  const doc = await api('save', x)
  x.revision = doc.revision
  await s.launch({ path: x.path, action: preview ? 'preview' : 'sweep' })
}
actions.previewSweep = () => runExperiment(true)
actions.startSweep = () => runExperiment(false)

const sample = {
  state: 'A required field is missing.',
  questions: {
    needs_review: {
      type: 'noul',
      instructions: 'Is manual review required?',
      criteria: { false: 'Can be processed', true: 'Requires manual review' },
    },
  },
}
function probabilities(answer) {
  const probs =
    answer.type === 'noul'
      ? { true: answer.noul, false: 1 - answer.noul }
      : answer.probabilities || {}
  return h`<div class="probabilities">${Object.entries(probs).map(([key, value]) => h`<div class="row"><b>${key}</b><div class="bar"><i style="width:${value * 100}%"></i></div><span>${pct(value)}</span></div>`)}</div>`
}
s.inferenceResults = (results) =>
  h`<div class="${results.length > 1 ? 'two' : ''}">${results.map((item) =>
    panel(
      short(item.model),
      h`<div class="stack">${item.predictions.map(
        (
          p,
          i,
        ) => h`<div class="between"><small>#${i + 1}</small><small>${p.usage.input_tokens} tokens</small></div>
 ${Object.entries(p.answers).map(
   ([
     key,
     ans,
   ]) => h`<div class="answer"><div class="between"><b>${key}</b><span class="pill">${ans.type}</span></div>
 <strong>${ans.type === 'noul' ? pct(ans.noul) : ans.type === 'score' ? num(ans.score, 4) : ans.choice}</strong>
 ${probabilities(ans)}
 <details><summary>JSON</summary><pre>${JSON.stringify(ans, null, 2)}</pre></details></div>`,
 )}`,
      )}</div>`,
    ),
  )}</div>`
actions.try = (model) => {
  s.primary = model
  go('predict')
}
export function predict() {
  const models = s.data.models
  if (!s.request) s.request = JSON.stringify(sample, null, 2)
  return h`${head(t('推理测试', 'Playground'), t('用同一批请求对比两个导出模型的预测与概率。', 'Compare probabilities and predictions across exports with the same inputs.'), [device(), btn('infer', t('开始推理', 'Run inference'), 'play', 'primary', '', !edit() || !models.length)])}
 ${
   models.length
     ? h`<div class="overview-grid">
 <section class="card editor"><div class="section-title"><h2>${t('输入请求', 'Request')}</h2><label class="button small">${icon('file', 14)} ${t('导入 JSON / JSONL', 'Import JSON / JSONL')}<input type="file" accept=".json,.jsonl" data-change="upload" hidden></label></div>
 <div class="image-picker">${btn('imageExample', t('图文样例', 'Image example'), 'file', 'small')}<label class="button small">${icon('file', 14)} ${t('附加图片', 'Attach image')}<input type="file" accept="image/png,image/jpeg" data-change="imageUpload" hidden></label>
 <span id="imageInfo">${t('单个请求 · state.image · PNG / JPEG', 'Single request · state.image · PNG / JPEG')}</span><img id="imagePreview" alt="" width="52" height="52" hidden>
 <button id="clearImage" class="button small" data-action="clearImage" hidden>${t('移除', 'Remove')}</button></div>
 <textarea class="code" id="request" spellcheck="false" rows="16" data-input="request">${s.request}</textarea></section>
 ${panel(
   t('选择模型', 'Models'),
   h`<div class="stack">
 <label>${t('主模型', 'Primary')}<select id="model" data-change="primary">${options(models, s.primary)}</select></label>
 <label>${t('对比模型', 'Compare with')}<select id="second" data-change="secondary">${options([['', t('不对比', 'None')], ...models], s.secondary)}</select></label>
 <p>${t('支持单个请求、JSON 数组和每行一条的 JSONL。标注数据中的 targets 字段将自动移除。', 'Supply a request, JSON array or JSONL. The targets field is removed from labeled records.')}</p></div>`,
 )}</div>`
     : ''
 }
 ${panel(t('部署模型', 'Exported models'), modelTable(models))}`
}
inputs.request = (v) => (s.request = v)
changes.primary = (v) => (s.primary = v)
changes.secondary = (v) => (s.secondary = v)
actions.imageExample = () => {
  if (
    s.request !== JSON.stringify(sample, null, 2) &&
    !confirm(t('用图文示例替换当前请求？', 'Replace this request with an image example?'))
  )
    return
  s.request = JSON.stringify(
    {
      state: { caption: 'A yellow square.' },
      questions: { relevant: { type: 'matching', criteria: 'The image matches the caption.' } },
    },
    null,
    2,
  )
  $('#request').value = s.request
}
actions.clearImage = () => {
  $('#imagePreview').hidden = true
  $('#imagePreview').removeAttribute('src')
  $('#clearImage').hidden = true
  $('#imageInfo').textContent = 'state.image · PNG / JPEG'
}
changes.imageUpload = async (_, el) => {
  const file = el.files[0]
  if (!file) return
  el.value = ''
  if (!['image/jpeg', 'image/png'].includes(file.type) || file.size > 8388608)
    throw Error(t('请选择不超过 8 MiB 的 PNG 或 JPEG', 'Choose a PNG or JPEG up to 8 MiB'))
  const reader = new FileReader()
  const uri = await new Promise((resolve, reject) => {
    reader.onload = () => resolve(reader.result)
    reader.onerror = () => reject(reader.error)
    reader.readAsDataURL(file)
  })
  const preview = $('#imagePreview')
  preview.src = uri
  preview.hidden = false
  $('#clearImage').hidden = false
  $('#imageInfo').textContent = file.name
}
changes.upload = async (_, el) => {
  actions.clearImage()
  if (el.files.length) {
    s.request = await el.files[0].text()
    $('#request').value = s.request
  }
}
actions.infer = async () => {
  let batch
  try {
    batch = JSON.parse(s.request)
  } catch {
    batch = s.request
      .trim()
      .split('\n')
      .filter((v) => v.trim())
      .map((v) => JSON.parse(v))
  }
  const requests = (Array.isArray(batch) ? batch : [batch]).map(({ state, questions }) => ({
    state,
    questions,
  }))
  if (!$('#imagePreview').hidden) {
    const request = requests[0]
    if (
      requests.length !== 1 ||
      !request.state ||
      typeof request.state !== 'object' ||
      Array.isArray(request.state) ||
      'image' in request.state
    )
      throw Error(
        t(
          '请提供一个 state 为对象且未包含 image 的请求。',
          'Use a single request with a state object and no existing image.',
        ),
      )
    request.state.image = $('#imagePreview').src
  }
  const models = Array.from(new Set([$('#model').value, $('#second').value].filter(Boolean)))
  await s.launch({ action: 'infer', models, requests })
}

const discard = () => !s.dirty || confirm(t('放弃未保存的修改？', 'Discard unsaved changes?'))
actions.newRecipe = async () => {
  if (discard()) {
    await loadRecipe(null)
    go('builder')
  }
}
function sourceRow(k, source, index) {
  const datasets = s.data.datasets.map((p) => '../'.repeat(s.recipePath.split('/').length - 1) + p)
  const path = source?.path ?? source
  return h`<div class="source-row" data-index="${index}">
    <select id="split-${k}${index ? '-' + index : ''}" aria-label="${k} ${index + 1}">${options([['', t('未选择', 'None')], ...new Set([...datasets, ...(path ? [path] : [])])], path)}</select>
    ${k === 'train' && h`<input aria-label="${t('采样权重', 'Sampling weight')} ${index + 1}" type="number" min="0.00000001" step="any" placeholder="${t('权重', 'Weight')}" value="${source?.weight}">`}
    <button class="ghost square" type="button" data-action="clearSource" data-value="${k}-${index}" aria-label="${t('移除', 'Remove')} ${k} ${index + 1}">${icon('x', 16)}</button>
  </div>`
}
actions.addSplit = (k) => {
  const el = $('#sources-' + k)
  el.insertAdjacentHTML('beforeend', String(sourceRow(k, null, el.children.length)))
  $('select', el.lastElementChild).focus()
}
actions.clearSource = (value) => {
  const [k, index] = value.split('-')
  const row = $$('#sources-' + k + ' .source-row')[Number(index)]
  $('select', row).value = ''
  if ($('input', row)) $('input', row).value = ''
  row.hidden = true
}
actions.settings = async () => {
  clearTimeout(timer)
  if (!(await parse())) return
  if (s.parseError) throw Error(s.parseError)
  const raw = s.form.raw,
    training = raw.training || {},
    data = raw.data || {}
  const file = (k, label) => {
    const paths = Array.isArray(data[k]) ? data[k] : [data[k]]
    return h`<section class="split-editor">
      <div class="section-title"><strong>${label}</strong>${btn('addSplit', t('添加文件', 'Add file'), 'plus', 'small', k)}</div>
      <div class="stack" id="sources-${k}">${paths.map((source, i) => sourceRow(k, source, i))}</div>
      <small>${k === 'train' ? t('留空按文件顺序读取。填写权重后按比例采样，空白权重按 1 计算。', 'Leave weights empty to read in order. With weighted sampling, blank weights default to 1.') : t('按文件顺序验证，选择「未选择」可移除。', 'Evaluate in order. Select None to remove a file.')}</small>
    </section>`
  }
  const numeric = (k, label, defaultVal) =>
    h`<label>${label}<input id="cfg-${k}" type="number" step="1" min="1" value="${training[k] ?? defaultVal}"></label>`
  const metric = training.best_model?.metric || (training.early_stopping ? 'accuracy' : '')
  modal(
    t('数据与训练参数', 'Data and training'),
    h`<div class="two">
 <label>${t('实验名称', 'Experiment name')}<input id="cfg-name" value="${raw.name || ''}"></label>
 <label>${t('注意力模式', 'Attention')}<select id="cfg-attention">${attentionOptions(raw.backbone?.attention)}</select></label>
 ${file('train', t('训练集', 'Training data'))}${file('validation', t('验证集', 'Validation data'))}
 <label>${t('训练策略', 'Training policy')}<select id="cfg-policy">${options(
   [
     ['', t('沿用手动设置', 'Manual')],
     ['balanced', t('自动 · 均衡', 'Auto · Balanced')],
     ['speed', t('吞吐优先', 'Throughput')],
     ['memory', t('节省显存', 'Memory')],
     ['stable', t('稳定优先', 'Stability')],
     ['quality', t('质量优先', 'Quality')],
   ],
   training.strategy === 'auto' ? training.objective || training.optimize_for || 'balanced' : '',
 )}</select></label>
 <label>${t('显存使用目标', 'Memory target')}<input id="cfg-budget" type="number" min="0.01" max="1" step="0.01" value="${training.memory_utilization ?? 0.9}"></label>
 ${numeric('epochs', t('训练轮数', 'Epochs'), 2)}
 ${numeric('batch_size', t('批量大小（留空自动）', 'Batch size (optional)'), '')}
 ${numeric('gradient_accumulation', t('梯度累积', 'Gradient accumulation'), '')}
 ${numeric('bucket_window', t('长度分桶窗口', 'Length bucket window'), '')}
 ${numeric('plan_trials', t('自动试跑次数（1–6）', 'Auto trials (1–6)'), '')}
 <label>${t('多任务优化', 'Multi-task optimization')}<select id="cfg-multi">${options([['static', t('固定权重', 'Static')], 'pcgrad', 'gradnorm', 'uncertainty'], training.multi_task || 'static')}</select></label>
 <label>${t('梯度诊断', 'Gradient diagnostics')}<select id="cfg-diagnostics">${options(
   [
     ['', t('关闭', 'Off')],
     ['on', t('开启', 'On')],
   ],
   training.diagnostics ? 'on' : '',
 )}</select></label>
 <label>${t('评分头学习率', 'Head learning rate')}<input id="cfg-head_lr" type="number" step="any" min="0" value="${learningRate(training.head_lr ?? raw.optimizer?.lr ?? 1e-4)}"></label>
 ${numeric('eval_steps', t('验证间隔（步）', 'Evaluate every N steps'), '')}
 <label>${t('最佳模型指标', 'Best checkpoint metric')}<select id="cfg-best">${options([['', t('不启用', 'Disabled')], ...new Set(['accuracy', 'nll', 'brier', ...(s.form.selected.types?.includes('score') ? ['score.expected_level_mae'] : []), ...(metric ? [metric] : [])])], metric)}</select></label>
 <label>${t('早停等待次数', 'Early stopping patience')}<input type="number" min="1" placeholder="${t('不启用', 'Disabled')}" id="cfg-patience" value="${training.early_stopping?.patience}"></label>
 </div><small>${t('选优与早停需要验证集。选优默认对题型取平均，可在 YAML 中设置权重。', 'Selection and early stopping require validation data. Set task weights in YAML to override macro averaging.')}</small>`,
    btn('applySettings', t('更新配方', 'Update recipe'), 'check', 'primary'),
    true,
  )
}
actions.applySettings = async () => {
  const raw = s.form.raw,
    was = raw.training || {},
    training = {},
    data = {},
    change = { data, training }
  for (const node of $$('#modal input')) if (!node.reportValidity()) return
  for (const k of ['train', 'validation']) {
    const previous = raw.data?.[k]
    const paths = Array.isArray(previous) ? previous : [previous]
    const updated = []
    for (const row of $$('#sources-' + k + ' .source-row')) {
      const path = $('select', row).value
      if (!path) continue
      const before = paths[Number(row.dataset.index)]
      const item = { ...(before?.path ? before : {}), path }
      const weight = $('input', row)?.value
      if (weight) item.weight = Number(weight)
      else delete item.weight
      updated.push(Object.keys(item).length === 1 ? path : item)
    }
    const value = !updated.length
      ? null
      : updated.length === 1 && !Array.isArray(previous) && !updated[0].weight
        ? updated[0]
        : updated
    if (JSON.stringify(value) !== JSON.stringify(previous ?? null)) data[k] = value
  }
  const metric = $('#cfg-best').value,
    patience = Number($('#cfg-patience').value)
  if ((metric || patience) && !$$('#sources-validation select').some((node) => node.value))
    throw Error(t('请选择验证集', 'Choose validation data'))
  if (metric !== (was.best_model?.metric || (was.early_stopping ? 'accuracy' : '')))
    training.best_model = metric ? { metric } : null
  if (patience !== (was.early_stopping?.patience || 0))
    training.early_stopping = patience ? { patience } : null
  const policy = $('#cfg-policy').value
  if (policy) {
    training.strategy = 'auto'
    training.objective = policy
    training.memory_utilization = Number($('#cfg-budget').value)
    if (was.optimize_for) training.optimize_for = policy
  } else if (was.strategy === 'auto') {
    for (const key of ['strategy', 'objective', 'memory_utilization', 'plan_trials', 'plan_steps'])
      training[key] = null
  }
  const multi = $('#cfg-multi').value
  if (multi !== (was.multi_task || 'static')) training.multi_task = multi
  const diag = $('#cfg-diagnostics').value === 'on'
  if (diag !== Boolean(was.diagnostics)) training.diagnostics = diag
  for (const k of [
    'epochs',
    'batch_size',
    'head_lr',
    'eval_steps',
    'gradient_accumulation',
    'bucket_window',
    'plan_trials',
  ]) {
    if (k === 'plan_trials' && !policy) continue
    const v = $('#cfg-' + k).value
    if (k === 'head_lr' && v) {
      if (Number(v) <= 0) throw Error(t('学习率必须大于 0', 'Learning rate must be positive'))
      if (was[k] == null && Number(v) === raw.optimizer?.lr) continue
    }
    if (v && Number(v) !== was[k]) training[k] = Number(v)
    if (!v && was[k] != null) training[k] = null
  }
  if ($('#cfg-name').value.trim()) change.name = $('#cfg-name').value.trim()
  const mode = $('#cfg-attention').value
  if (mode !== (raw.backbone?.attention || '')) change.backbone = { attention: mode || null }
  actions.close()
  s.dirty = true
  await parse(change)
}

actions.parts = () => {
  const fields = [
    'heads',
    ...Object.keys(s.slots).filter((k) => k !== 'blocks' && s.slots[k].extension),
  ]
  modal(
    t('组件参数', 'Configure parts'),
    h`<div class="stack">${fields.map((group) => h`<div><b>${kinds()[group]}</b>${chosenParts(group)}<div class="row">${s.catalog.filter((c) => c.group === group && !c.error && !c.unresolved).map((c) => btn('partForm', partLabel(c), '', 'small', partKey(c)))}</div></div>`)}</div>`,
    '',
    true,
  )
}
actions.partForm = (key) => configurePart(partByKey(key))
actions.projectAt = (index) => configurePart(s.part, Number(index))
function parameterText(key, value) {
  if (key === 'lr' || key.endsWith('_lr') || key === 'learning_rate') return learningRate(value)
  if (key === 'lr_pattern' && value && typeof value === 'object')
    return (
      '{' +
      Object.entries(value)
        .map(
          ([name, rate]) =>
            JSON.stringify(name) +
            ':' +
            (Number.isFinite(rate) ? learningRate(rate) : JSON.stringify(rate)),
        )
        .join(',') +
      '}'
    )
  return typeof value === 'object' ? JSON.stringify(value) : value
}
function configurePart(c, at, task = '') {
  if (!c) throw Error(t('未找到零件', 'Part unavailable'))
  if (!task && c.group === 'heads' && s.form?.raw?.heads)
    throw Error(t('请在任务分支中设置评分头', 'Configure the head in a task route'))
  s.partTask = task
  s.part = c
  const path = task ? (c.group === 'heads' ? 'heads.' : 'task_losses.') + task : field(c.group)
  const setting = configured(c.group, task)
  const repeated = c.group === 'projectors' && setting.length > 0
  s.layerIndex = at ?? setting.findIndex((item) => matchesPart(c, item))
  const existing = setting[s.layerIndex]
  const remove = existing && removalLabel(c.group, task)
  const reason = blockedReason(c, task)
  const values =
    existing?.name === c.name
      ? existing.options || existing
      : c.group === 'decoders'
        ? { tags: setting[0]?.tags || ['O', 'ENT'] }
        : {}
  modal(
    (task ? task + ' · ' : '') + c.name,
    h`${reason && h`<p class="warning">${reason}</p>`}<p>${describe(c)}</p><small>${path} · ${c.source} · v${c.version} · ${c.status}</small>
 ${repeated && h`<div class="row">${setting.map((item, i) => (item?.name || item) === c.name && btn('projectAt', t('第 ' + (i + 1) + ' 层', 'Layer ' + (i + 1)), '', i === s.layerIndex ? 'small primary' : 'small', String(i)))}</div>`}
 ${Object.entries(c.parameters || {}).map(([key, schema]) => {
   const value = values[key] ?? schema.default ?? ''
   const choices =
     task && key === 'initialization'
       ? ['random']
       : schema.enum?.map(String) || (schema.type === 'boolean' ? ['true', 'false'] : null)
   const required = schema.required && schema.default === undefined
   if (choices && !required && schema.default === undefined) choices.unshift('')
   const bounds = [
     ['≥', schema.minimum],
     ['>', schema.exclusiveMinimum],
     ['≤', schema.maximum],
     ['<', schema.exclusiveMaximum],
   ]
     .filter(([, bound]) => bound !== undefined)
     .map(([op, bound]) => op + ' ' + bound)

   return h`<label>${key}${required ? ' *' : ''} · ${schema.type}${bounds.length ? ' · ' + bounds.join(', ') : ''}
 ${choices ? h`<select data-param="${key}">${options(choices, String(value))}</select>` : h`<input data-param="${key}" type="${['integer', 'number'].includes(schema.type) ? 'number' : 'text'}" step="${schema.type === 'integer' ? '1' : 'any'}" value="${parameterText(key, value)}">`}</label>`
 })}
 ${['requires', 'provides', 'conflicts', 'dependencies'].map((k) => c[k]?.length > 0 && h`<p>${k} · ${c[k].join(', ')}</p>`)}`,
    [
      remove && btn('removePart', remove, 'x', 'danger'),
      repeated &&
        s.layerIndex >= 0 &&
        btn('applyPart', t('追加一层', 'Append layer'), 'plus', '', 'append', reason),
      btn('applyPart', t('应用到配方', 'Apply to recipe'), 'check', 'primary', '', reason),
    ],
  )
}
actions.removePart = () => unpick(s.part.group, s.layerIndex, s.partTask)
actions.applyPart = async (mode) => {
  if (!s.source) await loadRecipe(null)
  if (!s.form) await parse()
  if (s.parseError) throw Error(s.parseError)
  const c = s.part,
    task = s.partTask,
    part = { name: c.name }
  for (const input of $$('[data-param]', $('#modal'))) {
    const key = input.dataset.param,
      rule = c.parameters[key]
    if (!input.reportValidity()) return
    if (!input.value) {
      if (rule.required && rule.default === undefined)
        throw Error(t('必填参数', 'Required field') + ' · ' + key)
      continue
    }
    if (['number', 'integer'].includes(rule.type)) {
      const value = Number(input.value)
      if (
        !Number.isFinite(value) ||
        (rule.type === 'integer' && !Number.isInteger(value)) ||
        value < rule.minimum ||
        value > rule.maximum ||
        value <= rule.exclusiveMinimum ||
        value >= rule.exclusiveMaximum
      )
        throw Error(key + ' · ' + t('超出允许范围', 'Outside allowed range'))
      part[key] = value
    } else {
      part[key] = rule.type === 'string' ? input.value : JSON.parse(input.value)
    }
  }
  const value = Object.keys(part).length === 1 ? c.name : part
  let next = value
  if (s.slots[c.group].multiple) {
    next = configured(c.group, task).slice()
    if (mode === 'append' || s.layerIndex < 0) next.push(value)
    else next[s.layerIndex] = value
  }
  const change = partChange(c.group, task, next)
  const reason = blockedReason(c, task)
  if (reason) throw Error(reason)
  selectSource(change, c)
  actions.close()
  s.dirty = true
  await parse(change)
  if (s.page !== 'builder') go('builder')
}
