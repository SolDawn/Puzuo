import { h, t, $, $$, btn, modal, state as s, actions, changes, options, num } from './ui.js'

const nameOf = (block) => (typeof block === 'string' ? block : block?.name)
const list = (items) => (Array.isArray(items) ? items : [])
const refs = (node) => (Array.isArray(node.from) ? node.from : node.from ? [node.from] : [])
const blocks = () => s.catalog.filter((c) => c.group === 'blocks' && !c.error && !c.unresolved)
const descriptions = {
  project: '逐词投影到指定宽度',
  pool: '把有效词元汇聚成一个向量',
  concat: '按特征维拼接两路向量',
  stack: '沿序列轴连接两路词元',
  'cross-attention': '第一路提供查询，第二路提供键和值。保留查询序列的长度和宽度。',
  rope: '沿序列位置成对旋转通道，宽度需为偶数',
  gqa: '多个查询头共享键和值，可选旋转位置编码与因果掩码',
  'gqa-block': '组合分组查询注意力与 SwiGLU 前馈层，支持重复堆叠',
  swiglu: '带 SiLU 门控的前馈残差层',
  conv1d: '沿词元序列提取局部特征，保持序列长度',
  'gated-fusion': '逐通道学习两条等宽、对齐分支的混合比例',
  transformer: '双向自注意力与前馈残差网络',
  moe: '为每个词元选择得分最高的 K 个专家',
  mamba: '因果卷积与选择性状态空间扫描',
  product: '逐元素相乘',
  cosine: '计算两路向量的余弦相似度',
  add: '对齐后的两路特征相加',
}
const preset = (kind) => {
  if (kind === 'single')
    return {
      inputs: [{ id: 'text', source: 'prompt', encoder: 'main' }],
      nodes: [{ id: 'hidden', from: 'text', block: { name: 'project', width: 128 } }],
      output: 'hidden',
    }
  if (['native-image', 'image-retrieval', 'image-fusion'].includes(kind)) {
    const picture = {
      id: 'picture',
      source: 'state.image',
      transform: { name: 'rgb', size: 128 },
      encoder: 'qwen3_5-vision',
    }
    if (kind === 'native-image')
      return {
        inputs: [{ ...picture, context: 'prompt' }],
        nodes: [{ id: 'decision', from: 'picture', block: { name: 'pool', mode: 'last' } }],
        output: 'decision',
      }
    const pair = preset('retrieval')
    pair.inputs = [
      { id: 'query', source: 'state.caption', encoder: 'main' },
      { ...picture, id: 'document' },
    ]
    if (kind === 'image-retrieval') return pair
    return {
      inputs: pair.inputs,
      nodes: [
        ...pair.nodes.slice(0, 2),
        { id: 'attention', from: ['left', 'right'], block: 'cross-attention' },
        { id: 'mixed', from: ['left', 'attention'], block: 'gated-fusion' },
        { id: 'decision', from: 'mixed', block: 'pool' },
      ],
      output: 'decision',
    }
  }
  if (kind === 'retrieval')
    return {
      inputs: [
        { id: 'query', source: 'state.query', encoder: 'main' },
        { id: 'document', source: 'state.document', encoder: 'main' },
      ],
      nodes: [
        { id: 'left', from: 'query', block: { name: 'project', width: 64 } },
        { id: 'right', from: 'document', share: 'left' },
        { id: 'q', from: 'left', block: 'pool' },
        { id: 'd', from: 'right', block: 'pool' },
        { id: 'similarity', from: ['q', 'd'], block: 'cosine' },
      ],
      output: 'similarity',
    }
  const hybrid = kind === 'hybrid'
  const inputs = [
    { id: 'query', source: 'question', encoder: hybrid ? 'embedding' : 'main' },
    { id: 'document', source: 'state', encoder: hybrid ? 'embedding' : 'main' },
  ]
  if (kind === 'dual')
    return {
      inputs,
      nodes: [
        { id: 'q', from: 'query', block: 'pool' },
        { id: 'd', from: 'document', block: 'pool' },
        { id: 'pair', from: ['q', 'd'], block: 'concat' },
      ],
      output: 'pair',
    }
  if (kind === 'cross')
    return {
      inputs,
      nodes: [{ id: 'interaction', from: ['query', 'document'], block: 'cross-attention' }],
      output: 'interaction',
    }
  return {
    inputs,
    nodes: [
      { id: 'tokens', from: 'document', block: { name: 'project', width: 64 } },
      { id: 'memory', from: 'query', share: 'tokens' },
      { id: 'context', from: 'tokens', block: 'transformer', repeat: 4 },
      { id: 'scan', from: 'context', block: 'mamba', repeat: 2 },
      { id: 'experts', from: 'scan', block: 'moe', repeat: 4 },
      { id: 'interaction', from: ['experts', 'memory'], block: 'cross-attention' },
    ],
    output: 'interaction',
  }
}

function rowsOf(net, full) {
  const rows = []
  const levels = new Map()
  const widths = s.form.matches.network_widths || {}
  const add = (item, level) => {
    if (!rows[level]) rows[level] = []
    rows[level].push(item)
    levels.set(item.id, level)
  }
  for (const [i, entry] of list(net.inputs).entries()) {
    if (!entry?.id) continue
    add(
      {
        id: entry.id,
        detail: entry.source,
        title: entry.context ? t('原生图文', 'Image + text') : nameOf(entry.encoder) || 'main',
        key: 'inputs.' + i,
        parents: [],
        type: 'input',
      },
      0,
    )
  }
  const pending = list(net.nodes)
    .map((node, i) => ({ node, i }))
    .filter(({ node }) => node?.id)
  while (pending.length) {
    const index = pending.findIndex(({ node }) => refs(node).every((k) => levels.has(k)))
    const { node: n, i } = pending.splice(Math.max(index, 0), 1)[0]
    const parents = refs(n).filter((k) => levels.has(k))
    const level = 1 + Math.max(0, ...parents.map((k) => levels.get(k)))
    const repeat = n.repeat > 1 ? ' × ' + n.repeat + (n.tie ? ' ↻' : '') : ''
    const title = n.share ? t('共享 ', 'Share ') + n.share : (nameOf(n.block) || '?') + repeat
    const count = s.inspection?.architecture.stages['network.' + n.id]?.parameters
    add(
      {
        id: n.id,
        parents,
        title,
        key: 'nodes.' + i,
        type: parents.length > 1 ? 'join' : 'block',
        detail: [
          widths[n.id] && 'H ' + widths[n.id],
          count && num(count) + ' params',
          net.output === n.id ? t('输出', 'Output') : '',
        ]
          .filter(Boolean)
          .join(' · '),
      },
      level,
    )
  }
  if (full && levels.has(net.output)) {
    let last = net.output
    const { raw, selected } = s.form
    const addStep = (id, title, detail) => {
      add({ id, parents: [last], title, detail, type: 'post' }, rows.length)
      last = id
    }
    addStep('01 · ' + t('读出', 'Readout'), selected.readouts, raw.name)
    for (const [i, v] of list(raw.projector).entries())
      addStep('02 · ' + (i + 1), v?.share != null ? '↻ ' + v.share : nameOf(v), v?.output_size)
    const level = rows.length
    for (const task of list(selected.types))
      add(
        {
          id: '→ ' + task,
          title: nameOf(raw.heads?.[task] || raw.head) || 'linear',
          type: 'post',
          parents: [last],
          detail: t('评分头', 'Scoring head'),
        },
        level,
      )
  }
  return rows.filter(Boolean)
}

// Screen diagrams inherit the UI theme. Downloads use literal colors so the
// SVG can be read by standalone viewers without the workbench stylesheet.
const printColors = {
  ink: '#141921', sub: '#525e70', surface: '#ffffff', bg: '#f8f9fc', line: '#e1e6ed',
  accent: '#235cdb', wire: '#7094d6', purple: '#7351bb', cyan: '#087793', red: '#be3547',
  tint: '#eaf1ff', soft: '#f6f8fb', input: '#e9f7fc', join: '#f3efff', invalid: '#ffeff0',
}
export const diagramColor = (standalone) => (key) =>
  standalone ? printColors[key] : 'var(--' + key + ')'

// Measure each label before laying out ranks. Skipped ranks use an outside rail.
export function tokenDiagram(net, full = false, paint = diagramColor(false)) {
  const rows = rowsOf(net, full)
  const positions = new Map()
  const links = [],
    nodes = []
  const measure = document.createElement('canvas').getContext('2d')
  const wrap = (value, font) => {
    measure.font = font + 'px system-ui, sans-serif'
    const result = ['']
    for (const ch of String(value ?? '')) {
      if (measure.measureText(result.at(-1) + ch).width > 143) result.push(ch)
      else result[result.length - 1] += ch
    }
    return result
  }
  const spans = (parts, y, size, fill, bold = false) =>
    h`<text x="84" y="${y}" text-anchor="middle" font-size="${size}" font-weight="${bold ? 650 : 500}" fill="${fill}">${parts.map((v, i) => h`<tspan x="84" dy="${i ? 16 : 0}">${v}</tspan>`)}</text>`
  const columns = Math.max(2, ...rows.map((row) => row.length))
  const width = columns * 184 + 16
  let top = 12
  const marker = full ? 'reviewArrow' : 'graphArrow'
  const diagnostics = s.form.matches.diagnostics || []
  for (const [level, row] of rows.entries()) {
    // Keep parallel towers over their own inputs, even for forward references.
    const center = (item) =>
      item.parents.reduce((sum, key) => sum + (positions.get(key)?.x ?? 0), 0) /
      Math.max(item.parents.length, 1)
    row.sort((a, b) => center(a) - center(b))
    let height = 0
    for (const [i, item] of row.entries()) {
      const title = wrap(item.title, 13),
        id = wrap(item.id, 11),
        detail = item.detail ? wrap(item.detail, 11) : []
      const size = 15 + 16 * (title.length + id.length + detail.length)
      height = Math.max(size, height)
      const x =
        row.length === 1 && item.parents.length === 1
          ? (positions.get(item.parents[0])?.x ?? width / 2)
          : width / 2 + (i - (row.length - 1) / 2) * 184
      const invalid = diagnostics.some((issue) =>
        issue.fields?.some(
          (k) => k === 'network.' + item.key || k.startsWith('network.' + item.key + '.'),
        ),
      )
      const color = paint(invalid ? 'red' : { input: 'cyan', join: 'purple', post: 'sub' }[item.type] || 'accent')
      const fill = paint(invalid ? 'invalid' : { input: 'input', join: 'join', post: 'soft' }[item.type] || 'tint')
      const action =
        !full && item.key
          ? h`role="button" tabindex="0" data-action="editStream" data-value="${item.key}"`
          : ''
      nodes.push(h`<g transform="translate(${x - 84} ${top})" ${action}>
        <title>${item.id} · ${item.title} · ${item.detail}</title>
        <rect width="168" height="${size}" rx="9" fill="${fill}" stroke="${color}" stroke-opacity="${invalid ? 1 : 0.35}"/>
        ${spans(id, 17, 11, color)}
        ${spans(title, 19 + 16 * id.length, 13, paint('ink'), true)}
        ${spans(detail, 19 + 16 * (id.length + title.length), 11, color)}
      </g>`)
      const ports = [...item.parents].sort(
        (a, b) => (positions.get(a)?.x ?? 0) - (positions.get(b)?.x ?? 0),
      )
      for (const [j, parent] of ports.entries()) {
        const from = positions.get(parent)
        if (!from) continue
        const dest = x + (j - (item.parents.length - 1) / 2) * 30
        const start = from.bottom
        const path =
          level - from.level > 1
            ? `M${from.x} ${start} V${start + 12} H${from.x > width / 2 ? width - 6 : 6} V${top - 12} H${dest} V${top - 3}`
            : from.x === dest
              ? `M${dest} ${start} V${top - 3}`
              : `M${from.x} ${start} V${top - 15} H${dest} V${top - 3}`
        links.push(
          h`<path d="${path}" fill="none" stroke="${paint('wire')}" stroke-width="1.5" stroke-linejoin="round" marker-end="url(#${marker})"/>`,
        )
      }
      positions.set(item.id, { x, bottom: top + size, level })
    }
    top += height + 32
  }
  return h`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${Math.max(24, top - 20)}" width="${width}" font-family="system-ui,sans-serif">
    <defs><marker id="${marker}" viewBox="0 0 8 8" refX="6" refY="4" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L7 4L0 8Z" fill="${paint('wire')}"/></marker></defs>
    ${full && h`<rect width="100%" height="100%" fill="${paint('bg')}"/>`}
    ${links}${nodes}
  </svg>`
}

export function tokenCanvas(net) {
  if (!net)
    return btn(
      'startNetwork',
      t('多输入与自定义网络', 'Multi-input & custom network'),
      'components',
      'new-network',
    )
  return h`<div class="token-graph" data-slot="blocks">
    <div class="between"><b>${t('词元计算图', 'Token graph')}</b><small>${list(net.inputs).length} ${t('路输入', 'inputs')} · ${list(net.nodes).length} ${t('个节点', 'nodes')}</small>
    ${btn('clearNetwork', t('移除图', 'Remove graph'), 'x', 'small ghost danger')}</div>
    <div class="token-board">${tokenDiagram(net)}</div>
    <div class="row">${btn('editStream', t('输入', 'Input'), 'plus', 'small', 'inputs')}${btn('editStream', t('网络块', 'Block'), 'plus', 'small', 'nodes')}
    ${btn('chooseOutput', t('输出', 'Output'), 'tune', 'small')}</div></div>`
}

const graph = () => s.form.raw.network
const streams = () => list(graph()?.inputs)
const nodes = () => list(graph()?.nodes)
const names = () => [...streams(), ...nodes()].map((n) => n?.id).filter(Boolean)
const childrenOf = (id) => {
  const found = new Set(id ? [id] : [])
  for (let i = 0; i < nodes().length; i++) {
    for (const n of nodes())
      if (n && (found.has(n.share) || refs(n).some((k) => found.has(k)))) found.add(n.id)
  }
  return found
}
const blockKey = (b) => b.name + (b.pack ? '@' + b.source : '')
function selectBlock(node) {
  const key = $('#opType').value
  const part = blocks().find((c) => blockKey(c) === key)
  if (!key) {
    $('#opOptions').innerHTML =
      h`<small>${t('请手动选择一个可用的网络块。', 'Select an available block.')}</small>`
    return
  }
  const reused = key.startsWith('@') && nodes().find((n) => n?.id === key.slice(1))
  const arity = part?.arity || refs(reused || {}).length || 1
  const exclude = childrenOf(node?.id)
  const ids = names().filter((id) => !exclude.has(id))
  const from = refs(node || {})
  const entry = node?.block
  const old = entry?.options || entry
  const params = Object.entries(part?.parameters || {})
  $('#opOptions').innerHTML = h`
  <small>${part ? t(descriptions[part.name] || part.description, part.description) : t('复用所选节点的整组参数。', 'Reuse the selected stack and its parameters.')}</small>
  <div class="op-grid">${Array.from(
    { length: arity },
    (
      _,
      i,
    ) => h`<label>${key === 'cross-attention' ? (i ? t('键和值', 'Key & value') : t('查询', 'Query')) : t('输入 ', 'Input ') + (i + 1)}
    <select data-op-ref>${options([['', t('选择来源', 'Select source')], ...ids], from[i] || (!i ? graph().output : ''))}</select></label>`,
  )}
   ${
     part &&
     arity === 1 &&
     h`<label>${t('重复层数', 'Repeat')}<input id="opRepeat" type="number" min="1" max="128" value="${node?.repeat || 1}"></label>
    <label class="op-toggle"><input id="opTie" type="checkbox" ${node?.tie && 'checked'}>${t('重复层共享参数', 'Tie repeated layers')}</label>`
   }
   ${params.map(([name, rule]) => {
     const value = nameOf(entry) === part.name ? (old?.[name] ?? rule.default) : rule.default
     const choices = rule.enum || (rule.type === 'boolean' ? ['true', 'false'] : null)
     return h`<label>${name}${
       choices
         ? h`<select data-op-param="${name}">${options(choices.map(String), String(value))}</select>`
         : h`<input data-op-param="${name}" value="${typeof value === 'object' ? JSON.stringify(value) : value}" placeholder="${rule.type}" />`
     }</label>`
   })}
  </div>`
}

export function networkActions(update) {
  const apply = async (network, extra = {}) => {
    if (s.parseError || s.form?.source !== s.source)
      throw Error(t('请等草稿解析完成。', 'Wait for draft parsing.'))
    actions.close()
    await update({ ...extra, network })
  }
  actions.startNetwork = () =>
    modal(
      t('新建计算图', 'Create a token graph'),
      h`
    <small>${t('选择起点，再点击画布节点编辑输入、连接和参数。只添加 network 字段。', 'Choose a starting graph. Click nodes to edit inputs, edges and parameters. Only network is added.')}</small>
    ${[
      ['single', t('单路投影', 'Single stream'), 'prompt → main → project'],
      ['dual', t('双塔编码', 'Dual tower'), 'question + state → pool × 2 → concat'],
      [
        'retrieval',
        t('双塔检索 · 需 matching 任务', 'Retrieval · requires matching'),
        'state.query + state.document → q, d → cosine',
      ],
      [
        'native-image',
        t('原生图文 · Qwen3.5', 'Native vision · Qwen3.5'),
        'state.image + prompt → M-RoPE → pool',
      ],
      [
        'image-retrieval',
        t('图文检索 · 双塔', 'Image retrieval · dual tower'),
        'state.caption + state.image → q, d → cosine',
      ],
      [
        'image-fusion',
        t('图文融合 · 交叉注意力', 'Vision fusion · cross-attention'),
        'Text × Vision → Cross-attention → Gate',
      ],
      ['cross', t('交叉注意力', 'Cross-attention'), 'question × state → cross-attention'],
      [
        'hybrid',
        t('混合网络 · 需冻结主干', 'Hybrid · requires frozen backbone'),
        'Embedding → Transformer × 4 → Mamba × 2 → MoE × 4 → Cross-attention',
      ],
    ].map(([id, label, detail]) =>
      btn('insertNetwork', h`<b>${label}</b><small>${detail}</small>`, '', 'op-preset', id),
    )}`,
    )
  actions.insertNetwork = (kind) => apply(preset(kind))
  actions.clearNetwork = () => {
    if (confirm(t('从草稿中移除整个计算图？', 'Remove the entire graph from this draft?')))
      return apply(null)
  }
  actions.chooseOutput = () =>
    modal(
      t('读出来源', 'Readout source'),
      h`<select id="opOut">${options(
        nodes()
          .map((n) => n?.id)
          .filter(Boolean),
        graph().output,
      )}</select>`,
      btn('changeOutput', t('应用', 'Apply'), 'check', 'primary'),
    )
  actions.changeOutput = () => apply({ ...graph(), output: $('#opOut').value })
  let current
  actions.editStream = (path, _, preferred) => {
    const [group, idx] = path.split('.')
    const index = idx == null ? -1 : Number(idx)
    const input = group === 'inputs'
    const item = graph()?.[group]?.[index]
    current = { group, index, item }
    const encoderOptions = s.catalog.filter(
      (c) => c.group === 'encoders' && !c.error && !c.unresolved,
    )
    const encoderName = nameOf(item?.encoder)
    const encoders = [
      ['main', t('主干 · 共享权重', 'Main · shared weights')],
      ['embedding', t('主干词嵌入 + 位置编码', 'Embedding + positions')],
      ...encoderOptions.map((c) => [c.name, c.name + ' · ' + c.modality]),
      ...list(s.form.raw.features?.backbones).map((path, i) => [
        'aux.' + i,
        'aux.' + i + ' · ' + String(path).split('/').at(-1),
      ]),
    ]
    const blocked = childrenOf(item?.id)
    const name = nameOf(item?.block)
    const pin = String(s.form.raw.sources?.['blocks/' + name] || '').split('==')[0]
    const found = blocks().find((c) => c.name === name && (pin ? c.source === pin : !c.pack))
    const chosen =
      preferred ||
      (item?.share ? '@' + item.share : found ? blockKey(found) : item ? '' : 'project')
    const parts = blocks().map((c) => [blockKey(c), blockKey(c)])
    const share = nodes()
      .filter((n) => n?.id && !blocked.has(n.id))
      .map((n) => ['@' + n.id, t('共享 · ', 'Share · ') + n.id])
    if (![...parts, ...share].some(([key]) => key === chosen))
      parts.unshift(['', t('不可用 · ', 'Unavailable · ') + (name || item?.share || '?')])
    if (input && item?.encoder && !encoders.some(([key]) => key === encoderName))
      encoders.unshift(['', t('不可用 · ', 'Unavailable · ') + item.encoder])
    modal(
      input ? t('输入分支', 'Input stream') : t('网络块', 'Network block'),
      h`
    <label>${t('节点名称', 'Node ID')}<input id="opName" value="${item?.id}" placeholder="${input ? 'query' : 'hidden'}" ${item && 'readonly'}></label>
    ${
      input
        ? h`<label>${t('数据来源', 'Source')}<input id="opSource" value="${item?.source || 'state'}" list="opSources"><datalist id="opSources">${options(['state', 'question', 'prompt', 'instructions', 'state.query', 'state.document', 'state.image', 'state.caption'])}</datalist></label>
     <small>${t('state 为原始材料，question 包含问题和选项。使用 state.字段名 读取独立文本。', 'Use state for material, question for the question and options, or state.key for a separate text field.')}</small>
     <label>${t('编码器', 'Encoder')}<select id="opEncoder" data-change="mediaEncoder">${options(encoders, encoderName || 'main')}</select></label>
     <div id="mediaSettings" class="stack" hidden>
       <label>${t('输入预处理', 'Input transform')}<select id="opTransform">${options(
         s.catalog
           .filter((c) => c.group === 'transforms' && !c.error && !c.unresolved)
           .map((c) => c.name),
         nameOf(item?.transform) || 'rgb',
       )}</select></label>
       <label>${t('图像边长 · 像素', 'Image size · px')}<input id="opSize" type="number" min="32" max="1024" step="32" value="${item?.transform?.size ?? item?.transform?.options?.size ?? 128}"></label>
       <label>${t('特征输出', 'Output')}<select id="opContext" data-change="mediaContext">${options(
         [
           ['', t('独立视觉塔', 'Independent tower')],
           ['prompt', t('原生图文 · 主干权重', 'Native image + prompt')],
         ],
         item?.context || '',
       )}</select></label>
       <label id="mediaPath">${t('视觉权重 · 留空使用主干', 'Vision checkpoint · defaults to main')}<input id="opCheckpoint" list="visionWeights" value="${item?.checkpoint || ''}"><datalist id="visionWeights">${options(s.data.weights.map((p) => '../'.repeat(s.recipePath.split('/').length - 1) + p))}</datalist></label>
       <small>${t('图像来源使用 state.image。Qwen3.5 的边长须为 32 的倍数。', 'Use state.image for the image. Qwen3.5 requires multiples of 32.')}</small>
     </div>`
        : h`<label>${t('算子或共享层', 'Block or shared stack')}<select id="opType" data-change="opType">${options([...parts, ...share], chosen)}</select></label>
      <div id="opOptions"></div>
      ${!item && h`<label class="op-toggle"><input type="checkbox" id="opFinal">${t('将该节点设为读出来源', 'Use this node for readout')}</label>`}`
    }`,
      [
        index >= 0 && btn('deleteStream', t('移除', 'Remove'), 'x', 'danger ghost'),
        btn('applyStream', t('应用', 'Apply'), 'check', 'primary'),
      ],
    )
    if (!input) selectBlock(item)
    else changes.mediaEncoder()
  }
  changes.mediaEncoder = () => {
    $('#mediaSettings').hidden = !s.catalog.some(
      (c) => c.group === 'encoders' && c.name === $('#opEncoder').value,
    )
    changes.mediaContext()
  }
  changes.mediaContext = () => ($('#mediaPath').hidden = $('#opContext').value === 'prompt')
  changes.opType = () => selectBlock(current.item)
  actions.deleteStream = () => {
    const { group, index, item } = current
    if (
      nodes().some((n) => n && (n.share === item.id || refs(n).includes(item.id))) ||
      graph().output === item.id
    )
      throw Error(
        t(
          '此节点仍被引用，请先修改下游连接或读出来源。',
          'This node is still referenced. Change consumers or output first.',
        ),
      )
    return apply({ ...graph(), [group]: graph()[group].filter((_, i) => i !== index) })
  }
  actions.applyStream = () => {
    const { group, index } = current
    const id = $('#opName').value.trim()
    if (!/^[A-Za-z][\w-]*$/.test(id) || (index < 0 && names().includes(id)))
      throw Error(
        t('请使用不重复且以字母开头的英文名称。', 'Enter a unique ID starting with a letter.'),
      )
    const next = { ...graph(), [group]: [...list(graph()[group])] }
    const value = { id }
    const extra = {}
    if (group === 'inputs') {
      value.source = $('#opSource').value.trim()
      value.encoder = $('#opEncoder').value
      if (!$('#mediaSettings').hidden) {
        const item = current.item
        const original = item?.transform
        const transform = $('#opTransform').value
        if (nameOf(item?.encoder) === value.encoder) value.encoder = item.encoder
        value.transform = nameOf(original) === transform ? structuredClone(original) : transform
        if (transform === 'rgb')
          value.transform = { name: transform, size: Number($('#opSize').value) }
        if ($('#opContext').value) value.context = 'prompt'
        else if ($('#opCheckpoint').value.trim()) value.checkpoint = $('#opCheckpoint').value.trim()
      }
      if (!value.encoder) throw Error(t('请选择可用的编码器。', 'Select an available encoder.'))
    } else {
      const from = $$('[data-op-ref]').map((v) => v.value)
      if (from.some((k) => !k)) throw Error(t('请选择全部输入。', 'Select all inputs.'))
      value.from = from.length === 1 ? from[0] : from
      const key = $('#opType').value
      if (key.startsWith('@')) value.share = key.slice(1)
      else {
        const c = blocks().find((part) => blockKey(part) === key)
        if (!c) throw Error(t('请选择可用的网络块。', 'Select an available block.'))
        const params = {}
        for (const input of $$('[data-op-param]')) {
          const name = input.dataset.opParam
          const rule = c.parameters[name]
          if (input.value === '') continue
          let v = input.value
          if (rule.type !== 'string') {
            try {
              v = JSON.parse(v)
            } catch {
              throw Error(name + t(' 的参数格式有误。', ' has an invalid value.'))
            }
          }
          if (v !== rule.default) params[name] = v
        }
        value.block = Object.keys(params).length ? { name: c.name, ...params } : c.name
        const pin = 'blocks/' + c.name
        if (c.pack || s.form.raw.sources?.[pin])
          extra.sources = { [pin]: c.pack?.version ? c.source + '==' + c.pack.version : c.source }
        const repeat = Number($('#opRepeat')?.value ?? 1)
        if (repeat !== 1) value.repeat = repeat
        if ($('#opTie')?.checked) value.tie = true
      }
      if ($('#opFinal')?.checked) next.output = id
    }
    next[group][index < 0 ? next[group].length : index] = value
    return apply(next, extra)
  }
  document.addEventListener('keydown', (e) => {
    if ((e.key === 'Enter' || e.key === ' ') && e.target.matches?.('g[data-action=editStream]')) {
      e.preventDefault()
      actions.editStream(e.target.dataset.value)
    }
  })
}
