import {
  h,
  $,
  t,
  num,
  pct,
  size,
  title,
  short,
  btn,
  modal,
  head,
  empty,
  panel,
  table,
  select,
  actions,
  changes,
  state as s,
  edit,
  api,
  device,
  blobDownload,
  notify,
} from './ui.js'

const lab = {}
const json = (value) => h`<pre class="detail-json">${JSON.stringify(value, null, 2)}</pre>`
const query = (key, params) => api(key + '?' + new URLSearchParams(params))
const field = (name, body) => h`<label>${name}${body}</label>`
const tiles = (items) =>
  h`<div class="lab-tiles">${items.map(([name, value, desc]) => h`<div class="card pad"><small>${name}</small><strong>${value}</strong><small>${desc}</small></div>`)}</div>`
const command = (action, label, key = '', icon = 'arrow', style = 'small') =>
  btn(action, label, icon, style, key, !edit())
const plain = (value) => JSON.stringify(value).slice(0, 180)
const updated = () => {
  actions.close()
  return s.refresh()
}
const choose = (id, items, placeholder) => select(id, items, lab[id], placeholder)
for (const k of [
  'dataset',
  'report',
  'predictions',
  'secondaryPath',
  'stateMode',
  'labRecipe',
  'filterMode',
])
  changes[k] = (v) => {
    lab[k] = v
    lab.offset = 0
    return s.render()
  }
const count = (t) => t?.count ?? 0

export async function datasets() {
  const list = s.data.datasets
  const label = t('数据集', 'Datasets')
  const path = list.includes(lab.dataset) ? lab.dataset : list[0]
  const heading = head(
    label,
    t(
      '查看标注、检查重复记录，或核对分词和取分位置。',
      'Review labels, duplicates and exact scoring tokens.',
    ),
    command('renderRow', t('渲染预览', 'Render row'), '', 'code', 'primary'),
  )
  if (!path)
    return h`${heading}${empty(t('把数据放入项目的 data 目录', 'Add files to the project data folder'), 'JSONL · JSON · CSV · Parquet')}`
  lab.dataset = path
  const res = await query('dataset', { path, offset: lab.offset || 0, search: lab.search || '' })
  const offset = res.offset,
    items = res.items
  lab.items = items
  return h`${heading}
 <div class="card pad between"><div class="row">${choose('dataset', list, label)}<input type="search" id="searchData" placeholder="${t('搜索问题、文本、标签', 'Search questions and labels')}" value="${lab.search || ''}">${btn('filterData', t('搜索', 'Search'), 'search')}</div><div class="row">${command('dataStats', t('质量检查', 'Inspect'), '', 'chart')}${command('convertData', t('转换与拆分', 'Transform'), '', 'swap')}</div></div>
 ${panel(
   t('原始记录', 'Records') + ' · ' + res.total,
   table(
     [t('行号', 'Line'), t('材料', 'State'), t('问题', 'Questions'), t('标签', 'Targets'), ''],
     items.map(({ line, record }, i) => [
       line,
       h`<div class="lab-text">${plain(record.state ?? '')}</div>`,
       Object.keys(record.questions || {}).length,
       h`<div class="lab-text">${plain(record.targets || {})}</div>`,
       btn('inspectRow', t('详情', 'View'), 'file', 'small', i),
     ]),
   ),
   [
     btn('prevData', '←', '', 'small', '', offset === 0),
     offset + 1 + ' – ' + (offset + items.length),
     btn('nextData', '→', '', 'small', '', offset + items.length >= res.total),
   ],
 )}`
}
actions.prevData = () => {
  lab.offset = Math.max(0, lab.offset - 20)
  return s.render()
}
actions.nextData = () => {
  lab.offset = (lab.offset || 0) + 20
  return s.render()
}
actions.filterData = () => {
  lab.offset = 0
  lab.search = $('#searchData').value
  return s.render()
}
actions.inspectRow = (i) =>
  modal(
    t('记录', 'Record') + ' · ' + lab.items[i].line,
    json(lab.items[i].record),
    command('renderRow', t('查看分词', 'Preview tokens'), lab.items[i].line, 'code'),
    true,
  )
actions.renderRow = (line) =>
  modal(
    t('配方渲染', 'Rendered prompt'),
    h`${field(t('配方', 'Recipe'), choose('labRecipe', s.data.recipes, 'Recipe'))}<div class="two">${field(t('划分', 'Split'), select('split', ['train', 'validation', 'calibration', 'test']))}${field(t('行号', 'Line'), h`<input type="number" id="recordLine" min="1" value="${line || 1}">`)}</div><div id="rendered"></div>`,
    [
      command('validateData', t('校验全量数据', 'Validate all'), '', 'check'),
      command('previewRecord', t('渲染', 'Render'), '', 'arrow', 'primary'),
    ],
    true,
  )
actions.validateData = async () => {
  $('#rendered').innerHTML = json(
    await api('data', {
      action: 'validate',
      path: $('[data-change=labRecipe]', $('#modal')).value,
    }),
  )
}
actions.previewRecord = async () => {
  const res = await api('data', {
    action: 'preview',
    path: $('[data-change=labRecipe]', $('#modal')).value,
    split: $('[data-change=split]').value,
    line: Number($('#recordLine').value),
  })
  $('#rendered').innerHTML =
    h`<details><summary>${t('原始记录', 'Original record')}</summary>${json(res.record)}</details>${Object.entries(res.rendered).map(([key, { prompt, tokens, ...other }]) => h`<h3>${key} · ${tokens} tokens</h3><pre>${prompt}</pre>${json(other)}`)}`
}
actions.dataStats = async () => {
  const row = (await api('data', { action: 'inspect', path: lab.dataset })).splits.train
  modal(
    t('标注质量', 'Label quality'),
    h`${tiles([
      [t('记录', 'Records'), row.records],
      [t('问题', 'Questions'), row.questions],
      [t('重复', 'Duplicates'), count(row.duplicate_records)],
      [t('标签冲突', 'Conflicts'), count(row.conflicting_targets)],
    ])}
 ${table(
   [t('任务', 'Task'), t('数量', 'Count'), t('标签分布', 'Distribution')],
   Object.entries(row.by_task).map(([k, v]) => [k, v.count, plain(v.accepted_labels)]),
 )}${json(row)}`,
    '',
    true,
  )
}
actions.convertData = () =>
  modal(
    t('另存数据集', 'Save a new dataset'),
    h`${field(
      t('操作', 'Operation'),
      select('dataOp', [
        ['convert', t('转换格式', 'Convert')],
        ['deduplicate', t('去重', 'Deduplicate')],
        ['split', t('分层拆分', 'Split')],
      ]),
    )}${field(t('目标文件，拆分时填目录', 'Output path, directory for split'), h`<input id="dest" value="data/clean.jsonl">`)}${field(t('验证集占比', 'Validation fraction'), h`<input id="fraction" type="number" step=".05" min=".01" max=".99" value=".2">`)}`,
    command('saveData', t('生成', 'Save'), '', 'check', 'primary'),
  )
actions.saveData = async () => {
  await api('data', {
    path: lab.dataset,
    output: $('#dest').value,
    action: $('[data-change=dataOp]').value,
    fraction: Number($('#fraction').value),
  })
  return updated()
}

export function analysis() {
  const recipes = s.data.recipes
  return h`${head(t('模型分析', 'Model analysis'), t('静态估算不加载权重。性能剖析和自动调优会在所选设备短暂训练。', 'Estimates use model geometry. Profiling and tuning train short trials on the selected device.'))}
 <div class="card pad row">${field(t('配方', 'Recipe'), choose('labRecipe', recipes, 'Recipe'))}${field(t('计算设备', 'Device'), device())}</div>
 <div class="lab-tiles">${[
   [
     'analyze',
     t('结构与资源', 'Architecture'),
     t('参数、LoRA 注入、张量形状、显存预算', 'Parameters, adapters, shapes and memory'),
   ],
   [
     'profile',
     t('性能剖析', 'Profile'),
     t('计时前向、反向、同步与优化器', 'Time forward, backward, synchronization and updates'),
   ],
   [
     'tune',
     t('自动调优', 'Tune'),
     t('实测四组配置，保留 15% 显存余量', 'Measure four configurations with 15% headroom'),
   ],
 ].map(
   ([key, name, desc]) =>
     h`<section class="card pad"><h2>${name}</h2><p>${desc}</p>${btn('labJob', t('运行', 'Run') + ' ' + key, 'play', 'primary', key, !edit() || !recipes.length)}</section>`,
 )}</div>
 ${panel(
   t('分析历史', 'Recent analyses'),
   table(
     [t('配方', 'Recipe'), t('工具', 'Tool'), t('状态', 'Status'), ''],
     s.data.jobs
       .filter((j) => ['analyze', 'tune', 'profile'].includes(j.action))
       .map((j) => [
         short(j.target),
         j.action,
         j.status,
         btn('job', t('查看', 'Open'), 'arrow', 'small', j.id),
       ]),
   ),
 )}`
}
actions.labJob = (action) => s.launch({ action, path: $('[data-change=labRecipe]').value })
export function performance(r) {
  if (r.architecture) {
    const a = r.architecture
    return h`${tiles([
      [t('参数总数', 'Parameters'), num(a.parameters, 0)],
      [t('可训练', 'Trainable'), pct(a.trainable_fraction), num(a.trainable, 0)],
      ['LoRA', a.injections.length],
      [t('预估峰值', 'Est. peak'), size(r.memory_bytes.estimated_peak)],
    ])}
 ${r.warnings.map((w) => h`<p class="warning">${w}</p>`)}
 ${panel(
   r.model_type,
   table(
     [t('模块', 'Module'), t('类型', 'Class'), t('参数', 'Parameters'), t('可训练', 'Trainable')],
     a.tree.map((n) => [
       h`<span style="padding-inline-start:${12 * n.depth}px">${n.name}</span>`,
       n.class,
       num(n.parameters, 0),
       num(n.trainable, 0),
     ]),
   ),
 )}
 ${panel(t('规模估计', 'Budget'), json({ shapes: r.shapes, memory: r.memory_bytes, steps: r.steps, tokens: r.tokens, flops: r.estimated_flops, compute_seconds: r.estimated_compute_seconds, assumptions: r.assumptions }))}`
  }
  if (r.trials)
    return h`${panel(t('推荐配置', 'Recommended settings'), json(r.recommended))}${table(
      ['#', 'Q/s', 'Tokens/s', t('峰值', 'Peak'), t('状态', 'Status')],
      r.trials.map((v, i) => [
        i + 1,
        num(v.questions_per_second),
        num(v.tokens_per_second),
        size(v.peak_bytes),
        v.accepted ? '✓' : v.error || '—',
      ]),
    )}`
  return h`${tiles([
    ['Q/s', num(r.questions_per_second)],
    ['Tokens/s', num(r.tokens_per_second)],
    [t('峰值', 'Peak'), size(r.peak_bytes)],
  ])}${panel(t('阶段耗时', 'Timings'), h`<div class="pad">${Object.entries(r.seconds).map(([k, v]) => h`<div class="lab-bar"><span>${k}</span><progress max="${Math.max(0.001, ...Object.values(r.seconds))}" value="${v}"></progress>${num(v, 4)} s</div>`)}${r.suggestions.map((x) => h`<p>${x}</p>`)}</div>`)}`
}

function line(points, name) {
  const coords = points.map(([x, y]) => [8 + 184 * x, 98 - 90 * y])
  return h`<figure><figcaption>${name}</figcaption><svg viewBox="0 0 200 106"><path d="M8 8V98H192" fill="none" stroke="var(--line)"/><polyline points="${coords.map((p) => p.join(',')).join(' ')}" fill="none" stroke="var(--accent)" stroke-width="2"/>${coords.length < 60 && coords.map(([x, y]) => h`<circle cx="${x}" cy="${y}" r="2.5" fill="var(--accent)"/>`)}</svg></figure>`
}
function quality(name, r) {
  const bins = r.calibration || []
  const ids = (r.classes || []).map((c) => c.index)
  return panel(
    name + ' · ' + r.count,
    h`<div class="pad"><div class="lab-scores">${['accuracy', 'f1', 'weighted_f1', 'precision', 'recall', 'roc_auc', 'pr_auc', 'nll', 'brier', 'ece', 'expected_level_mae'].filter((k) => Number.isFinite(r[k])).map((k) => h`<div><small>${k}</small><b>${num(r[k], 4)}</b></div>`)}</div>
 <div class="lab-tiles">${
   bins.length > 0 &&
   line(
     bins.filter((b) => b.count).map((b) => [b.confidence, b.accuracy]),
     t('置信度与准确率', 'Calibration'),
   )
 }${
   bins.length > 0 &&
   line(
     bins.map((b) => [b.lower, b.count / r.count]),
     t('置信度分布', 'Confidence'),
   )
 }${r.roc && line(r.roc, 'ROC')}${r.pr && line(r.pr, 'PR')}</div>
 ${
   r.confusion &&
   h`<details><summary>${t('混淆矩阵 · 真实 × 预测', 'Confusion · actual × predicted')}</summary>${table(
     ['', ...ids],
     r.confusion.map((row, i) => [ids[i], ...row]),
   )}</details>`
 }</div>`,
  )
}
export async function evaluations() {
  const { reports, predictions } = await api('evaluations')
  const label = t('评测中心', 'Evaluation')
  const heading = head(
    label,
    t(
      '比较类别表现、校准误差和逐题预测。',
      'Inspect classes, calibration and per-question predictions.',
    ),
    [
      select(
        'evaluationRun',
        s.data.runs.filter((r) => r.checkpoint).map((r) => [r.directory, title(r)]),
      ),
      command('labEvaluate', t('评测验证集', 'Evaluate validation'), '', 'play', 'primary'),
    ],
  )
  if (!reports.length)
    return h`${heading}${empty(t('当前没有评测报告', 'No reports yet'), t('在实验详情中运行评测。', 'Evaluate a checkpoint to begin.'))}`
  const path = reports.includes(lab.report) ? lab.report : reports[0]
  const result = await query('evaluation', { path })
  const lens = Object.entries(result.lengths || {})
  const current = predictions.includes(lab.predictions)
    ? lab.predictions
    : predictions.includes(path.replace(/json$/, 'jsonl'))
      ? path.replace(/json$/, 'jsonl')
      : predictions[0]
  return h`${heading}<div class="card between pad">${select('report', reports, path, label)}<a class="button" download href="/api/evaluation?download=true&path=${encodeURIComponent(path)}">HTML ↓</a></div>
 ${Object.entries(result.metrics || {}).map(([k, row]) => quality(k, row))}
 ${lens.length > 0 && panel(t('词元长度分布', 'Token lengths'), h`<div class="pad">${lens.slice(0, 20).map(([k, v]) => h`<div class="lab-bar"><span>${k}</span><progress value="${v}" max="${Math.max(...lens.map((a) => a[1]))}"></progress><b>${v}</b></div>`)}</div>`)}
 ${
   current &&
   panel(
     t('逐题分析', 'Error explorer'),
     h`<div class="pad stack"><div class="row">${select('predictions', predictions, current)}${select('secondaryPath', [['', t('选择对照', 'Compare with')], ...predictions.filter((p) => p !== current)], lab.secondaryPath)}</div>
 <div class="row">${select(
   'filterMode',
   [
     ['wrong', t('错题', 'Wrong')],
     ['all', t('全部', 'All')],
     ['disagreement', t('模型分歧', 'Disagreement')],
     ['intersection', t('共同错误', 'Common errors')],
   ],
   lab.filterMode,
 )}
 ${select('errorTask', [['', t('全部任务', 'All tasks')], ...Object.keys(result.metrics || {})])}<input id="filterLabel" placeholder="${t('目标类别', 'Target label')}"><input id="minConf" type="number" min="0" max="1" step=".1" value="0" aria-label="min"><input id="maxConf" type="number" min="0" max="1" step=".1" value="1" aria-label="max">${btn('filterErrors', t('筛选', 'Filter'), 'search', 'primary')}</div><div id="errors"></div></div>`,
   )
 }`
}
actions.labEvaluate = () =>
  s.launch({ action: 'evaluate', path: $('[data-change=evaluationRun]').value })
changes.report = (v) => {
  lab.report = v
  lab.predictions = ''
  return s.render()
}
actions.filterErrors = () => loadErrors(0)
actions.prevErrors = () => loadErrors(Math.max(0, lab.errorOffset - 50))
actions.nextErrors = () => loadErrors(lab.errorOffset + 50)
async function loadErrors(offset) {
  const { items: rows, more } = await query('errors', {
    paged: true,
    offset,
    task: $('[data-change=errorTask]').value,
    path: $('[data-change=predictions]').value,
    other: $('[data-change=secondaryPath]').value,
    mode: lab.filterMode || 'wrong',
    label: $('#filterLabel').value,
    minimum: $('#minConf').value,
    maximum: $('#maxConf').value,
  })
  lab.errorOffset = offset
  lab.errors = rows
  $('#errors').innerHTML = h`${table(
    [
      t('行', 'Line'),
      t('问题', 'Question'),
      t('目标', 'Target'),
      t('预测', 'Prediction'),
      t('置信度', 'Confidence'),
    ],
    rows.map((r) => [
      r.line,
      r.question_id,
      r.targets.join(', '),
      r.predictions.join(' / '),
      pct(r.confidence),
    ]),
  )}
 <div class="row">${btn('prevErrors', '←', '', 'small', '', !offset)}${rows.length ? offset + 1 : 0} – ${offset + rows.length}${btn('nextErrors', '→', '', 'small', '', !more)}${btn('saveErrors', t('下载当前结果', 'Download this page'), 'download')}</div>`
}
actions.saveErrors = () =>
  blobDownload('errors.jsonl', lab.errors.map((v) => JSON.stringify(v)).join('\n'))

export async function models() {
  const cards = await api('models')
  const services = s.data.jobs.filter((j) => j.action === 'serve' && j.status === 'running')
  return h`${head(t('模型仓库', 'Model registry'), t('登记独立版本，检查模型能力并运行本地推理服务。', 'Version exports and run a local inference service.'), [device(), command('registerModel', t('登记模型', 'Register'), '', 'plus', 'primary')])}
 ${
   services.length > 0 &&
   panel(
     t('在线服务', 'Local services'),
     table(
       [t('模型', 'Model'), t('端口', 'Port'), ''],
       services.map((j) => [
         short(j.target),
         j.port,
         h`<div class="row">${command('probeService', t('测试', 'Test'), j.id, 'play')}${command('stop', t('停止', 'Stop'), j.id, 'stop')}</div>`,
       ]),
     ),
   )
 }
 <div class="lab-tiles">${cards.map(
   (
     card,
   ) => h`<article class="card pad stack"><div class="between"><h2>${card.name}</h2><span class="pill">v${card.version}</span></div><small>${card.components.backbone.model_type} · ${card.components.head.type}</small>
 <p>${card.description || Object.keys(card.components.tasks).join(' · ')}</p>
 <div class="row">${command('serveModel', t('启动服务', 'Serve'), short(card.path), 'play', 'primary small')}${btn('modelCard', t('详情', 'Card'), 'file', 'small', card.key)}${command('removeModel', t('移除', 'Remove'), card.key, 'stop')}</div></article>`,
 )}</div>
 ${!cards.length && empty(t('暂无已登记版本', 'No registered versions'), t('先从训练检查点导出模型，然后登记一份独立副本。', 'Export a checkpoint, then register an independent copy.'))}`
}
actions.registerModel = async () => {
  const { reports } = await api('evaluations')
  modal(
    t('登记模型', 'Register export'),
    h`${field(t('导出目录', 'Export'), select('registerPath', s.data.models))}${field(t('仓库名', 'Name'), h`<input id="modelName" placeholder="review">`)}${field(t('说明', 'Description'), h`<input id="modelDescription">`)}${field(t('评测报告', 'Report'), select('modelReport', ['', ...reports]))}`,
    command('registerCopy', t('保存独立副本', 'Save a copy'), '', 'check', 'primary'),
  )
}
actions.registerCopy = async () => {
  await api('models', {
    action: 'register',
    path: $('[data-change=registerPath]').value,
    report: $('[data-change=modelReport]').value,
    name: $('#modelName').value,
    description: $('#modelDescription').value,
  })
  return updated()
}
actions.modelCard = async (key) =>
  modal(key, json(await api('models', { action: 'show', key })), '', true)
actions.removeModel = async (key) => {
  if (confirm(t('移到回收站？', 'Move to trash?') + ' ' + key)) {
    await api('models', { action: 'delete', key, apply: true })
    return updated()
  }
}
actions.serveModel = (path) =>
  modal(
    t('启动服务', 'Launch service'),
    h`<p>${path}</p><label>127.0.0.1<input id="port" value="8090" type="number" min="1024" max="65535"></label>`,
    command('startService', t('启动', 'Start'), path, 'play', 'primary'),
  )
actions.startService = (path) => s.launch({ action: 'serve', path, port: Number($('#port').value) })
actions.probeService = async (id) =>
  modal(
    t('服务测试', 'Service test'),
    h`${json(await api('service', { id }))}<textarea id="serviceInput" rows="8">${JSON.stringify({ state: 'Application complete', questions: { q: { type: 'noul', instructions: 'Complete?', criteria: { false: 'No', true: 'Yes' } } } }, null, 2)}</textarea><div id="serviceAnswer"></div>`,
    command('sendService', t('预测', 'Predict'), id, 'play', 'primary'),
    true,
  )
actions.sendService = async (id) => {
  $('#serviceAnswer').innerHTML = json(
    await api('service', { id, request: JSON.parse($('#serviceInput').value) }),
  )
}

export async function storage() {
  const info = await api('storage')
  return h`${head(t('存储与诊断', 'Storage & health'), t('维护操作先展示影响。移入回收站的文件仍占用磁盘。', 'Review the impact before changing files. Trash still uses disk space.'), [btn('doctor', t('环境诊断', 'Doctor'), 'status'), command('cleanRuns', t('清理失败记录', 'Clean failed runs'), '', 'stop')])}
 ${panel(
   t('实验版本', 'Run versions'),
   table(
     [t('名称', 'Name'), t('状态', 'Status'), t('路径', 'Path'), ''],
     s.data.runs.map((run, i) => [
       title(run) + (run.pinned ? ' ★' : ''),
       run.status,
       short(run.directory),
       command('manageRun', t('管理', 'Manage'), i, 'settings'),
     ]),
   ),
 )}
 ${panel(
   t('回收站', 'Trash') + ' · ' + info.trash.length,
   table(
     [t('收据', 'Receipt'), ''],
     info.trash.map((path) => [
       path,
       h`<div class="row">${command('undoTrash', t('恢复', 'Restore'), path)}${command('purgeTrash', t('永久删除', 'Purge'), path, 'stop')}</div>`,
     ]),
   ),
 )}
 ${
   info.archives.length > 0 &&
   panel(
     t('归档', 'Archives'),
     table(
       [t('文件', 'File'), ''],
       info.archives.map((path) => [path, command('unpack', t('解包', 'Unpack'), path)]),
     ),
   )
 }`
}
actions.doctor = async () =>
  modal(t('运行环境', 'Environment'), json(await api('diagnostics')), '', true)
actions.manageRun = async (i) => {
  const r = s.data.runs[i]
  lab.maintain = r.directory
  const result = await api('storage', { path: r.directory, action: 'size' })
  modal(
    title(r),
    h`<h2>${size(result.bytes)}</h2><p>${short(r.directory)}</p>
 ${field(
   t('操作', 'Operation'),
   select('maintenance', [
     [r.pinned ? 'unpin' : 'pin', r.pinned ? t('取消固定', 'Unpin') : t('固定版本', 'Pin')],
     ['verify', t('验证检查点', 'Verify')],
     ['rename', t('修改显示名称', 'Rename')],
     ['archive', t('归档为 ZIP', 'Archive ZIP')],
     ['best', t('仅保留最佳检查点', 'Keep best only')],
     ['optimizer', t('移除训练状态', 'Remove optimizer state')],
     ['reports', t('仅保留记录和报告', 'Keep reports and logs')],
     ['run', t('整次实验移入回收站', 'Move run to trash')],
   ]),
 )}
 ${field(t('新名称或归档文件名', 'Name or archive filename'), h`<input id="maintainName" value="${r.name}-v${r.version}">`)}`,
    command('planRun', t('查看影响', 'Review impact'), '', 'arrow', 'primary'),
  )
}
actions.planRun = () => {
  const action = $('[data-change=maintenance]').value
  const name = $('#maintainName').value
  const payload = { path: lab.maintain, action }
  if (action === 'archive') payload.output = 'archives/' + name + '.zip'
  if (action === 'rename') payload.name = name
  if (['best', 'optimizer', 'reports', 'run'].includes(action))
    Object.assign(payload, { action: 'delete', mode: action })
  return plan(payload)
}
actions.cleanRuns = () => plan({ action: 'clean', path: 'outputs', failed: true })
actions.undoTrash = (path) => plan({ action: 'restore', path })
actions.purgeTrash = (path) => plan({ action: 'purge', path })
actions.unpack = (path) =>
  plan({
    action: 'restore',
    path,
    output:
      'outputs/restored/' +
      path
        .split('/')
        .at(-1)
        .replace(/\.zip$/, ''),
  })
async function plan(payload) {
  const res = await api('storage', payload)
  lab.plan = payload
  modal(
    t('操作预览', 'Preview') + ' · ' + res.action,
    h`<h2>${size(res.bytes || 0)}</h2>${json(res)}`,
    payload.action === 'verify'
      ? ''
      : command('applyRun', t('确认执行', 'Apply'), '', 'check', 'primary'),
    true,
  )
}
actions.applyRun = async () => {
  await api('storage', { ...lab.plan, apply: true })
  notify(t('操作已完成', 'Done'))
  return updated()
}
