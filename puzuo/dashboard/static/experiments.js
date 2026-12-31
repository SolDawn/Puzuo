import { performance as performanceReport } from './labs.js'
import {
  h,
  $,
  $$,
  t,
  num,
  pct,
  size,
  clock,
  time,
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
import { chart, lines, kpi, bindCharts } from './charts.js'
const trainButton = () =>
  btn(
    'train',
    t('启动训练', 'Start training'),
    'play',
    'primary',
    '',
    !edit() || !s.data.recipes.length,
  )
const newRecipe = () =>
  btn('newRecipe', t('新建配方', 'New recipe'), 'plus', '', 'builder', !edit())
const mean = (values) => (values.length ? values.reduce((a, b) => a + b, 0) / values.length : null)
const validation = (r) => r.latest_evaluation?.splits?.validation || r.last_validation?.metrics
const accuracy = (r) =>
  mean(
    Object.values(validation(r) || {})
      .map((v) => v.accuracy)
      .filter(Number.isFinite),
  )
const lastLoss = (r) => r.last_step?.loss
const live = (r) => r.status === 'Running'
const metrics = () => [
  ['loss', t('训练损失', 'Training loss')],
  ['accuracy', t('验证准确率', 'Validation accuracy')],
  ['nll', 'NLL'],
  ['brier', 'Brier'],
  ['lr', t('学习率', 'Learning rate')],
  ['grad_norm', t('梯度范数', 'Gradient norm')],
  ['questions_per_second', t('吞吐量', 'Throughput')],
  ['tokens_per_second', 'Tokens / s'],
  ['allocated_bytes', t('显存分配', 'GPU memory')],
]
const getDetail = (path) => api('run?path=' + pathUrl(path))
function meter(value, tone = 'accent') {
  return h`<div class="bar"><i style="width:${Math.min(100, Math.max(0, Number(value) || 0))}%;background:var(--${tone})"></i></div>`
}
const memory = (g) => (g['memory.total'] > 0 ? (100 * g['memory.used']) / g['memory.total'] : null)
function gpuCard() {
  const devices = s.data.gpus
  const current = devices.find((g) => String(g.index) === s.gpuIndex) || devices[0]
  const temperature = current?.['temperature.gpu']
  const used = current?.['memory.used'],
    total = current?.['memory.total']
  const util = current?.['utilization.gpu']
  return panel(
    t('计算资源', 'Compute'),
    current
      ? h`<div class="devices">
 <div class="between"><small>${t('各卡显存占用', 'Memory by GPU')}</small><small>${devices.length} GPU</small></div>
 <div class="gpu-grid">${devices.map((g) => {
   const fill = memory(g)
   return h`<button aria-pressed="${String(current === g)}" data-action="monitor" data-value="${g.index}" title="${g.name} · GPU ${g.index}"><span>GPU ${g.index}</span><b>${Number.isFinite(fill) ? num(fill, 0) + '%' : '—'}</b>${meter(fill)}</button>`
 })}</div>
 <div class="gpu-detail">
 <div class="between"><b>GPU ${current.index} · ${current.name.replace(/^NVIDIA /, '')}</b><small>${Number.isFinite(temperature) && num(temperature) + ' °C'}</small></div>
 <div class="between"><span>${t('计算利用率', 'Utilization')}</span><b>${Number.isFinite(util) ? num(util) + '%' : '—'}</b></div>${meter(util)}
 <div class="between"><span>${t('显存', 'Memory')}</span><b>${num(used / 1024, 1)} / ${num(total / 1024, 1)} GiB</b></div>${meter(memory(current), 'purple')}
 </div></div>`
      : empty(
          t('CPU 模式', 'CPU mode'),
          t(
            '未检测到 NVIDIA GPU，可使用 CPU 训练。',
            'No NVIDIA GPUs detected. CPU training is available.',
          ),
        ),
    icon('gpu', 20),
    'resources',
  )
}
export function refreshDevices() {
  const card = $('.resources')
  if (!card) return
  const focus = card.contains(document.activeElement) ? document.activeElement.dataset.value : null
  const scroll = $('.gpu-grid', card)?.scrollTop
  card.outerHTML = gpuCard()
  if (scroll && $('.gpu-grid')) $('.gpu-grid').scrollTop = scroll
  if (focus != null)
    $$('[data-action=monitor]')
      .find((b) => b.dataset.value === focus)
      ?.focus({ preventScroll: true })
}
actions.monitor = (index) => {
  s.gpuIndex = index
  refreshDevices()
}
function cards() {
  const runs = s.data.runs,
    done = runs.filter((r) => r.status === 'Completed'),
    active = runs.filter(live),
    values = done.map(accuracy).filter(Number.isFinite)
  const throughput = done.map((r) => r.performance.questions_per_second).filter(Number.isFinite)
  return h`<div class="card metrics summary">
 ${kpi(t('实验总数', 'Total runs'), runs.length, t('已完成 ', 'Completed ') + done.length + ' / ' + runs.length, 'components', 'accent')}
 ${kpi(t('活跃任务', 'Active jobs'), s.data.jobs.filter((j) => ['running', 'stopping'].includes(j.status)).length, t('训练中 ', 'Running ') + active.length, 'status', 'cyan')}
 ${kpi(t('最近验证准确率', 'Latest validation'), pct(values[0]), t('按题型取平均', 'Macro average'), 'chart', 'purple', values.slice(0, 20).reverse())}
 ${kpi(t('最近训练吞吐量', 'Latest throughput'), h`${num(throughput[0], 1)} <em>q/s</em>`, t('仅统计训练阶段', 'Training only'), 'jobs', 'orange', throughput.slice(0, 20).reverse())}
 </div>`
}
function runTable(runs, check = false) {
  if (!runs.length)
    return empty(
      t('没有匹配的实验', 'No matching experiments'),
      s.data.runs.length
        ? t('调整搜索条件后重试。', 'Try another search.')
        : t('从一份配方开始你的首次训练。', 'Start your first run from a recipe.'),
      s.data.runs.length ? btn('clearSearch', t('清空筛选', 'Reset filters')) : newRecipe(),
    )
  return table(
    [
      ...(check ? [''] : []),
      t('实验名称', 'Experiment'),
      t('状态', 'State'),
      t('组件组合', 'Components'),
      'Step',
      'Loss',
      t('验证准确率', 'Validation'),
      t('耗时', 'Duration'),
      t('启动时间', 'Started'),
      '',
    ],
    runs.map((r) => [
      ...(check
        ? [
            h`<input type="checkbox" aria-label="${title(r)}" value="${r.directory}" data-change="pick" ${s.selected.has(r.directory) ? 'checked' : ''}>`,
          ]
        : []),
      h`<button class="link name" data-action="run" data-value="${r.directory}">${r.name}<span class="ver">v${r.version}</span></button>${r.tags.length ? h`<div class="tags">${r.tags.map((name) => h`<span>${name}</span>`)}</div>` : ''}`,
      badge(r.status),
      h`<div class="pair">${r.components.readout} ${icon('chev', 12)} ${r.components.head}</div>`,
      num(r.last_step?.step ?? r.step, 0),
      num(lastLoss(r), 4),
      pct(accuracy(r)),
      clock(r.performance.total_seconds),
      time(r.created_at),
      tool('run', t('查看详情', 'Details'), 'chev', r.directory),
    ]),
  )
}
// A bracket set built from two mirrored rows of isometric beams.
function bracket() {
  const beam = (
    x,
    y,
    w,
    mirror = false,
    accent = false,
  ) => h`<g transform="translate(${x} ${y}) scale(${mirror ? -1 : 1} 1)">
 <path d="M0 0 l${w} ${w / 2} 24 -12 -${w} -${w / 2}Z" fill="${accent ? '#f2f6ff' : '#c5dbff'}"/>
 <path d="M0 0 l${w} ${w / 2} v19 l-${w} -${w / 2}Z" fill="${accent ? '#8bb5ff' : mirror ? '#325fce' : '#5186fa'}"/>
 <path d="M${w} ${w / 2}l24 -12 v19 l-24 12Z" fill="${accent ? '#5a89ea' : mirror ? '#75a3ff' : '#2453b9'}"/></g>`
  return h`<svg class="bracket" viewBox="0 0 360 230" aria-hidden="true">
 <g stroke="currentColor" stroke-width=".7" fill="none" opacity=".32"><path d="M0 128l180 90 180-90M0 101l180 90 180-90M0 74l180 90 180-90M38 38l284 142M322 38L38 180M180 4v222" stroke-dasharray="4 5"/><path d="M12 104l168 84 168-84M12 158l168-84 168 84"/></g>
 <path fill="#164bc6" opacity=".1" d="M95 174l85-42 85 42-85 42z"/>
 ${beam(156, 172, 24)}${beam(228, 132, 72, true)}
 ${beam(108, 92, 120)}${beam(252, 60, 120, true)}
 ${beam(64, 32, 96)}${beam(200, 100, 72)}
 ${beam(296, 32, 96, true)}${beam(160, 100, 72, true)}
 ${beam(156, 44, 24, false, true)}</svg>`
}
function welcome() {
  const recipes = s.data.recipes
  const sorted = [...recipes].sort(
    (a, b) => Number(b.includes('/quickstart/')) - Number(a.includes('/quickstart/')),
  )
  const intro = t('从配方开始实验', 'Start with a recipe')
  const library = btn('go', t('浏览组件', 'Explore components'), 'components', '', 'components')
  return h`<section class="card welcome">
 <div><small>${icon('builder', 16)} ${t('模型组装与训练框架', 'Model Assembly and Training')}</small>
 <h1>${intro}</h1>
 <p>${t('用配方组合主干、网络层和任务头。检查组件兼容性后，开始训练、评估和导出。', 'Combine backbones, layers and task heads in a recipe. Check compatibility, then train, evaluate and export your model.')}</p>
 <div class="row">${edit() && btn('newRecipe', t('新建配方', 'New recipe'), 'plus', 'primary', 'builder')}${library}</div></div>${bracket()}</section>
 <div class="overview-grid">
 ${panel(
   t('项目配方', 'Project recipes'),
   recipes.length
     ? h`<div class="recipe-list">${sorted.map(
         (path) => h`<div class="recipe-row">
 ${btn('openRecipe', h`<span><b>${path.replace(/^recipes\//, '').replace(/\/model\.yaml$/, '')}</b><small>${path}</small></span>`, 'file', 'link', path)}
 ${edit() && btn('train', t('训练', 'Train'), 'play', 'small', path)}</div>`,
       )}</div>`
     : h`<div class="onboard">${[
         [
           'datasets',
           t('查看数据集', 'Explore datasets'),
           t('预览样本，确认问题和标签。', 'Preview examples and labels.'),
         ],
         [
           'components',
           t('选择组件', 'Choose components'),
           t('了解支持的主干和兼容组合。', 'Browse backbones and compatible combinations.'),
         ],
         [
           'builder',
           t('打开配方编辑器', 'Open the recipe builder'),
           t('拼装模型并生成 model.yaml。', 'Assemble a model and generate model.yaml.'),
         ],
       ].map(
         ([k, label, sub]) =>
           h`<a href="#${k}"><span class="symbol">${icon(k)}</span><div><b>${label}</b><p>${sub}</p></div>${icon('chev', 16)}</a>`,
       )}</div>`,
   recipes.length
     ? h`<span class="pill">${recipes.length}</span>`
     : t('尚未创建配方', 'No recipes yet'),
 )}
 ${gpuCard()}</div>`
}
export async function home() {
  const runs = s.data.runs
  if (!runs.length) return welcome()
  const selected =
    runs.find((r) => r.directory === s.chartRun) ||
    runs.find(live) ||
    runs.find((r) => r.last_step) ||
    runs[0]
  const info = await getDetail(selected.directory)
  const series = lines(info.history, s.metric)
  const latest = series[0]?.points.findLast((p) => Number.isFinite(p[1]))
  return h`${head(t('实验总览', 'Overview'), '', [newRecipe(), trainButton()])}
 ${cards()}
 <div class="overview-grid">${panel(
   t('训练趋势', 'Training trends'),
   h`<div class="trend-summary">
 ${latest && h`<strong>${num(latest[1], Math.abs(latest[1]) < 0.001 ? 8 : 4)}</strong> <span>${series[0].name} · Step ${num(latest[0], 0)}</span>`}
 ${btn('run', t('实验详情', 'View run'), 'arrow', 'ghost small', selected.directory)}</div>
 ${chart(series, { height: 176 })}`,
   [
     select(
       'chartRun',
       runs.map((r) => [r.directory, title(r)]),
       selected.directory,
       t('实验', 'Experiment'),
     ),
     select('metric', metrics(), s.metric, t('指标', 'Metric')),
   ],
   'trend',
 )}
 ${gpuCard()}</div>
 ${panel(t('最近实验', 'Recent experiments'), runTable(runs.slice(0, 6)), btn('go', t('全部实验', 'All runs'), 'arrow', 'ghost small', 'runs'), 'recent')}`
}
changes.chartRun = (v) => {
  s.chartRun = v
  s.render()
}
changes.metric = (v) => {
  s.metric = v
  s.render()
}
actions.run = (v) => go('run', v)
function filtered() {
  let rows = s.data.runs.filter(
    (r) =>
      (!s.status || r.status === s.status) &&
      [title(r), ...r.tags, r.note, ...Object.values(r.components)]
        .join(' ')
        .toLowerCase()
        .includes(s.query.toLowerCase()),
  )
  if (s.sort === 'accuracy') rows.sort((a, b) => (accuracy(b) ?? -1) - (accuracy(a) ?? -1))
  if (s.sort === 'loss') rows.sort((a, b) => (lastLoss(a) ?? Infinity) - (lastLoss(b) ?? Infinity))
  if (s.sort === 'name') rows.sort((a, b) => title(a).localeCompare(title(b)))
  return rows
}
function results() {
  const rows = filtered()
  return h`${runTable(rows.slice(s.offset, s.offset + s.pageSize), true)}<div class="pager between"><small>${rows.length} ${t('条实验', 'runs')}</small><div class="row">${btn('prev', '', 'back', 'small', '', !s.offset)}${Math.floor(s.offset / s.pageSize) + 1} / ${Math.max(1, Math.ceil(rows.length / s.pageSize))}${btn('next', '', 'arrow', 'small', '', s.offset + s.pageSize >= rows.length)}</div></div>`
}
export function runs() {
  return h`${head(t('实验记录', 'Experiments'), t('搜索名称、标签、备注或组件，勾选多个版本进行对比。', 'Search names, tags, notes and components. Select versions to compare.'), [btn('go', t('对比所选', 'Compare') + ' (' + s.selected.size + ')', 'compare', '', 'compare', s.selected.size < 2), trainButton()])}
 <section class="card"><div class="section-title"><label class="search">${icon('search')}<input type="search" value="${s.query}" placeholder="${t('搜索实验或标签', 'Search experiments')}" data-input="search"></label>
 <div class="row">${select('status', [['', t('所有状态', 'All states')], ...[...new Set(s.data.runs.map((r) => r.status))]], s.status)}${select(
   'sort',
   [
     ['recent', t('最新优先', 'Newest')],
     ['name', t('名称', 'Name')],
     ['accuracy', t('准确率优先', 'Accuracy')],
     ['loss', 'Loss ↑'],
   ],
   s.sort,
 )}</div></div><div id="results">${results()}</div></section>`
}
for (const key of ['status', 'sort'])
  changes[key] = (v) => {
    s[key] = v
    s.offset = 0
    s.render()
  }
inputs.search = (v) => {
  s.query = v
  s.offset = 0
  $('#results').innerHTML = results()
}
actions.clearSearch = () => {
  s.query = s.status = ''
  s.offset = 0
  s.render()
}
actions.prev = () => {
  s.offset -= s.pageSize
  s.render()
}
actions.next = () => {
  s.offset += s.pageSize
  s.render()
}
changes.pick = (value, node) => {
  if (node.checked) s.selected.add(value)
  else s.selected.delete(value)
  s.render()
}
function trainingMetrics(r) {
  const history = r.history.filter((v) => v.event === 'train'),
    last = history.at(-1)
  return h`<div class="metrics">
 ${kpi(t('训练进度', 'Training progress'), h`${num(last?.step ?? r.step, 0)} <em>/ ${num(last?.total_steps, 0)}</em>`, 'Epoch ' + (last?.epoch ?? '—'), 'time', 'cyan')}
 ${kpi(
   t('当前损失', 'Latest loss'),
   num(last?.loss, 5),
   t('滑动均值 ', 'Rolling avg ') + num(last?.loss_mean, 5),
   'jobs',
   'accent',
   history.slice(-30).map((v) => v.loss),
 )}
 ${kpi(
   t('训练吞吐', 'Throughput'),
   h`${num(r.performance.questions_per_second ?? last?.questions_per_second, 2)} <em>q/s</em>`,
   num(last?.tokens_per_second, 0) + ' tok/s',
   'status',
   'orange',
   history.slice(-30).map((v) => v.questions_per_second),
 )}
 ${kpi(t('验证最优值', 'Best validation'), num(r.best?.value, 5), r.best ? r.best.metric + ' · Step ' + r.best.step : t('未设置选优', 'Selection off'), 'glow', 'purple')}</div>`
}
export const metricsTable = (ms) =>
  table(
    [t('题型', 'Task'), t('题量', 'Count'), t('准确率', 'Accuracy'), 'NLL', 'Brier', 'Level MAE'],
    Object.entries(ms).map(([k, v]) => [
      k,
      v.count,
      pct(v.accuracy),
      num(v.nll, 4),
      num(v.brier, 4),
      num(v.expected_level_mae, 4),
    ]),
  )
const actionLabel = (k) =>
  ({ resume: t('续训', 'Resume'), export: t('导出', 'Export'), evaluate: t('评测', 'Evaluate') })[k]
function checkpointActions(r, k) {
  const ready = r.checks.length > 0 && edit()
  return ['resume', 'evaluate', 'export'].map((a) =>
    btn(
      'checkpoint',
      actionLabel(a),
      '',
      'small',
      a + ':' + k,
      !ready || (a === 'resume' && !r.resumable),
    ),
  )
}
function artifacts(r) {
  return h`${panel(
    t('检查点', 'Checkpoints'),
    r.checks.length
      ? table(
          ['Step', t('标记', 'Selection'), t('操作', 'Actions')],
          r.checks
            .slice()
            .reverse()
            .map((k) => [
              k,
              h`<span class="pill">${Number(k.slice(5)) === r.best?.step ? t('最佳', 'Best') : k === r.checks.at(-1) ? t('最新', 'Latest') : '—'}</span>`,
              h`<div class="row">${checkpointActions(r, k)}${download(r.directory + '/checkpoints/' + k, t('下载', 'Download'))}</div>`,
            ]),
        )
      : empty(t('尚无检查点', 'No checkpoints yet')),
  )}
 ${panel(t('部署模型', 'Exports'), modelTable(s.data.models.filter((m) => (s.data.root + '/' + m).startsWith(r.directory + '/'))))}
 ${
   r.latest_evaluation &&
   panel(
     t('最近评测', 'Latest evaluation'),
     Object.entries(r.latest_evaluation.splits).map(
       ([split, v]) =>
         h`<div class="pad">${split} · Step ${r.latest_evaluation.step}</div>${metricsTable(v)}`,
     ),
   )
 }`
}
export function modelTable(models) {
  return models.length
    ? table(
        [t('模型目录', 'Model directory'), t('操作', 'Actions')],
        models.map((m) => [
          m,
          h`<div class="row">${btn('try', t('推理', 'Predict'), 'play', 'small', m, !edit())}${download(m, 'ZIP')}</div>`,
        ]),
      )
    : empty(
        t('还没有导出的模型', 'No exported models'),
        t('从实验详情页选择一个检查点导出。', 'Export a checkpoint from a run.'),
      )
}
export async function runPage() {
  const r = await getDetail(s.value)
  s.current = r
  const tab = s.runTab || 'metrics'
  const tabs = [
    ['metrics', t('监控', 'Monitor')],
    ['log', t('日志与事件', 'Logs & events')],
    ['artifacts', t('检查点与导出', 'Artifacts')],
    ['config', t('配置与数据', 'Configuration')],
  ]
  let content
  if (tab === 'metrics')
    content = h`<div class="two">${['loss', 'accuracy', 'grad_norm', 'lr', 'tokens_per_second', 'allocated_bytes'].map((k) => panel(metrics().find((m) => m[0] === k)[1], chart(lines(r.history, k), { compact: true, height: 166 })))}</div>${r.last_validation && panel(t('最近验证', 'Last validation') + ' · Step ' + r.last_validation.step, metricsTable(r.last_validation.metrics))}`
  if (tab === 'artifacts')
    content = h`${artifacts(r)}${(r.verification || []).map((report) =>
      panel(
        report.name + ' · ' + t('导出校验', 'Verification'),
        table(
          [
            t('任务', 'Task'),
            t('样本', 'Count'),
            t('一致率', 'Agreement'),
            t('最大偏差', 'Max drift'),
            t('宏 F1 下降', 'Macro F1 drop'),
          ],
          Object.entries(report.tasks).map(([task, row]) => [
            task,
            row.count,
            row.max_prediction_drift != null ? '—' : pct(row.answer_agreement),
            num(row.max_probability_drift ?? row.max_prediction_drift, 5),
            num(row.macro_f1_drop, 5),
          ]),
        ),
      ),
    )}`
  if (tab === 'metrics' && r.plan)
    content = h`${panel(t('训练计划', 'Training plan'), table([t('执行方式', 'Execution'), t('注意力', 'Attention'), t('目标', 'Objective'), t('批量', 'Batch'), t('累积', 'Accumulation'), t('有效批量上限', 'Batch ceiling')], [[r.plan.parallelism, r.plan.backend, r.plan.optimize_for, r.plan.batch_size, r.plan.gradient_accumulation, r.plan.effective_batch_ceiling]]))}${content}`
  if (tab === 'log')
    content = h`${panel(t('训练日志', 'Training log'), h`<pre class="logs" id="log">${r.log}</pre>`, btn('saveLog', t('保存当前视图', 'Save view'), 'download', 'small'))}${panel(
      t('运行事件', 'Run events'),
      table(
        ['Time', 'Step', 'Event', 'Detail'],
        r.events
          .slice(-80)
          .reverse()
          .map((e) => [time(e.time), e.step, e.event, e.message || e.phase || e.path || '—']),
      ),
    )}`
  if (tab === 'config')
    content = h`<div class="two">${panel(t('拼装信息', 'Assembly'), h`<pre>${JSON.stringify(r.components, null, 2)}</pre>`)}${panel(t('训练参数', 'Training'), h`<pre>${JSON.stringify(r.training, null, 2)}</pre>`)}</div>${panel(
      t('数据指纹', 'Dataset fingerprints'),
      table(
        ['Split', 'Path', 'SHA-256'],
        Object.entries(r.data).map(([k, v]) => [k, short(v.source), v.sha256]),
      ),
    )}`
  return h`${head(title(r), h`${badge(r.status)} · ${short(r.directory)} · ${time(r.created_at)}`, [s.data.jobs.some((j) => j.id === r.job_id && j.status === 'running') && btn('stop', t('暂停', 'Pause'), 'stop', 'danger', r.job_id, !edit()), btn('tag', t('标签与备注', 'Tags & notes'), 'tag', '', r.directory, !edit()), ...checkpointActions(r, 'latest')])}
 ${(r.note || r.tags.length > 0) && h`<div class="row tags">${r.tags.map((tag) => h`<span>${tag}</span>`)} ${r.note}</div>`}
 ${trainingMetrics(r)}<nav class="tabs">${tabs.map(([k, label]) => btn('runTab', label, '', k === tab ? 'active' : '', k))}</nav>${content}`
}
actions.runTab = (v) => {
  s.runTab = v
  s.render()
}
actions.saveLog = () => blobDownload('train.log', s.current.log)
actions.tag = () =>
  modal(
    t('编辑标签与备注', 'Edit tags and notes'),
    h`<label>${t('标签，用逗号分隔', 'Tags, separated by commas')}<input id="tags" value="${s.current.tags.join(', ')}"></label><label>${t('实验备注', 'Note')}<textarea id="note" rows="6">${s.current.note}</textarea></label>`,
    btn('saveTag', t('保存', 'Save'), 'save', 'primary'),
  )
actions.saveTag = async () => {
  await api('tag', {
    path: s.value,
    tags: $('#tags')
      .value.split(/[,，]/)
      .map((v) => v.trim())
      .filter(Boolean),
    note: $('#note').value,
  })
  actions.close()
  await s.refresh()
}
actions.checkpoint = (v) => {
  const [action, k] = v.split(':'),
    r = s.current
  modal(
    actionLabel(action),
    h`<div class="row">${title(r)} ${action === 'resume' ? trainingDevices() : device()}</div>
 <label>${t('选择检查点', 'Choose checkpoint')}<select id="ckpt">${options([['latest', t('最新', 'Latest')], ...(r.best ? [['best', t('最佳', 'Best') + ' · Step ' + r.best.step]] : []), ...r.checks], k)}</select></label>
 ${action === 'evaluate' && h`<label>${t('数据分片', 'Split')}<select id="split">${options(r.splits, r.splits.includes('validation') ? 'validation' : r.splits[0])}</select></label>`}
 ${action === 'resume' && h`<label>${t('目标总步数（可选）', 'Total target steps (optional)')}<input id="steps" type="number" min="1" placeholder="${r.training.max_steps || t('按训练轮数', 'Follow epochs')}"></label>`}
 ${
   action === 'export' &&
   h`<div class="two">
 <label>${t('导出格式', 'Format')}<select id="export-format" data-change="exportFormat">
 <option value="">${t('沿用配方', 'From recipe')} · ${r.training.export_target || 'merged'}</option>
 ${r.exporters.map((x) => h`<option value="${x.name}" ${x.reason ? 'disabled' : ''}>${x.label}${x.reason ? ' · ' + x.reason : ''}</option>`)}
 </select></label>
 <div id="export-options"></div>
 <label>${t('ONNX 精度', 'ONNX precision')}<select id="onnx-precision">${options([['', t('沿用配方', 'From recipe')], 'fp32', 'fp16', 'int8', 'int4', 'awq', 'gptq'], '')}</select></label>
 <label>${t('权重选择', 'Weights')}<select id="export-average">${options([['', t('沿用配方', 'From recipe')], ...(r.training.ema_decay != null ? ['ema'] : []), ...(r.training.swa_start ? ['swa'] : []), ...(r.checks.length >= 2 ? [['last:2', t('最近两次均值', 'Last two checkpoints')]] : [])], '')}</select></label>
 <label>${t('权重量化', 'Quantization')}<select id="quant">${options([['', t('沿用配方', 'From recipe')], ...s.catalog.filter((c) => c.group === 'quantizers' && !c.error && !c.unresolved).map((c) => c.name)], '')}</select></label>
 <label>${t('交付内容', 'Package')}<select id="export-bundle">${options(
   [
     ['', t('沿用配方', 'From recipe')],
     ['on', t('含模型卡与校验清单', 'Model card and checksums')],
     ['off', t('不附加交付包', 'No extra bundle')],
   ],
   '',
 )}</select></label>
 <label>${t('导出验收', 'Verification')}<select id="export-verify">${options(
   [
     ['', t('沿用配方', 'From recipe')],
     ['on', t('发布前验收', 'Verify before publishing')],
     ['off', t('跳过本次验收', 'Skip for this export')],
   ],
   '',
 )}</select></label></div>
 <small>${t('验收默认使用验证集。答案一致率、F1 或预测偏差超出阈值时取消发布。', 'Verification uses validation data by default. Failed agreement, F1 or drift checks block publication.')}</small>`
 }`,
    btn('startCheckpoint', actionLabel(action), 'play', 'primary', action),
  )
  if (action === 'export') changes.exportFormat('')
}
changes.exportFormat = (value) => {
  const r = s.current
  const name = value || r.training.export_target || 'merged'
  const component = r.exporters.find((x) => x.name === name)
  const hide = (id, hidden) => {
    const field = $(id)
    field.disabled = hidden
    field.closest('label').hidden = hidden
  }
  hide('#onnx-precision', name !== 'onnx')
  hide('#quant', component?.kind !== 'native')
  hide('#export-average', component?.kind === 'checkpoint')
  hide('#export-verify', component?.kind === 'checkpoint')
  $('#export-options').innerHTML = h`<small>${component?.reason || component?.description}</small>
  ${Object.entries(component?.parameters || {}).map(([key, rule]) => {
    const current = component.options[key] ?? rule.default
    const type = rule.type
    const choices = rule.enum || (type === 'boolean' ? [true, false] : null)
    const text = current == null ? '' : typeof current === 'string' ? current : JSON.stringify(current)
    return h`<label>${key}${rule.required ? ' *' : ''}
      ${choices
        ? h`<select data-export-param="${key}" data-type="${type}">${options(['', ...choices.map(String)], text)}</select>`
        : h`<input data-export-param="${key}" data-type="${type}" value="${text}" placeholder="${type}">`}
    </label>`
  })}`
}
function exportOptions() {
  const fields = $$('[data-export-param]').filter((el) => el.value !== '')
  if (!fields.length) return undefined
  return Object.fromEntries(fields.map((el) => {
    const { exportParam, type } = el.dataset
    return [exportParam, type === 'string' ? el.value : JSON.parse(el.value)]
  }))
}
function exportOverride(id) {
  const value = $(id)?.value
  return value && !$(id).disabled ? value === 'on' : undefined
}
actions.startCheckpoint = (action) =>
  s.launch({
    action,
    path: s.value,
    checkpoint: $('#ckpt').value,
    ...(action === 'resume' ? gpuSelection() : {}),
    max_steps: Number($('#steps')?.value) || undefined,
    split: $('#split')?.value,
    quantization: $('#quant:enabled')?.value,
    format: $('#export-format')?.value,
    format_options: action === 'export' ? exportOptions() : undefined,
    precision: $('#onnx-precision:enabled')?.value,
    average: $('#export-average:enabled')?.value,
    verify: exportOverride('#export-verify'),
    bundle: exportOverride('#export-bundle'),
  })

export async function compare() {
  const runs = s.data.runs
  if (s.selected.size === 0 && runs.length >= 2)
    s.selected = new Set(runs.slice(0, 2).map((r) => r.directory))
  const paths = [...s.selected],
    ready = paths.length >= 2
  const [report, details] = ready
    ? await Promise.all([
        api('compare', { paths, split: s.split }),
        Promise.all(paths.map(getDetail)),
      ])
    : [null, []]
  const metric = s.compareMetric || 'loss'
  const series = details.flatMap((r) =>
    lines(r.history, metric)
      .filter((v, i) => i === 0 || metric !== 'loss')
      .map((v) => ({ ...v, name: title(r) + ' · ' + v.name })),
  )
  const values = report?.runs.map((r) => r.name) || []
  const field = (key, v) =>
    typeof v === 'number'
      ? key.includes('accuracy')
        ? pct(v)
        : key.includes('bytes')
          ? size(v)
          : num(v, 5)
      : v === null
        ? '—'
        : typeof v === 'object'
          ? JSON.stringify(v)
          : v
  return h`${head(t('实验对比', 'Compare runs'), t('以第一个版本为基准，查看组件、配置与评测差异。', 'Use the first run as the baseline for quality, configuration and performance.'), [select('split', ['validation', 'test', 'train', 'calibration', 'external'], s.split), ...['json', 'csv', 'md'].map((fmt) => btn('report', fmt.toUpperCase(), 'download', 'small', fmt, !ready))])}
 <div class="card pad row">${paths.map((p, i) => btn('unpick', i + 1 + '. ' + title(runs.find((r) => r.directory === p) || { name: short(p), version: '?' }), 'x', 'small', p))}
 ${select('addRun', [['', t('＋ 添加实验', '＋ Add run')], ...runs.filter((r) => !s.selected.has(r.directory)).map((r) => [r.directory, title(r)])], '')}
 </div>
 ${
   !ready
     ? empty(t('请选择至少两个实验', 'Select at least two runs'))
     : h`
 ${report.warnings.length > 0 && h`<div class="warning">${report.warnings.map((w) => h`<div>${t(w.startsWith('Different ') ? '以下条件有差异，请结合配置解读指标变化。' + w.split('.')[0].slice(10) : w.startsWith('Missing ') ? '缺少评测记录或数据指纹，请先在相同分片上评测。' : '评测条件存在差异，已隐藏质量指标的差值。' + w.split(': ').at(-1), w)}</div>`)}</div>`}
 ${panel(t('训练曲线对比', 'Training curves'), chart(series), select('compareMetric', metrics(), metric))}
 ${[
   ['quality', t('评测表现', 'Evaluation')],
   ['performance', t('训练性能', 'Performance')],
   ['components', t('组件组合', 'Components')],
   ['configuration', t('配置差异', 'Differences')],
   ['conditions', t('评测条件', 'Conditions')],
 ].map(([k, label]) => {
   const delta =
     paths.length === 2 && (k === 'performance' || (k === 'quality' && report.comparable))
   const rows = report.rows.filter((r) => r.group === k)
   return rows.length
     ? panel(
         label,
         table(
           [t('指标', 'Field'), ...values, ...(delta ? ['Δ'] : [])],
           rows.map((r) => [
             r.field,
             ...r.values.map((v) => field(r.field, v)),
             ...(delta
               ? [
                   r.delta[1] == null
                     ? '—'
                     : (r.delta[1] > 0 ? '+' : '') + field(r.field, r.delta[1]),
                 ]
               : []),
           ]),
         ),
       )
     : ''
 })}`
 }`
}
changes.compareMetric = (v) => {
  s.compareMetric = v
  s.render()
}
changes.addRun = (v) => {
  if (v) {
    s.selected.add(v)
    s.render()
  }
}
actions.unpick = (v) => {
  s.selected.delete(v)
  s.render()
}
changes.split = (v) => {
  s.split = v
  s.render()
}
actions.report = async (fmt) =>
  blobDownload(
    'comparison.' + fmt,
    await api('compare', { paths: [...s.selected], split: s.split, format: fmt }, true),
  )
export function jobs() {
  const rows = s.data.jobs
  return h`${head(t('任务中心', 'Jobs'), t('查看工作台发起的训练、评测、导出与推理任务。', 'Manage training, evaluation, export and inference processes.'), trainButton())}
 ${panel(
   t('任务记录', 'Job history'),
   rows.length
     ? table(
         [
           t('操作', 'Job'),
           t('目标', 'Target'),
           t('状态', 'State'),
           t('开始', 'Started'),
           t('结束', 'Finished'),
           '',
         ],
         rows.map((j) => [
           j.action,
           short(j.target),
           badge(j.status),
           time(j.started_at),
           time(j.finished_at),
           h`<div class="row">${btn('job', t('详情', 'Details'), '', 'small', j.id)}${j.status === 'running' && btn('stop', t('停止', 'Stop'), 'stop', 'small', j.id, !edit())}</div>`,
         ]),
       )
     : empty(
         t('还没有任务', 'No jobs yet'),
         t('可以从工作台发起训练。', 'Start training from this workspace.'),
       ),
 )}`
}
actions.downloadResult = async (key) => {
  const { result } = await api('jobs/' + key)
  blobDownload('puzuo-' + key + '.json', JSON.stringify(result, null, 2))
}
actions.job = (v) => go('job', v)
actions.stop = (v) =>
  modal(
    t('停止任务？', 'Stop job?'),
    h`<p>${t('训练会在当前优化步结束后保存检查点并暂停。其他操作将取消。', 'Training will save a checkpoint and pause after the current step. Other actions will be cancelled.')}</p>`,
    btn('stopConfirm', t('确认停止', 'Confirm stop'), 'stop', 'danger', v),
  )
actions.stopConfirm = async (key) => {
  await api('jobs/' + key + '/stop', {})
  actions.close()
  await s.refresh()
}
export async function job() {
  const j = await api('jobs/' + s.value),
    result = j.result
  let content = ''
  if (result && ['analyze', 'tune', 'profile'].includes(j.action))
    content = performanceReport(result)
  else if (result && j.action === 'evaluate' && result.metrics)
    content = panel(t('评测结果', 'Evaluation'), metricsTable(result.metrics))
  else if (result && j.action === 'infer' && Array.isArray(result))
    content = s.inferenceResults(result)
  else if (
    result?.trials &&
    ['preview', 'sweep', 'resume-sweep', 'export-winner'].includes(j.action)
  )
    content = s.sweepTable(result)
  else if (result?.execution && j.action === 'plan') {
    const p = result.execution
    content = panel(
      t('执行计划', 'Execution plan'),
      h`<div class="pad"><div class="row"><b>${p.trainable}</b><span class="pill">${p.attention}</span><span class="pill">${p.backend}</span><small>${p.fingerprint.slice(0, 16)}</small></div>
    <p>${Object.entries(p.resources).map(([key, v]) => h`<span class="pill">${key} · ${String(v)}</span>`)}</p>
    ${p.automatic.length > 0 && h`<small>${t('运行时自动选择', 'Automatic at runtime')} · ${p.automatic.join(', ')}</small>`}</div>
    ${table(
      [
        t('配方字段', 'Field'),
        t('零件', 'Part'),
        t('来源', 'Source'),
        t('参数', 'Options'),
        t('代码指纹', 'Code hash'),
      ],
      p.parts.map((row) => [
        row.field,
        row.id.split('/')[1],
        row.source,
        Object.keys(row.options).length ? JSON.stringify(row.options) : '—',
        row.sha256.slice(0, 10),
      ]),
    )}`,
    )
  } else if (result && ['check', 'plan'].includes(j.action))
    content = panel(
      t('配方检查', 'Recipe check'),
      h`<div class="pad">${result.ok ? badge('completed') : result.conflicts?.map((r) => h`<p class="warning">${r.message}</p>`)}<pre>${JSON.stringify(result.coverage, null, 2)}</pre></div>`,
    )
  const run = s.data.runs.find((r) => r.directory === String(result) || r.job_id === j.id)
  return h`${head(t('任务详情', 'Job') + ' · ' + j.action, h`${badge(j.status)} · ${time(j.started_at)} · ${short(j.target)}`, [run && btn('run', t('查看实验', 'View experiment'), 'jobs', '', run.directory), j.status === 'running' && btn('stop', t('停止', 'Stop'), 'stop', 'danger', j.id, !edit())])}
 ${content}
 ${result && btn('downloadResult', t('下载结果', 'Download result'), 'download', 'small', j.id)}
 ${run && ['running', 'stopping'].includes(j.status) && trainingMetrics(await getDetail(run.directory))}
 ${result?.export && btn('try', t('测试最佳模型', 'Test winner'), 'play', 'primary', short(result.export))}
 ${panel(t('实时日志', 'Live log'), h`<pre class="logs" id="log">${j.log || (['running', 'stopping'].includes(j.status) ? t('正在启动…', 'Starting…') : t('无额外日志', 'No additional logs'))}</pre>`)}
 ${result && h`<details class="card pad"><summary>${t('完整输出', 'Raw output')}</summary><pre>${JSON.stringify(result, null, 2)}</pre></details>`}`
}
function trainingDevices() {
  if (!s.data.devices.length) return device()
  return h`<div><label>${t('训练设备', 'Training devices')}</label><div class="row">${device()}</div>
  <div class="row">${s.data.devices.map((name) => h`<label class="row"><input type="checkbox" data-gpu="${name.split(':')[1]}">${name}</label>`)}</div>
  <small>${t('勾选多张卡可并行训练。勾选项优先于上方设备。', 'Check GPUs to override the device above. Multiple GPUs start distributed training.')}</small></div>`
}
function gpuSelection() {
  const gpus = $$('[data-gpu]:checked', $('#modal')).map((node) => Number(node.dataset.gpu))
  return gpus.length ? { gpus, device: undefined } : {}
}
actions.train = (path) =>
  modal(
    t('启动训练', 'Start training'),
    h`<label>${t('配方', 'Recipe')}<select id="recipe">${options(s.data.recipes, path || s.recipePath)}</select></label>${trainingDevices()}<div class="two">
 <label>${t('最大步数', 'Max steps')}<input id="steps" type="number" min="1" placeholder="${t('沿用配方', 'From recipe')}"></label>
 <label>${t('验证间隔', 'Eval interval')}<input id="evalSteps" type="number" min="1" placeholder="${t('沿用配方', 'From recipe')}"></label></div>
 <p>${t('训练将执行项目中的 Python 组件，请仅运行可信项目。', 'Training executes project Python components. Run trusted projects only.')}</p>`,
    btn('begin', t('开始训练', 'Start training'), 'play', 'primary'),
  )
actions.begin = () =>
  s.launch({
    action: 'train',
    path: $('#recipe').value,
    ...gpuSelection(),
    max_steps: Number($('#steps').value) || undefined,
    eval_steps: Number($('#evalSteps').value) || undefined,
  })
