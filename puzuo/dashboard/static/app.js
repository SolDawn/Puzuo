import {
  h,
  $,
  $$,
  t,
  icon,
  btn,
  tool,
  modal,
  title,
  api,
  state as s,
  actions,
  changes,
  inputs,
  go,
  notify,
  edit,
} from './ui.js'
import { home, runs, job, jobs, runPage, compare, refreshDevices } from './experiments.js'
import { components, builder, sweep, predict } from './studio.js'
import { bindCharts } from './charts.js'

import { datasets, analysis, evaluations, models, storage } from './labs.js'
const pages = {
  datasets,
  analysis,
  evaluations,
  models,
  storage,
  home,
  runs,
  run: runPage,
  compare,
  sweep,
  components,
  builder,
  predict,
  jobs,
  job,
}
const labels = () => ({
  home: t('总览', 'Overview'),
  datasets: t('数据集', 'Datasets'),
  analysis: t('模型分析', 'Analysis'),
  evaluations: t('评测中心', 'Evaluation'),
  models: t('模型仓库', 'Model registry'),
  storage: t('存储与诊断', 'Storage & health'),
  runs: t('实验记录', 'Experiments'),
  compare: t('实验对比', 'Compare'),
  sweep: t('组合搜索', 'Sweeps'),
  components: t('组件库', 'Components'),
  builder: t('配方编辑器', 'Recipe builder'),
  predict: t('推理测试', 'Playground'),
  jobs: t('任务中心', 'Jobs'),
})
const active = () => ({ run: 'runs', job: 'jobs' })[s.page] || s.page
const brand = () =>
  h`<a class="brand" href="#home"><img src="/logo.svg" alt="" width="38" height="38">Puzuo 铺作</a>`
const themeIcon = () => icon(s.theme === 'light' ? 'sun' : 'moon', 14)
const appearance = () =>
  h`<div class="row">
    ${btn('language', s.lang === 'zh' ? 'EN' : '中', 'language', 'ghost small')}
    <button class="theme-switch" type="button" data-action="theme" role="switch" aria-checked="${String(s.theme === 'dark')}" aria-label="${t('暗色模式', 'Dark mode')}" title="${t('切换主题', 'Toggle theme')}">
      ${themeIcon()}
    </button>
  </div>`
function nav(keys) {
  return keys.map(
    (k) =>
      h`<a href="#${k}" ${k === active() && h`aria-current="page"`} class="nav-item ${k === active() ? 'active' : ''}">${icon(k, 19)}${labels()[k]}${k === 'jobs' && h`<span id="running"></span>`}</a>`,
  )
}
function shell() {
  const d = s.data
  $('#root').innerHTML = h`<aside>${brand()}
 <nav><h4>${t('实验空间', 'Experiments')}</h4>${nav(['home', 'runs', 'compare', 'sweep'])}
 <h4>${t('构建与训练', 'Build & train')}</h4>${nav(['components', 'datasets', 'builder', 'analysis', 'jobs'])}
 <h4>${t('评测与管理', 'Evaluate & manage')}</h4>${nav(['evaluations', 'predict', 'models', 'storage'])}</nav>
 <div class="side-bottom"><div class="side-foot"><span>${icon('folder', 16)} ${t('工作区权限', 'Access')}</span><span class="access">${edit() ? t('可编辑', 'Operator') : t('只读', 'Viewer')}</span></div></div>
 </aside><div class="veil" data-action="menu"></div>
 <div class="body"><header><div class="row">${tool('menu', t('菜单', 'Menu'), 'menu')}<span class="crumb" title="${d.root}">${icon('folder', 17)} <span>${d.project}</span></span>${icon('chev', 14)}<b>${labels()[active()]}</b></div>
 <div class="row"><button class="jump" data-action="jump" aria-label="${t('快速跳转', 'Quick jump')}">${icon('search', 16)}<span>${t('搜索页面、配方和实验', 'Pages, recipes & runs')}</span><kbd>${navigator.platform.includes('Mac') ? '⌘' : 'Ctrl'} K</kbd></button>
 <span id="stream" class="online">${t('实时连接', 'Live')}</span><span class="divider"></span>
 ${appearance()}
 ${d.authenticated && tool('logout', t('退出', 'Sign out'), 'logout')}</div></header><main></main></div>`
  updateCount()
}
function jumpResults(query) {
  const filter = query.trim().toLowerCase()
  const entries = [
    ...Object.entries(labels()).map(([key, label]) => [key, label, t('页面', 'Page'), 'go', key]),
    ...s.data.recipes.map((path) => ['builder', path, t('配方', 'Recipe'), 'openRecipe', path]),
    ...s.data.runs.map((r) => ['runs', title(r), t('实验', 'Run'), 'run', r.directory]),
  ]
  return entries
    .filter(([key, label, kind]) => [key, label, kind].join(' ').toLowerCase().includes(filter))
    .slice(0, 40)
    .map(([key, label, kind, action, value]) =>
      btn(action, h`<span>${label}</span><small>${kind}</small>`, key, 'ghost', value),
    )
}
actions.jump = () => {
  modal(
    t('快速跳转', 'Quick jump'),
    h`<input id="quick" type="search" autocomplete="off" autofocus aria-label="${t('搜索', 'Search')}" placeholder="${t('输入页面、配方路径或实验名称', 'Search pages, recipe paths or runs')}"><div id="jump-results"></div>`,
  )
  const input = $('#quick'),
    results = $('#jump-results')
  input.oninput = () => {
    const matches = jumpResults(input.value)
    results.innerHTML = matches.length
      ? h`${matches}`
      : h`<p>${t('没有匹配的结果', 'No matches')}</p>`
    results.scrollTop = 0
  }
  input.oninput()
  input.focus()
}
document.addEventListener('keydown', (e) => {
  if (e.isComposing) return
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k' && !$('#modal').open) {
    e.preventDefault()
    actions.jump()
  } else if ($('#modal').open && $('#quick')) {
    const matches = $$('#jump-results button')
    if (e.key === 'Enter' && e.target === $('#quick')) {
      e.preventDefault()
      matches[0]?.click()
    }
    if (['ArrowUp', 'ArrowDown'].includes(e.key)) {
      e.preventDefault()
      const choices = [$('#quick'), ...matches]
      choices[
        (choices.indexOf(e.target) + (e.key === 'ArrowDown' ? 1 : -1) + choices.length) %
          choices.length
      ].focus()
    }
  }
})
function updateCount() {
  const n = s.data.jobs.filter((j) => ['running', 'stopping'].includes(j.status)).length
  if ($('#running')) $('#running').textContent = n || ''
}
function route() {
  const [p, v] = location.hash.slice(1).split('/')
  s.page = Object.hasOwn(pages, p) ? p : 'home'
  s.value = decodeURIComponent(v || '')
  s.runTab = 'metrics'
  s.offset = 0
  actions.close()
  document.body.classList.remove('menu')
  shell()
  s.render()
  window.scrollTo(0, 0)
}
let serial = 0
s.render = async () => {
  const id = ++serial
  try {
    const target = $('main')
    if (!target) return
    const content = await pages[s.page]()
    if (id !== serial) return
    const old = $('#log'),
      distance = old ? old.scrollHeight - old.clientHeight - old.scrollTop : 0
    target.innerHTML = content
    $('#tip').hidden = true
    bindCharts()
    const log = $('#log')
    if (log) log.scrollTop = log.scrollHeight - log.clientHeight - distance
  } catch (e) {
    if (id === serial) {
      notify(e.message, true)
      $('main').innerHTML = h`<div class="warning">${e.message}</div>`
    }
    console.error(e)
  }
}
s.refresh = async () => {
  s.data = await api('state')
  updateCount()
  await s.render()
}
s.launch = async (payload) => {
  if (!edit()) throw new Error(t('当前为只读模式', 'Read-only session'))
  const result = await api('jobs', { device: s.device, ...payload })
  actions.close()
  s.data = await api('state')
  go('job', result.id)
}
function setLocale() {
  document.documentElement.lang = s.lang === 'zh' ? 'zh-CN' : 'en'
  document.documentElement.dataset.theme = s.theme
  document.title = t(
    '铺作工作台 · 模型组装与训练框架',
    'Puzuo Workbench · A Framework for Model Assembly and Training',
  )
}
actions.theme = () => {
  s.theme = s.theme === 'light' ? 'dark' : 'light'
  localStorage.setItem('theme', s.theme)
  setLocale()
  // Keep the editor, focus and any unsubmitted values intact.
  const toggle = $('.theme-switch')
  toggle.setAttribute('aria-checked', String(s.theme === 'dark'))
  toggle.innerHTML = themeIcon()
}
actions.language = () => {
  s.lang = s.lang === 'zh' ? 'en' : 'zh'
  localStorage.setItem('lang', s.lang)
  setLocale()
  if ($('#token')) return login()
  shell()
  s.render()
}
actions.menu = () => document.body.classList.toggle('menu')
actions.logout = async () => {
  await api('logout', {})
  location.reload()
}
for (const [type, key, handlers] of [
  ['click', 'action', actions],
  ['change', 'change', changes],
  ['input', 'input', inputs],
]) {
  document.addEventListener(type, async (e) => {
    const node = e.target.closest('[data-' + key + ']')
    if (!node || node.disabled || node.dataset.busy) return
    const fn = handlers[node.dataset[key]]
    if (!fn) return
    if (type === 'click') node.dataset.busy = '1'
    try {
      await fn(type === 'click' ? node.dataset.value : node.value, node)
    } catch (err) {
      notify(err.message, true)
    } finally {
      delete node.dataset.busy
    }
  })
}
function login() {
  const value = $('#token')?.value || ''
  $('#root').innerHTML = h`<div class="login card">
    <div class="between">${brand()}${appearance()}</div>
    <div><h1>${t('连接工作台', 'Open workspace')}</h1>
      <div class="login-host">${icon('runs', 16)}${location.host}</div>
    </div>
    <div>
      <label>${t('访问令牌', 'Access token')}<input type="password" autocomplete="current-password" id="token" aria-describedby="token-help" placeholder="${t('粘贴访问令牌', 'Paste your access token')}"></label>
      <p id="token-help">${t('请使用启动终端显示或管理员提供的令牌。', 'Get the token from the terminal that started the workbench or ask your administrator.')}</p>
      <p id="token-error" role="alert" hidden></p>
    </div>
    ${btn('login', t('登录', 'Sign in'), 'arrow', 'primary')}
  </div>`
  const input = $('#token')
  input.value = value
  input.focus()
  input.oninput = () => {
    input.removeAttribute('aria-invalid')
    $('#token-error').hidden = true
  }
  input.onkeydown = (e) => {
    if (e.key === 'Enter') $('[data-action=login]').click()
  }
}
actions.login = async (_, button) => {
  const input = $('#token')
  button.disabled = true
  try {
    await api('login', { token: input.value })
    location.reload()
  } catch (err) {
    if (err.status !== 401) throw err
    $('#token-error').textContent = t(
      '令牌无效，请核对后重试。',
      'Invalid token. Check it and try again.',
    )
    $('#token-error').hidden = false
    input.setAttribute('aria-invalid', 'true')
    input.select()
  } finally {
    button.disabled = false
  }
}
let pendingRefresh = false
function refreshPage() {
  if (
    !pendingRefresh ||
    $('#modal').open ||
    document.activeElement.matches('input,select,textarea')
  )
    return
  pendingRefresh = false
  if (
    ![
      'builder',
      'components',
      'predict',
      'datasets',
      'evaluations',
      'analysis',
      'storage',
      'models',
    ].includes(s.page)
  )
    s.render()
}
$('#modal').addEventListener('close', refreshPage)
document.addEventListener('focusout', () => setTimeout(refreshPage, 50))
function connect() {
  const stream = new EventSource('/api/events')
  stream.onerror = () => {
    if ($('#stream')) {
      $('#stream').classList.add('offline')
      $('#stream').textContent = t('重连中', 'Reconnecting')
    }
  }
  stream.onmessage = (e) => {
    const d = JSON.parse(e.data)
    const changed =
      JSON.stringify([d.runs, d.jobs, d.sweeps, d.recipes]) !==
      JSON.stringify([s.data.runs, s.data.jobs, s.data.sweeps, s.data.recipes])
    const devicesChanged = JSON.stringify(d.gpus) !== JSON.stringify(s.data.gpus)
    s.data = d
    updateCount()
    if ($('#stream')) {
      $('#stream').classList.remove('offline')
      $('#stream').textContent = t('实时连接', 'Live')
    }
    if (devicesChanged && s.page === 'home') {
      refreshDevices()
    }
    pendingRefresh ||=
      changed ||
      (s.page === 'job' &&
        d.jobs.some((j) => j.id === s.value && ['running', 'stopping'].includes(j.status)))
    refreshPage()
  }
}
setLocale()
try {
  s.data = await api('state')
  ;[s.slots, s.catalog] = await Promise.all([api('slots'), api('components')])
  addEventListener('hashchange', route)
  route()
  connect()
} catch (e) {
  if (e.status === 401) login()
  else notify(e.message, true)
}
