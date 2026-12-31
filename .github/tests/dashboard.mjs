import assert from 'node:assert/strict'
import { chromium } from 'playwright-core'
import { spawn } from 'node:child_process'
import { mkdir, writeFile, mkdtemp, readFile, rm, cp } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { once } from 'node:events'

const directory = await mkdtemp(join(tmpdir(), 'puzuo-ui-'))
await cp(
  join(process.env.GITHUB_WORKSPACE || process.cwd(), 'data/example'),
  join(directory, 'data/example'),
  { recursive: true },
)
for (const model of ['Qwen3-0.6B', 'extra']) {
  const dir = join(directory, 'weights', model)
  await mkdir(dir, { recursive: true })
  await writeFile(
    join(dir, 'config.json'),
    JSON.stringify({ model_type: 'qwen3', num_hidden_layers: 4, hidden_size: 32 }),
  )
}
const exportDir = join(directory, 'outputs/vision/v1/export')
await mkdir(exportDir, { recursive: true })
await writeFile(join(exportDir, 'decision_config.json'), '{}')
const server = spawn(
  process.env.PYTHON || 'python',
  ['-m', 'puzuo', 'dashboard', directory, '--port', '0'],
  { stdio: ['ignore', 'inherit', 'pipe'], env: { ...process.env, CUDA_VISIBLE_DEVICES: '3,6' } },
)
let browser
try {
  const url = await new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(Error('Dashboard startup timed out')), 30000)
    server.stderr.on('data', (chunk) => {
      const match = /http:\/\/127\.0\.0\.1:\d+/.exec(String(chunk))
      if (match) {
        clearTimeout(timer)
        resolve(match[0])
      } else process.stderr.write(chunk)
    })
    server.on('exit', () => {
      clearTimeout(timer)
      reject(Error('Dashboard exited'))
    })
  })
  browser = await chromium.launch({ executablePath: process.env.CHROME })
  const page = await browser.newPage({ viewport: { width: 1440, height: 930 } })
  const errors = []
  page.on('pageerror', (e) => errors.push(e.message))
  page.setDefaultTimeout(10000)
  const click = (name) =>
    page
      .locator('[data-action=' + name + ']')
      .first()
      .click()
  await page.goto(url)
  await page.locator('.welcome .row').waitFor()
  assert.match(await page.title(), /模型组装与训练框架/)
  assert.match(await page.locator('.welcome small').innerText(), /模型组装与训练框架/)
  const sidebar = page.locator('aside')
  const brand = sidebar.locator('.brand')
  const theme = page.getByRole('switch')
  assert.equal(await brand.innerText(), 'Puzuo 铺作')
  assert.equal(await theme.getAttribute('aria-checked'), 'false')
  assert.equal(await brand.locator('img').evaluate((el) => getComputedStyle(el).filter), 'none')
  const background = (element) => element.evaluate((el) => getComputedStyle(el).backgroundColor)
  assert.equal(await background(sidebar), 'rgb(255, 255, 255)')
  assert.equal(await sidebar.evaluate((el) => getComputedStyle(el).backgroundImage), 'none')
  assert.equal(await page.locator('.metric').count(), 0)
  if ((await page.locator('[data-action=monitor]').count()) > 1) {
    const second = page.locator('[data-action=monitor]').nth(1)
    await second.click()
    assert.equal(await second.getAttribute('aria-pressed'), 'true')
  }
  await page.goto(url + '/#runs')
  await page.locator('main #results').waitFor()
  await page.keyboard.press('Control+k')
  await page.fill('#quick', 'components')
  await page.keyboard.press('ArrowDown')
  await page.keyboard.press('Enter')
  await page.waitForURL(/#components$/)
  await click('packIndex')
  await page.fill('[data-input=packSearch]', 'accepted_mass')
  assert.match(await page.innerText('#pack-results'), /lab==1.0.0/)
  await page.fill('[data-input=packSearch]', 'absent-package')
  assert.equal(await page.locator('#pack-results article').count(), 0)
  await click('close')
  await page.fill('[data-input=component]', 'qwen3_5_text')
  assert.equal(await page.locator('.component').count(), 1)
  await page.locator('[data-action=group][data-value=backbones]').click()
  const family = page
    .locator('article')
    .filter({ has: page.locator('[data-value="backbones/qwen3_5"]') })
  assert.equal(await family.locator('[data-action=component]').count(), 2)
  assert.match(await family.locator('code').innerText(), /qwen3_5\/__init__\.py/)
  await family.locator('[data-value="backbones/qwen3_5_text"]').click()
  await page.locator('#modal[open] h2').waitFor()
  assert.equal(await page.locator('#modal h2').innerText(), 'qwen3_5_text')
  await click('close')
  await page.goto(url + '/#home')
  await click('newRecipe')
  const checkConnections = async () => {
    const links = page.locator('.canvas .stage-link')
    await links.first().waitFor()
    assert.equal(await links.count(), 3)
    assert.ok(
      await links.evaluateAll((arrows) =>
        arrows.every((arrow) => {
          const before = arrow.previousElementSibling.getBoundingClientRect()
          const after = arrow.nextElementSibling.getBoundingClientRect()
          const box = arrow.getBoundingClientRect()
          const center = (rect) => rect.left + rect.width / 2
          return (
            Math.abs(center(box) - center(before)) < 1 &&
            Math.abs(center(box) - center(after)) < 1 &&
            Math.abs(box.top - before.bottom) < 1 &&
            Math.abs(box.bottom - after.top) < 1
          )
        }),
      ),
    )
  }
  await checkConnections()
  const pattern = (selector) =>
    page.locator(selector).evaluate((el) => getComputedStyle(el).backgroundImage)
  assert.equal(await pattern('.canvas'), 'none')
  const original = await page.inputValue('#yaml')
  await click('startNetwork')
  await page.click('[data-action=insertNetwork][data-value=dual]')
  await page.locator('.token-board g[role=button]').first().waitFor()
  assert.equal(await page.locator('.token-board g[role=button]').count(), 5)
  assert.equal(await page.locator('.token-board path[marker-end]').count(), 4)
  await page.locator('#graph .badge.completed').waitFor()
  await page.click('.token-board [data-value="inputs.0"]')
  await page.fill('#opSource', 'state.query')
  await click('applyStream')
  await page.locator('.token-board').getByText('state.query', { exact: true }).waitFor()
  await page.click('.token-graph [data-value=nodes]')
  await page.fill('#opName', 'mix')
  await page.selectOption('#opType', 'transformer')
  await page.fill('#opRepeat', '3')
  await page.check('#opTie')
  await page.check('#opFinal')
  await click('applyStream')
  await page.locator('.token-board').getByText('transformer × 3 ↻', { exact: true }).waitFor()
  await page.locator('#graph .badge.completed').waitFor()
  const editor = page.locator('#yaml')
  await editor.evaluate((el) => el.setSelectionRange(3, 9))
  const node = page.locator('.token-board g[role=button] rect').first()
  const fill = (locator) => locator.evaluate((el) => getComputedStyle(el).fill)
  const lightFill = await fill(node)
  await click('theme')
  assert.deepEqual(await editor.evaluate((el) => [el.selectionStart, el.selectionEnd]), [3, 9])
  assert.notEqual(await fill(node), lightFill)
  assert.equal(await pattern('.token-board'), 'none')
  await click('showDiagram')
  assert.match(await page.textContent('#modal'), /transformer/)
  assert.equal(await fill(page.locator('.network-preview svg > rect')), await background(page.locator('html')))
  await click('close')
  await click('theme')
  await click('undoGraph')
  await page.waitForFunction(() => !document.querySelector('#yaml').value.includes('transformer'))
  await click('undoGraph')
  await page.waitForFunction(() => !document.querySelector('#yaml').value.includes('state.query'))
  await click('undoGraph')
  await page.locator('.token-board').waitFor({ state: 'detached' })
  assert.equal(await page.inputValue('#yaml'), original)
  await click('startNetwork')
  await page.click('[data-action=insertNetwork][data-value=retrieval]')
  await page.locator('.token-board').getByText('state.document', { exact: true }).waitFor()
  assert.equal(await page.locator('.token-board g[role=button]').count(), 7)
  assert.equal(await page.locator('.token-board path[marker-end]').count(), 6)
  await page.click('.token-graph [data-value=nodes]')
  for (const name of ['rope', 'gqa', 'gqa-block', 'swiglu', 'conv1d', 'gated-fusion']) {
    assert.equal(await page.locator(`#opType option[value="${name}"]`).count(), 1)
  }
  await click('close')
  await click('undoGraph')
  await page.locator('.token-board').waitFor({ state: 'detached' })
  assert.equal(await page.inputValue('#yaml'), original)
  await click('startNetwork')
  await page.click('[data-action=insertNetwork][data-value=image-fusion]')
  await page.locator('.token-board').getByText('state.image', { exact: true }).waitFor()
  await page.click('.token-board [data-value="inputs.1"]')
  assert.equal(await page.inputValue('#opEncoder'), 'qwen3_5-vision')
  assert.equal(await page.inputValue('#opTransform'), 'rgb')
  await page.fill('#opSize', '192')
  await page.fill('#opCheckpoint', '../../weights/extra')
  await click('applyStream')
  await page.waitForFunction(() => document.querySelector('#yaml').value.includes('192'))
  await click('undoGraph')
  await page.waitForFunction(() => !document.querySelector('#yaml').value.includes('192'))
  await click('undoGraph')
  await page.locator('.token-board').waitFor({ state: 'detached' })
  assert.equal(await page.inputValue('#yaml'), original)
  const missingBlock =
    original +
    '\nnetwork:\n  inputs: [{id: text, source: state}]\n  nodes: [{id: result, from: text, block: missing-block}]\n  output: result\n'
  await page.fill('#yaml', missingBlock)
  await page.click('.token-board [data-value="nodes.0"]')
  assert.equal(await page.inputValue('#opType'), '')
  await click('applyStream')
  assert.equal(await page.inputValue('#yaml'), missingBlock)
  await click('close')
  await page.fill('#yaml', original)
  await page.locator('.token-board').waitFor({ state: 'detached' })
  await page.click('#palette [data-value=readouts]')
  const candidate = page.locator('#palette [data-value="readouts/candidate-last"]')
  assert.ok(await candidate.isDisabled())
  assert.match(await candidate.innerText(), /逐候选/)
  const single = original
    .replace('types: [noul, choice, score]', 'types: [choice]')
    .replace('head: linear', 'head: mlp')
  await page.fill('#yaml', single)
  await candidate.click()
  const mlp = page.locator('#palette [data-value="heads/mlp"]')
  assert.ok(await mlp.isDisabled())
  assert.match(await mlp.innerText(), /每道题/)
  assert.match(await page.inputValue('#yaml'), /head: mlp/)
  await page.locator('#graph .badge.failed').waitFor()
  await page.locator('#graph [data-slot=heads].invalid-part').waitFor()
  assert.equal(await page.locator('#graph [data-slot=labels].invalid-part').count(), 0)
  assert.equal(await page.locator('#graph [data-slot=readouts].invalid-part').count(), 1)
  assert.equal(await page.locator('#graph [data-slot=losses].affected-part').count(), 1)
  assert.match(await page.innerText('#graph .diagnostic'), /B × C × H/)
  assert.match(await page.innerText('#graph .diagnostic'), /每个候选项/)
  const badSource = await page.inputValue('#yaml')
  await page
    .locator('#graph [data-action=locateField]')
    .filter({ hasText: 'head = mlp' })
    .first()
    .click()
  assert.match(
    await page
      .locator('#yaml')
      .evaluate((el) => el.value.slice(el.selectionStart, el.selectionEnd)),
    /head: mlp/,
  )
  const writes = []
  page.on('request', (req) => {
    if (/\/api\/(save|jobs)$/.test(req.url())) writes.push(req.url())
  })
  await click('trainRecipe')
  await page.locator('#modal[open] .diagnostic').waitFor()
  await click('close')
  for (const action of ['checkRecipe', 'planRecipe']) {
    if (action === 'planRecipe') await click('builderMore')
    // The first full check imports the model runtime on a cold dashboard process.
    const response = page.waitForResponse((r) => r.url().endsWith('/api/preview'), {
      timeout: 45000,
    })
    await click(action)
    const preview = await response
    assert.equal(preview.status(), 200)
    assert.equal(preview.request().postDataJSON().source, badSource)
    await page.locator('#modal[open] .diagnostic').waitFor()
    await click('close')
  }
  assert.deepEqual(writes, [])
  assert.equal(await page.inputValue('#yaml'), badSource)
  await page.click('#palette [data-value="heads/candidate-mlp"]')
  assert.ok(await page.locator('#palette [data-value="attention/prefix"]').isDisabled())
  await page.locator('#graph .badge.completed').waitFor()
  await page.click('#palette [data-value="attention/causal"]')
  await page.locator('#palette [data-value="labels/standard"]').waitFor()
  await page.route('**/api/preview', (route) => route.fulfill({ json: { ok: true } }), { times: 1 })
  const dialog = page.waitForEvent('dialog')
  const starting = click('trainRecipe')
  const confirmation = await dialog
  assert.match(confirmation.message(), /保存当前草稿/)
  await confirmation.dismiss()
  await starting
  assert.deepEqual(writes, [])
  const longName = 'long-component-name-'.repeat(9)
  await page.fill('#yaml', original + '\ntuner: frozen\nprojector: [' + longName + ']\n')
  await page.locator('[data-layer="0"]').waitFor()
  await page.click('#graph [data-slot=tuners]')
  await page.setViewportSize({ width: 360, height: 750 })
  await checkConnections()
  assert.ok(await page.evaluate(() => document.body.scrollWidth <= innerWidth))
  assert.ok(await page.locator('.transform').evaluate((el) => el.scrollWidth <= el.clientWidth))
  await click('showDiagram')
  const wrapped = page
    .locator('.network-preview g')
    .filter({ hasText: longName })
    .locator('text[font-size="14"]')
  assert.equal(await wrapped.textContent(), longName)
  assert.ok((await wrapped.locator('tspan').count()) > 1)
  await click('close')
  await page.click('#palette [data-action=unpick]')
  await page.waitForFunction(() => !document.querySelector('#yaml').value.includes('tuner:'))
  await click('undoGraph')
  await page.waitForFunction(() => document.querySelector('#yaml').value.includes('tuner: frozen'))
  await page.setViewportSize({ width: 1440, height: 930 })
  await page.fill('#yaml', original + '\nprojector: [rmsnorm, rmsnorm, {share: 1}]\n')
  await page.locator('[data-layer="2"]').waitFor()
  await page.click('[data-action=removeLayer][data-value="0"]')
  await page.waitForFunction(() => document.querySelector('#yaml').value.includes('share: 0'))
  await page.click('[data-action=removeLayer][data-value="0"]')
  await page.locator('#toast.error').filter({ hasText: 'share' }).waitFor()
  assert.equal(await page.locator('[data-layer]').count(), 2)
  await page.fill('#yaml', original)
  await page.locator('[data-layer]').first().waitFor({ state: 'detached' })
  await page.click('#palette [data-value=heads]')
  await page.locator('[data-value="heads/mlp"]').dragTo(page.locator('[data-slot=heads]'))
  await page.waitForFunction(() => document.querySelector('#yaml').value.includes('head: mlp'))
  await click('builderMore')
  await click('parts')
  await page.locator('[data-value="losses/focal"]').click()
  await page.fill('[data-param=gamma]', '1.5')
  await page.fill('[data-param=weight]', '0.3')
  await click('applyPart')
  await page.waitForFunction(() => document.querySelector('#yaml').value.includes('gamma: 1.5'))
  await click('builderMore')
  await click('parts')
  await page.locator('[data-value="losses/nll"]').click()
  await page.fill('[data-param=weight]', '0.7')
  await click('applyPart')
  await page.waitForFunction(() => document.querySelector('#yaml').value.includes('weight: 0.7'))
  await click('builderMore')
  await click('parts')
  await page.locator('[data-value="losses/focal"]').click()
  assert.equal(await page.inputValue('[data-param=weight]'), '0.3')
  await page.fill('[data-param=gamma]', '2.5')
  await click('applyPart')
  await page.waitForFunction(() => document.querySelector('#yaml').value.includes('gamma: 2.5'))
  assert.match(await page.inputValue('#yaml'), /weight: 0\.7/)
  const nested = (await page.inputValue('#yaml')).replace(
    'train: ../../data/example/train.jsonl',
    'train: {path: ../../data/example/train.jsonl, source: jsonl}',
  )
  await page.fill('#yaml', nested)
  await click('settings')
  assert.equal(await page.inputValue('#split-train'), '../../data/example/train.jsonl')
  await page.fill('#cfg-name', 'web-test')
  await page.fill('#cfg-epochs', '2')
  assert.equal(await page.inputValue('#modal[open] #cfg-head_lr'), '1e-4')
  await page.fill('#cfg-head_lr', '0.0000325')
  await page.selectOption('#cfg-policy', 'balanced')
  await page.fill('#cfg-budget', '0.85')
  await page.selectOption('#cfg-diagnostics', 'on')
  await click('applySettings')
  await page.waitForFunction(() => document.querySelector('#yaml').value.includes('name: web-test'))
  const source = await page.inputValue('#yaml')
  assert.match(source, /source: jsonl/)
  assert.match(source, /strategy: auto/)
  assert.match(source, /memory_utilization: 0\.85/)
  assert.match(source, /head_lr: 3\.25e-5/)
  assert.match(source, /diagnostics: true/)
  await click('settings')
  assert.equal(await page.inputValue('#modal[open] #cfg-head_lr'), '3.25e-5')
  await page.click('[data-action=addSplit][data-value=train]')
  await page.selectOption('#split-train-1', '../../data/example/validation.jsonl')
  await page.fill('#sources-train input >> nth=0', '3')
  await click('applySettings')
  await page.waitForFunction(() => document.querySelector('#yaml').value.includes('weight: 3'))
  await click('settings')
  assert.equal(await page.inputValue('#split-train-1'), '../../data/example/validation.jsonl')
  await click('close')
  await page.fill('#yaml', source + '\nprojector: [rmsnorm, rmsnorm]\n')
  await page.waitForFunction(() => document.querySelector('#yaml').value.includes('rmsnorm'))
  await click('settings')
  await click('close')
  await click('builderMore')
  await click('parts')
  await page.click('[data-value="projectors/rmsnorm"]')
  await page.click('[data-action=projectAt][data-value="1"]')
  await click('removePart')
  await page.waitForFunction(
    () => document.querySelector('#yaml').value.split('rmsnorm').length === 2,
  )
  await page.click('#graph [data-slot=backbones]')
  await page.check('[data-aux][value$="/extra"]')
  await click('setWeights')
  await page.waitForFunction(() => document.querySelector('#yaml').value.includes('weights/extra'))
  await page.click('#graph [data-slot=backbones]')
  await page.uncheck('[data-aux][value$="/extra"]')
  await click('setWeights')
  await page.waitForFunction(() => !document.querySelector('#yaml').value.includes('weights/extra'))
  await click('featureLayers')
  await page.fill('#layerIds', '-1, -2')
  await click('setLayers')
  await page.locator('.taps b').nth(1).waitFor()
  await page.click('#graph [data-slot=fusions]')
  await page.click('#palette [data-value="fusions/weighted-sum"]')
  await click('applyPart')
  await page.waitForFunction(() => document.querySelector('#yaml').value.includes('weighted-sum'))
  await page.click('#graph .insert')
  await page
    .locator('#palette [data-value="projectors/linear"]')
    .dragTo(page.locator('#graph .insert'))
  await page.fill('[data-param=output_size]', '128')
  await click('applyPart')
  await page.locator('[data-layer="1"]').waitFor()
  await page.locator('[data-layer="1"]').dragTo(page.locator('[data-layer="0"]'))
  await page.waitForFunction(() =>
    document.querySelector('[data-layer="0"]').innerText.includes('linear'),
  )
  const linear = await page.inputValue('#yaml')
  await page.fill('#yaml', linear.replace('output_size: 128', 'input_size: 96\n  output_size: 128'))
  await page.locator('#graph .badge.failed').waitFor()
  assert.equal(await page.locator('[data-action=bridgeWidth],[data-action=fixWidth]').count(), 0)
  assert.match(await page.innerText('#graph .diagnostic'), /96/)
  assert.match(await page.inputValue('#yaml'), /input_size: 96/)
  await page.fill('#yaml', linear)
  await page.locator('#graph .badge.completed').waitFor()
  const invalidHeads = original.replace(
    'head: linear',
    'heads: {noul: ordinal, choice: linear, score: linear}',
  )
  await page.fill('#yaml', invalidHeads)
  const headIssue = page.locator('#graph [data-code="head.score_only"] b').first()
  assert.notEqual(invalidHeads, original)
  await headIssue.waitFor()
  await click('language')
  await page.waitForFunction(() =>
    document.querySelector('#graph [data-code="head.score_only"] b')?.textContent.includes('ordered scoring task'),
  )
  assert.equal(await headIssue.innerText(), 'noul · This head requires a single ordered scoring task.')
  assert.equal(await page.inputValue('#yaml'), invalidHeads)
  await click('language')
  await page.fill('#yaml', linear)
  await page.locator('#graph .badge.completed').waitFor()
  await click('toggleHeads')
  await page.click('[data-slot=heads][data-task=score]')
  await page.click('#palette [data-value="heads/ordinal"]')
  await click('applyPart')
  await page.waitForFunction(() => document.querySelector('#yaml').value.includes('name: ordinal'))
  await page.click('[data-slot=losses][data-task=choice]')
  assert.ok(await page.locator('#palette [data-value="losses/dice"]').isDisabled())
  assert.match(await page.locator('#palette [data-value="losses/dice"]').innerText(), /multilabel/)
  await page
    .locator('#palette [data-value="losses/focal"]')
    .dragTo(page.locator('[data-slot=losses][data-task=choice]'))
  await click('applyPart')
  await page.waitForFunction(() => document.querySelector('#yaml').value.includes('task_losses:'))
  await page.click('[data-action=removeTask][data-value=choice]')
  await page.waitForFunction(() => !document.querySelector('#yaml').value.includes('task_losses:'))
  assert.equal(await page.locator('[data-slot=heads][data-task=choice]').count(), 0)
  await click('undoGraph')
  await page.waitForFunction(() => document.querySelector('#yaml').value.includes('task_losses:'))
  await page.locator('#graph .badge.completed').waitFor()
  await checkConnections()
  await click('showDiagram')
  const diagram = page.locator('.network-preview svg')
  assert.match(await diagram.textContent(), /weighted-sum/)
  assert.match(await diagram.textContent(), /32 → 128/)
  await click('zoomDiagram')
  const getting = page.waitForEvent('download')
  await click('saveDiagram')
  const file = await getting
  assert.equal(file.suggestedFilename(), 'puzuo-network.svg')
  const svg = await readFile(await file.path(), 'utf8')
  assert.doesNotMatch(svg, /<path d="[^"]*[CQ][^"]*"[^>]*marker-end=/)
  assert.doesNotMatch(svg, /(?:fill|stroke)="var\(/)
  assert.equal(
    await page.evaluate(
      (s) => new DOMParser().parseFromString(s, 'image/svg+xml').documentElement.localName,
      svg,
    ),
    'svg',
  )
  await click('close')
  await click('undoGraph')
  await page.waitForFunction(() => !document.querySelector('#yaml').value.includes('task_losses:'))
  assert.match(await page.inputValue('#yaml'), /output_size: 128/)
  await page.click('#palette [data-value=heads]')
  await page.fill(
    '#yaml',
    'name: ner\nbackbone: {path: ../../weights/Qwen3-0.6B}\ntypes: [sequence]\n',
  )
  await page.click('#graph [data-slot=decoders]')
  assert.ok(await page.locator('#palette [data-value="decoders/crf"]').isDisabled())
  await page.click('#palette [data-value=templates]')
  await page.click('#palette [data-value="templates/joint"]')
  await page.click('#palette [data-value="readouts/question-anchor"]')
  await page.locator('#palette [data-value="heads/mlp"]').waitFor()
  await page.click('#palette [data-value=processors]')
  await page.click('#palette [data-value="processors/token-labels"]')
  await click('applyPart')
  await page.waitForFunction(() => document.querySelector('#yaml').value.includes('token-labels'))
  await page.click('#graph [data-slot=decoders]')
  await page.click('#palette [data-value="decoders/crf"]')
  await page.fill('[data-param=tags]', '["O","PER","LOC"]')
  await click('applyPart')
  await page.waitForFunction(() => document.querySelector('#yaml').value.includes('token-labels'))
  await page.waitForFunction(() => document.querySelector('#yaml').value.includes('name: crf'))
  await page.locator('#graph .badge.completed').waitFor()
  assert.match(await page.inputValue('#yaml'), /question-anchor/)
  await page.click('#graph [data-slot=decoders]')
  await page.click('#palette [data-value="decoders/independent"]')
  assert.deepEqual(JSON.parse(await page.inputValue('[data-param=tags]')), ['O', 'PER', 'LOC'])
  await click('close')
  await page.fill('#yaml', source.replace('readout: question-mean', 'readout: candidate-last'))
  await page.locator('#graph .badge.failed').waitFor()
  await page.fill('#yaml', source)
  await page.locator('#graph .badge.completed').waitFor()
  const saved = page.waitForResponse((r) => r.url().endsWith('/api/save'))
  await click('saveRecipe')
  assert.equal((await saved).status(), 200)
  assert.equal(await readFile(join(directory, 'recipes/my-model/model.yaml'), 'utf8'), source)
  await page.goto(url + '/#home')
  await page.locator('.recipe-row [data-action=train]').first().click()
  assert.equal(await page.inputValue('#recipe'), 'recipes/my-model/model.yaml')
  await page.locator('[data-gpu="0"]').check()
  await page.locator('[data-gpu="1"]').check()
  await page.route(
    '**/api/jobs',
    (route) => route.fulfill({ status: 400, json: { error: 'Test submission' } }),
    { times: 1 },
  )
  const posted = page.waitForRequest(
    (req) => req.url().endsWith('/api/jobs') && req.method() === 'POST',
  )
  await click('begin')
  const payload = (await posted).postDataJSON()
  assert.deepEqual(payload.gpus, [0, 1])
  assert.equal(payload.device, undefined)
  await click('close')
  await click('jump')
  await page.fill('#quick', 'my-model')
  await page.keyboard.press('Enter')
  await page.waitForURL(/#builder$/)
  await page.locator('#yaml').waitFor()
  assert.equal(await page.inputValue('#yaml'), source)
  await page.goto(url + '/#datasets')
  await click('inspectRow')
  await page.locator('#modal pre').waitFor()
  await click('close')
  await click('dataStats')
  await page.locator('#modal').waitFor()
  await click('close')
  await page.goto(url + '/#analysis')
  assert.equal(await page.locator('[data-action=labJob]').count(), 3)
  await click('theme')
  await click('language')
  assert.equal(await page.locator('html').getAttribute('lang'), 'en')
  assert.match(await page.title(), /A Framework for Model Assembly and Training/)
  assert.equal(await page.locator('html').getAttribute('data-theme'), 'dark')
  assert.equal(await brand.innerText(), 'Puzuo 铺作')
  assert.equal(await theme.getAttribute('aria-checked'), 'true')
  assert.equal(await brand.locator('img').evaluate((el) => getComputedStyle(el).filter), 'invert(1)')
  assert.equal(await background(sidebar), await background(page.locator('header')))
  assert.notEqual(await background(sidebar), 'rgb(255, 255, 255)')
  await page.setViewportSize({ width: 390, height: 844 })
  await page.locator('header button[data-action=menu]').click()
  await sidebar.locator('a[href="#components"]').click()
  await page.locator('.catalog-nav').waitFor()
  assert.equal(await page.locator('body.menu').count(), 0)
  for (const route of [
    'home',
    'runs',
    'compare',
    'sweep',
    'components',
    'builder',
    'predict',
    'jobs',
    'datasets',
    'analysis',
    'evaluations',
    'models',
    'storage',
  ]) {
    await page.goto(url + '/#' + route)
    await page.locator('main h1').waitFor()
    assert.ok(await page.evaluate(() => document.body.scrollWidth <= innerWidth), route)
  }
  await page.goto(url + '/#predict')
  await click('imageExample')
  const request = JSON.parse(await page.inputValue('#request'))
  assert.ok(request.state.caption)
  const image = JSON.parse(
    await readFile(
      join(process.env.GITHUB_WORKSPACE || process.cwd(), 'recipes/vision-language/request.json'),
      'utf8',
    ),
  ).state.image
  await page
    .locator('[data-change=imageUpload]')
    .setInputFiles({
      name: 'fixture.png',
      mimeType: 'image/png',
      buffer: Buffer.from(image.split(',')[1], 'base64'),
    })
  await page.locator('#imagePreview').waitFor()
  assert.equal(await page.getAttribute('#imagePreview', 'src'), image)
  await click('clearImage')
  assert.equal(await page.locator('#imagePreview').isVisible(), false)
  assert.deepEqual(errors, [])
} finally {
  if (browser) await browser.close()
  if (server.exitCode === null && server.signalCode === null) {
    const exited = once(server, 'exit')
    server.kill()
    await exited
  }
  await rm(directory, { recursive: true, force: true })
}
