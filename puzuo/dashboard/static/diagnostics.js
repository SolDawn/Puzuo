import { h, t, state as s, table, num } from './ui.js'

const explanations = {
  'head.candidate_scores': '读出为每个候选项提供一个向量，评分头需要每道题一个向量。',
  'head.candidate_features': '读出为每道题提供一个向量，评分头需要每个候选项一个向量。',
  'head.score_only': '该评分头仅支持单一有序评分任务。',
  'readout.candidate_task': '逐候选读出要求只启用一种支持逐候选评分的任务。',
  'readout.candidate_attention': '逐候选读出要求 causal 注意力。',
  'readout.candidate_positions': '模板需要在每个候选项末尾标记 option.end。',
  'readout.candidate_tokenizer': '逐候选读出需要支持词元偏移的快速分词器。',
  'readout.packed': '当前读出不支持共享前缀训练。',
  'template.layout': '提示模板、读出和题目布局需要一致。',
  'backbone.layout': '注意力模式与题目布局不兼容。',
  'backbone.missing': '主干路径下缺少本地模型，请检查权重目录。',
  'data.missing': '找不到数据文件，请检查路径。',
  'training.validation_split': '当前训练设置需要验证集。',
  'decoder.layout': '序列解码需要联合布局和按位置读出。',
  'decoder.types': '序列解码仅支持单一 sequence 任务。',
  'decoder.loss': '结构化解码仅支持全局 nll 损失。',
  'head.initialization': '独立评分头需要随机初始化，请在主网络中定义特征变换。',
  'head.row_layout': '评分头与标签排列不兼容，请检查标签顺序和数量。',
  'head.task': '评分头不支持这项任务，请选择兼容的评分头。',
  'task_losses.tasks': '请只为已启用的任务指定损失函数。',
  'loss.scope': '任务分支只接受逐题损失，请将辅助目标放在全局 loss 中。',
  'loss.empty': '请为该任务指定至少一个逐题损失，或移除该配置以沿用全局损失。',
  'heads.tasks': '每个任务都需要对应的独立评分头。',
  'heads.readout': '独立评分头要求每道题一个向量。',
}

export function issueText(item) {
  if (item.code === 'head.score_only') {
    return t(explanations[item.code], 'This head requires a single ordered scoring task.')
  }
  if (item.code === 'loss.targets') {
    const route = item.fields?.find((key) => key.startsWith('task_losses.')) || 'loss'
    return t(`${route} 中的损失函数不支持该任务的目标类型，请选择兼容的损失函数。`, item.message)
  }
  const width = {
    'projector.input_size': '当前层的输入宽度与上游输出不匹配',
    'projector.share': '共享层的输入宽度必须与原层一致',
    'projector.add': '残差相加的两路宽度必须一致',
    'projector.when': '条件变换必须保持输入宽度',
  }[item.code]
  if (width) return t(`${width}，要求 ${item.expected}，实际 ${item.actual}。`, item.message)
  return t(explanations[item.code] || explainReason(item.message), item.message)
}

function issueField(item, key) {
  const line = item.lines?.[key]
  const value = key.split('.').reduce((v, field) => v?.[field], s.form?.raw)
  const name = typeof value === 'string' ? value : value?.name
  const label = name && /^[\w-]{1,36}$/.test(name) ? key + ' = ' + name : key
  return line
    ? h`<button type="button" class="small ghost issue-field" data-action="locateField" data-value="${line}">${label} · L${line}</button>`
    : h`<code>${label}</code>`
}

export function issueList(items) {
  return items.map((item) => {
    const fields = item.fields || []
    const shapes = {
      'head.candidate_scores': ['B × C × H', 'B × H'],
      'head.candidate_features': ['B × H', 'B × C × H'],
    }[item.code]
    const text = issueText(item)
    const prefix = item.task ? item.task + ' · ' : ''
    return h`<article class="diagnostic" data-code="${item.code}">
      <b>${text.startsWith(prefix) ? text : prefix + text}</b>
      ${shapes && h`<div class="row"><span>${t('读出', 'Output')} <code>${shapes[0]}</code></span><span>${t('评分头要求', 'Expected')} <code>${shapes[1]}</code></span></div>`}
      <div class="row">${fields.map((key) => issueField(item, key))}</div>
      <details><summary>${item.code || t('详细信息', 'Details')}</summary>
        ${text !== item.message && h`<p>${item.message}</p>`}
        ${item.missing?.length > 0 && h`<p>${t('缺失能力', 'Missing')} · ${item.missing.join(', ')}</p>`}</details>
    </article>`
  })
}

export function draftReport(report) {
  if (!report.ok) return issueList(report.conflicts)
  const { coverage, execution } = report
  const splits = Object.entries(coverage.splits)
  return h`<div class="row"><span class="badge completed">${coverage.model_shapes ? t('模型形状已验证', 'Model shapes verified') : t('配方已解析', 'Recipe compiled')}</span>
    <small>${t('草稿预览 · 未写入文件', 'Draft preview · No file written')}</small></div>
    ${
      splits.length > 0 &&
      table(
        [t('数据', 'Split'), t('记录数', 'Records'), t('问题数', 'Views')],
        splits.map(([k, v]) => [k, num(v.records), num(v.views)]),
      )
    }
    <h3>${t('执行计划', 'Execution plan')}</h3>
    <p>${execution.trainable} · ${execution.attention} · ${execution.backend}</p>
    ${table(
      [t('字段', 'Field'), t('实现', 'Implementation'), t('来源', 'Source')],
      execution.parts.map((entry) => [entry.field, entry.id, entry.source]),
    )}
    <details><summary>${t('完整计划', 'Full plan')}</summary><pre>${JSON.stringify(execution, null, 2)}</pre></details>`
}

// Fields identify the actual conflict. A disabled menu entry alone does not.
export function socketState(group, task) {
  const { raw, matches } = s.form
  const fields =
    {
      types: ['types'],
      templates: ['template', 'question_layout'],
      labels: ['labels'],
      readouts: ['readout'],
      backbones: ['backbone.path', 'backbone.adapter'],
      fusions: ['features.fusion'],
      tuners: ['tuner', 'training.backbone_tuning'],
      heads: task ? ['heads', 'heads.' + task] : ['head'],
      losses: task && raw.task_losses?.[task] ? ['task_losses.' + task] : ['loss', 'losses'],
      decoders: ['decoder'],
      attention: ['backbone.attention'],
    }[group] || []
  const issues = (matches.diagnostics || []).filter(
    (item) => !item.task || item.task === task || !task,
  )
  const direct = issues.find((item) =>
    item.fields?.some((field) =>
      fields.some((key) => field === key || (key !== 'heads' && field.startsWith(key + '.'))),
    ),
  )
  if (direct) return ['invalid-part', issueText(direct)]
  const affected = issues.some((item) =>
    item.fields?.some((field) => {
      if (field === 'head' || field === 'heads.' + task || field === 'heads')
        return group === 'losses'
      if (field.startsWith('network')) return ['readouts', 'heads', 'losses'].includes(group)
      if (field === 'readout' || field.startsWith('projector.'))
        return ['heads', 'losses', 'decoders'].includes(group)
      if (['template', 'question_layout', 'backbone.path', 'backbone.attention'].includes(field))
        return ['readouts', 'heads', 'losses'].includes(group)
      return false
    }),
  )
  return affected ? ['affected-part', t('受上游冲突影响', 'Upstream conflict')] : ['', '']
}

export function explainReason(reason) {
  if (!reason || s.lang !== 'zh') return reason
  const hints = {
    'embedding-only graphs bypass': '仅使用主干词嵌入时，需要选择 frozen 微调策略',
    'network requires causal': '多路输入支持 causal 或 bidirectional 注意力',
    'network streams must be batched': '独立输入分支与共享前缀训练不兼容',
    'cycle involving': '节点之间存在循环依赖',
    'is disconnected from output': '该节点没有连接到读出来源',
    'references an unknown or missing input': '节点引用了不存在的输入',
    'needs aligned sequences': '两路序列的词元位置不对齐，可先分别池化',
    'Token graphs require independent streams': '计算图使用独立输入，并按题汇聚输出',
    'readout.question_features': '需要每道题一个特征向量',
    'readout.candidate_features': '需要每个候选项一个特征向量',
    'task.choice_only': '只能选择一种支持逐候选评分的任务',
    'task.score_only': '仅支持单一有序评分任务',
    'task.ordered': '需包含有序评分任务',
    'template.candidate_positions': '模板需标记每个候选项的末尾',
    'template.question_positions': '模板需提供每道题的锚点',
    'backbone.attention.causal': '主干需支持因果注意力',
    'same question layout': '模板与读出需要相同的题目布局',
    'candidate-last requires causal': 'candidate-last 仅支持 causal 注意力',
    'require a per-question loss': '任务分支仅支持按题计算的损失',
    'require one vector per question': '独立任务分支需要每道题一个特征向量',
    'require a question scoring head': '独立任务分支需要按题评分',
    'require a shared head': '序列解码器需要共享评分头',
    'decoder reads word positions': '需先选择联合布局和 question-anchor 读出',
    'decoder needs types': '序列解码器仅支持单一 sequence 任务',
    'Shared-prefix training requires': '共享前缀训练需要独立布局',
    'does not support shared-prefix': '该读出不支持共享前缀训练',
  }
  const messages = Object.entries(hints)
    .filter(([key]) => reason.includes(key))
    .map(([, value]) => value)
  const layout = reason.match(/(\w+) layout does not support (\w+) attention/)
  if (layout) messages.push(layout[1] + ' 布局不支持 ' + layout[2] + ' 注意力')
  const targets = reason.match(/accepts (.+?) targets\. (.+?) produces (.+?) targets/)
  if (targets) messages.push(targets[2] + ' 输出 ' + targets[3] + '，该损失支持 ' + targets[1])
  return messages.join('。') || reason
}
