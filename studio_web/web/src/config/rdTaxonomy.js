// 全局日志规范：所有 AI 启动提示词统一追加
export const LOG_RULE = `
【日志规范（必须遵守）】brush_cli.py 与 brush-task 每次调用会自动写入 logs/<ai>/<会话或任务ID>.md/.jsonl，并刷新 .status.md（已完成/未完成/最近调用）。开工后用 brush_cli.py todo add "<事项>" 登记计划与遗留问题，完成后 todo done <id>。git、自写脚本、目检决定等工具外操作，手动向同一 .md 追加一行；收尾写总结与剩余问题并随提交保存。接手他人工作先读 .status.md。`

export const WORK_CATEGORIES = [
  {
    id: 'data_compute',
    name: '数据与算力',
    short: '数据/算力',
    description: '真实轨迹盘点、阶段标签规范化、合成样本生成、算力节点批处理与笔刷物理验证',
    modules: ['DATA', 'BRUSH'],
    accent: 'text-sky-700 bg-sky-50 border-sky-200',
    badge: 'bg-sky-50 text-sky-700 border-sky-200',
  },
  {
    id: 'model_training',
    name: '模型训练',
    short: '模型训练',
    description: '单笔/多笔预测网络、真实轨迹模仿学习、偏好与价值网络、候选排序',
    modules: ['TRAIN'],
    accent: 'text-violet-700 bg-violet-50 border-violet-200',
    badge: 'bg-violet-50 text-violet-700 border-violet-200',
  },
  {
    id: 'engine_tools',
    name: '画室与引擎工具',
    short: '引擎工具',
    description: '误差热力图、方向场分析、局部试画回滚、自动笔触规划、画病自检、技法推荐与五官分析',
    modules: ['TOOL'],
    accent: 'text-rose-700 bg-rose-50 border-rose-200',
    badge: 'bg-rose-50 text-rose-700 border-rose-200',
  },
  {
    id: 'engine_copy',
    name: '引擎与临摹算法',
    short: '引擎/算法',
    description: '油画引擎接口、跨作品配方库、自动临摹基线、区域选择与视觉分析评分',
    modules: ['OIL', 'COPY', 'VISION'],
    accent: 'text-amber-800 bg-amber-50 border-amber-200',
    badge: 'bg-amber-50 text-amber-800 border-amber-200',
  },
  {
    id: 'frontend_qa',
    name: '前端与测试验收',
    short: '前端/验收',
    description: '画室与研发中心前端、跨作品基线复测、技术文档与发布隔离部署',
    modules: ['WEB', 'TEST', 'DOC', 'REL'],
    accent: 'text-emerald-700 bg-emerald-50 border-emerald-200',
    badge: 'bg-emerald-50 text-emerald-700 border-emerald-200',
  },
]

// 协作原则：不设严格分工，在谁的对话框派发就由谁直接在当前主窗口完成（包括画画与工程任务），严禁跨模型调用（如禁止 ChatGPT/Codex 调用 MiniMax 代画）。以下仅保留各模型常用参考方向；人工负责验收拍板与偏好标注。
export const AI_ROSTER = [
  {
    id: 'Gemini',
    label: 'Gemini',
    role: 'Hydrogen (中推理) · 通用执行（参考：前端/汇总/临摹）',
    suitedModules: ['WEB', 'REL', 'TEST', 'BRUSH', 'TRAIN', 'COPY'],
    suitedText: '不设严格分工，可直接承接前端看板、跨作品汇总、工程隔离与绘画临摹',
    agentMatch: 'Antigravity',
    color: 'text-sky-700 border-sky-200 bg-sky-50',
    dot: 'bg-sky-500',
  },
  {
    id: 'Codex',
    label: 'GPT (Codex)',
    role: 'Codex · 底座开发与核心临摹',
    suitedModules: ['COPY', 'OIL', 'VISION', 'DOC'],
    suitedText: '分析缓存/统计底座、核心油画临摹（COPY-*）与架构审查',
    agentMatch: 'Codex',
    color: 'text-amber-800 border-amber-200 bg-amber-50',
    dot: 'bg-amber-500',
  },
  {
    id: 'MiniMax',
    label: 'MiniMax',
    role: 'MiniMax M4 · 并行临摹与独立工具',
    suitedModules: ['COPY', 'TOOL', 'DATA'],
    suitedText: '并行临摹（COPY-*）、独立工具封装（TOOL-*）与数据合成',
    agentMatch: 'MiniMax Code',
    color: 'text-violet-700 border-violet-200 bg-violet-50',
    dot: 'bg-violet-500',
  },
  {
    id: 'qcoder',
    label: 'qcoder',
    role: 'MiniMax M4 · 复测与辅助跑批',
    suitedModules: ['TEST', 'BRUSH'],
    suitedText: '跨作品复测与轻量脚本验证',
    agentMatch: 'qcoder',
    color: 'text-teal-700 border-teal-200 bg-teal-50',
    dot: 'bg-teal-500',
  },
  {
    id: '人工',
    label: '人工',
    role: '验收拍板 · 真实临摹 · 偏好标注',
    suitedModules: [],
    suitedText: '待验收审批、质量门槛、人类偏好标注',
    agentMatch: null,
    color: 'text-emerald-700 border-emerald-200 bg-emerald-50',
    dot: 'bg-emerald-500',
  },
]

export function getTaskCategory(moduleCode) {
  return (
    WORK_CATEGORIES.find((c) => c.modules.includes(moduleCode)) ||
    WORK_CATEGORIES[3]
  )
}

export function getRecommendedAI(task) {
  if (!task) return AI_ROSTER[0]
  if (task.status === '待验收') {
    return {
      ...AI_ROSTER[4],
      reason: '等待人工验收拍板',
    }
  }
  const title = (task.title || '').toLowerCase()
  if (title.includes('偏好') || title.includes('人工')) {
    return { ...AI_ROSTER[4], reason: '需要人类审美与偏好标注' }
  }
  if (task.module === 'COPY' || title.includes('临摹')) {
    return { ...AI_ROSTER[0], reason: '不设严格分工：在谁的对话框派发就由谁直接临摹（禁止跨模型调用代画）' }
  }
  if (title.includes('规划') || title.includes('文档') || title.includes('说明')) {
    return { ...AI_ROSTER[1], reason: 'GPT 负责规划与文档审查' }
  }
  for (const ai of AI_ROSTER) {
    if (ai.suitedModules.includes(task.module)) {
      return { ...ai, reason: ai.suitedText }
    }
  }
  return { ...AI_ROSTER[0], reason: 'Gemini 负责工程与前端辅助' }
}

export const EXECUTION_ROADMAP = {
  mainline: [
    {
      level: 1,
      stage: '第 1 关 · 底座先行（最高优先级 P0）',
      owners: '任意模型（不设严格分工，在谁的对话框派发就由谁直接执行）',
      dependsOn: '无前置依赖（立即可做，打通后解锁第 2 关）',
      prompt: `请从当前 main 新建独立分支 codex/p0-cache-stats，完成 PROJECT_PLAN.md 第 0.5 节中的 P0-1 与 P0-2：
1. P0-1（分析结果缓存与关键帧摘要）：在 engine/daemon.py 与 brush_cli.py 中为参考图分析（FastSAM、色彩区域分割、光影分解、方向场）增加基于参考图内容的落盘缓存，同一参考图二次分析直接复用；返回给调用方的结果仅包含简短摘要 JSON 与关键帧/预览图路径，禁止返回完整分割数组。
2. P0-2（工具调用自动统计与 finish 校验）：在 engine/daemon.py 记录每次工具调用的耗时、实际后端（含回退情况）、缓存命中与笔数；在 brush_cli.py finish 时自动生成会话根目录的 tool_stats.json，并校验 README.md 工具评测报告是否存在（若缺失则自动生成标准模板并输出提醒）。
3. 严格遵守 AGENTS.md：只改实验版源码，不改发布版与历史会话；补充单元测试并通过 pytest；完成后务必做好本地 Git 提交，并汇报分支名、提交号与测试结果。${LOG_RULE}`,
      items: [
        {
          id: 'P0-1',
          matchTitle: '分析结果缓存',
          title: '分析结果缓存与关键帧摘要',
          state: '待执行',
          prompt: `请从当前 main 新建独立分支 codex/p0-1-analysis-cache，完成 PROJECT_PLAN.md 中的 P0-1（分析结果缓存与关键帧摘要）：
1. 在 engine/daemon.py 与 brush_cli.py 中为参考图分析（FastSAM、色彩区域分割、光影分解、方向场）增加基于参考图内容哈希的落盘缓存，同一参考图二次分析直接复用。
2. 返回给调用方的结果仅包含简短 JSON 摘要与关键帧/预览图路径，禁止返回完整分割坐标或像素数组，允许画师按需查看原尺寸图像。
3. 严格遵守 AGENTS.md：只改实验版源码，不改发布版与历史会话；补充单元测试并通过 pytest；完成后务必做好本地 Git 提交，并汇报分支名、提交号与测试结果。${LOG_RULE}`,
        },
        {
          id: 'P0-2',
          matchTitle: '工具调用',
          title: '工具调用自动统计与 finish 校验',
          state: '待执行',
          prompt: `请从当前 main 新建独立分支 codex/p0-2-tool-stats，完成 PROJECT_PLAN.md 中的 P0-2（工具调用自动统计与 finish 校验）：
1. 在 engine/daemon.py 记录每次工具调用的耗时、实际后端（含回退情况）、缓存命中与笔数。
2. 在 brush_cli.py finish 时自动生成会话根目录的 tool_stats.json，并校验 README.md 工具评测报告是否存在（若缺失则自动生成标准模板并输出提醒）。
3. 严格遵守 AGENTS.md：只改实验版源码，不改发布版与历史会话；补充单元测试并通过 pytest；完成后务必做好本地 Git 提交，并汇报分支名、提交号与测试结果。${LOG_RULE}`,
        },
        {
          id: 'P0-3',
          title: '前端评测报告标签页 + 归档白名单防删 + 全局画师规范',
          builtInDone: true,
        },
      ],
    },
    {
      level: 2,
      stage: '第 2 关 · 批量临摹实战与评测沉淀',
      owners: '任意模型（GPT / Gemini / MiniMax 均可，在谁的对话框派发就由谁画）',
      dependsOn: '需打通第 1 关后解锁',
      prompt: `请先阅读 AGENTS.md 与 skills/brush-painter/SKILL.md，从当前 main 认领一张未完成的 COPY 临摹任务（不设严格分工，当前对话框模型直接执行，严禁委托子代理或调用其他模型代画）：
1. 运行 ./brush-task show <COPY-ID> 与 ./brush-task start <COPY-ID> --actor <Codex|Gemini|MiniMax|qcoder>。
2. 以绘画质量和作品完成度为第一目标。按需查看原图、全图和原尺寸局部，自主审稿、精修与复查。Token 成本仅作辅助观察指标。工具停笔后仍须目检，确认完成后执行 finish，核对 tool_stats.json 并补全 README.md 工具评测报告。
3. 完成后务必做好本地 Git 提交（仅提交本作品会话与必要产物，不改无关源码），执行 ./brush-task submit <COPY-ID> 并汇报分支名与提交号。${LOG_RULE}`,
      dynamicModule: 'COPY',
      items: [],
    },
    {
      level: 3,
      stage: '第 3 关 · 跨作品评测汇总与配方库',
      owners: '任意模型（参考：汇总统计 / 配方提炼，不设严格分工）',
      dependsOn: '需第 2 关积累足够临摹样本后解锁',
      prompt: `请从当前 main 新建独立分支，推进 P0-4 跨作品评测汇总与 OIL-003/004 配方库：
1. 扫描 sessions/ 与 archive/by_artwork/ 下的 README.md 与 tool_stats.json，量化各工具调用次数、缓存命中率、回退率与闲置率。
2. 基于真实跨作品证据提炼油画配方并补充对照测试。
3. 完成后务必做好本地 Git 提交，并汇报分支名、提交号与验证输出。${LOG_RULE}`,
      items: [
        {
          id: 'P0-4',
          matchTitle: '跨作品工具评测汇总',
          title: '跨作品工具评测汇总脚本与看板',
          state: '待执行',
          prompt: `请从当前 main 新建独立分支 gemini/p0-4-eval-summary，完成 PROJECT_PLAN.md 中的 P0-4（跨作品工具评测汇总）：
1. 在 tools/ 编写汇总脚本，扫描 sessions/ 与 archive/by_artwork/ 下的 README.md 与 tool_stats.json，统计各工具调用次数、缓存命中率、回退率与闲置率。
2. 补充单元测试并接入 studio_web 展示接口（若修改 studio_web/ 执行 ./tools/publish_studio.zsh --commit "..."）。
3. 完成后务必做好本地 Git 提交，并汇报分支名、提交号与测试结果。${LOG_RULE}`,
        },
        { id: 'OIL-003', title: '建立跨作品配方库' },
        { id: 'OIL-004', title: '按需检索并回退配方' },
      ],
    },
  ],
  sidelines: [
    {
      track: '支线 A · 独立画室工具封装（随时可做）',
      owners: '任意模型（不设严格分工，按需派发）',
      dependsOn: '不依赖主线底座，可与第 1 关并行',
      prompt: `请先阅读 AGENTS.md 与 PROJECT_PLAN.md 第 0.6 节，从当前 main 拉取独立分支并认领支线任务 TOOL-001（或 TOOL-002 / TOOL-003 / TOOL-004）：
1. 运行 ./brush-task show <TOOL-ID> 核对范围与验收标准，并执行 ./brush-task start <TOOL-ID> --actor <Gemini|Codex|MiniMax|qcoder>。
2. 完成对应画室 CLI/daemon 工具封装，补充单元测试并通过 pytest。
3. 完成后务必做好本地 Git 提交，执行 ./brush-task submit <TOOL-ID> 并汇报分支名与提交号。${LOG_RULE}`,
      modules: ['TOOL'],
      taskIds: [],
    },
    {
      track: '支线 B · 工程隔离、数据准备、前端与测试',
      owners: '任意模型（不设严格分工，按需派发）',
      dependsOn: '工程与数据可并行，测试按任务卡前置依赖执行',
      prompt: `请先阅读 AGENTS.md 与 PROJECT_PLAN.md 第 0.6 节，从当前 main 拉取独立分支，推进支线 B（不设严格分工，当前对话框模型直接执行）：
1. 优先处理 REL-001 返工（./brush-task show REL-001），确认实验版与发布版物理隔离与只读权限验证通过。
2. 推进 DATA-005 数据准备或 P0-4 跨作品评测汇总脚本原型，补充单元测试并通过 pytest。
3. 完成后务必做好本地 Git 提交（若修改 studio_web/ 执行 ./tools/publish_studio.zsh --commit "..."），并汇报分支名与提交号。${LOG_RULE}`,
      modules: ['TEST'],
      taskIds: ['REL-001', 'DATA-005', 'WEB-003'],
    },
  ],
}

export function getLiveAIStatus(tasks = [], agents = []) {
  return AI_ROSTER.map((ai) => {
    const activeTasks = tasks.filter(
      (t) =>
        t.assignee === ai.id &&
        ['进行中', '已分配', '阻塞', '返工'].includes(t.status)
    )
    const reviewTasks =
      ai.id === '人工' ? tasks.filter((t) => t.status === '待验收') : []
    const workingOn = [...activeTasks, ...reviewTasks]
    const proc = ai.agentMatch
      ? agents.find((a) => a.name === ai.agentMatch)
      : null
    const doneCount = tasks.filter(
      (t) => t.assignee === ai.id && t.status === '已完成'
    ).length
    return {
      ...ai,
      workingOn,
      doneCount,
      up: proc ? proc.up : ai.id === '人工',
      procState: proc ? proc.state : ai.id === '人工' ? '人工验收席位' : '未连接',
      lastMsg: proc?.messages?.at(-1) || '',
    }
  })
}

export const SYNTHESIS_STRATEGY = {
  title: '轨迹盘点与合成数据训练方案',
  summary:
    '真实轨迹集中于少数作品且阶段标签不一致，采用「真实轨迹学阶段顺序 + 引擎合成补全笔触控制与物理变化」双轨方案，并严格按作品切分训练集与留出集。',
  realWorks: [
    {
      name: '《黄色的房子》',
      strokes: '约 10.8 万笔',
      labels: 'blockin · form · detail',
      quality: '阶段信号最清晰（先铺色、再塑形、后刻画）',
      tone: 'text-emerald-700 bg-emerald-50 border-emerald-200',
    },
    {
      name: '《星空》',
      strokes: '约 3.36 万笔',
      labels: 'contours · detail 图层（阶段几乎全标 detail）',
      quality: '图层可作阶段代理，但缺乏明确阶段切换信号',
      tone: 'text-amber-800 bg-amber-50 border-amber-200',
    },
    {
      name: '《戴珍珠耳环的少女》',
      strokes: '约 3.27 万笔',
      labels: '背景/底色/人物/细节图层 + blockin/highlight',
      quality: '有顺序信息，阶段粒度较粗需映射统一',
      tone: 'text-sky-700 bg-sky-50 border-sky-200',
    },
  ],
  steps: [
    {
      step: '1. 阶段标签规范化',
      detail: '统一映射为 blockin（铺色）→ form（塑形）→ detail（刻画）三段，利用《星空》contours/《少女》图层做弱监督对齐。',
    },
    {
      step: '2. 按作品严格切分',
      detail: '禁止同一幅作品的相邻切片同时出现在训练集和验证集，防止自回归模型记忆单幅作品顺序。',
    },
    {
      step: '3. 引擎自主合成数据',
      detail: '用油画引擎生成单笔基准（DATA-002/007）与多笔遮挡/停止样本（DATA-003），本机先跑小批验证再分发 win1/win2 节点。',
    },
    {
      step: '4. 双轨分开验证',
      detail: '真实轨迹训练阶段切换与动作序列，合成数据强化笔刷参数控制与物理混合，分别在留出作品上消融评测。',
    },
  ],
}
