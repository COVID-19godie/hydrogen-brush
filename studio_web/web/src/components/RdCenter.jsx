import React, { useEffect, useState, useMemo } from 'react'
import {
  Plus,
  GitBranch,
  Clock,
  AlertTriangle,
  Copy,
  Check,
  X,
  FileText,
  BarChart3,
  ShieldCheck,
  Database,
  Layers,
  Search,
  ArrowRight,
  Radio,
  Fingerprint,
  Lock,
  Unlock,
  CheckCircle2,
} from 'lucide-react'
import { rdApi, agentsApi } from '../api'
import Modal from './Modal'
import OwnerModal from './OwnerModal'
import {
  WORK_CATEGORIES,
  AI_ROSTER,
  getTaskCategory,
  getRecommendedAI,
  getLiveAIStatus,
  SYNTHESIS_STRATEGY,
  EXECUTION_ROADMAP,
} from '../config/rdTaxonomy'

const STATUS_BADGE = {
  已完成: 'bg-emerald-50 text-emerald-700 border-emerald-200',
  待验收: 'bg-amber-50 text-amber-800 border-amber-200',
  进行中: 'bg-sky-50 text-sky-700 border-sky-200',
  已分配: 'bg-sky-50 text-sky-700 border-sky-200',
  阻塞: 'bg-rose-50 text-rose-700 border-rose-200',
  返工: 'bg-rose-50 text-rose-700 border-rose-200',
  待办: 'bg-stone-100 text-stone-700 border-stone-200',
  暂缓: 'bg-stone-100 text-stone-500 border-stone-200',
  取消: 'bg-stone-50 text-stone-400 border-stone-200',
}

const EVENT_NAMES = {
  import: '历史导入',
  create: '创建',
  edit: '修改',
  assign: '分配',
  unassign: '撤销分配',
  start: '开工',
  progress: '进展',
  block: '阻塞',
  resume: '恢复',
  submit: '提交验收',
  review: '记录审查',
  approve: '通过',
  rework: '返工',
  metrics: '更新用量',
  cancel: '取消',
  reopen: '重开',
  hold: '暂缓',
}

const TABS = [
  '总览',
  '分类看板',
  '训练与数据方案',
  '验收中心',
  '路线图',
  'Git 记录',
  '模型统计',
]

function TaskCard({ task, modules, onOpen }) {
  const cat = getTaskCategory(task.module)
  const rec = getRecommendedAI(task)
  const isLive = ['进行中', '已分配', '返工'].includes(task.status) && task.assignee
  const lastNote = task.events?.at(-1)?.note

  return (
    <button
      onClick={() => onOpen(task)}
      className={`text-left w-full p-4 rounded-xl border transition-all group flex flex-col gap-2.5 bg-white shadow-2xs hover:shadow-sm ${
        isLive
          ? 'border-sky-300 ring-1 ring-sky-100'
          : 'border-stone-200 hover:border-stone-300'
      }`}
    >
      <div className="flex items-center justify-between gap-2 flex-wrap">
        <div className="flex items-center gap-1.5">
          <span className="font-mono text-xs font-semibold text-stone-700">
            {task.id}
          </span>
          <span
            className={`text-[10px] px-1.5 py-0.5 rounded border font-mono ${
              task.priority === 'P0'
                ? 'bg-amber-50 text-amber-800 border-amber-200'
                : 'bg-stone-100 text-stone-600 border-stone-200'
            }`}
          >
            {task.priority}
          </span>
          <span className={`text-[10px] px-1.5 py-0.5 rounded border ${cat.badge}`}>
            {modules?.[task.module] || task.module}
          </span>
        </div>
        <span
          className={`text-[11px] px-2 py-0.5 rounded-full border font-medium ${
            STATUS_BADGE[task.status] || STATUS_BADGE['待办']
          }`}
        >
          {task.status}
        </span>
      </div>

      <div className="font-medium text-stone-900 group-hover:text-amber-700 transition-colors line-clamp-2">
        {task.title}
      </div>

      {isLive && (
        <div className="px-2.5 py-1.5 rounded-lg bg-sky-50 border border-sky-200 text-xs text-sky-800 flex items-center gap-1.5">
          <Radio className="w-3.5 h-3.5 text-sky-600 animate-pulse shrink-0" />
          <span className="font-medium shrink-0">{task.assignee} 正在做：</span>
          <span className="truncate text-sky-700">
            {lastNote || task.goal || '执行中'}
          </span>
        </div>
      )}

      <div className="flex items-center justify-between gap-2 pt-2 border-t border-stone-100 text-xs">
        <span className="text-stone-500">
          执行：
          <strong className={task.assignee ? 'text-stone-800' : 'text-stone-400'}>
            {task.assignee || '未分配'}
          </strong>
        </span>
        <span className={`px-2 py-0.5 rounded border text-[11px] font-medium ${rec.color}`}>
          适合 {rec.label}
        </span>
      </div>

      {task.missing?.length > 0 && (
        <div className="text-[11px] text-amber-700 flex items-center gap-1">
          <Clock className="w-3 h-3 shrink-0" />
          等待依赖：{task.missing.join('、')}
        </div>
      )}
      {task.status === '阻塞' && task.events?.length > 0 && (
        <div className="text-[11px] text-rose-700 flex items-center gap-1">
          <AlertTriangle className="w-3 h-3 shrink-0" />
          {task.events.at(-1).note}
        </div>
      )}
    </button>
  )
}

export default function RdCenter({ initialDb, initialAgents, onDbLoaded, onAgentsLoaded, onError }) {
  const [db, setDb] = useState(initialDb || null)
  const [agents, setAgents] = useState(initialAgents || [])
  const [tab, setTab] = useState('总览')
  const [filter, setFilter] = useState({
    category: '',
    mod: '',
    owner: '',
    recAi: '',
    status: '',
    days: '',
    q: '',
  })
  const [docIndex, setDocIndex] = useState(0)
  const [modal, setModal] = useState(null)
  const [saving, setSaving] = useState(false)
  const [modalErr, setModalErr] = useState('')
  const [copied, setCopied] = useState(false)

  const refresh = async () => {
    try {
      const [rdData, agData] = await Promise.all([
        rdApi.get(),
        agentsApi.list().catch(() => []),
      ])
      setDb(rdData)
      setAgents(agData)
      onDbLoaded?.(rdData)
      onAgentsLoaded?.(agData)
    } catch (e) {
      onError?.(e.message)
    }
  }

  useEffect(() => {
    refresh()
    const timer = setInterval(() => {
      if (!document.hidden && !modal) refresh()
    }, 15000)
    return () => clearInterval(timer)
  }, [])

  const liveAI = useMemo(
    () => getLiveAIStatus(db?.tasks || [], agents),
    [db, agents]
  )

  const summary = (items) => {
    const active = items.filter((t) => t.status !== '取消')
    const done = active.filter((t) => t.status === '已完成').length
    return {
      total: active.length,
      done,
      pct: active.length ? Math.round((100 * done) / active.length) : 0,
    }
  }

  const writeAction = async (body, reopenTask = true) => {
    if (saving) return
    setSaving(true)
    setModalErr('')
    try {
      const res = await rdApi.post(body)
      const fresh = await rdApi.get()
      setDb(fresh)
      onDbLoaded?.(fresh)
      if (res?.task && reopenTask) {
        const updated = fresh.tasks.find((t) => t.id === res.task.id)
        setModal(updated ? { type: 'task', task: updated } : null)
      } else {
        setModal(null)
      }
    } catch (e) {
      setModalErr(e.message)
    } finally {
      setSaving(false)
    }
  }

  const filteredTasks = useMemo(() => {
    if (!db) return []
    return db.tasks.filter((t) => {
      if (filter.category && getTaskCategory(t.module).id !== filter.category)
        return false
      if (filter.mod && filter.mod !== t.module) return false
      if (filter.owner && filter.owner !== t.assignee) return false
      if (filter.recAi && filter.recAi !== getRecommendedAI(t).id) return false
      if (filter.status && filter.status !== t.status) return false
      if (
        filter.q &&
        ![t.id, t.title, t.goal, t.assignee]
          .join(' ')
          .toLowerCase()
          .includes(filter.q.toLowerCase())
      )
        return false
      if (filter.days && t.events?.length) {
        const lastAt = new Date(t.events.at(-1).at).getTime()
        if (lastAt < Date.now() - Number(filter.days) * 86400000) return false
      }
      return true
    })
  }, [db, filter])

  const jumpToBoard = (extra = {}) => {
    setTab('分类看板')
    setFilter({
      category: '',
      mod: '',
      owner: '',
      recAi: '',
      status: '',
      days: '',
      q: '',
      ...extra,
    })
  }

  const roadmapState = useMemo(() => {
    const tasks = db?.tasks || []
    const taskById = new Map(tasks.map((t) => [t.id, t]))
    const findSlotTask = (slot) => {
      if (slot.builtInDone) return null
      if (taskById.has(slot.id)) return taskById.get(slot.id)
      if (slot.matchTitle) {
        return tasks.find((t) => (t.title || '').includes(slot.matchTitle)) || null
      }
      return null
    }

    const stages = []
    for (let idx = 0; idx < EXECUTION_ROADMAP.mainline.length; idx++) {
      const def = EXECUTION_ROADMAP.mainline[idx]
      let resolvedItems = []
      if (def.dynamicModule) {
        const modTasks = tasks
          .filter((t) => t.module === def.dynamicModule)
          .sort((a, b) => a.priority.localeCompare(b.priority) || a.id.localeCompare(b.id))
        resolvedItems = modTasks.map((t) => ({
          id: t.id,
          title: t.title,
          task: t,
          done: t.status === '已完成',
        }))
      } else {
        resolvedItems = def.items.map((slot) => {
          const found = findSlotTask(slot)
          return {
            id: found ? found.id : slot.id,
            title: found ? found.title : slot.title,
            task: found,
            prompt: slot.prompt || '',
            builtInDone: !!slot.builtInDone,
            done: !!slot.builtInDone || found?.status === '已完成',
          }
        })
      }

      const doneCount = resolvedItems.filter((i) => i.done).length
      const totalCount = resolvedItems.length
      const cleared =
        def.dynamicModule === 'COPY'
          ? doneCount >= Math.min(10, Math.max(1, totalCount))
          : totalCount > 0 && doneCount === totalCount
      const prevCleared = idx === 0 ? true : stages[idx - 1].cleared
      const unlocked = prevCleared
      const blockers =
        idx === 0
          ? []
          : stages[idx - 1].items.filter((i) => !i.done).map((i) => i.id)

      stages.push({
        ...def,
        items: resolvedItems,
        doneCount,
        totalCount,
        pct: totalCount ? Math.round((doneCount / totalCount) * 100) : 0,
        cleared,
        unlocked,
        blockers,
      })
    }

    const sidelines = EXECUTION_ROADMAP.sidelines.map((s) => ({
      ...s,
      items: tasks.filter((t) =>
        t.status !== '取消' && (s.taskIds.includes(t.id) || s.modules.includes(t.module))
      ),
    }))

    const recent = tasks
      .filter((t) => t.status !== '取消' && t.events?.[0]?.action === 'create')
      .sort((a, b) => b.created.localeCompare(a.created) || a.id.localeCompare(b.id))
      .slice(0, 5)

    return { stages, sidelines, recent }
  }, [db])

  const [copiedKey, setCopiedKey] = useState('')

  if (!db) {
    return (
      <div className="p-8 text-stone-500 flex items-center gap-3">
        <div className="w-4 h-4 border-2 border-amber-500 border-t-transparent rounded-full animate-spin" />
        正在加载研发中心数据…
      </div>
    )
  }

  const copyPrompt = async (key, text) => {
    if (!text) return
    await navigator.clipboard.writeText(text).catch(() => {})
    setCopiedKey(key)
    setTimeout(() => setCopiedKey((prev) => (prev === key ? '' : prev)), 1800)
  }

  const allSummary = summary(db.tasks)
  const docPaths = Object.keys(db.docs || {})

  const openRoadmapItem = (item) => {
    setModalErr('')
    if (item.task) {
      setModal({ type: 'task', task: item.task })
      return
    }
    if (item.prompt) {
      copyPrompt(`item-${item.id}`, item.prompt)
      setModal({ type: 'prompt', item })
    }
  }

  return (
    <div className="space-y-6">
      {/* Top Bar */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <h1 className="text-2xl font-bold tracking-tight text-stone-900">
            研发中心
          </h1>
          <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium bg-emerald-50 text-emerald-700 border border-emerald-200">
            <GitBranch className="w-3.5 h-3.5" />
            {db.branch}
          </span>
        </div>
        <div className="flex items-center gap-2">
          {!db.hasOwner && db.local && (
            <button
              onClick={() => {
                setModalErr('')
                setModal({ type: 'owner', action: 'setup' })
              }}
              className="px-3 py-2 rounded-lg text-xs font-medium bg-rose-50 text-rose-700 border border-rose-200 hover:bg-rose-100 transition-colors"
            >
              设置验收口令
            </button>
          )}
          <button
            onClick={() => {
              setModalErr('')
              setModal({ type: 'agentBridge' })
            }}
            className="px-3 py-2 rounded-lg text-xs font-medium bg-sky-50 text-sky-700 border border-sky-200 hover:bg-sky-100 transition-colors"
          >
            Agent 自助领任务
          </button>
          <button
            onClick={() => {
              setModalErr('')
              setModal({ type: 'edit', task: {} })
            }}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-sm font-medium bg-amber-600 hover:bg-amber-700 text-white transition-colors shadow-xs"
          >
            <Plus className="w-4 h-4" />
            新建任务
          </button>
        </div>
      </div>

      {/* AI Live Roster & Suitability Strip */}
      <section className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-5 gap-3">
        {liveAI.map((ai) => (
          <div
            key={ai.id}
            onClick={() => jumpToBoard({ recAi: ai.id })}
            role="button"
            tabIndex={0}
            className="cursor-pointer rounded-xl border border-stone-200 bg-white hover:border-stone-300 hover:shadow-sm p-4 transition-all flex flex-col justify-between gap-2.5 shadow-2xs"
          >
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <span
                  className={`w-2.5 h-2.5 rounded-full ${
                    ai.up ? ai.dot : 'bg-stone-300'
                  }`}
                />
                <span className="font-semibold text-stone-900">{ai.label}</span>
              </div>
              <span
                className={`text-[11px] px-2 py-0.5 rounded-full border font-medium ${
                  ai.procState === '处理中'
                    ? 'bg-sky-50 text-sky-700 border-sky-200'
                    : ai.up
                    ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                    : 'bg-stone-100 text-stone-500 border-stone-200'
                }`}
              >
                {ai.procState}
              </span>
            </div>

            <div className="text-xs text-stone-600 leading-relaxed">
              <span className="text-stone-400">定位：</span>
              {ai.suitedText}
            </div>

            <div className="pt-2 border-t border-stone-100 text-xs">
              {ai.workingOn.length > 0 ? (
                <div className="space-y-1">
                  <div className="text-[11px] text-sky-700 font-medium flex items-center gap-1">
                    <Radio className="w-3 h-3 animate-pulse" />
                    当前在干（{ai.workingOn.length}）：
                  </div>
                  {ai.workingOn.slice(0, 2).map((w) => (
                    <div
                      key={w.id}
                      className="truncate text-stone-800 font-mono text-[11px]"
                    >
                      {w.id} · {w.title}
                    </div>
                  ))}
                </div>
              ) : (
                <div className="text-stone-400 flex items-center justify-between">
                  <span>
                    {ai.procState === '处理中'
                      ? '本机活跃中 · 点击关联任务'
                      : '当前空闲 · 点击看适配任务'}
                  </span>
                  <span className="text-stone-600 font-mono font-medium">
                    已完成 {ai.doneCount}
                  </span>
                </div>
              )}
            </div>
          </div>
        ))}
      </section>

      {/* Tabs */}
      <div className="flex items-center gap-1.5 border-b border-stone-200 pb-2 overflow-x-auto">
        {TABS.map((name) => (
          <button
            key={name}
            onClick={() => setTab(name)}
            className={`px-3.5 py-1.5 rounded-lg text-sm font-medium whitespace-nowrap transition-colors ${
              tab === name
                ? 'bg-amber-50 text-amber-900 border border-amber-200'
                : 'text-stone-600 hover:text-stone-900 hover:bg-stone-100'
            }`}
          >
            {name}
          </button>
        ))}
      </div>

      {/* TAB: 总览 */}
      {tab === '总览' && (
        <div className="space-y-6">
          {roadmapState.recent.length > 0 && (
            <section className="rounded-2xl border border-stone-200 bg-white p-4">
              <h2 className="text-sm font-semibold text-stone-900 mb-3">最近发布</h2>
              <div className="grid gap-2 md:grid-cols-2 xl:grid-cols-3">
                {roadmapState.recent.map((task) => (
                  <button
                    key={task.id}
                    onClick={() => openRoadmapItem({ task })}
                    className="rounded-xl border border-stone-200 p-3 text-left hover:border-amber-400 hover:bg-amber-50/40"
                  >
                    <span className="flex items-center gap-2 text-xs text-stone-500">
                      <strong className="font-mono text-stone-800">{task.id}</strong>
                      {task.priority}
                      <span className="ml-auto">{task.status}</span>
                    </span>
                    <span className="block mt-1 text-sm text-stone-800">{task.title}</span>
                  </button>
                ))}
              </div>
            </section>
          )}
          {/* Game-style Mainline & Sideline Execution Roadmap (Hero Section) */}
          <div className="rounded-2xl border border-stone-200 bg-white p-4 md:p-5 space-y-4 shadow-2xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="text-base font-bold text-stone-900 flex items-center gap-2">
                  <GitBranch className="w-4 h-4 text-amber-600" />
                  主线闯关 & 支线并行（打通上一关才解锁下一关）
                </h2>
                <p className="text-xs text-stone-500 mt-0.5">
                  直接点击任意任务即可查看详情或复制对应 AI 启动提示词，发给对应模型开干即可。不设严格分工，在谁的对话框派发就由谁直接执行（严禁跨模型调用代画）。
                </p>
              </div>
              <button
                onClick={() => setTab('路线图')}
                className="text-xs text-amber-700 hover:text-amber-800 font-medium inline-flex items-center gap-1"
              >
                查看完整计划文档 <ArrowRight className="w-3.5 h-3.5" />
              </button>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-3 gap-3.5">
              {roadmapState.stages.map((st) => (
                <div
                  key={st.level}
                  className={`rounded-xl border p-4 space-y-3 transition-all ${
                    st.cleared
                      ? 'border-emerald-300 bg-emerald-50/30'
                      : st.unlocked
                      ? 'border-amber-300 bg-amber-50/40 ring-1 ring-amber-200/70'
                      : 'border-stone-200 bg-stone-100/70 opacity-85'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-bold text-stone-900 flex items-center gap-1.5">
                      {st.cleared ? (
                        <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0" />
                      ) : st.unlocked ? (
                        <Unlock className="w-4 h-4 text-amber-600 shrink-0" />
                      ) : (
                        <Lock className="w-4 h-4 text-stone-400 shrink-0" />
                      )}
                      {st.stage}
                    </span>
                    <div className="flex items-center gap-1.5 shrink-0">
                      {st.prompt && (
                        <button
                          type="button"
                          onClick={() => copyPrompt(`stage-${st.level}`, st.prompt)}
                          className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full border text-[10px] font-medium bg-white text-stone-700 border-stone-200 hover:border-amber-400 hover:text-amber-800"
                          title="复制本关 AI 启动提示词"
                        >
                          {copiedKey === `stage-${st.level}` ? (
                            <Check className="w-3 h-3 text-emerald-600" />
                          ) : (
                            <Copy className="w-3 h-3" />
                          )}
                          {copiedKey === `stage-${st.level}` ? '已复制' : '复制提示词'}
                        </button>
                      )}
                      <span
                        className={`text-[10px] px-2 py-0.5 rounded-full border shrink-0 font-medium ${
                          st.cleared
                            ? 'bg-emerald-100 text-emerald-800 border-emerald-300'
                            : st.unlocked
                            ? 'bg-amber-100 text-amber-900 border-amber-300'
                            : 'bg-stone-200 text-stone-600 border-stone-300'
                        }`}
                      >
                        {st.cleared ? '已通关' : st.unlocked ? '当前主攻' : '未解锁'}
                      </span>
                    </div>
                  </div>

                  <div className="space-y-1">
                    <div className="flex items-center justify-between text-[11px] text-stone-600">
                      <span>完成度 {st.doneCount} / {st.totalCount}</span>
                      <span className="font-mono">{st.pct}%</span>
                    </div>
                    <div className="h-1.5 w-full rounded-full bg-stone-200 overflow-hidden">
                      <div
                        className={`h-full rounded-full transition-all ${
                          st.cleared ? 'bg-emerald-500' : st.unlocked ? 'bg-amber-500' : 'bg-stone-400'
                        }`}
                        style={{ width: `${st.pct}%` }}
                      />
                    </div>
                  </div>

                  <div className="text-[11px] text-stone-600 space-y-0.5">
                    <div>
                      <span className="font-semibold text-stone-700">负责：</span>
                      {st.owners}
                    </div>
                    {!st.unlocked && st.blockers.length > 0 && (
                      <div className="text-rose-700 font-medium">
                        🔒 需先完成第 {st.level - 1} 关：{st.blockers.slice(0, 4).join('、')}
                        {st.blockers.length > 4 ? ` 等 ${st.blockers.length} 项` : ''}
                      </div>
                    )}
                  </div>

                  <div className="flex flex-wrap gap-1.5 pt-2 border-t border-stone-200/70 max-h-40 overflow-y-auto">
                    {st.items.map((it) => {
                      const clickable = Boolean(it.task || it.prompt)
                      const statusText = it.builtInDone
                        ? '已落地'
                        : it.task
                        ? it.task.status
                        : copiedKey === `item-${it.id}`
                        ? '已复制提示词'
                        : '复制AI提示词'
                      return (
                        <button
                          key={it.id}
                          type="button"
                          disabled={!clickable}
                          onClick={() => openRoadmapItem(it)}
                          title={it.title}
                          className={`text-left text-[11px] px-2 py-1 rounded-lg border transition-all inline-flex items-center gap-1.5 ${
                            it.done
                              ? 'bg-emerald-50 text-emerald-800 border-emerald-200 hover:bg-emerald-100'
                              : it.task
                              ? 'bg-white text-stone-800 border-stone-200 hover:border-amber-400 hover:bg-amber-50/40'
                              : it.prompt
                              ? 'bg-amber-50 text-amber-900 border-amber-200 hover:bg-amber-100'
                              : 'bg-stone-100 text-stone-500 border-stone-200'
                          } disabled:cursor-default`}
                        >
                          <span className="font-mono font-semibold">{it.id}</span>
                          <span className="max-w-[140px] truncate">{it.title}</span>
                          <span className="text-[10px] opacity-75">· {statusText}</span>
                        </button>
                      )
                    })}
                  </div>
                </div>
              ))}
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-3 pt-1">
              {roadmapState.sidelines.map((s) => (
                <div
                  key={s.track}
                  className="rounded-xl border border-stone-200 bg-stone-50/60 p-3.5 space-y-2"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-semibold text-stone-800">{s.track}</span>
                    <div className="flex items-center gap-1.5 shrink-0">
                      {s.prompt && (
                        <button
                          type="button"
                          onClick={() => copyPrompt(`side-${s.track}`, s.prompt)}
                          className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full border text-[10px] font-medium bg-white text-stone-700 border-stone-200 hover:border-amber-400 hover:text-amber-800"
                          title="复制本支线 AI 启动提示词"
                        >
                          {copiedKey === `side-${s.track}` ? (
                            <Check className="w-3 h-3 text-emerald-600" />
                          ) : (
                            <Copy className="w-3 h-3" />
                          )}
                          {copiedKey === `side-${s.track}` ? '已复制' : '复制提示词'}
                        </button>
                      )}
                      <span className="text-[10px] px-2 py-0.5 rounded-full bg-sky-50 text-sky-700 border border-sky-200 shrink-0">
                        {s.owners}
                      </span>
                    </div>
                  </div>
                  <div className="text-[11px] text-stone-500">{s.dependsOn}</div>
                  <div className="flex flex-wrap gap-1.5 pt-1">
                    {s.items.map((t) => (
                      <button
                        key={t.id}
                        type="button"
                        onClick={() => openRoadmapItem({ task: t })}
                        title={t.title}
                        className={`text-[11px] px-2 py-1 rounded-lg border transition-all inline-flex items-center gap-1 ${
                          t.status === '已完成'
                            ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                            : 'bg-white text-stone-700 border-stone-200 hover:border-amber-400 hover:bg-amber-50/40'
                        }`}
                      >
                        <span className="font-mono font-semibold">{t.id}</span>
                        <span className="max-w-[130px] truncate">{t.title}</span>
                        <span className="text-[10px] opacity-70">· {t.status}</span>
                      </button>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-2 md:grid-cols-5 gap-3">
            {[
              { label: '项目完成度', value: `${allSummary.pct}%`, action: () => jumpToBoard() },
              {
                label: '已完成',
                value: `${allSummary.done} / ${allSummary.total}`,
                action: () => jumpToBoard({ status: '已完成' }),
              },
              {
                label: '进行中',
                value: db.tasks.filter((t) => t.status === '进行中').length,
                action: () => jumpToBoard({ status: '进行中' }),
              },
              {
                label: '阻塞',
                value: db.tasks.filter((t) => t.status === '阻塞').length,
                action: () => jumpToBoard({ status: '阻塞' }),
              },
              {
                label: '待验收',
                value: db.tasks.filter((t) => t.status === '待验收').length,
                action: () => setTab('验收中心'),
              },
            ].map((k) => (
              <button
                key={k.label}
                onClick={k.action}
                className="text-left p-4 rounded-xl border border-stone-200 bg-white hover:border-stone-300 hover:shadow-xs transition-all"
              >
                <div className="text-xs text-stone-500">{k.label}</div>
                <div className="text-2xl font-bold text-stone-900 mt-1">
                  {k.value}
                </div>
              </button>
            ))}
          </div>

          {/* 4 Work Categories */}
          <div>
            <h2 className="text-sm font-semibold text-stone-700 mb-3 flex items-center gap-2">
              <Layers className="w-4 h-4 text-amber-600" />
              按工作种类分组
            </h2>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              {WORK_CATEGORIES.map((cat) => {
                const group = db.tasks.filter((t) =>
                  cat.modules.includes(t.module)
                )
                const s = summary(group)
                return (
                  <button
                    key={cat.id}
                    onClick={() => jumpToBoard({ category: cat.id })}
                    className="text-left p-4 rounded-xl border border-stone-200 bg-white hover:border-stone-300 hover:shadow-xs transition-all space-y-3"
                  >
                    <div className="flex items-center justify-between">
                      <span className="font-semibold text-stone-900">
                        {cat.name}
                      </span>
                      <span className={`text-xs px-2 py-0.5 rounded border ${cat.badge}`}>
                        {cat.modules.join(' · ')}
                      </span>
                    </div>
                    <p className="text-xs text-stone-500 leading-relaxed">
                      {cat.description}
                    </p>
                    <div className="space-y-1.5">
                      <div className="h-2 rounded-full bg-stone-100 overflow-hidden">
                        <div
                          className="h-full bg-amber-500 transition-all"
                          style={{ width: `${s.pct}%` }}
                        />
                      </div>
                      <div className="flex justify-between text-xs text-stone-500">
                        <span>
                          完成 {s.done} / {s.total}
                        </span>
                        <span className="font-mono">{s.pct}%</span>
                      </div>
                    </div>
                  </button>
                )
              })}
            </div>
          </div>

          {/* Active & Ready */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="space-y-3">
              <h3 className="text-sm font-semibold text-stone-700">
                当前协作中（谁在做什么）
              </h3>
              <div className="grid gap-3">
                {db.tasks
                  .filter((t) =>
                    ['进行中', '已分配', '返工', '阻塞'].includes(t.status)
                  )
                  .map((t) => (
                    <TaskCard
                      key={t.id}
                      task={t}
                      modules={db.modules}
                      onOpen={(tk) => {
                        setModalErr('')
                        setModal({ type: 'task', task: tk })
                      }}
                    />
                  ))}
                {db.tasks.filter((t) =>
                  ['进行中', '已分配', '返工', '阻塞'].includes(t.status)
                ).length === 0 && (
                  <div className="p-6 rounded-xl border border-dashed border-stone-300 bg-white text-center text-xs text-stone-500">
                    暂无进行中的任务，可点击右侧「可立即分配」派发给对应 AI（任务卡上会实时高亮显示「谁正在做」）。
                  </div>
                )}
              </div>
            </div>

            <div className="space-y-3">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-semibold text-stone-700">
                  可立即分配（依赖已满足）
                </h3>
                <button
                  onClick={() => jumpToBoard({ status: '待办' })}
                  className="text-xs text-amber-700 hover:text-amber-800 flex items-center gap-1 font-medium"
                >
                  查看全部待办 <ArrowRight className="w-3.5 h-3.5" />
                </button>
              </div>
              <div className="grid gap-3">
                {db.tasks
                  .filter(
                    (t) =>
                      t.status === '待办' &&
                      !t.missing?.length &&
                      !t.overlaps?.length
                  )
                  .sort(
                    (a, b) =>
                      a.priority.localeCompare(b.priority) ||
                      a.id.localeCompare(b.id)
                  )
                  .slice(0, 4)
                  .map((t) => (
                    <TaskCard
                      key={t.id}
                      task={t}
                      modules={db.modules}
                      onOpen={(tk) => {
                        setModalErr('')
                        setModal({ type: 'task', task: tk })
                      }}
                    />
                  ))}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* TAB: 分类看板 */}
      {tab === '分类看板' && (
        <div className="space-y-5">
          <div className="flex flex-wrap items-center gap-2.5 p-3 rounded-xl border border-stone-200 bg-white shadow-2xs">
            <select
              value={filter.category}
              onChange={(e) =>
                setFilter({ ...filter, category: e.target.value })
              }
              className="px-3 py-1.5 rounded-lg bg-stone-50 border border-stone-200 text-xs text-stone-800"
            >
              <option value="">全部工作种类</option>
              {WORK_CATEGORIES.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.name}
                </option>
              ))}
            </select>

            <select
              value={filter.recAi}
              onChange={(e) => setFilter({ ...filter, recAi: e.target.value })}
              className="px-3 py-1.5 rounded-lg bg-stone-50 border border-stone-200 text-xs text-stone-800"
            >
              <option value="">全部推荐 AI</option>
              {AI_ROSTER.map((ai) => (
                <option key={ai.id} value={ai.id}>
                  适合 {ai.label}
                </option>
              ))}
            </select>

            <select
              value={filter.status}
              onChange={(e) => setFilter({ ...filter, status: e.target.value })}
              className="px-3 py-1.5 rounded-lg bg-stone-50 border border-stone-200 text-xs text-stone-800"
            >
              <option value="">全部状态</option>
              {db.states.map((s) => (
                <option key={s} value={s}>
                  {s}
                </option>
              ))}
            </select>

            <select
              value={filter.owner}
              onChange={(e) => setFilter({ ...filter, owner: e.target.value })}
              className="px-3 py-1.5 rounded-lg bg-stone-50 border border-stone-200 text-xs text-stone-800"
            >
              <option value="">全部执行人</option>
              {AI_ROSTER.map((ai) => (
                <option key={ai.id} value={ai.id}>
                  {ai.label}
                </option>
              ))}
            </select>

            <div className="relative flex-1 min-w-[180px]">
              <Search className="w-3.5 h-3.5 text-stone-400 absolute left-3 top-1/2 -translate-y-1/2" />
              <input
                type="search"
                value={filter.q}
                onChange={(e) => setFilter({ ...filter, q: e.target.value })}
                placeholder="搜索编号、名称、目标…"
                className="w-full pl-8 pr-3 py-1.5 rounded-lg bg-stone-50 border border-stone-200 text-xs text-stone-800 placeholder:text-stone-400"
              />
            </div>

            {(filter.category ||
              filter.recAi ||
              filter.status ||
              filter.owner ||
              filter.q) && (
              <button
                onClick={() =>
                  setFilter({
                    category: '',
                    mod: '',
                    owner: '',
                    recAi: '',
                    status: '',
                    days: '',
                    q: '',
                  })
                }
                className="text-xs text-stone-500 hover:text-stone-900 px-2"
              >
                重置
              </button>
            )}
          </div>

          <div className="space-y-6">
            {WORK_CATEGORIES.map((cat) => {
              const items = filteredTasks
                .filter((t) => cat.modules.includes(t.module))
                .sort((a, b) => a.priority.localeCompare(b.priority))
              if (!items.length) return null
              return (
                <div key={cat.id} className="space-y-3">
                  <div className="flex items-center justify-between border-b border-stone-200 pb-2">
                    <div className="flex items-center gap-2.5">
                      <span
                        className={`text-xs font-semibold px-2.5 py-0.5 rounded-md border ${cat.accent}`}
                      >
                        {cat.name}
                      </span>
                      <span className="text-xs text-stone-500">
                        {items.length} 项任务
                      </span>
                    </div>
                    <span className="text-xs text-stone-400 hidden sm:inline">
                      {cat.description}
                    </span>
                  </div>
                  <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-3">
                    {items.map((t) => (
                      <TaskCard
                        key={t.id}
                        task={t}
                        modules={db.modules}
                        onOpen={(tk) => {
                          setModalErr('')
                          setModal({ type: 'task', task: tk })
                        }}
                      />
                    ))}
                  </div>
                </div>
              )
            })}
            {filteredTasks.length === 0 && (
              <div className="p-8 text-center text-stone-500 text-sm">
                没有匹配的任务。
              </div>
            )}
          </div>
        </div>
      )}

      {/* TAB: 训练与数据方案 */}
      {tab === '训练与数据方案' && (
        <div className="space-y-6">
          <div className="rounded-2xl border border-amber-200 bg-gradient-to-br from-white via-white to-amber-50/60 p-5 space-y-4 shadow-2xs">
            <div className="flex items-start justify-between gap-4 flex-wrap">
              <div className="space-y-1">
                <div className="flex items-center gap-2 text-amber-800 font-semibold">
                  <Database className="w-4 h-4" />
                  {SYNTHESIS_STRATEGY.title}
                </div>
                <p className="text-xs text-stone-600 leading-relaxed max-w-4xl">
                  {SYNTHESIS_STRATEGY.summary}
                </p>
              </div>
              <button
                onClick={() => jumpToBoard({ category: 'data_compute' })}
                className="px-3 py-1.5 rounded-lg text-xs font-medium bg-amber-50 text-amber-800 border border-amber-200 hover:bg-amber-100"
              >
                查看数据合成任务 →
              </button>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
              {SYNTHESIS_STRATEGY.realWorks.map((w) => (
                <div
                  key={w.name}
                  className="p-3.5 rounded-xl border border-stone-200 bg-white space-y-1.5"
                >
                  <div className="flex items-center justify-between">
                    <span className="font-medium text-stone-900 text-sm">
                      {w.name}
                    </span>
                    <span className={`text-[11px] px-2 py-0.5 rounded border ${w.tone}`}>
                      {w.strokes}
                    </span>
                  </div>
                  <div className="text-[11px] font-mono text-stone-500">
                    {w.labels}
                  </div>
                  <div className="text-xs text-stone-700">{w.quality}</div>
                </div>
              ))}
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-3">
              {SYNTHESIS_STRATEGY.steps.map((s) => (
                <div
                  key={s.step}
                  className="p-3 rounded-xl border border-stone-200 bg-stone-50/70 space-y-1"
                >
                  <div className="text-xs font-semibold text-sky-700">
                    {s.step}
                  </div>
                  <div className="text-xs text-stone-600 leading-relaxed">
                    {s.detail}
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="space-y-5">
            {db.phases.map((phaseName, idx) => {
              const group = db.tasks.filter((t) => t.phase === idx)
              const s = summary(group)
              return (
                <div key={phaseName} className="space-y-3">
                  <div className="flex items-center justify-between">
                    <h3 className="text-sm font-semibold text-stone-800">
                      {phaseName}
                    </h3>
                    <span className="text-xs text-stone-500 font-mono">
                      {s.done} / {s.total} · {s.pct}%
                    </span>
                  </div>
                  <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-3">
                    {group.map((t) => (
                      <TaskCard
                        key={t.id}
                        task={t}
                        modules={db.modules}
                        onOpen={(tk) => {
                          setModalErr('')
                          setModal({ type: 'task', task: tk })
                        }}
                      />
                    ))}
                  </div>
                </div>
              )
            })}
          </div>
        </div>
      )}

      {/* TAB: 验收中心 */}
      {tab === '验收中心' && (
        <div className="space-y-6">
          <div className="space-y-3">
            <h3 className="text-sm font-semibold text-amber-800 flex items-center gap-2">
              <ShieldCheck className="w-4 h-4" />
              等待验收 · {db.tasks.filter((t) => t.status === '待验收').length}
            </h3>
            <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-3">
              {db.tasks
                .filter((t) => t.status === '待验收')
                .map((t) => (
                  <TaskCard
                    key={t.id}
                    task={t}
                    modules={db.modules}
                    onOpen={(tk) => {
                      setModalErr('')
                      setModal({ type: 'task', task: tk })
                    }}
                  />
                ))}
            </div>
          </div>
          <div className="space-y-3">
            <h3 className="text-sm font-semibold text-rose-700">
              返工中 · {db.tasks.filter((t) => t.status === '返工').length}
            </h3>
            <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-3">
              {db.tasks
                .filter((t) => t.status === '返工')
                .map((t) => (
                  <TaskCard
                    key={t.id}
                    task={t}
                    modules={db.modules}
                    onOpen={(tk) => {
                      setModalErr('')
                      setModal({ type: 'task', task: tk })
                    }}
                  />
                ))}
            </div>
          </div>
        </div>
      )}

      {/* TAB: 路线图 */}
      {tab === '路线图' && docPaths.length > 0 && (
        <div className="space-y-4">
          <div className="flex items-center gap-3">
            <FileText className="w-4 h-4 text-amber-600" />
            <select
              value={docIndex}
              onChange={(e) => setDocIndex(Number(e.target.value))}
              className="px-3 py-1.5 rounded-lg bg-white border border-stone-200 text-sm text-stone-800"
            >
              {docPaths.map((p, i) => (
                <option key={p} value={i}>
                  {p}
                </option>
              ))}
            </select>
          </div>
          <pre className="p-5 rounded-xl border border-stone-200 bg-white text-xs text-stone-700 whitespace-pre-wrap leading-relaxed font-sans max-h-[68vh] overflow-y-auto">
            {db.docs[docPaths[docIndex]]}
          </pre>
        </div>
      )}

      {/* TAB: Git 记录 */}
      {tab === 'Git 记录' && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="p-4 rounded-xl border border-stone-200 bg-white space-y-3">
            <h3 className="text-sm font-semibold text-stone-900">本地分支</h3>
            <div className="space-y-2">
              {Object.entries(db.branches || {}).map(([name, b]) => (
                <div
                  key={name}
                  className="flex items-center justify-between text-xs p-2.5 rounded-lg bg-stone-50 border border-stone-200"
                >
                  <div className="flex items-center gap-2 min-w-0">
                    <code className="text-amber-700">{b.sha}</code>
                    <span className="truncate text-stone-800">
                      {name}
                      {b.checked ? ' · 工作区已挂载' : ''}
                    </span>
                  </div>
                  <span className="text-stone-400 shrink-0">
                    {new Date(b.time).toLocaleString('zh-CN', { hour12: false })}
                  </span>
                </div>
              ))}
            </div>
          </div>

          <div className="p-4 rounded-xl border border-stone-200 bg-white space-y-3">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-stone-900">
                管理分支 · {db.branch}
              </h3>
              {db.local && (
                <button
                  onClick={() => {
                    setModalErr('')
                    setModal({ type: 'owner', action: 'push' })
                  }}
                  className="text-xs px-2.5 py-1 rounded bg-stone-100 hover:bg-stone-200 text-stone-700"
                >
                  推送到 origin
                </button>
              )}
            </div>
            <div className="space-y-2 max-h-[55vh] overflow-y-auto">
              {(db.history || []).map(([sha, at, subject]) => (
                <div
                  key={sha + at}
                  className="flex items-center justify-between text-xs p-2.5 rounded-lg bg-stone-50 border border-stone-200 gap-3"
                >
                  <div className="flex items-center gap-2 min-w-0">
                    <code className="text-emerald-700">{sha}</code>
                    <span className="truncate text-stone-700">{subject}</span>
                  </div>
                  <span className="text-stone-400 shrink-0">
                    {new Date(at).toLocaleString('zh-CN', { hour12: false })}
                  </span>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* TAB: 模型统计 */}
      {tab === '模型统计' && (
        <div className="space-y-4">
          <div className="text-xs text-stone-500 flex items-center gap-2">
            <BarChart3 className="w-4 h-4 text-amber-600" />
            按执行 AI 与模块统计完成率、返工次数与用量。
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {AI_ROSTER.map((ai) => {
              const items = db.tasks.filter(
                (t) => t.assignee === ai.id && t.status !== '取消'
              )
              const done = items.filter((t) => t.status === '已完成')
              const reworkCount = items
                .flatMap((t) => t.events || [])
                .filter((e) => e.action === 'rework').length
              return (
                <div
                  key={ai.id}
                  className="p-4 rounded-xl border border-stone-200 bg-white space-y-3"
                >
                  <div className="flex items-center justify-between">
                    <span className="font-semibold text-stone-900">
                      {ai.label}
                    </span>
                    <span className={`text-xs px-2 py-0.5 rounded border ${ai.color}`}>
                      {ai.role}
                    </span>
                  </div>
                  <div className="grid grid-cols-3 gap-2 text-center">
                    <div className="p-2.5 rounded-lg bg-stone-50 border border-stone-100">
                      <div className="text-[11px] text-stone-500">负责任务</div>
                      <div className="text-lg font-bold text-stone-900">
                        {items.length}
                      </div>
                    </div>
                    <div className="p-2.5 rounded-lg bg-stone-50 border border-stone-100">
                      <div className="text-[11px] text-stone-500">已完成</div>
                      <div className="text-lg font-bold text-emerald-700">
                        {done.length}
                      </div>
                    </div>
                    <div className="p-2.5 rounded-lg bg-stone-50 border border-stone-100">
                      <div className="text-[11px] text-stone-500">返工次数</div>
                      <div className="text-lg font-bold text-rose-700">
                        {reworkCount}
                      </div>
                    </div>
                  </div>
                </div>
              )
            })}
          </div>
        </div>
      )}

      {/* Task Detail Modal */}
      {modal?.type === 'task' && modal.task && (
        <Modal
          open
          wide
          title={`${modal.task.id} · ${modal.task.title}`}
          onClose={() => setModal(null)}
        >
          {modalErr && (
            <div className="p-3 rounded-lg bg-rose-50 border border-rose-200 text-rose-700 text-xs">
              {modalErr}
            </div>
          )}
          <div className="flex flex-wrap items-center gap-2">
            <span
              className={`text-xs px-2.5 py-0.5 rounded-full border ${
                STATUS_BADGE[modal.task.status]
              }`}
            >
              {modal.task.status}
            </span>
            <span className="text-xs px-2 py-0.5 rounded bg-stone-100 text-stone-700 font-mono">
              {modal.task.priority}
            </span>
            <span className="text-xs text-stone-600">
              执行人：<strong>{modal.task.assignee || '未分配'}</strong>
            </span>
            <span
              className={`text-xs px-2 py-0.5 rounded border ${
                getRecommendedAI(modal.task).color
              }`}
            >
              推荐：{getRecommendedAI(modal.task).label}（
              {getRecommendedAI(modal.task).reason}）
            </span>
          </div>

          <div className="flex flex-wrap gap-2">
            {['待办', '已分配', '暂缓'].includes(modal.task.status) && (
              <button
                onClick={() => setModal({ type: 'edit', task: modal.task })}
                className="px-3 py-1.5 rounded-lg bg-stone-100 hover:bg-stone-200 text-xs text-stone-700"
              >
                编辑
              </button>
            )}
            {modal.task.status === '待办' && !modal.task.missing?.length && (
              <button
                onClick={() => setModal({ type: 'assign', task: modal.task })}
                className="px-3 py-1.5 rounded-lg bg-amber-600 hover:bg-amber-700 text-white font-medium text-xs"
              >
                分配任务
              </button>
            )}
            {['已分配', '进行中', '阻塞', '返工'].includes(
              modal.task.status
            ) && (
              <>
                <button
                  onClick={() =>
                    setModal({ type: 'handoff', task: modal.task, review: false })
                  }
                  className="px-3 py-1.5 rounded-lg bg-sky-50 hover:bg-sky-100 text-sky-700 border border-sky-200 text-xs"
                >
                  交接指令
                </button>
                {modal.task.assignee && modal.task.assignee !== '人工' && (
                  <button
                    onClick={async () => {
                      try {
                        const res = await rdApi.agentDispatch({
                          actor: modal.task.assignee,
                          id: modal.task.id,
                          mode: 'continue',
                        })
                        setModalErr(res.hint)
                      } catch (e) {
                        setModalErr(e.message)
                      }
                    }}
                    className="px-3 py-1.5 rounded-lg bg-amber-600 hover:bg-amber-700 text-white text-xs font-medium"
                  >
                    派发到 {modal.task.assignee} 主窗口
                  </button>
                )}
                <button
                  onClick={() =>
                    writeAction({
                      action: 'release',
                      id: modal.task.id,
                      revision: modal.task.revision,
                      note: '手动停止并释放回待办',
                    })
                  }
                  className="px-3 py-1.5 rounded-lg bg-rose-50 hover:bg-rose-100 text-rose-700 border border-rose-200 text-xs"
                >
                  停止并释放回待办
                </button>
              </>
            )}
            {modal.task.status === '待验收' && (
              <>
                <button
                  onClick={() =>
                    setModal({
                      type: 'handoff',
                      task: modal.task,
                      review: true,
                    })
                  }
                  className="px-3 py-1.5 rounded-lg bg-stone-100 hover:bg-stone-200 text-xs text-stone-700"
                >
                  审查指令
                </button>
                {db.hasOwner && (
                  <>
                    <button
                      onClick={() =>
                        setModal({
                          type: 'owner',
                          action: 'approve',
                          task: modal.task,
                        })
                      }
                      className="px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-700 text-white font-medium text-xs"
                    >
                      验收通过
                    </button>
                    <button
                      onClick={() =>
                        setModal({
                          type: 'owner',
                          action: 'rework',
                          task: modal.task,
                        })
                      }
                      className="px-3 py-1.5 rounded-lg bg-rose-50 hover:bg-rose-100 text-rose-700 border border-rose-200 text-xs"
                    >
                      退回返工
                    </button>
                  </>
                )}
              </>
            )}
          </div>

          <div className="p-4 rounded-xl bg-stone-50 border border-stone-200 space-y-2 text-xs">
            <div>
              <span className="text-stone-500">目标：</span>
              <span className="text-stone-800">{modal.task.goal}</span>
            </div>
            <div>
              <span className="text-stone-500">验收条件：</span>
              <span className="text-stone-800">{modal.task.acceptance}</span>
            </div>
            <div>
              <span className="text-stone-500">允许范围：</span>
              <code className="text-amber-800">
                {(modal.task.scope || []).join('、') || '无'}
              </code>
            </div>
            <div>
              <span className="text-stone-500">禁止修改：</span>
              <span className="text-stone-700">{modal.task.forbidden || '无'}</span>
            </div>
            <div>
              <span className="text-stone-500">依赖：</span>
              <span className="text-stone-700">
                {(modal.task.depends || []).join('、') || '无'}
              </span>
            </div>
          </div>

          {modal.task.events?.length > 0 && (
            <div className="space-y-2">
              <div className="text-xs font-semibold text-stone-500">
                任务记录
              </div>
              <div className="space-y-1.5 max-h-48 overflow-y-auto">
                {[...modal.task.events].reverse().map((e, i) => (
                  <div
                    key={i}
                    className="flex items-center justify-between gap-2 text-xs p-2 rounded-lg bg-stone-50 border border-stone-200"
                  >
                    <div>
                      <strong className="text-stone-800">
                        {e.actor} · {EVENT_NAMES[e.action] || e.action}
                      </strong>
                      {e.note && (
                        <span className="text-stone-500 ml-2">{e.note}</span>
                      )}
                    </div>
                    <span className="text-stone-400 shrink-0">
                      {new Date(e.at).toLocaleString('zh-CN', { hour12: false })}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </Modal>
      )}

      {modal?.type === 'assign' && modal.task && (
        <AssignModal
          task={modal.task}
          saving={saving}
          error={modalErr}
          onClose={() => setModal({ type: 'task', task: modal.task })}
          onSubmit={(data) =>
            writeAction({
              action: 'assign',
              id: modal.task.id,
              revision: modal.task.revision,
              ...data,
            })
          }
        />
      )}

      {modal?.type === 'prompt' && modal.item && (
        <Modal
          open
          wide
          title={`${modal.item.id} · ${modal.item.title}（已自动复制到剪贴板）`}
          onClose={() => setModal(null)}
        >
          <pre className="p-4 rounded-xl bg-stone-50 border border-stone-200 text-xs text-stone-800 whitespace-pre-wrap leading-relaxed font-mono">
            {modal.item.prompt}
          </pre>
          <div className="flex justify-end gap-2">
            <button
              type="button"
              onClick={() => copyPrompt(`modal-${modal.item.id}`, modal.item.prompt)}
              className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-amber-600 hover:bg-amber-700 text-white text-xs font-medium"
            >
              {copiedKey === `modal-${modal.item.id}` ? (
                <Check className="w-3.5 h-3.5" />
              ) : (
                <Copy className="w-3.5 h-3.5" />
              )}
              {copiedKey === `modal-${modal.item.id}` ? '已复制' : '再次复制提示词'}
            </button>
          </div>
        </Modal>
      )}

      {modal?.type === 'edit' && (
        <EditTaskModal
          task={modal.task}
          db={db}
          saving={saving}
          error={modalErr}
          onClose={() => setModal(null)}
          onSubmit={(data) =>
            writeAction({
              action: modal.task?.id ? 'edit' : 'create',
              id: modal.task?.id,
              revision: modal.task?.revision,
              ...data,
            })
          }
        />
      )}

      {modal?.type === 'handoff' && modal.task && (
        <HandoffModal
          task={modal.task}
          review={modal.review}
          copied={copied}
          onCopy={async (txt) => {
            await navigator.clipboard.writeText(txt).catch(() => {})
            setCopied(true)
            setTimeout(() => setCopied(false), 1500)
          }}
          onClose={() => setModal({ type: 'task', task: modal.task })}
        />
      )}

      {modal?.type === 'agentBridge' && (
        <AgentBridgeModal
          onClose={() => setModal(null)}
          onClaimed={async (claimedTask) => {
            await refresh()
            setModal({ type: 'task', task: claimedTask })
          }}
        />
      )}

      {modal?.type === 'owner' && (
        <OwnerModal
          action={modal.action}
          task={modal.task}
          branch={db.branch}
          touchId={db.touchId}
          saving={saving}
          error={modalErr}
          onClose={() => setModal(null)}
          onSubmit={(data) =>
            writeAction(
              {
                action: modal.action,
                id: modal.task?.id,
                revision: modal.task?.revision,
                head: db.head,
                confirm: true,
                ...data,
              },
              !!modal.task
            )
          }
        />
      )}
    </div>
  )
}

function AssignModal({ task, saving, error, onClose, onSubmit }) {
  const rec = getRecommendedAI(task)
  const [assignee, setAssignee] = useState(rec.id === '人工' ? 'Gemini' : rec.id)
  const [branch, setBranch] = useState(`gemini/${task.id}`)
  const [note, setNote] = useState('')
  const [override, setOverride] = useState(false)

  return (
    <Modal open title={`分配 ${task.id}`} onClose={onClose}>
      {error && (
        <div className="p-2.5 rounded-lg bg-rose-50 text-rose-700 text-xs">
          {error}
        </div>
      )}
      <div className={`p-3 rounded-xl border text-xs ${rec.color}`}>
        系统推荐：<strong>{rec.label}</strong>（{rec.reason}）
      </div>
      <div className="space-y-3">
        <label className="block space-y-1">
          <span className="text-xs text-stone-500">执行 AI / 人员</span>
          <select
            value={assignee}
            onChange={(e) => setAssignee(e.target.value)}
            className="w-full px-3 py-2 rounded-lg bg-stone-50 border border-stone-200 text-stone-900"
          >
            {AI_ROSTER.map((ai) => (
              <option key={ai.id} value={ai.id}>
                {ai.label} — {ai.suitedText}
              </option>
            ))}
          </select>
        </label>
        <label className="block space-y-1">
          <span className="text-xs text-stone-500">开发分支（作品类留空）</span>
          <input
            value={branch}
            onChange={(e) => setBranch(e.target.value)}
            className="w-full px-3 py-2 rounded-lg bg-stone-50 border border-stone-200 text-stone-900"
          />
        </label>
        {task.overlaps?.length > 0 && (
          <label className="flex items-center gap-2 text-xs text-amber-700">
            <input
              type="checkbox"
              checked={override}
              onChange={(e) => setOverride(e.target.checked)}
            />
            已协调范围重叠：{task.overlaps.join('、')}
          </label>
        )}
        <label className="block space-y-1">
          <span className="text-xs text-stone-500">分配说明</span>
          <textarea
            rows={3}
            value={note}
            onChange={(e) => setNote(e.target.value)}
            className="w-full px-3 py-2 rounded-lg bg-stone-50 border border-stone-200 text-stone-900"
          />
        </label>
      </div>
      <div className="flex justify-end gap-2">
        <button
          onClick={onClose}
          className="px-4 py-2 rounded-lg bg-stone-100 text-stone-700 text-xs"
        >
          取消
        </button>
        <button
          disabled={saving}
          onClick={() => onSubmit({ assignee, branch, note, override })}
          className="px-4 py-2 rounded-lg bg-amber-600 hover:bg-amber-700 text-white font-medium text-xs"
        >
          {saving ? '保存中…' : '确认分配'}
        </button>
      </div>
    </Modal>
  )
}

function EditTaskModal({ task, db, saving, error, onClose, onSubmit }) {
  const [module, setModule] = useState(task?.module || 'WEB')
  const [priority, setPriority] = useState(task?.priority || 'P1')
  const [phase, setPhase] = useState(
    task?.phase === null || task?.phase === undefined ? '' : String(task.phase)
  )
  const [title, setTitle] = useState(task?.title || '')
  const [goal, setGoal] = useState(task?.goal || '')
  const [acceptance, setAcceptance] = useState(task?.acceptance || '')
  const [scope, setScope] = useState((task?.scope || []).join('\n'))
  const [forbidden, setForbidden] = useState(task?.forbidden || '')
  const [depends, setDepends] = useState((task?.depends || []).join(','))

  return (
    <Modal open wide title={task?.id || '新建任务'} onClose={onClose}>
      {error && (
        <div className="p-2.5 rounded-lg bg-rose-50 text-rose-700 text-xs">
          {error}
        </div>
      )}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
        <label className="block space-y-1">
          <span className="text-xs text-stone-500">模块</span>
          <select
            disabled={!!task?.id}
            value={module}
            onChange={(e) => setModule(e.target.value)}
            className="w-full px-3 py-2 rounded-lg bg-stone-50 border border-stone-200 text-stone-900 text-xs"
          >
            {Object.entries(db.modules).map(([k, v]) => (
              <option key={k} value={k}>
                {k} · {v}
              </option>
            ))}
          </select>
        </label>
        <label className="block space-y-1">
          <span className="text-xs text-stone-500">优先级</span>
          <select
            value={priority}
            onChange={(e) => setPriority(e.target.value)}
            className="w-full px-3 py-2 rounded-lg bg-stone-50 border border-stone-200 text-stone-900 text-xs"
          >
            {['P0', 'P1', 'P2', 'P3'].map((p) => (
              <option key={p} value={p}>
                {p}
              </option>
            ))}
          </select>
        </label>
        <label className="block space-y-1">
          <span className="text-xs text-stone-500">训练阶段</span>
          <select
            value={phase}
            onChange={(e) => setPhase(e.target.value)}
            className="w-full px-3 py-2 rounded-lg bg-stone-50 border border-stone-200 text-stone-900 text-xs"
          >
            <option value="">不属于训练计划</option>
            {db.phases.map((p, i) => (
              <option key={p} value={String(i)}>
                {p}
              </option>
            ))}
          </select>
        </label>
      </div>
      <div className="space-y-3">
        <label className="block space-y-1">
          <span className="text-xs text-stone-500">任务名称</span>
          <input
            value={title}
            onChange={(e) => setTitle(e.target.value)}
            className="w-full px-3 py-2 rounded-lg bg-stone-50 border border-stone-200 text-stone-900 text-xs"
          />
        </label>
        <label className="block space-y-1">
          <span className="text-xs text-stone-500">目标</span>
          <textarea
            rows={2}
            value={goal}
            onChange={(e) => setGoal(e.target.value)}
            className="w-full px-3 py-2 rounded-lg bg-stone-50 border border-stone-200 text-stone-900 text-xs"
          />
        </label>
        <label className="block space-y-1">
          <span className="text-xs text-stone-500">验收条件</span>
          <textarea
            rows={2}
            value={acceptance}
            onChange={(e) => setAcceptance(e.target.value)}
            className="w-full px-3 py-2 rounded-lg bg-stone-50 border border-stone-200 text-stone-900 text-xs"
          />
        </label>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
          <label className="block space-y-1">
            <span className="text-xs text-stone-500">允许范围（每行一项）</span>
            <textarea
              rows={3}
              value={scope}
              onChange={(e) => setScope(e.target.value)}
              className="w-full px-3 py-2 rounded-lg bg-stone-50 border border-stone-200 text-stone-900 text-xs font-mono"
            />
          </label>
          <label className="block space-y-1">
            <span className="text-xs text-stone-500">禁止修改</span>
            <textarea
              rows={3}
              value={forbidden}
              onChange={(e) => setForbidden(e.target.value)}
              className="w-full px-3 py-2 rounded-lg bg-stone-50 border border-stone-200 text-stone-900 text-xs"
            />
          </label>
        </div>
        <label className="block space-y-1">
          <span className="text-xs text-stone-500">依赖编号（逗号分隔）</span>
          <input
            value={depends}
            onChange={(e) => setDepends(e.target.value)}
            className="w-full px-3 py-2 rounded-lg bg-stone-50 border border-stone-200 text-stone-900 text-xs font-mono"
          />
        </label>
      </div>
      <div className="flex justify-end gap-2">
        <button
          onClick={onClose}
          className="px-4 py-2 rounded-lg bg-stone-100 text-stone-700 text-xs"
        >
          取消
        </button>
        <button
          disabled={saving}
          onClick={() =>
            onSubmit({
              module,
              priority,
              phase: phase === '' ? null : Number(phase),
              title: title.trim(),
              goal: goal.trim(),
              acceptance: acceptance.trim(),
              scope: scope
                .split(/\n/)
                .map((s) => s.trim())
                .filter(Boolean),
              forbidden: forbidden.trim(),
              depends: depends.split(/[,，\s]+/).filter(Boolean),
            })
          }
          className="px-4 py-2 rounded-lg bg-amber-600 hover:bg-amber-700 text-white font-medium text-xs"
        >
          {saving ? '保存中…' : '保存任务'}
        </button>
      </div>
    </Modal>
  )
}

function HandoffModal({ task, review, copied, onCopy, onClose }) {
  const quote = (s) => `'${(s || '').replaceAll("'", "'\\''")}'`
  const args = `${task.id} --actor ${quote(task.assignee)}`
  const report = task.reports?.at(-1)
  const lines = [
    `${task.id} · ${task.title}`,
    task.goal,
    `验收条件 ${task.acceptance}`,
    `允许范围 ${(task.scope || []).join('、')}`,
    `禁止修改 ${task.forbidden}`,
    `开发分支 ${task.branch || '无'}`,
  ]
  if (review) {
    lines.push('请只读审查并返回问题和验证建议，不修改文件或验收状态。', JSON.stringify(report))
  } else {
    lines.push(
      `执行人 ${task.assignee}。先核对工作区及分支。`,
      `brush-task show ${task.id}`,
      task.status === '阻塞'
        ? `brush-task resume ${args}`
        : task.status === '进行中'
        ? '继续当前任务'
        : `brush-task start ${args}`,
      `brush-task submit ${args}${task.branch ? ' --commit "提交号"' : ' --artifact "成果相对路径"'} --summary "摘要" --tests "验证结果" --issues "遗留问题" --issue-kind none|followup|rework`
    )
  }
  const text = lines.filter(Boolean).join('\n')

  return (
    <Modal open title="手动交接指令" onClose={onClose}>
      <textarea
        readOnly
        rows={12}
        value={text}
        className="w-full p-3 rounded-xl bg-stone-50 border border-stone-200 text-xs text-stone-800 font-mono"
      />
      <div className="flex justify-end gap-2">
        <button
          onClick={() => onCopy(text)}
          className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-amber-600 hover:bg-amber-700 text-white font-medium text-xs"
        >
          {copied ? <Check className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5" />}
          {copied ? '已复制' : '复制指令'}
        </button>
      </div>
    </Modal>
  )
}

function AgentBridgeModal({ onClose, onClaimed }) {
  const [actor, setActor] = useState('Gemini')
  const [nextData, setNextData] = useState(null)
  const [busy, setBusy] = useState(false)
  const [errMsg, setErrMsg] = useState('')

  useEffect(() => {
    setErrMsg('')
    rdApi
      .agentNext(actor)
      .then(setNextData)
      .catch((e) => setErrMsg(e.message))
  }, [actor])

  const dispatchMain = async (mode) => {
    if (busy || !nextData?.recommended) return
    setBusy(true)
    setErrMsg('')
    try {
      const res = await rdApi.agentDispatch({ actor, id: nextData.recommended.id, mode })
      setErrMsg(res.hint || '已派发到主窗口')
      if (res?.task) await onClaimed(res.task)
    } catch (e) {
      setErrMsg(e.message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <Modal open wide title="Agent 自助领任务接口" onClose={onClose}>
      {errMsg && (
        <div className="p-2.5 rounded-lg bg-rose-50 text-rose-700 text-xs">
          {errMsg}
        </div>
      )}
      <div className="flex flex-wrap items-center gap-3">
        <span className="text-xs text-stone-500">选择 Agent：</span>
        {AI_ROSTER.filter((a) => a.id !== '人工').map((a) => (
          <button
            key={a.id}
            onClick={() => setActor(a.id)}
            className={`px-3 py-1.5 rounded-lg text-xs border font-medium ${
              actor === a.id
                ? 'bg-amber-50 text-amber-900 border-amber-300'
                : 'bg-stone-50 text-stone-600 border-stone-200'
            }`}
          >
            {a.label}
          </button>
        ))}
      </div>

      <div className="p-3.5 rounded-xl bg-stone-50 border border-stone-200 space-y-2 text-xs">
        <div className="font-semibold text-stone-800">CLI / HTTP 自助领任务指令</div>
        <pre className="p-2.5 rounded-lg bg-white border border-stone-200 text-stone-700 font-mono overflow-x-auto">
{`# 1. CLI 一键领最高优适配任务并自动建分支
./brush-task claim --actor ${actor}

# 2. HTTP Agent API
GET  http://127.0.0.1:8764/rd/agent/next?actor=${actor}
POST http://127.0.0.1:8764/rd/agent/claim  {"actor": "${actor}"}`}
        </pre>
      </div>

      <div className="p-3.5 rounded-xl bg-white border border-stone-200 space-y-2 text-xs">
        <div className="flex items-center justify-between">
          <span className="font-semibold text-stone-800">
            当前推荐给 {actor} 的下一个任务（可领 {nextData?.count ?? 0} 项）
          </span>
          {nextData?.recommended && (
            <div className="flex items-center gap-2">
              <button
                disabled={busy}
                onClick={() => dispatchMain('continue')}
                className="px-3 py-1.5 rounded-lg bg-stone-100 hover:bg-stone-200 text-stone-800 border border-stone-200 font-medium"
              >
                在原主对话继续
              </button>
              <button
                disabled={busy}
                onClick={() => dispatchMain('new')}
                className="px-3 py-1.5 rounded-lg bg-amber-600 hover:bg-amber-700 text-white font-medium"
              >
                {busy ? '派发中…' : `新建 ${actor} 主对话开干`}
              </button>
            </div>
          )}
        </div>
        {nextData?.recommended ? (
          <div className="p-3 rounded-lg bg-stone-50 border border-stone-200 space-y-1">
            <div className="font-semibold text-stone-900">
              {nextData.recommended.id} · {nextData.recommended.title}
            </div>
            <div className="text-stone-600">{nextData.recommended.goal}</div>
          </div>
        ) : (
          <div className="text-stone-400">暂无可认领的待办任务。</div>
        )}
      </div>
    </Modal>
  )
}
