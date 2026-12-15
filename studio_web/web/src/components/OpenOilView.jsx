import React, { useEffect, useState } from 'react'
import { Palette, ShieldCheck, Search, Sparkles, Copy, Check, X, ZoomIn, ZoomOut, ChevronLeft, ChevronRight } from 'lucide-react'
import { filesApi, rdApi } from '../api'

const IMITATORS = [
  {
    id: 'Codex',
    label: 'GPT',
    modelHint: 'GPT 主窗口',
    aiName: 'codex',
    promptPrefix: '请在 Codex 主窗口直接执行本次临摹，严禁委托子代理或调用其他模型代画。',
  },
  {
    id: 'Gemini',
    label: 'Gemini',
    modelHint: 'Antigravity (Gemini) 主窗口',
    aiName: 'gemini',
    promptPrefix: '请在 Antigravity (Gemini) 主窗口直接执行本次临摹，严禁委托子代理或调用其他模型代画。',
  },
  {
    id: 'MiniMax',
    label: 'MiniMax',
    modelHint: 'MiniMax 主窗口',
    aiName: 'minimax',
    promptPrefix: '请在 MiniMax 主窗口直接执行本次临摹，严禁委托子代理或调用其他模型代画。',
  },
  {
    id: 'qcoder',
    label: 'qcoder',
    modelHint: 'Qoder CN 主窗口',
    aiName: 'qcoder-m4',
    promptPrefix: '请在 Qoder CN 主窗口直接执行本次临摹，严禁委托子代理或调用其他模型代画。',
  },
]

export default function OpenOilView({ initialItems, initialTasks, onItemsLoaded, onError }) {
  const [items, setItems] = useState(initialItems || [])
  const [tasks, setTasks] = useState(initialTasks || [])
  const [query, setQuery] = useState('')
  const [statusFilter, setStatusFilter] = useState('all')
  const [loading, setLoading] = useState(!initialItems)
  const [claiming, setClaiming] = useState('')
  const [promptModal, setPromptModal] = useState(null)
  const [dispatchMode, setDispatchMode] = useState('new')
  const [autoSwitchModel, setAutoSwitchModel] = useState(false)
  const [copied, setCopied] = useState(false)
  const [previewItem, setPreviewItem] = useState(null)
  const [previewZoomed, setPreviewZoomed] = useState(false)

  const refresh = async () => {
    if (!items.length) setLoading(true)
    try {
      const list = await filesApi.openOil()
      setItems(list || [])
      onItemsLoaded?.(list || [])
      setLoading(false)
      const rd = await rdApi.get().catch(() => ({ tasks: [] }))
      setTasks(rd?.tasks || [])
    } catch (e) {
      onError?.(e.message)
      setLoading(false)
    }
  }

  useEffect(() => {
    refresh()
    const timer = setInterval(() => {
      if (!document.hidden) {
        rdApi.get().then((rd) => setTasks(rd?.tasks || [])).catch(() => {})
      }
    }, 10000)
    return () => clearInterval(timer)
  }, [])

  const findTask = (item) =>
    tasks.find(
      (t) =>
        t.goal?.includes(item.file) ||
        t.title?.includes(item.title?.slice(0, 24))
    )

  const buildPrompt = (item, task, im) => {
    const branch = task.branch || `${im.id.toLowerCase()}/${task.id}`
    return [
      `【主窗口任务派发】${im.promptPrefix}（使用当前窗口实际模型即可，在 --ai 中如实记录身份，必须使用完整画室工具与视觉核验能力）`,
      `任务：${task.id} · ${task.title}`,
      `开发分支：${branch}（已自动创建；若分支缺少最新引擎或指纹模块，先合并 main 再开工）`,
      `参考图路径：${item.file}（SHA256: ${item.sha256?.slice(0, 16)}）`,
      `模型指纹规范：调用 brush_cli.py init 时必须显式传入 --ai ${im.aiName}`,
      `要求：仅使用 Hydrogen Brush 真实笔触（copy 模式）临摹，严禁调用生图工具；完成后执行 inspect、qa-log 并 finish 导出。`,
      `交接命令（无遗留问题且验证通过将自动审批）：./brush-task submit ${task.id} --actor ${im.id} --commit "<提交号>" --summary "完成临摹" --tests "qa-log通过" --issues "无"`,
    ].join('\n')
  }

  const claimFor = async (item, im) => {
    const t = findTask(item)
    if (!t || claiming) return
    setClaiming(`${item.id}:${im.id}`)
    try {
      const res = await rdApi.agentClaim({ actor: im.id, id: t.id })
      await refresh()
      const claimed = res?.task || t
      setCopied(false)
      setPromptModal({
        title: `${claimed.id} · 已认领给 ${im.label}（${im.modelHint}）`,
        actor: im.id,
        taskId: claimed.id,
        text: buildPrompt(item, claimed, im),
      })
    } catch (e) {
      onError?.(e.message)
    } finally {
      setClaiming('')
    }
  }

  const releaseTask = async (task) => {
    if (!task || claiming) return
    setClaiming(`${task.id}:release`)
    try {
      await rdApi.post({
        action: 'release',
        id: task.id,
        revision: task.revision,
        note: '从开源油画库撤回并释放回待办',
      })
      const rd = await rdApi.get().catch(() => ({ tasks: [] }))
      setTasks(rd?.tasks || [])
    } catch (e) {
      onError?.(e.message)
    } finally {
      setClaiming('')
    }
  }

  const getBucket = (task) => {
    if (!task || task.status === '待办') return 'todo'
    if (['已完成', '待验收'].includes(task.status)) return 'done'
    return 'active'
  }

  const shown = items.filter((x) => {
    if (
      query &&
      ![x.title, x.artist, x.sha256]
        .join(' ')
        .toLowerCase()
        .includes(query.toLowerCase())
    ) {
      return false
    }
    if (statusFilter !== 'all') {
      const t = findTask(x)
      if (getBucket(t) !== statusFilter) return false
    }
    return true
  })

  const previewIndex = previewItem
    ? shown.findIndex((x) => x.id === previewItem.id)
    : -1

  const stepPreview = (delta) => {
    if (!shown.length || previewIndex < 0) return
    const next = (previewIndex + delta + shown.length) % shown.length
    setPreviewZoomed(false)
    setPreviewItem(shown[next])
  }

  useEffect(() => {
    if (!previewItem) return
    const onKeyDown = (e) => {
      if (e.key === 'Escape') {
        setPreviewItem(null)
      } else if (e.key === 'ArrowLeft') {
        stepPreview(-1)
      } else if (e.key === 'ArrowRight') {
        stepPreview(1)
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [previewItem, previewIndex, shown])

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <h1 className="text-2xl font-bold tracking-tight text-stone-900">
            开源油画库
          </h1>
          <span className="text-xs px-2.5 py-0.5 rounded-full bg-amber-50 text-amber-800 border border-amber-200 font-mono">
            {shown.length} 幅 · Public Domain
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {[
            { id: 'all', label: '全部' },
            { id: 'todo', label: '待临摹' },
            { id: 'active', label: '临摹中' },
            { id: 'done', label: '已完成' },
          ].map((f) => (
            <button
              key={f.id}
              onClick={() => setStatusFilter(f.id)}
              className={`px-2.5 py-1 rounded-lg text-xs border font-medium transition-colors ${
                statusFilter === f.id
                  ? 'bg-amber-50 text-amber-900 border-amber-300'
                  : 'bg-white text-stone-600 border-stone-200 hover:bg-stone-50'
              }`}
            >
              {f.label}
            </button>
          ))}
          <div className="relative">
            <Search className="w-3.5 h-3.5 text-stone-400 absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="搜索画作标题、哈希…"
              className="pl-8 pr-3 py-1.5 rounded-lg bg-white border border-stone-200 text-xs text-stone-800"
            />
          </div>
        </div>
      </div>

      {loading ? (
        <div className="text-sm text-stone-500 py-12 text-center">
          正在加载开源油画参考库…
        </div>
      ) : (
        <div className="grid grid-cols-2 md:grid-cols-3 xl:grid-cols-4 gap-3 md:gap-4">
          {shown.map((item) => {
            const task = findTask(item)
            return (
              <div
                key={item.id}
                className="rounded-xl border border-stone-200 bg-white overflow-hidden shadow-2xs hover:shadow-sm transition-all flex flex-col justify-between"
              >
                <div>
                  <div
                    onClick={() => {
                      setPreviewZoomed(false)
                      setPreviewItem(item)
                    }}
                    title="点击放大查看原图"
                    className="aspect-square bg-stone-100 p-2 relative overflow-hidden flex items-center justify-center cursor-zoom-in group"
                  >
                    <img
                      src={filesApi.fileUrl(item.file, 'thumb', 0)}
                      alt={item.title}
                      loading="lazy"
                      className="w-full h-full object-contain transition-transform duration-200 group-hover:scale-[1.02]"
                    />
                    <span className="absolute top-2 left-2 text-[10px] px-2 py-0.5 rounded-full bg-emerald-50/95 text-emerald-700 border border-emerald-200 font-medium inline-flex items-center gap-1">
                      <ShieldCheck className="w-3 h-3" />
                      原作参考 · CC0
                    </span>
                    <span className="absolute top-2 right-2 text-[10px] px-2 py-0.5 rounded-full bg-white/90 text-stone-700 border border-stone-200 font-mono">
                      {item.width}×{item.height}
                    </span>
                    <span className="absolute bottom-2 right-2 p-1.5 rounded-full bg-stone-900/65 text-white opacity-0 group-hover:opacity-100 transition-opacity pointer-events-none">
                      <ZoomIn className="w-3.5 h-3.5" />
                    </span>
                  </div>

                  <div className="p-3 space-y-1">
                    <div className="font-medium text-xs md:text-sm text-stone-900 line-clamp-2">
                      {item.title}
                    </div>
                    <div className="text-[11px] text-stone-400 font-mono truncate">
                      SHA256: {item.sha256?.slice(0, 12)} · dhash: {item.dhash}
                    </div>
                  </div>
                </div>

                <div className="px-3 pb-3 pt-2 border-t border-stone-100 flex items-center justify-between gap-2 text-[11px]">
                  {task ? (
                    task.status === '待办' ? (
                      <div className="flex items-center gap-1 w-full justify-between">
                        <span className="font-mono text-stone-500">{task.id}</span>
                        <div className="flex items-center gap-1">
                          {IMITATORS.map((im) => (
                            <button
                              key={im.id}
                              title={im.modelHint}
                              disabled={!!claiming}
                              onClick={() => claimFor(item, im)}
                              className="px-2 py-0.5 rounded bg-amber-50 hover:bg-amber-100 text-amber-800 border border-amber-200 font-medium"
                            >
                              {im.label}
                            </button>
                          ))}
                        </div>
                      </div>
                    ) : (
                      <div className="flex items-center justify-between w-full gap-1">
                        <span className="font-mono text-stone-500">{task.id}</span>
                        <div className="flex items-center gap-1.5">
                          <button
                            onClick={() => {
                              const im = IMITATORS.find((x) => x.id === task.assignee) || IMITATORS[0]
                              setCopied(false)
                              setPromptModal({
                                title: `${task.id} · ${task.assignee}（${task.status}）`,
                                actor: task.assignee,
                                taskId: task.id,
                                text: buildPrompt(item, task, im),
                              })
                            }}
                            className={`inline-flex items-center gap-1 font-medium hover:underline ${
                              task.status === '已完成' ? 'text-emerald-700' : 'text-sky-700'
                            }`}
                          >
                            <Sparkles className="w-3 h-3" />
                            {task.assignee} · {task.status}
                          </button>
                          {['已分配', '进行中', '阻塞', '返工'].includes(task.status) && (
                            <button
                              disabled={!!claiming}
                              onClick={() => releaseTask(task)}
                              className="px-1.5 py-0.5 rounded bg-rose-50 hover:bg-rose-100 text-rose-700 border border-rose-200"
                              title="反悔撤回，释放回待办"
                            >
                              撤回
                            </button>
                          )}
                        </div>
                      </div>
                    )
                  ) : (
                    <span className="text-stone-400 inline-flex items-center gap-1">
                      <Palette className="w-3 h-3" />
                      CC0 参考图
                    </span>
                  )}
                </div>
              </div>
            )
          })}
        </div>
      )}

      {promptModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-stone-900/40 backdrop-blur-xs p-4">
          <div className="w-full max-w-xl rounded-2xl border border-stone-200 bg-white shadow-2xl overflow-hidden">
            <div className="flex items-center justify-between px-5 py-4 border-b border-stone-200">
              <h3 className="text-sm font-semibold text-stone-900 truncate pr-4">
                {promptModal.title}
              </h3>
              <button
                onClick={() => setPromptModal(null)}
                className="p-1.5 rounded-lg text-stone-400 hover:text-stone-700 hover:bg-stone-100"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="p-5 space-y-3">
              <div className="p-3 rounded-xl bg-amber-50 border border-amber-200 text-xs text-amber-900 space-y-1.5">
                <div className="font-semibold">派发前核对（主窗口执行 · 禁止子代理）</div>
                <div>请确认目标客户端已切换为对应模型与推理强度，并选择对话方式：</div>
                <div className="flex flex-wrap items-center gap-3 pt-1">
                  <label className="inline-flex items-center gap-1.5 cursor-pointer">
                    <input
                      type="radio"
                      name="oilDispatchMode"
                      checked={dispatchMode === 'new'}
                      onChange={() => setDispatchMode('new')}
                    />
                    新建主对话（⌘N）
                  </label>
                  <label className="inline-flex items-center gap-1.5 cursor-pointer">
                    <input
                      type="radio"
                      name="oilDispatchMode"
                      checked={dispatchMode === 'continue'}
                      onChange={() => setDispatchMode('continue')}
                    />
                    在当前主对话继续
                  </label>
                  <label className="inline-flex items-center gap-1.5 cursor-pointer text-stone-700">
                    <input
                      type="checkbox"
                      checked={autoSwitchModel}
                      onChange={(e) => setAutoSwitchModel(e.target.checked)}
                    />
                    尝试用辅助功能切换模型下拉框
                  </label>
                </div>
              </div>
              <textarea
                rows={8}
                value={promptModal.text}
                onChange={(e) => setPromptModal((m) => ({ ...m, text: e.target.value }))}
                className="w-full p-3 rounded-xl bg-stone-50 border border-stone-200 text-xs text-stone-800 font-mono"
              />
              <div className="flex flex-wrap justify-end gap-2">
                <button
                  onClick={() => setPromptModal(null)}
                  className="px-4 py-2 rounded-lg bg-stone-100 text-stone-700 text-xs"
                >
                  关闭
                </button>
                <button
                  onClick={async () => {
                    await navigator.clipboard.writeText(promptModal.text).catch(() => {})
                    setCopied(true)
                  }}
                  className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-stone-200 hover:bg-stone-300 text-stone-800 font-medium text-xs"
                >
                  {copied ? <Check className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5" />}
                  {copied ? '已复制' : '仅复制指令'}
                </button>
                <button
                  onClick={async () => {
                    try {
                      const res = await rdApi.agentDispatch({
                        actor: promptModal.actor,
                        id: promptModal.taskId,
                        mode: dispatchMode,
                        autoSwitchModel,
                        prompt: promptModal.text,
                      })
                      setPromptModal((m) => ({ ...m, hint: res.hint }))
                    } catch (e) {
                      onError?.(e.message)
                    }
                  }}
                  className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-amber-600 hover:bg-amber-700 text-white font-medium text-xs"
                >
                  <Sparkles className="w-3.5 h-3.5" />
                  确认派发到主窗口
                </button>
              </div>
              {promptModal.hint && (
                <div className="p-2.5 rounded-lg bg-emerald-50 border border-emerald-200 text-emerald-800 text-xs">
                  {promptModal.hint}
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {previewItem && (
        <div
          className="fixed inset-0 z-50 flex flex-col bg-stone-950/90 backdrop-blur-xs select-none"
          onClick={() => setPreviewItem(null)}
        >
          <div
            className="flex items-center justify-between gap-4 px-5 py-3 text-white/90 border-b border-white/10"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="min-w-0">
              <div className="text-sm font-semibold truncate">
                {previewItem.title}
              </div>
              <div className="text-[11px] text-stone-300 font-mono truncate">
                {previewItem.width}×{previewItem.height} · SHA256: {previewItem.sha256?.slice(0, 12)}
                {previewIndex >= 0 ? ` · ${previewIndex + 1} / ${shown.length}` : ''}
              </div>
            </div>
            <div className="flex items-center gap-2 shrink-0">
              <button
                onClick={() => setPreviewZoomed((z) => !z)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-white/10 hover:bg-white/20 text-xs text-white transition-colors"
                title={previewZoomed ? '适应窗口' : '放大查看细节'}
              >
                {previewZoomed ? (
                  <>
                    <ZoomOut className="w-3.5 h-3.5" />
                    适应窗口
                  </>
                ) : (
                  <>
                    <ZoomIn className="w-3.5 h-3.5" />
                    放大细节
                  </>
                )}
              </button>
              <button
                onClick={() => setPreviewItem(null)}
                className="p-1.5 rounded-lg bg-white/10 hover:bg-white/20 text-white transition-colors"
                title="关闭 (Esc)"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
          </div>

          <div
            className={`relative flex-1 min-h-0 flex ${
              previewZoomed ? 'overflow-auto items-start justify-center p-6' : 'items-center justify-center p-4 md:p-8'
            }`}
          >
            {shown.length > 1 && (
              <button
                onClick={(e) => {
                  e.stopPropagation()
                  stepPreview(-1)
                }}
                className="fixed left-4 top-1/2 -translate-y-1/2 z-10 p-2.5 rounded-full bg-stone-900/70 hover:bg-stone-800 text-white border border-white/15 transition-colors"
                title="上一张 (←)"
              >
                <ChevronLeft className="w-5 h-5" />
              </button>
            )}

            <img
              src={filesApi.fileUrl(previewItem.file, 'view', 0)}
              alt={previewItem.title}
              onClick={(e) => {
                e.stopPropagation()
                setPreviewZoomed((z) => !z)
              }}
              className={
                previewZoomed
                  ? 'max-w-none w-auto h-auto rounded shadow-2xl cursor-zoom-out'
                  : 'max-w-full max-h-full object-contain rounded shadow-2xl cursor-zoom-in'
              }
            />

            {shown.length > 1 && (
              <button
                onClick={(e) => {
                  e.stopPropagation()
                  stepPreview(1)
                }}
                className="fixed right-4 top-1/2 -translate-y-1/2 z-10 p-2.5 rounded-full bg-stone-900/70 hover:bg-stone-800 text-white border border-white/15 transition-colors"
                title="下一张 (→)"
              >
                <ChevronRight className="w-5 h-5" />
              </button>
            )}
          </div>
        </div>
      )}
    </div>
  )
}
