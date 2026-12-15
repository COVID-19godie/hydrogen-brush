import React, { useEffect, useMemo, useState } from 'react'
import {
  ShieldCheck,
  Fingerprint,
  RotateCcw,
  CheckCircle2,
  Eye,
  GitCommit,
  FileImage,
  AlertTriangle,
  KeyRound,
  RefreshCw,
  ArrowRightCircle,
  HelpCircle,
} from 'lucide-react'
import { rdApi, filesApi } from '../api'
import { WORK_CATEGORIES, getTaskCategory } from '../config/rdTaxonomy'
import Modal from './Modal'
import OwnerModal from './OwnerModal'

const IMAGE_RE = /\.(png|jpe?g|webp|gif)$/i
const NO_ISSUE_SET = new Set(['', '无', 'none', 'n/a', 'nil', '暂无'])
const TEST_FAIL_RE = /(fail|error|失败|未通过|异常|报错)/i
const REWORK_KW_RE = /(阻塞|未完成|未通过|失败|崩溃|报错|无法|缺失|bug|broken|需返工|尚未实现)/i
const FOLLOWUP_KW_RE = /(后续|下一步|下一阶段|待后续|范围外|已知限制|已知局限|不影响|优化项|可后续|follow-?up|later|todo)/i

function assessIssue(report) {
  if (!report) return null
  const kind = (report.issueKind || '').toLowerCase()
  const issues = (report.issues || '').trim()
  const tests = (report.tests || '').trim()
  const noIssues = NO_ISSUE_SET.has(issues.toLowerCase())
  const testsFailed = TEST_FAIL_RE.test(tests)

  if (kind === 'rework') {
    return {
      level: 'rework',
      title: '建议退回返工',
      detail: '提交方已标注该遗留问题阻塞当前验收，建议退回原执行者修复后再提交。',
      box: 'bg-rose-50 border-rose-200 text-rose-800',
      Icon: AlertTriangle,
    }
  }
  if (kind === 'followup') {
    return {
      level: 'followup',
      title: '建议验收通过 · 后续再解',
      detail: '提交方已标注为非阻塞遗留（属后续工作或范围外优化），可先验收通过，在下一步任务中解决。',
      box: 'bg-sky-50 border-sky-200 text-sky-800',
      Icon: ArrowRightCircle,
    }
  }
  if (kind === 'none' || (noIssues && !testsFailed)) {
    return {
      level: 'none',
      title: '无阻塞问题 · 建议验收通过',
      detail: '验证结论正常且无遗留问题，可直接按指纹验收通过。',
      box: 'bg-emerald-50 border-emerald-200 text-emerald-800',
      Icon: CheckCircle2,
    }
  }
  if (testsFailed || REWORK_KW_RE.test(issues)) {
    return {
      level: 'rework',
      title: '疑似阻塞验收 · 建议退回返工',
      detail: '验证结论或遗留问题中包含失败/阻塞描述，建议对照验收条件后退回返工。',
      box: 'bg-rose-50 border-rose-200 text-rose-800',
      Icon: AlertTriangle,
    }
  }
  if (FOLLOWUP_KW_RE.test(issues)) {
    return {
      level: 'followup',
      title: '疑似非阻塞遗留 · 建议通过后下一步解决',
      detail: '遗留问题偏向后续优化或已知限制；若上方验收条件已满足，可先验收通过再在后续任务处理。',
      box: 'bg-sky-50 border-sky-200 text-sky-800',
      Icon: ArrowRightCircle,
    }
  }
  return {
    level: 'uncertain',
    title: '需人工对照判断',
    detail: '判断规则：若上方「验收条件」已全部满足、问题属后续优化或范围外 → 点「验收通过」；若导致验收条件未达标 → 点「退回返工」。',
    box: 'bg-amber-50 border-amber-200 text-amber-900',
    Icon: HelpCircle,
  }
}

function AcceptanceCard({ task, modules, hasOwner, touchId, onApprove, onRework, onDetail }) {
  const cat = getTaskCategory(task.module)
  const report = task.reports?.at(-1)
  const modLabel = modules?.[task.module]?.label || task.module
  const hasImageArtifact = report?.artifact && IMAGE_RE.test(report.artifact)
  const verdict = task.status === '待验收' ? assessIssue(report) : null
  const VerdictIcon = verdict?.Icon

  return (
    <div className="rounded-2xl border border-stone-200 bg-white p-5 space-y-4 shadow-xs hover:border-amber-300/80 transition-colors flex flex-col justify-between">
      <div className="space-y-3">
        <div className="flex items-start justify-between gap-3">
          <div className="min-w-0 space-y-1">
            <div className="flex items-center gap-2 flex-wrap">
              <span className="text-xs font-mono font-semibold text-amber-700 bg-amber-50 border border-amber-200 px-2 py-0.5 rounded-md">
                {task.id}
              </span>
              <span className={`text-[11px] px-2 py-0.5 rounded-md border ${cat.badge}`}>
                {modLabel}
              </span>
              {task.assignee && (
                <span className="text-[11px] px-2 py-0.5 rounded-md bg-stone-100 text-stone-700 border border-stone-200">
                  执行：{task.assignee}
                </span>
              )}
              {task.branch && (
                <span className="text-[11px] font-mono text-stone-500 truncate max-w-[180px]">
                  {task.branch}
                </span>
              )}
            </div>
            <h3 className="text-base font-semibold text-stone-900 leading-snug">
              {task.title}
            </h3>
          </div>
          <span
            className={`shrink-0 text-[11px] font-medium px-2.5 py-1 rounded-full border ${
              task.status === '待验收'
                ? 'bg-amber-50 text-amber-800 border-amber-200'
                : task.status === '返工'
                ? 'bg-rose-50 text-rose-700 border-rose-200'
                : 'bg-emerald-50 text-emerald-700 border-emerald-200'
            }`}
          >
            {task.status}
          </span>
        </div>

        <div className="p-3 rounded-xl bg-stone-50 border border-stone-200/80 space-y-1.5 text-xs">
          <div className="text-stone-500 font-medium">验收条件</div>
          <div className="text-stone-800 whitespace-pre-wrap leading-relaxed">
            {task.acceptance || '无'}
          </div>
        </div>

        {verdict && (
          <div className={`p-3 rounded-xl border text-xs space-y-1 ${verdict.box}`}>
            <div className="font-semibold flex items-center gap-1.5">
              <VerdictIcon className="w-3.5 h-3.5 shrink-0" />
              <span>{verdict.title}</span>
            </div>
            <div className="opacity-90 leading-relaxed">{verdict.detail}</div>
          </div>
        )}

        {report ? (
          <div className="p-3.5 rounded-xl bg-amber-50/40 border border-amber-200/70 space-y-2 text-xs">
            <div className="flex items-center justify-between text-[11px] text-stone-500">
              <span className="font-medium text-amber-900">
                最新提交 · {report.actor || task.assignee}
              </span>
              <span>{new Date(report.at).toLocaleString('zh-CN', { hour12: false })}</span>
            </div>

            {report.summary && (
              <div>
                <span className="text-stone-500">工作摘要：</span>
                <span className="text-stone-800">{report.summary}</span>
              </div>
            )}
            {report.tests && (
              <div>
                <span className="text-stone-500">验证结论：</span>
                <span className="text-stone-800">{report.tests}</span>
              </div>
            )}
            {report.issues && (
              <div className="flex items-start gap-1">
                <span className="text-stone-500 shrink-0">遗留问题：</span>
                <span
                  className={
                    NO_ISSUE_SET.has(report.issues.trim().toLowerCase())
                      ? 'text-emerald-700'
                      : 'text-rose-700 font-medium'
                  }
                >
                  {report.issues}
                </span>
              </div>
            )}

            <div className="flex items-center gap-3 flex-wrap pt-1 text-[11px] text-stone-600">
              {report.commit && (
                <span className="inline-flex items-center gap-1 font-mono bg-white px-2 py-0.5 rounded border border-stone-200">
                  <GitCommit className="w-3 h-3 text-amber-600" />
                  {report.commit.slice(0, 10)}
                </span>
              )}
              {report.artifact && (
                <span className="inline-flex items-center gap-1 font-mono bg-white px-2 py-0.5 rounded border border-stone-200 truncate max-w-full">
                  <FileImage className="w-3 h-3 text-sky-600 shrink-0" />
                  <span className="truncate">{report.artifact}</span>
                </span>
              )}
            </div>

            {hasImageArtifact && (
              <div className="pt-1">
                <img
                  src={filesApi.fileUrl(report.artifact)}
                  alt={task.title}
                  className="max-h-48 rounded-lg border border-stone-200 object-contain bg-white"
                />
              </div>
            )}
          </div>
        ) : (
          <div className="p-3 rounded-xl bg-stone-50 border border-stone-200 text-xs text-stone-500 flex items-center gap-2">
            <AlertTriangle className="w-3.5 h-3.5 text-amber-600 shrink-0" />
            暂无提交报告记录，可点击查看详情核对任务事件。
          </div>
        )}
      </div>

      <div className="pt-3 border-t border-stone-100 flex items-center justify-between gap-2 flex-wrap">
        <button
          onClick={() => onDetail(task)}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-stone-100 hover:bg-stone-200 text-stone-700 text-xs font-medium transition-colors"
        >
          <Eye className="w-3.5 h-3.5" />
          查看详情
        </button>

        {task.status === '待验收' && hasOwner && (
          <div className="flex items-center gap-2">
            <button
              onClick={() => onRework(task)}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-rose-50 hover:bg-rose-100 text-rose-700 border border-rose-200 text-xs font-medium transition-colors"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              退回返工
            </button>
            <button
              onClick={() => onApprove(task)}
              className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-700 text-white text-xs font-medium shadow-xs transition-colors"
            >
              {touchId ? (
                <Fingerprint className="w-3.5 h-3.5" />
              ) : (
                <CheckCircle2 className="w-3.5 h-3.5" />
              )}
              验收通过
            </button>
          </div>
        )}
      </div>
    </div>
  )
}

export default function AcceptanceCenter({ initialDb, onDbLoaded, onError }) {
  const [db, setDb] = useState(initialDb || null)
  const [filterTab, setFilterTab] = useState('待验收')
  const [categoryId, setCategoryId] = useState('all')
  const [modal, setModal] = useState(null)
  const [saving, setSaving] = useState(false)
  const [modalErr, setModalErr] = useState('')

  const refresh = async () => {
    try {
      const rdData = await rdApi.get()
      setDb(rdData)
      onDbLoaded?.(rdData)
      onError?.('')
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

  const writeAction = async (body) => {
    if (saving) return
    setSaving(true)
    setModalErr('')
    try {
      await rdApi.post(body)
      const fresh = await rdApi.get()
      setDb(fresh)
      onDbLoaded?.(fresh)
      setModal(null)
    } catch (e) {
      setModalErr(e.message)
    } finally {
      setSaving(false)
    }
  }

  const pendingTasks = useMemo(
    () => (db?.tasks || []).filter((t) => t.status === '待验收'),
    [db]
  )
  const reworkTasks = useMemo(
    () => (db?.tasks || []).filter((t) => t.status === '返工'),
    [db]
  )
  const doneTasks = useMemo(
    () => (db?.tasks || []).filter((t) => t.status === '已完成').slice(-12).reverse(),
    [db]
  )

  const statusTasks =
    filterTab === '待验收'
      ? pendingTasks
      : filterTab === '返工'
      ? reworkTasks
      : doneTasks

  const groupedByCategory = useMemo(() => {
    const groups = WORK_CATEGORIES.map((cat) => ({
      cat,
      tasks: statusTasks.filter((t) => getTaskCategory(t.module).id === cat.id),
    })).filter((g) => g.tasks.length > 0)
    return groups
  }, [statusTasks])

  if (!db) {
    return (
      <div className="flex flex-col items-center justify-center h-64 gap-3 text-sm text-stone-500">
        <span>正在加载验收中心…</span>
        <button
          onClick={refresh}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-stone-100 hover:bg-stone-200 text-stone-700 border border-stone-200 text-xs font-medium"
        >
          <RefreshCw className="w-3.5 h-3.5" />
          重新加载
        </button>
      </div>
    )
  }

  const visibleGroups =
    categoryId === 'all'
      ? groupedByCategory
      : groupedByCategory.filter((g) => g.cat.id === categoryId)

  return (
    <div className="space-y-5 max-w-7xl mx-auto">
      <div className="rounded-2xl border border-stone-200 bg-white p-5 flex flex-col md:flex-row md:items-center justify-between gap-4 shadow-xs">
        <div className="space-y-1">
          <div className="flex items-center gap-2.5 flex-wrap">
            <h2 className="text-lg font-semibold text-stone-900 flex items-center gap-2">
              <ShieldCheck className="w-5 h-5 text-amber-600" />
              验收中心
            </h2>
            {db.touchId && (
              <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full bg-emerald-50 text-emerald-700 border border-emerald-200 text-[11px] font-medium">
                <Fingerprint className="w-3 h-3" />
                Mac 触控 ID 一键验收已就绪
              </span>
            )}
          </div>
          <p className="text-xs text-stone-500">
            按工作分类查看待验收任务与遗留问题研判建议；点击「验收通过」自动填充默认意见并弹出指纹验证。
          </p>
        </div>

        <div className="flex items-center gap-2 flex-wrap">
          {!db.hasOwner && db.local && (
            <button
              onClick={() => {
                setModalErr('')
                setModal({ type: 'owner', action: 'setup' })
              }}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-amber-600 hover:bg-amber-700 text-white text-xs font-medium"
            >
              <KeyRound className="w-3.5 h-3.5" />
              设置验收口令
            </button>
          )}
          <button
            onClick={refresh}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-stone-100 hover:bg-stone-200 text-stone-700 border border-stone-200 text-xs font-medium"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            刷新队列
          </button>
        </div>
      </div>

      {/* Status tabs */}
      <div className="space-y-3 border-b border-stone-200 pb-3">
        <div className="flex items-center gap-2 flex-wrap">
          {[
            { id: '待验收', label: '等待验收', count: pendingTasks.length },
            { id: '返工', label: '返工中', count: reworkTasks.length },
            { id: '已完成', label: '最近已通过', count: doneTasks.length },
          ].map((item) => {
            const active = filterTab === item.id
            return (
              <button
                key={item.id}
                onClick={() => setFilterTab(item.id)}
                className={`inline-flex items-center gap-2 px-3.5 py-1.5 rounded-lg text-xs font-medium transition-colors ${
                  active
                    ? 'bg-amber-600 text-white shadow-xs'
                    : 'bg-white text-stone-600 hover:text-stone-900 border border-stone-200'
                }`}
              >
                <span>{item.label}</span>
                <span
                  className={`px-1.5 py-0.2 rounded-full text-[11px] font-mono ${
                    active ? 'bg-amber-700 text-amber-50' : 'bg-stone-100 text-stone-600'
                  }`}
                >
                  {item.count}
                </span>
              </button>
            )
          })}
        </div>

        {/* 5-category filter pills */}
        <div className="flex items-center gap-2 flex-wrap">
          <button
            onClick={() => setCategoryId('all')}
            className={`inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-medium border transition-colors ${
              categoryId === 'all'
                ? 'bg-stone-900 text-white border-stone-900'
                : 'bg-white text-stone-600 border-stone-200 hover:bg-stone-100'
            }`}
          >
            <span>全部分类</span>
            <span className="font-mono text-[11px] opacity-80">{statusTasks.length}</span>
          </button>
          {WORK_CATEGORIES.map((cat) => {
            const count = statusTasks.filter(
              (t) => getTaskCategory(t.module).id === cat.id
            ).length
            const active = categoryId === cat.id
            return (
              <button
                key={cat.id}
                onClick={() => setCategoryId(cat.id)}
                className={`inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-medium border transition-colors ${
                  active
                    ? cat.accent + ' ring-1 ring-offset-1 ring-stone-400'
                    : 'bg-white text-stone-600 border-stone-200 hover:bg-stone-50'
                }`}
              >
                <span>{cat.name}</span>
                <span className="font-mono text-[11px] opacity-80">{count}</span>
              </button>
            )
          })}
        </div>
      </div>

      {visibleGroups.length === 0 ? (
        <div className="rounded-2xl border border-dashed border-stone-300 bg-white/70 p-12 text-center space-y-2">
          <CheckCircle2 className="w-8 h-8 text-emerald-500 mx-auto" />
          <div className="text-sm font-medium text-stone-800">
            {filterTab === '待验收'
              ? '当前分类下没有待验收任务'
              : filterTab === '返工'
              ? '当前分类下没有返工中的任务'
              : '当前分类下暂无已完成任务'}
          </div>
          <div className="text-xs text-stone-500">
            执行者通过 brush-task submit 提交后会自动出现在这里。
          </div>
        </div>
      ) : (
        <div className="space-y-6">
          {visibleGroups.map(({ cat, tasks }) => (
            <section key={cat.id} className="space-y-3">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <span className={`px-2.5 py-0.5 rounded-full text-xs font-semibold border ${cat.badge}`}>
                    {cat.name}
                  </span>
                  <span className="text-xs text-stone-500 font-mono">{tasks.length} 项</span>
                </div>
                <span className="hidden sm:inline text-[11px] text-stone-400 truncate">
                  {cat.description}
                </span>
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                {tasks.map((t) => (
                  <AcceptanceCard
                    key={t.id}
                    task={t}
                    modules={db.modules}
                    hasOwner={db.hasOwner}
                    touchId={db.touchId}
                    onApprove={(tk) => {
                      setModalErr('')
                      setModal({ type: 'owner', action: 'approve', task: tk })
                    }}
                    onRework={(tk) => {
                      setModalErr('')
                      setModal({ type: 'owner', action: 'rework', task: tk })
                    }}
                    onDetail={(tk) => {
                      setModalErr('')
                      setModal({ type: 'detail', task: tk })
                    }}
                  />
                ))}
              </div>
            </section>
          ))}
        </div>
      )}

      {modal?.type === 'detail' && modal.task && (
        <Modal
          open
          wide
          title={`${modal.task.id} · ${modal.task.title}`}
          onClose={() => setModal(null)}
        >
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
          </div>

          {modal.task.events?.length > 0 && (
            <div className="space-y-2">
              <div className="text-xs font-semibold text-stone-500">任务记录</div>
              <div className="space-y-1.5 max-h-56 overflow-y-auto">
                {[...modal.task.events].reverse().map((e, i) => (
                  <div
                    key={i}
                    className="flex items-center justify-between gap-2 text-xs p-2 rounded-lg bg-stone-50 border border-stone-200"
                  >
                    <div>
                      <strong className="text-stone-800">
                        {e.actor} · {e.action}
                      </strong>
                      {e.note && <span className="text-stone-500 ml-2">{e.note}</span>}
                    </div>
                    <span className="text-stone-400 shrink-0">
                      {new Date(e.at).toLocaleString('zh-CN', { hour12: false })}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}

          {modal.task.status === '待验收' && db.hasOwner && (
            <div className="flex justify-end gap-2 pt-2 border-t border-stone-100">
              <button
                onClick={() => {
                  setModalErr('')
                  setModal({ type: 'owner', action: 'rework', task: modal.task })
                }}
                className="px-3 py-1.5 rounded-lg bg-rose-50 hover:bg-rose-100 text-rose-700 border border-rose-200 text-xs"
              >
                退回返工
              </button>
              <button
                onClick={() => {
                  setModalErr('')
                  setModal({ type: 'owner', action: 'approve', task: modal.task })
                }}
                className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-700 text-white font-medium text-xs"
              >
                {db.touchId && <Fingerprint className="w-3.5 h-3.5" />}
                验收通过
              </button>
            </div>
          )}
        </Modal>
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
            writeAction({
              action: modal.action,
              id: modal.task?.id,
              revision: modal.task?.revision,
              head: db.head,
              confirm: true,
              ...data,
            })
          }
        />
      )}
    </div>
  )
}
