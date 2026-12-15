import React, { useEffect, useRef, useState } from 'react'
import { Fingerprint } from 'lucide-react'
import Modal from './Modal'

export const DEFAULT_APPROVE_NOTE = '验收通过，符合要求'

export default function OwnerModal({
  action,
  task,
  branch,
  touchId,
  saving,
  error,
  onClose,
  onSubmit,
}) {
  const name = {
    setup: '设置口令',
    approve: '验收通过',
    rework: '退回返工',
    push: '推送管理分支',
  }[action]

  const [pin, setPin] = useState('')
  const [again, setAgain] = useState('')
  const [note, setNote] = useState(action === 'approve' ? DEFAULT_APPROVE_NOTE : '')
  const [localErr, setLocalErr] = useState('')
  const autoTriggeredRef = useRef(false)

  useEffect(() => {
    if (autoTriggeredRef.current) return
    if (action === 'approve' && touchId && !saving) {
      autoTriggeredRef.current = true
      onSubmit({ note: DEFAULT_APPROVE_NOTE })
    }
  }, [action, touchId, saving, onSubmit])

  const handleSubmit = () => {
    if (action === 'setup' && pin !== again) {
      setLocalErr('两次输入的口令不一致')
      return
    }
    if (task && !note.trim()) {
      setLocalErr('请填写验收意见')
      return
    }
    setLocalErr('')
    onSubmit(touchId && action !== 'setup' ? { note: note.trim() } : { pin, note: note.trim() })
  }

  return (
    <Modal open title={name} onClose={onClose}>
      {(error || localErr) && (
        <div className="p-2.5 rounded-lg bg-rose-50 text-rose-700 text-xs">
          {localErr || error}
        </div>
      )}
      <p className="text-xs text-stone-500">
        {task
          ? `${task.id} · ${task.title}`
          : action === 'push'
          ? `将规划、所有任务及报告推送至 origin/${branch}`
          : '请设置至少六位独立管理口令。'}
      </p>
      {task && (
        <label className="block space-y-1">
          <div className="flex items-center justify-between">
            <span className="text-xs text-stone-500">验收意见</span>
            {action === 'approve' && (
              <span className="text-[11px] text-emerald-700">已自动填充默认回复，可按需修改</span>
            )}
          </div>
          <textarea
            rows={3}
            value={note}
            onChange={(e) => setNote(e.target.value)}
            placeholder={action === 'rework' ? '请填写需要返工修改的原因…' : '填写验收意见…'}
            className="w-full px-3 py-2 rounded-lg bg-stone-50 border border-stone-200 text-stone-900 text-xs"
          />
        </label>
      )}
      {touchId && action !== 'setup' ? (
        <div className="p-3 rounded-xl bg-emerald-50 border border-emerald-200 text-xs text-emerald-800 flex items-center gap-2">
          <Fingerprint className="w-4 h-4 text-emerald-600 shrink-0" />
          <span>
            {saving && action === 'approve'
              ? '已自动弹出 Mac 触控 ID（Touch ID），请按指纹完成验收…'
              : action === 'approve'
              ? '已启用 Mac 触控 ID（Touch ID），若已取消指纹可修改意见后点击下方按钮重新验证。'
              : '已启用 Mac 触控 ID（Touch ID），填写意见后点击下方按钮将弹出系统指纹验证。'}
          </span>
        </div>
      ) : (
        <>
          <label className="block space-y-1">
            <span className="text-xs text-stone-500">管理口令</span>
            <input
              type="password"
              value={pin}
              onChange={(e) => setPin(e.target.value)}
              className="w-full px-3 py-2 rounded-lg bg-stone-50 border border-stone-200 text-stone-900 text-xs"
            />
          </label>
          {action === 'setup' && (
            <label className="block space-y-1">
              <span className="text-xs text-stone-500">再次输入口令</span>
              <input
                type="password"
                value={again}
                onChange={(e) => setAgain(e.target.value)}
                className="w-full px-3 py-2 rounded-lg bg-stone-50 border border-stone-200 text-stone-900 text-xs"
              />
            </label>
          )}
        </>
      )}
      <div className="flex justify-end gap-2">
        <button
          onClick={onClose}
          className="px-4 py-2 rounded-lg bg-stone-100 text-stone-700 text-xs"
        >
          取消
        </button>
        <button
          disabled={saving}
          onClick={handleSubmit}
          className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-amber-600 hover:bg-amber-700 disabled:opacity-60 text-white font-medium text-xs"
        >
          {touchId && action !== 'setup' && <Fingerprint className="w-3.5 h-3.5" />}
          {saving ? '指纹验证中…' : touchId && action !== 'setup' ? `指纹验证并${name}` : `确认${name}`}
        </button>
      </div>
    </Modal>
  )
}
