import React, { useEffect, useState } from 'react'
import { Bot, MessageSquare, X, Send } from 'lucide-react'
import { agentsApi } from '../api'

export default function AgentsView({ initialList, onLoaded, onError }) {
  const [list, setList] = useState(initialList || [])
  const [active, setActive] = useState(null)
  const [draft, setDraft] = useState('')
  const [note, setNote] = useState('')

  const refresh = async () => {
    try {
      const data = await agentsApi.list()
      setList(data)
      onLoaded?.(data)
    } catch (e) {
      onError?.(e.message)
    }
  }

  useEffect(() => {
    refresh()
  }, [])

  const openAgent = async (a) => {
    setActive(a)
    setNote('')
    setDraft('')
    if (a.thread) {
      try {
        setDraft((await agentsApi.getDraft(a.thread)) || '')
      } catch {
        // ignore
      }
    }
  }

  const timeAgo = (ts) => {
    if (!ts) return '未知'
    const s = Math.max(0, Math.floor(Date.now() / 1000 - ts))
    if (s < 60) return '刚刚'
    if (s < 3600) return `${Math.floor(s / 60)} 分钟前`
    if (s < 86400) return `${Math.floor(s / 3600)} 小时前`
    return `${Math.floor(s / 86400)} 天前`
  }

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-2xl font-bold tracking-tight text-stone-900">
          Agent 状态
        </h1>
        <p className="text-xs text-stone-500 mt-1">
          检测本机 Codex (GPT)、Antigravity (Gemini)、MiniMax Code、qcoder (Qoder CN) 客户端进程与最近会话。
        </p>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {list.map((a) => (
          <div
            key={a.name}
            className="p-4 rounded-xl border border-stone-200 bg-white space-y-3 flex flex-col justify-between shadow-2xs"
          >
            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <span className="font-semibold text-stone-900 flex items-center gap-2">
                  <Bot className="w-4 h-4 text-amber-600" />
                  {a.name === 'Antigravity' ? 'Antigravity (Gemini)' : a.name}
                </span>
                <span
                  className={`text-[11px] px-2 py-0.5 rounded-full border font-medium ${
                    a.state === '处理中'
                      ? 'bg-sky-50 text-sky-700 border-sky-200'
                      : a.up
                      ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                      : 'bg-stone-100 text-stone-500 border-stone-200'
                  }`}
                >
                  {a.up ? `● ${a.state}` : '未检测到'}
                </span>
              </div>
              <div className="text-xs text-stone-500">
                {a.thread ? '项目会话' : '全局记录'} · {timeAgo(a.last)}
              </div>
            </div>

            <button
              onClick={() => openAgent(a)}
              className="w-full py-2 rounded-lg bg-stone-100 hover:bg-stone-200 text-xs text-stone-700 flex items-center justify-center gap-1.5 font-medium"
            >
              <MessageSquare className="w-3.5 h-3.5" />
              {a.thread ? '查看消息与草稿' : '状态说明'}
            </button>
          </div>
        ))}
      </div>

      {active && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-stone-900/40 backdrop-blur-xs p-4">
          <div className="w-full max-w-2xl max-h-[85vh] flex flex-col rounded-2xl border border-stone-200 bg-white shadow-2xl">
            <div className="flex items-center justify-between px-5 py-4 border-b border-stone-200">
              <div>
                <h3 className="font-semibold text-stone-900">
                  {active.name} · {active.state}
                </h3>
                <div className="text-xs text-stone-500">
                  {active.thread
                    ? `最近会话 · ${active.thread.slice(-10)}`
                    : '暂时无法读取本项目会话'}
                </div>
              </div>
              <button
                onClick={() => setActive(null)}
                className="p-1.5 rounded-lg text-stone-400 hover:text-stone-700 hover:bg-stone-100"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="p-5 overflow-y-auto space-y-3 text-xs">
              {(active.messages || []).map((m, i) => (
                <pre
                  key={i}
                  className="p-3 rounded-xl bg-stone-50 border border-stone-200 text-stone-700 whitespace-pre-wrap font-sans"
                >
                  {m}
                </pre>
              ))}
              {active.thread && (
                <div className="space-y-2 pt-2 border-t border-stone-200">
                  <textarea
                    rows={4}
                    value={draft}
                    onChange={(e) => setDraft(e.target.value)}
                    placeholder="输入回复草稿（仅同步到工作台，不直接发送）"
                    className="w-full p-3 rounded-xl bg-stone-50 border border-stone-200 text-stone-900"
                  />
                  <div className="flex items-center justify-between">
                    <span className="text-stone-500">
                      {note || '重启服务后草稿清空'}
                    </span>
                    <button
                      onClick={async () => {
                        try {
                          await agentsApi.saveDraft(active.thread, draft)
                          setNote('已同步到工作台')
                        } catch {
                          setNote('同步失败')
                        }
                      }}
                      className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg bg-amber-600 hover:bg-amber-700 text-white font-medium"
                    >
                      <Send className="w-3.5 h-3.5" />
                      同步草稿
                    </button>
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
