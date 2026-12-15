import React, { useState } from 'react'
import { Smartphone, Cpu, HardDrive, Plus } from 'lucide-react'
import { libraryApi } from '../api'

export default function SettingsView({ library, onRefresh, onOpenPair, onError }) {
  const [name, setName] = useState('')
  const [version, setVersion] = useState('')
  const [color, setColor] = useState('#d97706')

  const addModel = async (e) => {
    e.preventDefault()
    if (!name.trim()) return
    try {
      await libraryApi.saveModel({
        id: '',
        name: name.trim(),
        version: version.trim(),
        color,
        position: (library?.models?.length || 0) + 1,
        remove: false,
      })
      setName('')
      setVersion('')
      await onRefresh?.()
    } catch (err) {
      onError?.(err.message)
    }
  }

  return (
    <div className="space-y-6 max-w-4xl">
      <div>
        <h1 className="text-2xl font-bold tracking-tight text-stone-900">
          系统设置
        </h1>
        <p className="text-xs text-stone-500 mt-1">
          管理画室模型标签、存储统计与局域网手机配对。
        </p>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <div className="p-5 rounded-xl border border-stone-200 bg-white space-y-3 shadow-2xs">
          <div className="flex items-center gap-2 font-semibold text-stone-900 text-sm">
            <Smartphone className="w-4 h-4 text-sky-600" />
            手机扫码连接
          </div>
          <p className="text-xs text-stone-500">
            在同一局域网下使用手机扫描二维码，免密访问本地氢画室工作台。
          </p>
          <button
            onClick={onOpenPair}
            className="px-4 py-2 rounded-lg bg-sky-50 hover:bg-sky-100 text-sky-700 border border-sky-200 text-xs font-medium"
          >
            显示配对二维码
          </button>
        </div>

        <div className="p-5 rounded-xl border border-stone-200 bg-white space-y-2 shadow-2xs">
          <div className="flex items-center gap-2 font-semibold text-stone-900 text-sm">
            <HardDrive className="w-4 h-4 text-amber-600" />
            作品库概览
          </div>
          <div className="text-xs text-stone-500">
            当前共收录 <strong className="text-stone-900">{library?.works?.length || 0}</strong> 件作品，
            已配置 <strong className="text-stone-900">{library?.models?.length || 0}</strong> 个模型标签。
          </div>
        </div>
      </div>

      <div className="p-5 rounded-xl border border-stone-200 bg-white space-y-4 shadow-2xs">
        <div className="flex items-center gap-2 font-semibold text-stone-900 text-sm">
          <Cpu className="w-4 h-4 text-amber-600" />
          模型分类管理
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
          {(library?.models || []).map((m) => (
            <div
              key={m.id}
              className="flex items-center justify-between p-2.5 rounded-lg bg-stone-50 border border-stone-200 text-xs"
            >
              <div className="flex items-center gap-2">
                <span
                  className="w-3 h-3 rounded-full"
                  style={{ background: m.color || '#d97706' }}
                />
                <span className="text-stone-800 font-medium">
                  {[m.name, m.version].filter(Boolean).join(' ')}
                </span>
              </div>
              <span className="text-stone-500">
                {(library?.works || []).filter((w) => w.model === m.id).length} 件
              </span>
            </div>
          ))}
        </div>

        <form onSubmit={addModel} className="flex flex-wrap gap-2 pt-2 border-t border-stone-200">
          <input
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="模型名称（如 Qwen-Paint）"
            className="px-3 py-1.5 rounded-lg bg-stone-50 border border-stone-200 text-xs text-stone-900"
          />
          <input
            value={version}
            onChange={(e) => setVersion(e.target.value)}
            placeholder="版本号"
            className="px-3 py-1.5 rounded-lg bg-stone-50 border border-stone-200 text-xs text-stone-900 w-28"
          />
          <input
            type="color"
            value={color}
            onChange={(e) => setColor(e.target.value)}
            className="h-8 w-10 rounded bg-stone-50 border border-stone-200"
          />
          <button
            type="submit"
            className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg bg-amber-600 hover:bg-amber-700 text-white font-medium text-xs"
          >
            <Plus className="w-3.5 h-3.5" />
            添加模型
          </button>
        </form>
      </div>
    </div>
  )
}
