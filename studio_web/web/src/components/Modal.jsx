import React from 'react'
import { X } from 'lucide-react'

export default function Modal({ open, title, onClose, children, wide = false }) {
  if (!open) return null
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-stone-900/40 backdrop-blur-xs p-4">
      <div
        className={`w-full ${wide ? 'max-w-3xl' : 'max-w-xl'} max-h-[88vh] flex flex-col rounded-2xl border border-stone-200 bg-white shadow-2xl`}
      >
        <div className="flex items-center justify-between px-5 py-4 border-b border-stone-200">
          <h3 className="text-base font-semibold text-stone-900 truncate pr-4">
            {title}
          </h3>
          <button
            onClick={onClose}
            aria-label="关闭弹窗"
            className="p-1.5 rounded-lg text-stone-400 hover:text-stone-700 hover:bg-stone-100 transition-colors"
          >
            <X className="w-4 h-4" />
          </button>
        </div>
        <div className="p-5 overflow-y-auto space-y-4 text-sm text-stone-800">
          {children}
        </div>
      </div>
    </div>
  )
}
