import React from 'react'
import {
  LayoutDashboard,
  FolderKanban,
  Activity,
  Bot,
  Archive,
  Trash2,
  Settings,
  Smartphone,
  Sparkles,
  X,
  Palette,
  ShieldCheck,
} from 'lucide-react'

export const NAV_ITEMS = [
  { id: '研发中心', label: '研发中心', icon: FolderKanban, badge: 'R&D' },
  { id: '验收中心', label: '验收中心', icon: ShieldCheck, badgeKey: 'pendingAcceptance' },
  { id: '我的作品', label: '我的作品', icon: LayoutDashboard },
  { id: '开源油画', label: '开源油画', icon: Palette, badge: '20' },
  { id: '实时画室', label: '实时画室', icon: Activity },
  { id: 'Agent 管理', label: 'Agent 状态', icon: Bot },
  { id: '已归档', label: '已归档', icon: Archive },
  { id: '回收站', label: '回收站', icon: Trash2 },
  { id: '设置', label: '系统设置', icon: Settings },
]

function SidebarContent({
  page,
  onNavigate,
  onOpenPair,
  healthOk,
  pendingAcceptanceCount = 0,
  onClose,
}) {
  return (
    <div className="flex flex-col justify-between h-full">
      <div>
        <div className="h-14 md:h-16 px-5 flex items-center justify-between border-b border-stone-200/80">
          <div className="flex items-center gap-3">
            <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-amber-500 to-orange-600 flex items-center justify-center text-white font-black text-sm shadow-sm">
              H
            </div>
            <div>
              <div className="font-semibold text-stone-900 tracking-tight leading-none">
                氢画室
              </div>
              <div className="text-[11px] text-stone-500 mt-1 flex items-center gap-1">
                <Sparkles className="w-3 h-3 text-amber-500" />
                Hydrogen Studio
              </div>
            </div>
          </div>
          {onClose && (
            <button
              onClick={onClose}
              aria-label="关闭菜单"
              className="p-1.5 rounded-lg text-stone-400 hover:text-stone-700 hover:bg-stone-100 md:hidden"
            >
              <X className="w-4 h-4" />
            </button>
          )}
        </div>

        <nav className="p-3 space-y-1">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon
            const active = page === item.id
            return (
              <button
                key={item.id}
                onClick={() => {
                  onNavigate(item.id)
                  onClose?.()
                }}
                className={`w-full flex items-center justify-between px-3 py-2.5 rounded-lg text-sm font-medium transition-all ${
                  active
                    ? 'bg-amber-50 text-amber-900 border border-amber-200 shadow-xs'
                    : 'text-stone-600 hover:text-stone-900 hover:bg-stone-100 border border-transparent'
                }`}
              >
                <span className="flex items-center gap-2.5">
                  <Icon className={`w-4 h-4 ${active ? 'text-amber-600' : 'text-stone-400'}`} />
                  {item.label}
                </span>
                {item.badgeKey === 'pendingAcceptance' ? (
                  <span
                    className={`text-[10px] px-1.5 py-0.5 rounded font-mono border ${
                      pendingAcceptanceCount > 0
                        ? 'bg-amber-100 text-amber-800 border-amber-300 font-semibold'
                        : 'bg-stone-100 text-stone-500 border-stone-200'
                    }`}
                  >
                    {pendingAcceptanceCount}
                  </span>
                ) : (
                  item.badge && (
                    <span className="text-[10px] px-1.5 py-0.5 rounded bg-stone-100 text-stone-600 font-mono border border-stone-200">
                      {item.badge}
                    </span>
                  )
                )}
              </button>
            )
          })}
        </nav>
      </div>

      <div className="p-3 border-t border-stone-200/80 space-y-2">
        <div className="px-3 py-2 rounded-lg bg-stone-50 border border-stone-200 flex items-center justify-between text-xs">
          <span className="text-stone-500">画室引擎</span>
          <span className={`flex items-center gap-1.5 font-medium ${healthOk ? 'text-emerald-700' : 'text-amber-700'}`}>
            <span className={`w-1.5 h-1.5 rounded-full ${healthOk ? 'bg-emerald-500 animate-pulse' : 'bg-amber-500'}`} />
            {healthOk ? '在线' : '检测中'}
          </span>
        </div>
        <button
          onClick={() => {
            onOpenPair()
            onClose?.()
          }}
          className="w-full flex items-center justify-center gap-2 px-3 py-2 rounded-lg text-xs font-medium bg-stone-100 hover:bg-stone-200 text-stone-700 border border-stone-200 transition-colors"
        >
          <Smartphone className="w-3.5 h-3.5 text-sky-600" />
          手机扫码连接
        </button>
      </div>
    </div>
  )
}

export default function Sidebar({
  page,
  onNavigate,
  onOpenPair,
  healthOk,
  pendingAcceptanceCount = 0,
  mobileOpen,
  onCloseMobile,
}) {
  return (
    <>
      {/* Desktop sidebar */}
      <aside className="hidden md:flex w-60 shrink-0 h-full border-r border-stone-200 bg-white flex-col overflow-y-auto">
        <SidebarContent
          page={page}
          onNavigate={onNavigate}
          onOpenPair={onOpenPair}
          healthOk={healthOk}
          pendingAcceptanceCount={pendingAcceptanceCount}
        />
      </aside>

      {/* Mobile slide-over drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 md:hidden flex">
          <div
            className="fixed inset-0 bg-stone-900/40 backdrop-blur-xs"
            onClick={onCloseMobile}
          />
          <aside className="relative w-64 max-w-[80vw] bg-white border-r border-stone-200 shadow-2xl z-10">
            <SidebarContent
              page={page}
              onNavigate={onNavigate}
              onOpenPair={onOpenPair}
              healthOk={healthOk}
              pendingAcceptanceCount={pendingAcceptanceCount}
              onClose={onCloseMobile}
            />
          </aside>
        </div>
      )}
    </>
  )
}
