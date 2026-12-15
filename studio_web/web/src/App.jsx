import React, { useEffect, useState } from 'react'
import { RefreshCw, X, Menu, FolderKanban, LayoutDashboard, Activity, Bot, ShieldCheck } from 'lucide-react'
import Sidebar from './components/Sidebar'
import RdCenter from './components/RdCenter'
import AcceptanceCenter from './components/AcceptanceCenter'
import GalleryView from './components/GalleryView'
import AgentsView from './components/AgentsView'
import SettingsView from './components/SettingsView'
import OpenOilView from './components/OpenOilView'
import { libraryApi, rdApi, agentsApi, filesApi } from './api'

const MOBILE_TABS = [
  { id: '研发中心', label: '研发', icon: FolderKanban },
  { id: '验收中心', label: '验收', icon: ShieldCheck },
  { id: '我的作品', label: '作品', icon: LayoutDashboard },
  { id: '实时画室', label: '画室', icon: Activity },
  { id: 'Agent 管理', label: 'Agent', icon: Bot },
]

export default function App() {
  const [page, setPage] = useState('研发中心')
  const [error, setError] = useState('')
  const [library, setLibrary] = useState(null)
  const [rdData, setRdData] = useState(null)
  const [agentsData, setAgentsData] = useState(null)
  const [openOilData, setOpenOilData] = useState(null)
  const [pairOpen, setPairOpen] = useState(false)
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false)
  const [refreshKey, setRefreshKey] = useState(0)

  useEffect(() => {
    if (window.location.hash) {
      document.cookie = `studio=${encodeURIComponent(window.location.hash.slice(1))}; Path=/; SameSite=Strict`
      window.history.replaceState(null, '', window.location.pathname)
    }
    // Preload all tabs in parallel for instant switching
    rdApi.get().then(setRdData).catch(() => {})
    agentsApi.list().then(setAgentsData).catch(() => {})
    libraryApi.list().then(setLibrary).catch(() => {})
    filesApi.openOil().then(setOpenOilData).catch(() => {})
  }, [])

  const navigate = (name) => {
    setError('')
    setPage(name)
    window.history.replaceState(null, '', name === '研发中心' ? '/research' : '/')
  }

  const pendingAcceptanceCount =
    rdData?.tasks?.filter((t) => t.status === '待验收').length || 0

  return (
    <div className="h-screen overflow-hidden flex bg-[#FAF9F6] text-stone-900">
      <Sidebar
        page={page}
        onNavigate={navigate}
        onOpenPair={() => setPairOpen(true)}
        healthOk={library?.health ?? true}
        pendingAcceptanceCount={pendingAcceptanceCount}
        mobileOpen={mobileMenuOpen}
        onCloseMobile={() => setMobileMenuOpen(false)}
      />

      <div className="flex-1 flex flex-col min-w-0 h-full overflow-hidden">
        <header className="h-14 shrink-0 border-b border-stone-200 bg-white/90 backdrop-blur-md px-4 md:px-6 flex items-center justify-between sticky top-0 z-30">
          <div className="flex items-center gap-2.5">
            <button
              onClick={() => setMobileMenuOpen(true)}
              aria-label="打开菜单"
              className="md:hidden p-1.5 -ml-1 rounded-lg text-stone-600 hover:text-stone-900 hover:bg-stone-100"
            >
              <Menu className="w-5 h-5" />
            </button>
            <div className="text-xs text-stone-500 flex items-center gap-2">
              <span className="font-semibold text-stone-800 md:font-normal md:text-stone-500">氢画室</span>
              <span>/</span>
              <span className="text-stone-900 font-medium">{page}</span>
            </div>
          </div>
          <button
            onClick={() => {
              setError('')
              setRefreshKey((k) => k + 1)
            }}
            className="inline-flex items-center gap-1.5 px-2.5 md:px-3 py-1.5 rounded-lg text-xs text-stone-700 bg-stone-100 hover:bg-stone-200 border border-stone-200 transition-colors"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            <span className="hidden sm:inline">刷新</span>
          </button>
        </header>

        {error && (
          <div className="mx-4 md:mx-6 mt-4 p-3 rounded-xl border border-rose-200 bg-rose-50 text-rose-700 text-xs flex items-center justify-between">
            <span>{error}</span>
            <button onClick={() => setError('')} className="text-rose-500 hover:text-rose-800">
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        )}

        <main key={refreshKey} className="flex-1 p-4 md:p-6 pb-20 md:pb-6 overflow-y-auto">
          {page === '研发中心' && (
            <RdCenter
              initialDb={rdData}
              initialAgents={agentsData}
              onDbLoaded={setRdData}
              onAgentsLoaded={setAgentsData}
              onError={setError}
            />
          )}
          {page === '验收中心' && (
            <AcceptanceCenter
              initialDb={rdData}
              onDbLoaded={setRdData}
              onError={setError}
            />
          )}
          {page === '开源油画' && (
            <OpenOilView
              initialItems={openOilData}
              initialTasks={rdData?.tasks}
              onItemsLoaded={setOpenOilData}
              onError={setError}
            />
          )}
          {['我的作品', '实时画室', '已归档', '回收站'].includes(page) && (
            <GalleryView
              page={page}
              initialLibrary={library}
              onLibraryLoaded={setLibrary}
              onError={setError}
            />
          )}
          {page === 'Agent 管理' && (
            <AgentsView
              initialList={agentsData}
              onLoaded={setAgentsData}
              onError={setError}
            />
          )}
          {page === '设置' && (
            <SettingsView
              library={library}
              onRefresh={() => libraryApi.list().then(setLibrary)}
              onOpenPair={() => setPairOpen(true)}
              onError={setError}
            />
          )}
        </main>

        {/* Mobile bottom navigation */}
        <nav className="md:hidden fixed bottom-0 inset-x-0 z-30 bg-white/95 backdrop-blur-md border-t border-stone-200 grid grid-cols-5 h-14">
          {MOBILE_TABS.map((t) => {
            const Icon = t.icon
            const active = page === t.id
            return (
              <button
                key={t.id}
                onClick={() => navigate(t.id)}
                className={`relative flex flex-col items-center justify-center gap-0.5 text-[11px] font-medium ${
                  active ? 'text-amber-700' : 'text-stone-500'
                }`}
              >
                <Icon className={`w-4 h-4 ${active ? 'text-amber-600' : 'text-stone-400'}`} />
                {t.id === '验收中心' && pendingAcceptanceCount > 0 && (
                  <span className="absolute top-1.5 right-3.5 w-2 h-2 rounded-full bg-amber-500" />
                )}
                {t.label}
              </button>
            )
          })}
        </nav>
      </div>

      {pairOpen && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-stone-900/40 backdrop-blur-xs p-4">
          <div className="p-6 rounded-2xl border border-stone-200 bg-white text-center space-y-4 max-w-xs w-full shadow-xl">
            <div className="flex items-center justify-between">
              <h3 className="font-semibold text-stone-900 text-sm">手机扫码连接</h3>
              <button
                onClick={() => setPairOpen(false)}
                className="text-stone-400 hover:text-stone-700"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <img
              src="/pair"
              alt="手机配对二维码"
              className="w-48 h-48 mx-auto rounded-xl border border-stone-200 p-2"
            />
            <p className="text-xs text-stone-500">
              请确保手机与 Mac 处于同一局域网
            </p>
          </div>
        </div>
      )}
    </div>
  )
}
