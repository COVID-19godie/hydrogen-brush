import React, { useEffect, useState, useMemo } from 'react'
import {
  Search,
  Image as ImageIcon,
  Play,
  Pause,
  ChevronLeft,
  ChevronRight,
  Archive,
  Trash2,
  RotateCcw,
  ArrowLeft,
  Radio,
  Sparkles,
  FolderOpen,
  ShieldCheck,
  FileText,
  Power,
  Cpu,
  ZoomIn,
  X,
} from 'lucide-react'
import { libraryApi, filesApi } from '../api'
import ReportMarkdown from './ReportMarkdown'
import Modal from './Modal'

const formatSize = (n = 0) =>
  n < 1024
    ? `${n} B`
    : n < 1048576
    ? `${(n / 1024).toFixed(1)} KiB`
    : `${(n / 1048576).toFixed(1)} MiB`

function CoverImage({ work }) {
  const [failed, setFailed] = useState(false)
  const src = `/library/cover/${encodeURIComponent(work.id)}?t=${work.coverTime || work.time || 0}`

  if (failed) {
    return <ImageIcon className="w-8 h-8 text-stone-300" />
  }
  return (
    <img
      src={src}
      alt={work.title || work.source}
      loading="lazy"
      onError={() => setFailed(true)}
      className="w-full h-full object-contain group-hover:scale-[1.03] transition-transform duration-300"
    />
  )
}

function LiveStreamImg({ src, alt, className }) {
  const [displaySrc, setDisplaySrc] = useState(src)
  const [failed, setFailed] = useState(false)

  useEffect(() => {
    if (!src) return
    let cancelled = false
    const img = new window.Image()
    img.onload = () => {
      if (!cancelled) {
        setDisplaySrc(src)
        setFailed(false)
      }
    }
    img.onerror = () => {
      if (!cancelled && !displaySrc) setFailed(true)
    }
    img.src = src
    return () => {
      cancelled = true
    }
  }, [src])

  if (failed && !displaySrc) {
    return (
      <div className="text-xs text-stone-400 flex flex-col items-center gap-1.5">
        <ImageIcon className="w-8 h-8 text-stone-300" />
        <span>等待首帧渲染…</span>
      </div>
    )
  }
  return <img src={displaySrc || src} alt={alt} className={className} />
}

export default function GalleryView({ page, initialLibrary, onLibraryLoaded, onError }) {
  const [library, setLibrary] = useState(initialLibrary || { works: [], models: [], health: true })
  const [loading, setLoading] = useState(!initialLibrary)
  const [query, setQuery] = useState('')
  const [byModel, setByModel] = useState('')
  const [byState, setByState] = useState('')
  const [byCategory, setByCategory] = useState('all')
  const [hideTests, setHideTests] = useState(true)
  const [mergeVersions, setMergeVersions] = useState(true)
  const [selected, setSelected] = useState(new Set())
  const [activeWork, setActiveWork] = useState(null)
  const [activeGroup, setActiveGroup] = useState([])
  const [workFiles, setWorkFiles] = useState(null)
  const [frameIdx, setFrameIdx] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [following, setFollowing] = useState(false)
  const [viewMode, setViewMode] = useState('画布')
  const [liveTick, setLiveTick] = useState(0)
  const [archivesData, setArchivesData] = useState({ artworks: [], records: [] })
  const [activeArchiveArt, setActiveArchiveArt] = useState(null)
  const [archiving, setArchiving] = useState(false)
  const [archiveReportModal, setArchiveReportModal] = useState(null)
  const [archiveNotice, setArchiveNotice] = useState('')
  const [daemons, setDaemons] = useState([])
  const [killingPid, setKillingPid] = useState(null)
  const [livePreviewModal, setLivePreviewModal] = useState(null)
  const [livePaused, setLivePaused] = useState(false)
  const [liveTab, setLiveTab] = useState('live')
  const [daemonFramesList, setDaemonFramesList] = useState([])
  const [daemonFrameIdx, setDaemonFrameIdx] = useState(0)
  const [daemonPlaying, setDaemonPlaying] = useState(false)

  const refresh = async () => {
    if (!library?.works?.length) setLoading(true)
    try {
      const [data, arch, daemonData] = await Promise.all([
        libraryApi.list(),
        libraryApi.archives().catch(() => ({ artworks: [], records: [] })),
        libraryApi.daemons().catch(() => ({ daemons: [] })),
      ])
      setLibrary(data)
      setArchivesData(arch || { artworks: [], records: [] })
      setDaemons(daemonData?.daemons || [])
      onLibraryLoaded?.(data)
    } catch (e) {
      onError?.(e.message)
    } finally {
      setLoading(false)
    }
  }

  const handleKillDaemon = async (pid) => {
    if (killingPid) return
    setKillingPid(pid)
    try {
      const res = await libraryApi.killDaemon(pid)
      setArchiveNotice(`已结束画室后端进程 PID ${pid}（${res?.signal || 'OK'}）`)
      await refresh()
    } catch (e) {
      onError?.(e.message)
    } finally {
      setKillingPid(null)
    }
  }

  const handleKillIdle = async () => {
    if (killingPid) return
    setKillingPid('idle')
    try {
      const res = await libraryApi.killIdleDaemons()
      setArchiveNotice(`已清理 ${res?.killed?.length || 0} 个空闲/已结束的画室进程`)
      await refresh()
    } catch (e) {
      onError?.(e.message)
    } finally {
      setKillingPid(null)
    }
  }

  const runSmartArchive = async () => {
    if (archiving) return
    setArchiving(true)
    setArchiveNotice('')
    try {
      const res = await libraryApi.smartArchive(false, 1.0)
      const artCount = Object.keys(res?.clusters || {}).length
      setArchiveNotice(
        `智能归档完成：整理 ${res?.processed || 0} 个会话到 ${artCount} 个作品集` +
          (res?.migrated_legacy ? `，迁移旧归档 ${res.migrated_legacy} 项` : '') +
          (res?.saved_mb ? `，释放 ${res.saved_mb} MiB` : '')
      )
      await refresh()
    } catch (e) {
      onError?.(e.message)
    } finally {
      setArchiving(false)
    }
  }

  useEffect(() => {
    refresh()
    setActiveWork(null)
    setActiveGroup([])
    setActiveArchiveArt(null)
    setWorkFiles(null)
    setSelected(new Set())
    setFollowing(false)
    setViewMode('画布')
    if (page === '实时画室') {
      const tMeta = setInterval(() => {
        if (!document.hidden) refresh()
      }, 3000)
      const tFrame = setInterval(() => {
        if (!document.hidden && !livePaused) {
          setLiveTick((n) => n + 1)
        }
      }, 1200)
      return () => {
        clearInterval(tMeta)
        clearInterval(tFrame)
      }
    }
  }, [page, livePaused])

  useEffect(() => {
    if (!livePreviewModal) return
    setLiveTab('live')
    setLivePaused(false)
    setDaemonPlaying(false)
    libraryApi
      .daemonFrames(livePreviewModal.pid, livePreviewModal.sessionId)
      .then((res) => {
        const list = res?.frames || []
        setDaemonFramesList(list)
        setDaemonFrameIdx(Math.max(0, list.length - 1))
      })
      .catch(() => setDaemonFramesList([]))
  }, [livePreviewModal?.pid, livePreviewModal?.sessionId])

  useEffect(() => {
    if (!livePreviewModal || liveTab !== 'frames' || !daemonPlaying || daemonFramesList.length <= 1) return
    const t = setInterval(() => {
      setDaemonFrameIdx((i) => (i + 1 >= daemonFramesList.length ? 0 : i + 1))
    }, 350)
    return () => clearInterval(t)
  }, [livePreviewModal, liveTab, daemonPlaying, daemonFramesList.length])

  const modelName = (id) => {
    const m = (library.models || []).find((x) => x.id === id)
    return m ? [m.name, m.version].filter(Boolean).join(' ') : '未分类'
  }

  const getCategory = (w) => {
    if (w.authStatus === 'verified' && w.workKind === 'ai_copy') return 'ai_copy'
    if (w.authStatus === 'verified' && w.workKind === 'ai_original') return 'ai_original'
    if (w.status === '测试记录' || w.workKind === 'engine_test' || w.test) return 'test'
    return 'other'
  }

  const baseWorks = useMemo(() => {
    return (library.works || []).filter((w) => {
      if (w.count === 0 || w.size === 0) return false
      if (page === '回收站') return !!w.trash
      if (page === '已归档') return !w.trash && w.state === 'archive'
      if (page === '实时画室')
        return !w.trash && w.state === 'active' && ['会话开启', '绘制中'].includes(w.status) && !w.test
      return !w.trash && w.state === 'active'
    })
  }, [library, page])

  const works = useMemo(() => {
    return baseWorks
      .filter((w) => {
        if (page === '我的作品' && hideTests && byCategory === 'all' && (w.status === '测试记录' || w.test))
          return false
        if (page === '我的作品' && byCategory !== 'all' && getCategory(w) !== byCategory)
          return false
        if (byModel === 'none' && w.model) return false
        if (byModel && byModel !== 'none' && w.model !== byModel) return false
        if (byState && w.status !== byState) return false
        if (
          query &&
          ![w.title, w.source, w.status, modelName(w.model)]
            .join(' ')
            .toLowerCase()
            .includes(query.toLowerCase())
        )
          return false
        return true
      })
      .sort((a, b) => (b.time || 0) - (a.time || 0))
  }, [baseWorks, page, hideTests, byCategory, byModel, byState, query])

  const normalizeGroupKey = (w) => {
    const raw = (w.source || '').replace(/^rel:/, '').split('/').pop().toLowerCase()
    if (raw.includes('pearl_earring')) return 'pearl_earring'
    if (raw.includes('starry_night')) return 'starry_night'
    if (raw.includes('gioconda') || raw.includes('mona_lisa')) return 'gioconda'
    if (raw.includes('cp_girl') || raw.includes('color_pencil_girl')) return 'cp_girl'
    if (raw.includes('monet') && !raw.includes('water_lil') && !raw.includes('sunrise'))
      return 'monet_woman_with_parasol'
    let s = raw
    for (let i = 0; i < 3; i++) {
      s = s
        .replace(/_(v\d+|\d{1,4}|copy|redo|study|studio|final|review|edges|replay|b|c)$/i, '')
        .replace(/(\d+|[bc])$/i, '')
    }
    return s || raw
  }

  const displayCards = useMemo(() => {
    if (page !== '我的作品' || !mergeVersions) {
      return works.map((w) => ({ primary: w, versions: [w] }))
    }
    const groups = new Map()
    for (const w of works) {
      const k = normalizeGroupKey(w)
      if (!groups.has(k)) groups.set(k, [])
      groups.get(k).push(w)
    }
    return [...groups.values()].map((list) => ({
      primary: list[0],
      versions: list,
    }))
  }, [works, page, mergeVersions])

  const openWork = async (w, versions = [w]) => {
    const isLive = page === '实时画室' || ['绘制中', '会话开启'].includes(w.status)
    setActiveWork(w)
    setActiveGroup(versions)
    setPlaying(false)
    setFollowing(isLive)
    setViewMode('画布')
    setFrameIdx(0)
    try {
      const detail = await libraryApi.work(w.id)
      setWorkFiles(detail)
      const list = [...(detail?.steps || []), ...(detail?.finals || [])]
      if (list.length) setFrameIdx(list.length - 1)
    } catch (e) {
      onError?.(e.message)
    }
  }

  useEffect(() => {
    if (!activeWork || !following) return
    const t = setInterval(async () => {
      if (document.hidden) return
      try {
        const detail = await libraryApi.work(activeWork.id)
        setWorkFiles(detail)
        setLiveTick((n) => n + 1)
        const steps = detail?.steps || []
        const finals = detail?.finals || []
        const merged = [...steps]
        for (const f of finals) {
          if (!merged.includes(f)) merged.push(f)
        }
        if (merged.length) setFrameIdx(merged.length - 1)
      } catch {
        // ignore transient poll errors
      }
    }, 3000)
    return () => clearInterval(t)
  }, [activeWork?.id, following])

  const frames = useMemo(() => {
    if (!workFiles) return []
    const steps = workFiles.steps || []
    const finals = workFiles.finals || []
    const merged = [...steps]
    for (const f of finals) {
      if (!merged.includes(f)) merged.push(f)
    }
    if (!merged.length && workFiles.frames) return workFiles.frames.map((p) => (typeof p === 'string' ? p : p.path || p.p || ''))
    return merged.map((p) => (typeof p === 'string' ? p : p.path || p.p || ''))
  }, [workFiles])

  const videoFile = useMemo(() => {
    const f = (workFiles?.files || []).find((x) => String(x.p || x.path || x.name || '').toLowerCase().endsWith('.mp4'))
    return f ? (f.p || f.path || f.name) : ''
  }, [workFiles])

  const refFile = useMemo(() => {
    const f = (workFiles?.files || []).find(
      (x) =>
        x.kind === '参考图' ||
        /^(ref|reference)/i.test(String(x.name || x.p || '').split('/').pop())
    )
    return f ? (f.p || f.path || f.name) : ''
  }, [workFiles])

  useEffect(() => {
    if (!playing || frames.length < 2) return
    const t = setInterval(() => {
      setFrameIdx((i) => {
        if (i >= frames.length - 1) {
          setPlaying(false)
          return i
        }
        return i + 1
      })
    }, 1000)
    return () => clearInterval(t)
  }, [playing, frames.length])

  const runBulk = async (action) => {
    const ids = [...selected]
    if (!ids.length) return
    try {
      await libraryApi.runJob({ action, ids })
      setSelected(new Set())
      await refresh()
    } catch (e) {
      onError?.(e.message)
    }
  }

  const archiveGroups = useMemo(() => {
    const list = archivesData?.artworks || []
    const q = query.trim().toLowerCase()
    const selModel = byModel ? modelName(byModel).toLowerCase() : ''
    return list.filter((art) => {
      if (byModel && byModel !== 'none') {
        const hasModel = Object.keys(art.models || {}).some((k) => k.toLowerCase().includes(selModel) || selModel.includes(k.toLowerCase()))
        if (!hasModel) return false
      }
      if (q) {
        const hay = [art.title, art.artwork, ...Object.keys(art.models || {})].join(' ').toLowerCase()
        if (!hay.includes(q)) return false
      }
      return true
    })
  }, [archivesData, query, byModel])

  if (activeArchiveArt) {
    const modelEntries = Object.entries(activeArchiveArt.models || {})
    return (
      <div className="space-y-5">
        <div className="flex items-center justify-between gap-4">
          <button
            onClick={() => setActiveArchiveArt(null)}
            className="inline-flex items-center gap-1.5 text-sm text-stone-600 hover:text-stone-900"
          >
            <ArrowLeft className="w-4 h-4" />
            返回作品集归档
          </button>
          <div className="text-right">
            <div className="font-semibold text-stone-900">{activeArchiveArt.title}</div>
            <div className="text-xs text-stone-500 font-mono">
              {activeArchiveArt.artwork} · {activeArchiveArt.model_count} 个模型指纹 · {activeArchiveArt.total_sessions} 个会话
            </div>
          </div>
        </div>

        <div className="space-y-6">
          {modelEntries.map(([ai, items]) => (
            <div key={ai} className="rounded-2xl border border-stone-200 bg-white p-4 space-y-3">
              <div className="flex items-center justify-between border-b border-stone-100 pb-2.5">
                <div className="flex items-center gap-2">
                  <ShieldCheck className="w-4 h-4 text-amber-600" />
                  <span className="font-semibold text-sm text-stone-900">{ai}</span>
                  <span className="text-[11px] px-2 py-0.5 rounded-full bg-stone-100 text-stone-600 font-mono">
                    {items.length} 件
                  </span>
                </div>
                <span className="text-[11px] text-stone-400 font-mono">
                  archive/by_artwork/{activeArchiveArt.artwork}/{ai}/
                </span>
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 gap-3">
                {items.map((item) => (
                  <div
                    key={item.id}
                    className="rounded-xl border border-stone-200 overflow-hidden bg-stone-50/50"
                  >
                    <div className="aspect-square bg-stone-100 p-2 relative flex items-center justify-center overflow-hidden">
                      {item.cover ? (
                        <img
                          src={`/library/archive-cover/${item.cover.split('/').map(encodeURIComponent).join('/')}`}
                          alt={item.session}
                          loading="lazy"
                          className="w-full h-full object-contain"
                        />
                      ) : (
                        <ImageIcon className="w-7 h-7 text-stone-300" />
                      )}
                      <span
                        className={`absolute top-2 left-2 text-[10px] px-2 py-0.5 rounded-full border font-medium ${
                          item.auth_status === 'verified'
                            ? 'bg-emerald-50/95 text-emerald-700 border-emerald-200'
                            : item.auth_status === 'legacy_trace'
                            ? 'bg-sky-50/95 text-sky-700 border-sky-200'
                            : 'bg-stone-100/95 text-stone-600 border-stone-200'
                        }`}
                      >
                        {item.auth_status === 'verified'
                          ? '已验签'
                          : item.auth_status === 'legacy_trace'
                          ? '轨迹完整'
                          : '未验签'}
                      </span>
                    </div>
                    <div className="p-2.5 space-y-1">
                      <div className="text-xs font-medium text-stone-900 truncate" title={item.session}>
                        {item.session}
                      </div>
                      <div className="flex items-center justify-between text-[11px] text-stone-500 font-mono">
                        <span>{item.size_mb} MiB</span>
                        <div className="flex items-center gap-1.5">
                          {item.has_report && item.report_path && (
                            <button
                              type="button"
                              onClick={async (e) => {
                                e.stopPropagation()
                                try {
                                  const res = await libraryApi.archiveReport(item.report_path)
                                  setArchiveReportModal({
                                    title: `${item.session} · 大模型评测报告`,
                                    content: res?.report || '',
                                  })
                                } catch (err) {
                                  onError?.(err.message)
                                }
                              }}
                              className="inline-flex items-center gap-0.5 px-1.5 py-0.5 rounded bg-emerald-50 text-emerald-700 border border-emerald-200 hover:bg-emerald-100 text-[10px] font-sans font-medium"
                            >
                              <FileText className="w-2.5 h-2.5" />
                              评测报告
                            </button>
                          )}
                          <span>{item.mtime ? new Date(item.mtime * 1000).toLocaleDateString() : ''}</span>
                        </div>
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          ))}
        </div>
        <Modal
          open={Boolean(archiveReportModal)}
          title={archiveReportModal?.title || '大模型评测报告'}
          onClose={() => setArchiveReportModal(null)}
          wide
        >
          <ReportMarkdown content={archiveReportModal?.content || ''} />
        </Modal>
      </div>
    )
  }

  if (activeWork) {
    const curFrame = frames[frameIdx]
    const prefix = activeWork.source?.startsWith('rel:') ? activeWork.source : `sessions/${activeWork.source}`
    const fullPath = curFrame
      ? curFrame.startsWith('sessions/') || curFrame.startsWith('rel:')
        ? curFrame
        : `${prefix}/${curFrame}`
      : activeWork.cover
      ? `${prefix}/${activeWork.cover}`
      : ''
    return (
      <div className="space-y-5">
        <div className="flex items-center justify-between gap-4">
          <button
            onClick={() => {
              setActiveWork(null)
              setActiveGroup([])
              setWorkFiles(null)
              setPlaying(false)
            }}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-white border border-stone-200 hover:bg-stone-100 text-xs text-stone-700"
          >
            <ArrowLeft className="w-3.5 h-3.5" />
            返回列表
          </button>
          <div className="text-right">
            <h2 className="text-lg font-semibold text-stone-900">
              {activeWork.title || activeWork.source}
            </h2>
            <div className="text-xs text-stone-500">
              {modelName(activeWork.model)} · {activeWork.status} · {formatSize(activeWork.size)}
            </div>
          </div>
        </div>

        {activeGroup.length > 1 && (
          <div className="flex flex-wrap items-center gap-1.5 p-2.5 rounded-xl border border-stone-200 bg-white">
            <span className="text-xs text-stone-500 mr-1">
              同系列版本（{activeGroup.length}）：
            </span>
            {activeGroup.map((v) => (
              <button
                key={v.id}
                onClick={() => openWork(v, activeGroup)}
                className={`px-2.5 py-1 rounded-lg text-xs border font-mono transition-colors ${
                  v.id === activeWork.id
                    ? 'bg-amber-50 text-amber-900 border-amber-300 font-semibold'
                    : 'bg-stone-50 text-stone-600 border-stone-200 hover:bg-stone-100'
                }`}
              >
                {v.source.replace(/^rel:/, '发布版/')}
              </button>
            ))}
          </div>
        )}

        <div className="rounded-2xl border border-stone-200 bg-white p-4 flex flex-col items-center gap-4 shadow-2xs">
          <div className="w-full flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-1.5">
              {['画布', '参考图', '并排对照', '评测报告'].map((m) => (
                <button
                  key={m}
                  disabled={(m === '参考图' || m === '并排对照') && !refFile}
                  onClick={() => setViewMode(m)}
                  className={`px-2.5 py-1 rounded-lg text-xs border font-medium disabled:opacity-40 inline-flex items-center gap-1 ${
                    viewMode === m
                      ? 'bg-amber-50 text-amber-900 border-amber-300'
                      : 'bg-stone-50 text-stone-600 border-stone-200 hover:bg-stone-100'
                  }`}
                >
                  {m === '评测报告' && <FileText className="w-3 h-3" />}
                  {m}
                  {m === '评测报告' && (
                    <span
                      className={`ml-0.5 text-[10px] px-1.5 py-0 rounded-full ${
                        workFiles?.report
                          ? 'bg-emerald-100 text-emerald-700'
                          : 'bg-stone-200 text-stone-500'
                      }`}
                    >
                      {workFiles?.report ? '已生成' : '无'}
                    </span>
                  )}
                </button>
              ))}
            </div>
            <button
              onClick={() => {
                setPlaying(false)
                setFollowing((f) => !f)
                if (!following && frames.length) setFrameIdx(frames.length - 1)
              }}
              className={`px-3 py-1 rounded-full text-xs border font-medium inline-flex items-center gap-1.5 ${
                following
                  ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                  : 'bg-stone-100 text-stone-600 border-stone-200 hover:bg-stone-200'
              }`}
            >
              <Radio className={`w-3 h-3 ${following ? 'animate-pulse text-emerald-600' : ''}`} />
              {following ? '● 跟随最新 (3s 直播中)' : '开启 3s 实时跟随'}
            </button>
          </div>

          {viewMode === '评测报告' ? (
            <div className="w-full space-y-4">
              {workFiles?.toolStats && (
                <div className="rounded-xl border border-stone-200 bg-stone-50 p-3 flex flex-wrap items-center gap-3 text-xs text-stone-700">
                  <span className="font-semibold text-stone-900">工具统计：</span>
                  {Object.entries(workFiles.toolStats).slice(0, 8).map(([k, v]) => (
                    <span key={k} className="px-2 py-0.5 rounded bg-white border border-stone-200 font-mono">
                      {k}: {typeof v === 'object' ? JSON.stringify(v) : String(v)}
                    </span>
                  ))}
                </div>
              )}
              <div className="rounded-xl border border-stone-200 bg-white p-5">
                {workFiles?.report ? (
                  <ReportMarkdown content={workFiles.report} />
                ) : (
                  <div className="py-10 text-center text-sm text-stone-400 space-y-1">
                    <div>当前作品尚未生成大模型工具评测报告。</div>
                    <div className="text-xs font-mono text-stone-400">
                      期望路径：sessions/&lt;ai&gt;/&lt;作品&gt;/README.md
                    </div>
                  </div>
                )}
              </div>
            </div>
          ) : fullPath ? (
            <div className={`w-full flex items-center justify-center gap-4 ${viewMode === '并排对照' ? 'grid grid-cols-1 md:grid-cols-2' : ''}`}>
              {(viewMode === '参考图' || viewMode === '并排对照') && refFile && (
                <img
                  src={filesApi.fileUrl(
                    refFile.startsWith('sessions/') || refFile.startsWith('rel:')
                      ? refFile
                      : `${prefix}/${refFile}`,
                    'view',
                    activeWork.time || 0
                  )}
                  alt="参考图"
                  className="max-h-[65vh] w-full rounded-xl border border-stone-200 object-contain bg-stone-50"
                />
              )}
              {(viewMode === '画布' || viewMode === '并排对照') && (
                <img
                  src={filesApi.fileUrl(fullPath, 'view', (activeWork.time || 0) + liveTick)}
                  alt={activeWork.title || '画作预览'}
                  className="max-h-[65vh] w-full rounded-xl border border-stone-200 object-contain bg-stone-50"
                />
              )}
            </div>
          ) : (
            <div className="h-64 flex items-center justify-center text-stone-400 text-sm">
              暂无可预览画面
            </div>
          )}

          {videoFile && (
            <details className="w-full max-w-2xl">
              <summary className="cursor-pointer text-xs text-amber-700 font-medium">
                展开延时视频回放（timelapse.mp4）
              </summary>
              <video
                controls
                src={filesApi.fileUrl(
                  videoFile.startsWith('sessions/') || videoFile.startsWith('rel:')
                    ? videoFile
                    : `${prefix}/${videoFile}`,
                  'view',
                  activeWork.time || 0
                )}
                className="mt-2 w-full rounded-xl border border-stone-200 bg-black max-h-[50vh]"
              />
            </details>
          )}

          {frames.length > 0 && (
            <div className="w-full max-w-2xl flex items-center gap-3 pt-2">
              <button
                onClick={() => {
                  setPlaying(false)
                  setFrameIdx((i) => Math.max(0, i - 1))
                }}
                disabled={frameIdx === 0}
                className="p-2 rounded-lg bg-stone-100 hover:bg-stone-200 disabled:opacity-40 text-stone-700"
              >
                <ChevronLeft className="w-4 h-4" />
              </button>
              <button
                onClick={() => {
                  if (!playing && frameIdx >= frames.length - 1) {
                    setFrameIdx(0)
                  }
                  setPlaying((p) => !p)
                }}
                disabled={frames.length < 2}
                className="px-3 py-1.5 rounded-lg bg-amber-600 hover:bg-amber-700 text-white text-xs font-medium inline-flex items-center gap-1"
              >
                {playing ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
                {playing ? '暂停' : '回放'}
              </button>
              <button
                onClick={() => {
                  setPlaying(false)
                  setFrameIdx((i) => Math.min(frames.length - 1, i + 1))
                }}
                disabled={frameIdx >= frames.length - 1}
                className="p-2 rounded-lg bg-stone-100 hover:bg-stone-200 disabled:opacity-40 text-stone-700"
              >
                <ChevronRight className="w-4 h-4" />
              </button>
              <input
                type="range"
                min={0}
                max={frames.length - 1}
                value={frameIdx}
                onChange={(e) => {
                  setPlaying(false)
                  setFrameIdx(Number(e.target.value))
                }}
                className="flex-1 accent-amber-600"
              />
              <span className="text-xs font-mono text-stone-500">
                {frameIdx + 1} / {frames.length}
              </span>
            </div>
          )}
        </div>
        <Modal
          open={Boolean(archiveReportModal)}
          title={archiveReportModal?.title || '大模型评测报告'}
          onClose={() => setArchiveReportModal(null)}
          wide
        >
          <ReportMarkdown content={archiveReportModal?.content || ''} />
        </Modal>
      </div>
    )
  }

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <h1 className="text-2xl font-bold tracking-tight text-stone-900">
            {page}
          </h1>
          <span className="text-xs px-2.5 py-0.5 rounded-full bg-stone-200/70 text-stone-700 font-mono">
            {page === '已归档'
              ? `${archiveGroups.length} 个作品集（共 ${archivesData?.records?.length || 0} 件）`
              : `${displayCards.length} 组${mergeVersions && displayCards.length !== works.length ? `（共 ${works.length} 件）` : ''}`}
          </span>
          {page === '实时画室' && (
            <span className="inline-flex items-center gap-1 text-xs text-emerald-700">
              <Radio className="w-3.5 h-3.5 animate-pulse" />
              活跃会话
            </span>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <select
            value={byModel}
            onChange={(e) => setByModel(e.target.value)}
            className="px-3 py-1.5 rounded-lg bg-white border border-stone-200 text-xs text-stone-800"
          >
            <option value="">全部模型</option>
            <option value="none">未分类</option>
            {(library.models || []).map((m) => (
              <option key={m.id} value={m.id}>
                {modelName(m.id)}
              </option>
            ))}
          </select>

          <select
            value={byState}
            onChange={(e) => setByState(e.target.value)}
            className="px-3 py-1.5 rounded-lg bg-white border border-stone-200 text-xs text-stone-800"
          >
            <option value="">全部状态</option>
            {['绘制中', '会话开启', '已完成', '未完成'].map((s) => (
              <option key={s} value={s}>
                {s}
              </option>
            ))}
          </select>

          <div className="relative">
            <Search className="w-3.5 h-3.5 text-stone-400 absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="搜索作品或模型…"
              className="pl-8 pr-3 py-1.5 rounded-lg bg-white border border-stone-200 text-xs text-stone-800"
            />
          </div>

          {(page === '我的作品' || page === '已归档') && (
            <button
              onClick={runSmartArchive}
              disabled={archiving}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-amber-600 hover:bg-amber-700 disabled:opacity-60 text-white shadow-2xs transition-colors"
            >
              <Sparkles className="w-3.5 h-3.5" />
              {archiving ? '归档整理中…' : '一键智能归档'}
            </button>
          )}
        </div>
      </div>

      {archiveNotice && (
        <div className="p-3 rounded-xl border border-emerald-200 bg-emerald-50 text-emerald-800 text-xs flex items-center justify-between">
          <span>{archiveNotice}</span>
          <button onClick={() => setArchiveNotice('')} className="text-emerald-600 hover:text-emerald-900">
            关闭
          </button>
        </div>
      )}

      {page === '我的作品' && (
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-1.5">
            {[
              { id: 'all', label: '全部作品', count: baseWorks.length },
              { id: 'ai_copy', label: 'AI 临摹', count: baseWorks.filter((w) => getCategory(w) === 'ai_copy').length },
              { id: 'ai_original', label: 'AI 原创', count: baseWorks.filter((w) => getCategory(w) === 'ai_original').length },
              { id: 'other', label: '旧版 / 外部图', count: baseWorks.filter((w) => getCategory(w) === 'other').length },
              { id: 'test', label: '测试记录', count: baseWorks.filter((w) => getCategory(w) === 'test').length },
            ].map((c) => (
              <button
                key={c.id}
                onClick={() => setByCategory(c.id)}
                className={`px-2.5 py-1 rounded-lg text-xs border font-medium transition-colors ${
                  byCategory === c.id
                    ? 'bg-amber-50 text-amber-900 border-amber-300'
                    : 'bg-white text-stone-600 border-stone-200 hover:bg-stone-50'
                }`}
              >
                {c.label} <span className="font-mono text-[11px] opacity-75">{c.count}</span>
              </button>
            ))}
          </div>
          <div className="flex items-center gap-3">
            <label className="inline-flex items-center gap-1.5 text-xs text-stone-600 cursor-pointer">
              <input
                type="checkbox"
                checked={mergeVersions}
                onChange={(e) => setMergeVersions(e.target.checked)}
                className="accent-amber-600"
              />
              合并迭代版本
            </label>
            {byCategory === 'all' && (
              <label className="inline-flex items-center gap-1.5 text-xs text-stone-600 cursor-pointer">
                <input
                  type="checkbox"
                  checked={hideTests}
                  onChange={(e) => setHideTests(e.target.checked)}
                  className="accent-amber-600"
                />
                隐藏测试记录
              </label>
            )}
          </div>
        </div>
      )}

      {selected.size > 0 && (
        <div className="flex items-center justify-between p-3 rounded-xl border border-amber-200 bg-amber-50 text-xs">
          <span className="text-amber-900 font-medium">已选择 {selected.size} 件作品</span>
          <div className="flex items-center gap-2">
            {page === '我的作品' && (
              <button
                onClick={() => runBulk('archive')}
                className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-white border border-stone-200 hover:bg-stone-100 text-stone-700"
              >
                <Archive className="w-3.5 h-3.5" />
                归档
              </button>
            )}
            {(page === '已归档' || page === '回收站') && (
              <button
                onClick={() => runBulk('restore')}
                className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-emerald-600 hover:bg-emerald-700 text-white"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                恢复
              </button>
            )}
            {page !== '回收站' && (
              <button
                onClick={() => runBulk('trash')}
                className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-rose-600 hover:bg-rose-700 text-white"
              >
                <Trash2 className="w-3.5 h-3.5" />
                移入回收站
              </button>
            )}
          </div>
        </div>
      )}

      {page === '实时画室' && (() => {
        const totalMem = daemons.reduce((sum, d) => sum + (d.memMb || 0), 0).toFixed(1)
        const idleCount = daemons.filter((d) => d.idle).length
        const liveSessions = daemons.flatMap((d) =>
          (d.sessions || []).map((s) => ({ daemon: d, session: s }))
        ).filter(({ daemon: d, session: s }) => {
          if (!query) return true
          const q = query.toLowerCase()
          return [s.sessionId, s.outDir, String(d.pid), String(d.port || '')]
            .join(' ')
            .toLowerCase()
            .includes(q)
        })

        return (
          <div className="space-y-4">
            <div className="rounded-xl border border-stone-200 bg-white p-4 space-y-3 shadow-2xs">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2.5">
                  <Cpu className="w-4 h-4 text-amber-600" />
                  <span className="text-sm font-semibold text-stone-900">
                    画室后端进程监控
                  </span>
                  <span className="text-xs px-2 py-0.5 rounded-full bg-stone-100 text-stone-700 font-mono">
                    {daemons.length} 个进程 · 共 {totalMem} MiB
                  </span>
                </div>
                {idleCount > 0 && (
                  <button
                    onClick={handleKillIdle}
                    disabled={!!killingPid}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-rose-600 hover:bg-rose-700 disabled:opacity-60 text-white transition-colors"
                  >
                    <Power className="w-3.5 h-3.5" />
                    {killingPid === 'idle' ? '清理中…' : `一键杀掉空闲/已结束进程 (${idleCount})`}
                  </button>
                )}
              </div>

              {daemons.length === 0 ? (
                <div className="text-xs text-stone-400 py-2">
                  当前没有运行中的画室后端进程（engine.daemon / uvicorn）。
                </div>
              ) : (
                <div className="divide-y divide-stone-100 border border-stone-100 rounded-lg overflow-hidden">
                  {daemons.map((d) => (
                    <div
                      key={d.pid}
                      className="flex flex-wrap items-center justify-between gap-3 px-3 py-2 bg-stone-50/50 hover:bg-stone-50 text-xs"
                    >
                      <div className="flex flex-wrap items-center gap-2 min-w-0">
                        <span
                          className={`px-2 py-0.5 rounded-full text-[11px] font-medium border ${
                            d.sessions.some((s) => s.activeDrawing)
                              ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                              : !d.idle
                              ? 'bg-sky-50 text-sky-700 border-sky-200'
                              : 'bg-stone-100 text-stone-500 border-stone-200'
                          }`}
                        >
                          {d.sessions.some((s) => s.activeDrawing)
                            ? '绘制中'
                            : !d.idle
                            ? '会话开启'
                            : '空闲/已结束'}
                        </span>
                        <span className="font-mono font-semibold text-stone-800">
                          {d.port ? `:${d.port}` : '无端口'}
                        </span>
                        <span className="font-mono text-stone-500">PID {d.pid}</span>
                        <span className="font-mono text-stone-600">
                          CPU {d.cpu}% · {d.memMb} MiB · 运行 {d.elapsed}
                        </span>
                        <span className="text-stone-500 truncate max-w-md">
                          {d.sessions.length
                            ? d.sessions.map((s) => `${s.sessionId} (${s.frames}帧)`).join('，')
                            : '无活跃会话'}
                        </span>
                      </div>
                      <button
                        onClick={() => handleKillDaemon(d.pid)}
                        disabled={!!killingPid}
                        className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md bg-white hover:bg-rose-50 text-rose-700 border border-rose-200 font-medium disabled:opacity-50 shrink-0"
                        title="结束该画室后端进程释放内存与 CPU"
                      >
                        <Power className="w-3 h-3" />
                        {killingPid === d.pid ? '结束中…' : '杀掉进程'}
                      </button>
                    </div>
                  ))}
                </div>
              )}
            </div>

            {liveSessions.length === 0 ? (
              <div className="p-12 rounded-2xl border border-dashed border-stone-300 bg-white text-center text-stone-500 text-sm">
                当前运行中的画室后端均无活跃绘画会话。
              </div>
            ) : (
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-3 md:gap-4">
                {liveSessions.map(({ daemon: d, session: s }) => {
                  const previewUrl = libraryApi.daemonPreviewUrl(d.pid, s.sessionId, liveTick)
                  return (
                    <div
                      key={`${d.pid}:${s.sessionId}`}
                      className="rounded-xl border border-stone-200 hover:border-amber-300 overflow-hidden bg-white shadow-2xs hover:shadow-sm transition-all flex flex-col justify-between group"
                    >
                      <div
                        onClick={() =>
                          setLivePreviewModal({
                            pid: d.pid,
                            port: d.port,
                            sessionId: s.sessionId,
                            outDir: s.outDir,
                            frames: s.frames,
                          })
                        }
                        className="aspect-square bg-stone-100 p-2 relative cursor-zoom-in overflow-hidden flex items-center justify-center"
                        title="点击查看实时绘制过程与历史帧回放"
                      >
                        <LiveStreamImg
                          src={previewUrl}
                          alt={s.sessionId}
                          className="w-full h-full object-contain group-hover:scale-[1.02] transition-transform duration-300"
                        />
                        <span
                          className={`absolute top-2 left-2 text-[10px] px-2 py-0.5 rounded-full border shadow-2xs font-medium inline-flex items-center gap-1 ${
                            s.activeDrawing
                              ? 'bg-emerald-50/95 text-emerald-700 border-emerald-200'
                              : s.hasFinal
                              ? 'bg-amber-50/95 text-amber-800 border-amber-200'
                              : 'bg-sky-50/95 text-sky-700 border-sky-200'
                          }`}
                        >
                          {s.activeDrawing && <Radio className="w-3 h-3 animate-pulse" />}
                          {s.activeDrawing ? '实时绘制中' : s.hasFinal ? '已出成品(未关)' : '会话开启'}
                        </span>
                        <span className="absolute top-2 right-2 text-[10px] px-2 py-0.5 rounded-full bg-white/90 text-stone-700 border border-stone-200 font-mono">
                          {s.frames} 帧 · :{d.port}
                        </span>
                        <span className="absolute bottom-2 right-2 p-1.5 rounded-full bg-stone-900/65 text-white opacity-0 group-hover:opacity-100 transition-opacity pointer-events-none">
                          <ZoomIn className="w-3.5 h-3.5" />
                        </span>
                      </div>

                      <div className="p-3 space-y-2">
                        <div>
                          <div className="font-semibold text-sm text-stone-900 truncate" title={s.sessionId}>
                            {s.sessionId}
                          </div>
                          <div className="text-[11px] text-stone-400 font-mono truncate" title={s.outDir}>
                            {s.outDir}
                          </div>
                        </div>
                        <div className="flex items-center justify-between gap-2 pt-1 border-t border-stone-100 text-[11px]">
                          <span className="font-mono text-stone-500">
                            PID {d.pid} · {d.cpu}% · {d.memMb}M
                          </span>
                          <button
                            onClick={() => handleKillDaemon(d.pid)}
                            disabled={!!killingPid}
                            className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-rose-50 hover:bg-rose-100 text-rose-700 border border-rose-200 font-medium"
                          >
                            <Power className="w-3 h-3" />
                            结束
                          </button>
                        </div>
                      </div>
                    </div>
                  )
                })}
              </div>
            )}
          </div>
        )
      })()}

      {page === '已归档' ? (
        archiveGroups.length === 0 ? (
          <div className="p-12 rounded-2xl border border-dashed border-stone-300 bg-white text-center text-stone-500 text-sm space-y-2">
            <div>暂无按作品聚合的归档记录。</div>
            <div className="text-xs text-stone-400">可点击右上角「一键智能归档」自动聚类相似临摹作品并按模型指纹分类。</div>
          </div>
        ) : (
          <div className="grid grid-cols-2 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-3 md:gap-4">
            {archiveGroups.map((art) => (
              <div
                key={art.artwork}
                onClick={() => setActiveArchiveArt(art)}
                className="rounded-xl border border-stone-200 hover:border-amber-300 overflow-hidden bg-white shadow-2xs hover:shadow-sm transition-all cursor-pointer group"
              >
                <div className="aspect-square bg-stone-100 p-2 relative overflow-hidden flex items-center justify-center">
                  {art.cover ? (
                    <img
                      src={`/library/archive-cover/${art.cover.split('/').map(encodeURIComponent).join('/')}`}
                      alt={art.title}
                      loading="lazy"
                      className="w-full h-full object-contain group-hover:scale-[1.03] transition-transform duration-300"
                    />
                  ) : (
                    <FolderOpen className="w-8 h-8 text-stone-300" />
                  )}
                  <span className="absolute top-2 right-2 text-[10px] px-2 py-0.5 rounded-full bg-stone-900/75 text-white font-mono">
                    {art.total_sessions} 件 · {art.model_count} 模型
                  </span>
                </div>
                <div className="p-3 space-y-2">
                  <div className="text-sm font-semibold text-stone-900 truncate" title={art.title}>
                    {art.title}
                  </div>
                  <div className="flex flex-wrap gap-1">
                    {Object.entries(art.models || {}).map(([ai, list]) => (
                      <span
                        key={ai}
                        className="text-[10px] px-1.5 py-0.5 rounded bg-amber-50 text-amber-800 border border-amber-200 font-mono"
                      >
                        {ai} · {list.length}
                      </span>
                    ))}
                  </div>
                </div>
              </div>
            ))}
          </div>
        )
      ) : page === '实时画室' ? null : loading ? (
        <div className="text-sm text-stone-500 py-12 text-center">正在加载作品库…</div>
      ) : works.length === 0 ? (
        <div className="p-12 rounded-2xl border border-dashed border-stone-300 bg-white text-center text-stone-500 text-sm">
          当前视图暂无作品。
        </div>
      ) : (
        <div className="grid grid-cols-2 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-3 md:gap-4">
          {displayCards.map(({ primary: w, versions }) => {
            const checked = selected.has(w.id)
            return (
              <div
                key={w.id}
                className={`rounded-xl border overflow-hidden bg-white shadow-2xs hover:shadow-sm transition-all group ${
                  checked ? 'border-amber-400 ring-1 ring-amber-200' : 'border-stone-200 hover:border-stone-300'
                }`}
              >
                <div
                  onClick={() => openWork(w, versions)}
                  className="aspect-square bg-stone-100 p-2 relative cursor-pointer overflow-hidden flex items-center justify-center"
                >
                  <CoverImage work={w} />
                  <span
                    className={`absolute top-2 left-2 text-[10px] px-2 py-0.5 rounded-full border shadow-2xs font-medium ${
                      w.authStatus === 'forged'
                        ? 'bg-rose-50/95 text-rose-700 border-rose-200'
                        : w.authStatus === 'verified' && w.workKind === 'ai_copy'
                        ? 'bg-amber-50/95 text-amber-800 border-amber-200'
                        : w.authStatus === 'verified' && w.workKind === 'ai_original'
                        ? 'bg-emerald-50/95 text-emerald-700 border-emerald-200'
                        : w.authentic
                        ? 'bg-sky-50/95 text-sky-700 border-sky-200'
                        : 'bg-stone-100/95 text-stone-500 border-stone-200'
                    }`}
                  >
                    {w.authStatus === 'forged'
                      ? '签名异常'
                      : w.authStatus === 'verified' && w.workKind === 'ai_copy'
                      ? `AI 临摹 · ${w.strokeEvents} 笔`
                      : w.authStatus === 'verified' && w.workKind === 'ai_original'
                      ? `AI 原创 · ${w.strokeEvents} 笔`
                      : w.authStatus === 'verified'
                      ? '引擎测试 · 0 笔'
                      : w.authentic
                      ? '旧版轨迹'
                      : '无轨迹'}
                  </span>
                  <span className="absolute top-2 right-2 text-[10px] px-2 py-0.5 rounded-full bg-white/90 text-stone-700 border border-stone-200 shadow-2xs">
                    {versions.length > 1 ? `${versions.length} 个版本 · ${w.status}` : w.status}
                  </span>
                </div>
                <div className="p-3 space-y-1.5">
                  <div className="flex items-start justify-between gap-2">
                    <button
                      onClick={() => openWork(w, versions)}
                      className="text-left font-medium text-sm text-stone-900 hover:text-amber-700 truncate"
                    >
                      {w.title || w.source}
                    </button>
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={() => {
                        const next = new Set(selected)
                        if (checked) next.delete(w.id)
                        else next.add(w.id)
                        setSelected(next)
                      }}
                      className="mt-0.5 accent-amber-600"
                    />
                  </div>
                  <div className="flex items-center justify-between text-[11px] text-stone-500">
                    <span className="truncate">{modelName(w.model)}</span>
                    <div className="flex items-center gap-1.5 shrink-0">
                      <span
                        className={`text-[10px] px-1.5 py-0.5 rounded border ${
                          w.hasReport
                            ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                            : 'bg-stone-50 text-stone-400 border-stone-200'
                        }`}
                      >
                        {w.hasReport ? '已评测' : '未评测'}
                      </span>
                      <span className="font-mono">{formatSize(w.size)}</span>
                    </div>
                  </div>
                </div>
              </div>
            )
          })}
        </div>
      )}

      {livePreviewModal && (
        <div
          className="fixed inset-0 z-50 flex flex-col bg-stone-950/92 backdrop-blur-xs"
          onClick={() => setLivePreviewModal(null)}
        >
          <div
            className="flex flex-wrap items-center justify-between gap-3 px-5 py-3 text-white border-b border-white/10"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="min-w-0">
              <div className="flex items-center gap-2 text-sm font-semibold truncate">
                <span>{livePreviewModal.sessionId}</span>
                <span className="text-xs px-2 py-0.5 rounded-full bg-white/10 font-mono font-normal">
                  :{livePreviewModal.port || '?'} · PID {livePreviewModal.pid}
                </span>
                {liveTab === 'live' && !livePaused && (
                  <span className="inline-flex items-center gap-1 text-[11px] px-2 py-0.5 rounded-full bg-emerald-500/20 text-emerald-300 border border-emerald-400/30 font-normal">
                    <Radio className="w-3 h-3 animate-pulse" />
                    实时直播中
                  </span>
                )}
              </div>
              <div className="text-[11px] text-stone-300 font-mono truncate">
                {livePreviewModal.outDir}
              </div>
            </div>

            <div className="flex items-center gap-2 shrink-0">
              <div className="flex rounded-lg bg-white/10 p-0.5 text-xs">
                <button
                  onClick={() => setLiveTab('live')}
                  className={`px-3 py-1 rounded-md transition-colors ${
                    liveTab === 'live' ? 'bg-amber-600 text-white font-medium' : 'text-stone-300 hover:text-white'
                  }`}
                >
                  实时画布
                </button>
                <button
                  onClick={() => {
                    setLiveTab('frames')
                    libraryApi
                      .daemonFrames(livePreviewModal.pid, livePreviewModal.sessionId)
                      .then((res) => {
                        const list = res?.frames || []
                        setDaemonFramesList(list)
                        setDaemonFrameIdx(Math.max(0, list.length - 1))
                      })
                      .catch(() => {})
                  }}
                  className={`px-3 py-1 rounded-md transition-colors ${
                    liveTab === 'frames' ? 'bg-amber-600 text-white font-medium' : 'text-stone-300 hover:text-white'
                  }`}
                >
                  过程帧回放 ({daemonFramesList.length})
                </button>
              </div>

              {liveTab === 'live' && (
                <button
                  onClick={() => setLivePaused((p) => !p)}
                  className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-white/10 hover:bg-white/20 text-xs text-white"
                >
                  {livePaused ? <Play className="w-3.5 h-3.5" /> : <Pause className="w-3.5 h-3.5" />}
                  {livePaused ? '继续直播' : '暂停'}
                </button>
              )}

              <button
                onClick={() => setLivePreviewModal(null)}
                className="p-1.5 rounded-lg bg-white/10 hover:bg-white/20 text-white"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
          </div>

          <div
            className="flex-1 min-h-0 flex items-center justify-center p-4 md:p-8"
            onClick={(e) => e.stopPropagation()}
          >
            {liveTab === 'live' ? (
              <LiveStreamImg
                src={libraryApi.daemonPreviewUrl(livePreviewModal.pid, livePreviewModal.sessionId, liveTick)}
                alt={livePreviewModal.sessionId}
                className="max-w-full max-h-full object-contain rounded shadow-2xl"
              />
            ) : daemonFramesList.length === 0 ? (
              <div className="text-sm text-stone-400">暂无已落盘的过程图片（画师当前笔触在实时画布中可见）。</div>
            ) : (
              <img
                src={libraryApi.daemonFrameUrl(
                  livePreviewModal.pid,
                  livePreviewModal.sessionId,
                  daemonFramesList[Math.min(daemonFrameIdx, daemonFramesList.length - 1)]?.rel || '',
                  daemonFramesList[Math.min(daemonFrameIdx, daemonFramesList.length - 1)]?.mtime || 0
                )}
                alt="过程帧"
                className="max-w-full max-h-full object-contain rounded shadow-2xl"
              />
            )}
          </div>

          {liveTab === 'frames' && daemonFramesList.length > 0 && (
            <div
              className="px-5 py-3 border-t border-white/10 flex flex-wrap items-center gap-3 text-white text-xs"
              onClick={(e) => e.stopPropagation()}
            >
              <button
                onClick={() => setDaemonFrameIdx((i) => Math.max(0, i - 1))}
                disabled={daemonFrameIdx <= 0}
                className="p-1.5 rounded bg-white/10 hover:bg-white/20 disabled:opacity-40"
              >
                <ChevronLeft className="w-4 h-4" />
              </button>
              <button
                onClick={() => setDaemonPlaying((p) => !p)}
                className="inline-flex items-center gap-1 px-3 py-1.5 rounded bg-amber-600 hover:bg-amber-700 font-medium"
              >
                {daemonPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
                {daemonPlaying ? '暂停' : '播放过程'}
              </button>
              <button
                onClick={() => setDaemonFrameIdx((i) => Math.min(daemonFramesList.length - 1, i + 1))}
                disabled={daemonFrameIdx >= daemonFramesList.length - 1}
                className="p-1.5 rounded bg-white/10 hover:bg-white/20 disabled:opacity-40"
              >
                <ChevronRight className="w-4 h-4" />
              </button>
              <input
                type="range"
                min={0}
                max={Math.max(0, daemonFramesList.length - 1)}
                value={daemonFrameIdx}
                onChange={(e) => {
                  setDaemonPlaying(false)
                  setDaemonFrameIdx(Number(e.target.value))
                }}
                className="flex-1 min-w-40 accent-amber-500"
              />
              <span className="font-mono text-stone-300">
                {daemonFrameIdx + 1} / {daemonFramesList.length} ·{' '}
                {daemonFramesList[Math.min(daemonFrameIdx, daemonFramesList.length - 1)]?.rel}
              </span>
            </div>
          )}
        </div>
      )}
    </div>
  )
}
