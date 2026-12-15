export async function fetchJSON(url, body) {
  const opts = body !== undefined
    ? {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-Studio': '1' },
        body: JSON.stringify(body),
      }
    : {}
  const res = await fetch(url, opts)
  const data = await res.json().catch(() => ({}))
  if (!res.ok) {
    throw new Error(typeof data.detail === 'string' ? data.detail : `请求失败 (${res.status})`)
  }
  return data
}

export const rdApi = {
  get: () => fetchJSON('/rd'),
  post: (body) => fetchJSON('/rd', body),
  agentNext: (actor) => fetchJSON(`/rd/agent/next?actor=${encodeURIComponent(actor)}`),
  agentClaim: (body) => fetchJSON('/rd/agent/claim', body),
  agentDispatch: (body) => fetchJSON('/rd/agent/dispatch', body),
}

export const agentsApi = {
  list: () => fetchJSON('/agents'),
  getDraft: (thread) => fetchJSON('/draft?thread=' + encodeURIComponent(thread)),
  saveDraft: (thread, text) => fetchJSON('/draft', { thread, text }),
}

export const filesApi = {
  list: () => fetchJSON('/files'),
  openOil: () => fetchJSON('/references/open-oil'),
  fileUrl: (path, mode = 'view', t = 0) =>
    `/file?path=${encodeURIComponent(path)}&mode=${mode}&t=${t}`,
}

export const libraryApi = {
  list: () => fetchJSON('/library'),
  work: (key) => fetchJSON(`/library/work/${encodeURIComponent(key)}`),
  setCover: (key, name) => fetchJSON(`/library/work/${encodeURIComponent(key)}/cover`, { name }),
  verify: (key) => fetchJSON(`/library/work/${encodeURIComponent(key)}/verify`, {}),
  playerFrame: (token, index) => fetchJSON(`/library/player/${encodeURIComponent(token)}/${index}`),
  closePlayer: (token) => fetchJSON(`/library/player/${encodeURIComponent(token)}/close`, {}),
  saveModel: (body) => fetchJSON('/library/model', body),
  runJob: (body) => fetchJSON('/library/jobs', body),
  getJob: (key) => fetchJSON(`/library/jobs/${encodeURIComponent(key)}`),
  archives: () => fetchJSON('/library/archives'),
  archiveReport: (relPath) =>
    fetchJSON('/library/archive-report/' + relPath.split('/').map(encodeURIComponent).join('/')),
  smartArchive: (dryRun = false, minAgeHours = 1.0) =>
    fetchJSON(`/library/smart-archive?dry_run=${dryRun ? 'true' : 'false'}&min_age_hours=${minAgeHours}`, {}),
  daemons: () => fetchJSON('/library/daemons'),
  daemonPreviewUrl: (pid, sessionId, t = 0) =>
    `/library/daemon-preview?pid=${pid}&session_id=${encodeURIComponent(sessionId)}&t=${t}`,
  daemonFrames: (pid, sessionId) =>
    fetchJSON(`/library/daemon-frames?pid=${pid}&session_id=${encodeURIComponent(sessionId)}`),
  daemonFrameUrl: (pid, sessionId, rel, t = 0) =>
    `/library/daemon-frame-file?pid=${pid}&session_id=${encodeURIComponent(sessionId)}&rel=${encodeURIComponent(rel)}&t=${t}`,
  killDaemon: (pid) => fetchJSON(`/library/daemons/${pid}/kill`, {}),
  killIdleDaemons: () => fetchJSON('/library/daemons/kill-idle', {}),
}
