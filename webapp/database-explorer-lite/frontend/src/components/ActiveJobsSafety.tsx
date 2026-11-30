import { useCallback, useEffect, useRef, useState } from 'react'
import { BACKEND } from '../config'

type ActiveJob = {
  jobId: string
  kind: 'analysis' | 'plugin'
  status: 'queued' | 'running'
  toolName: string
}

type JobResponse = { jobs?: Array<{jobId: string; status: string; toolName?: string}> }

/** Always-mounted control: active jobs remain discoverable across workspaces and reloads. */
export default function ActiveJobsSafety() {
  const [jobs, setJobs] = useState<ActiveJob[]>([])
  const [error, setError] = useState('')
  const [busyIds, setBusyIds] = useState<string[]>([])
  const jobsRef = useRef<ActiveJob[]>([])

  const refresh = useCallback(async () => {
    try {
      const responses = await Promise.all([
        fetch(`${BACKEND}/analysis-tools/jobs/active`, { cache: 'no-store' }),
        fetch(`${BACKEND}/tools/jobs/active`, { cache: 'no-store' }),
      ])
      if (!responses.every(response => response.ok)) throw new Error('Cannot load active jobs')
      const [analysis, plugins] = (await Promise.all(responses.map(response => response.json()))) as JobResponse[]
      const normalize = (data: JobResponse, kind: ActiveJob['kind']): ActiveJob[] =>
        (data.jobs || []).filter(job => job.status === 'queued' || job.status === 'running').map(job => ({
          jobId: job.jobId,
          kind,
          status: job.status as ActiveJob['status'],
          toolName: job.toolName || (kind === 'plugin' ? 'Plug-in tool' : 'Analysis tool'),
        }))
      const next = [...normalize(analysis, 'analysis'), ...normalize(plugins, 'plugin')]
      jobsRef.current = next
      setJobs(next)
      setError('')
    } catch {
      // Do not clear the last known active jobs if the backend is temporarily unreachable.
      // In particular, preserve the browser-close warning when a connection drops.
      setError('Unable to check running jobs. Check the backend connection.')
    }
  }, [])

  useEffect(() => {
    void refresh()
    const interval = window.setInterval(() => void refresh(), 3000)
    const onFocus = () => void refresh()
    window.addEventListener('focus', onFocus)
    return () => { window.clearInterval(interval); window.removeEventListener('focus', onFocus) }
  }, [refresh])

  useEffect(() => {
    const beforeUnload = (event: BeforeUnloadEvent) => {
      if (!jobsRef.current.length) return
      // Browser controls the confirmation text. This is a warning, NOT a cancellation.
      event.preventDefault()
      event.returnValue = ''
    }
    window.addEventListener('beforeunload', beforeUnload)
    return () => window.removeEventListener('beforeunload', beforeUnload)
  }, [])

  const cancel = async (job: ActiveJob) => {
    if (!window.confirm(`Cancel ${job.toolName} (${job.status})?`)) return
    setBusyIds(current => [...current, job.jobId])
    try {
      const endpoint = job.kind === 'plugin' ? 'tools' : 'analysis-tools'
      const response = await fetch(`${BACKEND}/${endpoint}/jobs/${encodeURIComponent(job.jobId)}`, { method: 'DELETE' })
      if (!response.ok) throw new Error(`Cancellation failed (HTTP ${response.status})`)
      window.dispatchEvent(new CustomEvent('amc-job-cancelled', { detail: { jobId: job.jobId, kind: job.kind } }))
      await refresh()
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Could not cancel job')
    } finally {
      setBusyIds(current => current.filter(id => id !== job.jobId))
    }
  }

  if (!jobs.length && !error) return null
  return (
    <section className="notice" aria-label="Active calculations" style={{ display: 'block', marginBottom: 8 }}>
      {jobs.length > 0 && (
        <>
          <strong>{jobs.length} active calculation{jobs.length === 1 ? '' : 's'}</strong>
          <span style={{ marginLeft: 8 }}>Closing or reloading this tab will interrupt browser-controlled workflow sequencing, but backend jobs may continue. Cancel them here before leaving if you want them to stop.</span>
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', marginTop: 8 }}>
            {jobs.map(job => (
              <span key={`${job.kind}-${job.jobId}`} style={{ display: 'inline-flex', alignItems: 'center', gap: 8, padding: '4px 8px', border: '1px solid var(--border)', borderRadius: 6 }}>
                <span>{job.toolName} · {job.status} ({job.kind})</span>
                <button type="button" className="btn" onClick={() => void cancel(job)} disabled={busyIds.includes(job.jobId)}>
                  {busyIds.includes(job.jobId) ? 'Stopping…' : 'Cancel job'}
                </button>
              </span>
            ))}
          </div>
        </>
      )}
      {error && <div role="alert" style={{ marginTop: 4 }}>{error}</div>}
    </section>
  )
}
