import React, { useEffect, useMemo, useState } from 'react'
import JSZip from 'jszip'
import { BarChart2, Download, FileJson2, RefreshCw, Search, Trash2 } from 'lucide-react'
import { BACKEND } from '../config'
import { tableToCsv, type SavedAnalysisTable } from '../utils/analysisResultCsv'
import './AnalysisResultsPage.css'

/** The persistent, method-independent schema-v1 analysis-result API. */
type ResultSummary = {
  id: string
  title: string
  schemaVersion: number
  createdAt: string
  source: { datasetId?: string; datasetFingerprint?: string; rowCount?: number } | null
  producer: { kind: string; id?: string; jobId?: string } | null
  tableSummaries: Array<{ id: string; title: string; rowCount: number; columnCount: number }>
}
type ResultDetail = ResultSummary & {
  metadata: Record<string, unknown>
  parameters: Record<string, unknown>
  tables: SavedAnalysisTable[]
}

const PAGE_SIZE = 100
const PREVIEW_PAGE_SIZE = 25

function filename(value: string) {
  return (value.replace(/[^a-zA-Z0-9_.-]+/g, '_').replace(/^\.+/, '').slice(0, 75) || 'analysis_result')
}

function dateLabel(value: string): string {
  const date = new Date(value)
  return Number.isNaN(date.valueOf()) ? value : date.toLocaleString()
}

function downloadBlob(blob: Blob, name: string) {
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = name
  document.body.appendChild(link)
  link.click()
  link.remove()
  window.setTimeout(() => URL.revokeObjectURL(url), 2000)
}

function formatCell(cell: string | number | boolean | null) {
  if (cell === null) return '—'
  return String(cell)
}

export default function AnalysisResultsPage({
  onOpenPlot,
  onCountChange,
}: {
  onOpenPlot: (resultId: string, tableId: string) => void
  onCountChange?: (count: number) => void
}) {
  const [items, setItems] = useState<ResultSummary[]>([])
  const [total, setTotal] = useState(0)
  const [offset, setOffset] = useState(0)
  const [refreshKey, setRefreshKey] = useState(0)
  const [listLoading, setListLoading] = useState(true)
  const [listError, setListError] = useState('')
  const [selectedId, setSelectedId] = useState('')
  const [detail, setDetail] = useState<ResultDetail | null>(null)
  const [detailLoading, setDetailLoading] = useState(false)
  const [detailError, setDetailError] = useState('')
  const [tableId, setTableId] = useState('')
  const [rowPage, setRowPage] = useState(0)
  const [query, setQuery] = useState('')
  const [busy, setBusy] = useState(false)
  const [actionError, setActionError] = useState('')

  useEffect(() => {
    const abort = new AbortController()
    setListLoading(true)
    setListError('')
    fetch(`${BACKEND}/analysis-results?limit=${PAGE_SIZE}&offset=${offset}`, { signal: abort.signal })
      .then(async response => {
        if (!response.ok) throw new Error(`Failed to list analysis results (HTTP ${response.status})`)
        return response.json() as Promise<{ total: number; items: ResultSummary[] }>
      })
      .then(data => {
        if (abort.signal.aborted) return
        const summaries = Array.isArray(data.items) ? data.items : []
        const count = Number.isInteger(data.total) ? data.total : summaries.length
        setItems(summaries)
        setTotal(count)
        onCountChange?.(count)
        setSelectedId(previous => summaries.some(item => item.id === previous) ? previous : summaries[0]?.id ?? '')
        if (count === 0) setDetail(null)
      })
      .catch(error => { if (!abort.signal.aborted) setListError(String(error?.message || error)) })
      .finally(() => { if (!abort.signal.aborted) setListLoading(false) })
    return () => abort.abort()
  }, [offset, refreshKey, onCountChange])

  useEffect(() => {
    if (!selectedId) { setDetail(null); return }
    const abort = new AbortController()
    setDetail(null)
    setDetailLoading(true)
    setDetailError('')
    setRowPage(0)
    fetch(`${BACKEND}/analysis-results/${encodeURIComponent(selectedId)}`, { signal: abort.signal })
      .then(async response => {
        if (!response.ok) throw new Error(`Failed to load analysis result (HTTP ${response.status})`)
        return response.json() as Promise<ResultDetail>
      })
      .then(data => {
        if (abort.signal.aborted) return
        setDetail(data)
        setTableId(previous => data.tables.some(table => table.id === previous) ? previous : data.tables[0]?.id ?? '')
      })
      .catch(error => { if (!abort.signal.aborted) setDetailError(String(error?.message || error)) })
      .finally(() => { if (!abort.signal.aborted) setDetailLoading(false) })
    return () => abort.abort()
  }, [selectedId, refreshKey])

  const visibleItems = useMemo(() => {
    const text = query.trim().toLowerCase()
    return text ? items.filter(item =>
      [item.title, item.id, item.source?.datasetId, item.producer?.id, item.producer?.kind]
        .some(value => String(value || '').toLowerCase().includes(text))
    ) : items
  }, [items, query])

  const table = detail?.tables.find(t => t.id === tableId) ?? null
  const pageCount = table ? Math.max(1, Math.ceil(table.rows.length / PREVIEW_PAGE_SIZE)) : 1
  const previewRows = table?.rows.slice(rowPage * PREVIEW_PAGE_SIZE, (rowPage + 1) * PREVIEW_PAGE_SIZE) ?? []

  const downloadJson = () => {
    if (!detail) return
    downloadBlob(new Blob([JSON.stringify(detail, null, 2) + '\n'], { type: 'application/json;charset=utf-8' }), `${filename(detail.title)}_${detail.id.slice(0, 8)}.json`)
  }
  const downloadCsv = () => {
    if (!detail || !table) return
    downloadBlob(new Blob([tableToCsv(table)], { type: 'text/csv;charset=utf-8' }), `${filename(detail.title)}_${filename(table.id)}.csv`)
  }
  const downloadZip = async () => {
    if (!detail || busy) return
    setBusy(true)
    setActionError('')
    try {
      const zip = new JSZip()
      zip.file('analysis_result.json', JSON.stringify(detail, null, 2) + '\n')
      for (const item of detail.tables) zip.file(`tables/${filename(item.id)}.csv`, tableToCsv(item))
      const blob = await zip.generateAsync({ type: 'blob', compression: 'DEFLATE' })
      downloadBlob(blob, `${filename(detail.title)}_${detail.id.slice(0, 8)}.zip`)
    } catch (error: any) {
      setActionError(`Could not create ZIP: ${error?.message || error}`)
    } finally { setBusy(false) }
  }
  const deleteResult = async () => {
    if (!detail || busy) return
    if (!window.confirm(`Permanently delete "${detail.title}"?\n\nThis removes the stored result and all its tables. It cannot be undone.`)) return
    setBusy(true)
    setActionError('')
    try {
      const response = await fetch(`${BACKEND}/analysis-results/${encodeURIComponent(detail.id)}`, { method: 'DELETE' })
      if (!response.ok) throw new Error(`Delete failed (HTTP ${response.status})`)
      setSelectedId('')
      setDetail(null)
      setRefreshKey(current => current + 1)
      window.dispatchEvent(new Event('analysis-results-changed'))
    } catch (error: any) {
      setActionError(String(error?.message || error))
    } finally { setBusy(false) }
  }

  return <section className="analysis-library">
    <div className="analysis-library-heading">
      <div>
        <h2>Saved analysis results <span className="analysis-library-count">{total}</span></h2>
        <p className="legend">Results from plug-ins, imports and other analyses. Available independently of the loaded molecular dataset.</p>
      </div>
      <button className="btn-action" onClick={() => setRefreshKey(v => v + 1)} disabled={listLoading}><RefreshCw size={14} /> Refresh</button>
    </div>
    {listError && <div className="analysis-library-error" role="alert">{listError}</div>}
    {actionError && <div className="analysis-library-error" role="alert">{actionError}</div>}
    <div className="analysis-library-grid">
      <aside className="card analysis-library-list" aria-label="Saved analysis results">
        <div className="analysis-library-search"><Search size={15} /><input aria-label="Search saved results" placeholder="Search title, dataset, plugin…" value={query} onChange={e => setQuery(e.target.value)} /></div>
        {listLoading ? <p className="legend">Loading results…</p> : total === 0 ? <p className="legend">No saved analysis results yet. Run a plug-in that produces analysis tables or import existing results.</p> : visibleItems.length === 0 ? <p className="legend">No matching results on this page.</p> : (
          <div className="analysis-library-items">{visibleItems.map(item => <button key={item.id} type="button" className={`analysis-library-item${selectedId === item.id ? ' active' : ''}`} onClick={() => setSelectedId(item.id)}>
            <strong>{item.title}</strong>
            <small>{dateLabel(item.createdAt)} · {item.tableSummaries.length} table{item.tableSummaries.length === 1 ? '' : 's'}</small>
            <small>{item.source?.datasetId || 'Unspecified dataset'} · {item.producer?.id || item.producer?.kind || 'Unknown producer'}</small>
          </button>)}</div>
        )}
        {total > PAGE_SIZE && <div className="analysis-library-pagination">
          <button disabled={offset === 0} onClick={() => setOffset(v => Math.max(0, v - PAGE_SIZE))}>Previous</button>
          <span>{offset + 1}–{Math.min(offset + PAGE_SIZE, total)} of {total}</span>
          <button disabled={offset + PAGE_SIZE >= total} onClick={() => setOffset(v => v + PAGE_SIZE)}>Next</button>
        </div>}
      </aside>

      <div className="card analysis-library-detail">
        {detailLoading ? <p className="legend">Loading result tables…</p> : detailError ? <div className="analysis-library-error" role="alert">{detailError}</div> : !detail ? <div className="analysis-library-empty">Select a saved result to inspect its data and download it.</div> : <>
          <div className="analysis-library-detail-heading"><div><h3>{detail.title}</h3><p className="legend">Saved {dateLabel(detail.createdAt)} · Result ID <code>{detail.id}</code></p></div></div>
          <dl className="analysis-library-meta">
            <div><dt>Source dataset</dt><dd>{detail.source?.datasetId || 'Not specified'}</dd></div>
            <div><dt>Source rows</dt><dd>{detail.source?.rowCount?.toLocaleString() ?? 'Not specified'}</dd></div>
            <div><dt>Producer</dt><dd>{[detail.producer?.kind, detail.producer?.id].filter(Boolean).join(' · ') || 'Not specified'}</dd></div>
            <div><dt>Tables</dt><dd>{detail.tables.length}</dd></div>
            {detail.producer?.jobId && <div><dt>Job ID</dt><dd><code>{detail.producer.jobId}</code></dd></div>}
            {detail.source?.datasetFingerprint && <div><dt>Dataset fingerprint</dt><dd title={detail.source.datasetFingerprint}><code>{detail.source.datasetFingerprint}</code></dd></div>}
          </dl>
          <div className="analysis-library-actions">
            <button className="btn-action" onClick={downloadJson} title="Complete result, metadata, parameters, and all rows"><FileJson2 size={15} /> Download JSON</button>
            <button className="btn-action" onClick={downloadZip} disabled={busy} title="All result tables as CSV plus an original JSON copy"><Download size={15} /> {busy ? 'Preparing…' : 'Download all tables (ZIP)'}</button>
            <button className="btn-danger analysis-library-delete" disabled={busy} onClick={deleteResult}><Trash2 size={14} /> Delete result</button>
          </div>
          {(Object.keys(detail.parameters || {}).length > 0 || Object.keys(detail.metadata || {}).length > 0) && <details className="analysis-library-parameters"><summary>Parameters and metadata</summary><pre>{JSON.stringify({ parameters: detail.parameters, metadata: detail.metadata }, null, 2)}</pre></details>}
          <div className="analysis-library-table-head"><h4>Numerical tables</h4><span className="legend">Preview: {PREVIEW_PAGE_SIZE} rows per page · Downloads include all rows</span></div>
          <div className="analysis-library-table-tabs" role="group" aria-label="Result tables">{detail.tables.map(item => <button key={item.id} type="button" className={item.id === tableId ? 'active' : ''} onClick={() => { setTableId(item.id); setRowPage(0) }}>{item.title} <small>({item.rows.length})</small></button>)}</div>
          {table && <>
            <div className="analysis-library-table-summary"><span>{table.rows.length.toLocaleString()} rows × {table.columns.length} columns</span><div>
              <button className="btn-action" onClick={() => onOpenPlot(detail.id, table.id)}><BarChart2 size={14} /> Plot this table</button>
              <button className="btn-action" onClick={downloadCsv}><Download size={14} /> Download table CSV</button>
            </div></div>
            <div className="analysis-library-table-scroll" role="region" aria-label={`Preview of ${table.title}`} tabIndex={0}>
              <table><thead><tr><th scope="col">#</th>{table.columns.map(col => <th key={col.name} scope="col" title={`${col.type}${col.unit ? ` · ${col.unit}` : ''}`}>{col.label || col.name}{col.unit ? ` (${col.unit})` : ''}</th>)}</tr></thead><tbody>{previewRows.map((row, index) => <tr key={rowPage * PREVIEW_PAGE_SIZE + index}><td>{rowPage * PREVIEW_PAGE_SIZE + index + 1}</td>{row.map((cell, i) => <td key={i} title={formatCell(cell)}>{formatCell(cell)}</td>)}</tr>)}</tbody></table>
            </div>
            {table.rows.length > PREVIEW_PAGE_SIZE && <div className="analysis-library-pagination"><button onClick={() => setRowPage(v => Math.max(0, v - 1))} disabled={rowPage === 0}>Previous rows</button><span>Page {rowPage + 1} / {pageCount}</span><button onClick={() => setRowPage(v => Math.min(pageCount - 1, v + 1))} disabled={rowPage + 1 >= pageCount}>Next rows</button></div>}
          </>}
        </>}
      </div>
    </div>
  </section>
}
