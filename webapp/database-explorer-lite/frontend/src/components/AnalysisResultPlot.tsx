import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Download, RefreshCw, Plus, Trash2 } from 'lucide-react'
import { BACKEND } from '../config'
import './AnalysisResultPlot.css'

/** Generic schema-v1 result contract (no scientific-method-specific fields). */
type Value = string | number | boolean | null
export type AnalysisTable = {
  id: string
  title: string
  columns: Array<{ name: string; type: 'number' | 'integer' | 'string' | 'boolean'; label?: string; unit?: string }>
  rows: Value[][]
}
type AnalysisSummary = {
  id: string
  title: string
  createdAt: string
  source?: { datasetId?: string; datasetFingerprint?: string; rowCount?: number } | null
  tableSummaries: Array<{ id: string; title: string; rowCount: number }>
}
type AnalysisDetail = AnalysisSummary & { tables: AnalysisTable[] }
type AxisSeries = { id: string; x: string; y: string }
export type FullDataPlotKind = 'scatter-full' | 'hist-full'

const PLOT_COLORS = ['#38bdf8', '#fbbf24', '#34d399', '#c084fc', '#fb7185', '#7dd3fc', '#f472b6']
const WIDTH = 900
const HEIGHT = 410
const LEFT = 82
const RIGHT = 28
const TOP = 26
const BOTTOM = 67
const PLOT_WIDTH = WIDTH - LEFT - RIGHT
const PLOT_HEIGHT = HEIGHT - TOP - BOTTOM
const MAX_RENDER_POINTS = 6000

function finiteNumber(v: Value): number | null {
  return typeof v === 'number' && Number.isFinite(v) ? v : null
}
function fmt(v: number): string {
  if (!Number.isFinite(v)) return ''
  return (Math.abs(v) > 0 && Math.abs(v) < 0.001) || Math.abs(v) >= 10000 ? v.toExponential(2) : Number(v.toPrecision(4)).toString()
}
function domain(values: number[], includeZero = false): [number, number] {
  let min = Infinity, max = -Infinity
  for (const value of values) { if (value < min) min = value; if (value > max) max = value }
  if (!Number.isFinite(min) || !Number.isFinite(max)) return [0, 1]
  const lo = includeZero ? Math.min(min, 0) : min
  const hi = includeZero ? Math.max(max, 0) : max
  const pad = Math.max((hi - lo) * 0.07, 1e-8)
  return [lo - (includeZero ? 0 : pad), hi + pad]
}
function labelFor(table: AnalysisTable, name: string): string {
  const col = table.columns.find(c => c.name === name)
  return (col?.label || name) + (col?.unit ? ` (${col.unit})` : '')
}
function closestInitialSeries(table: AnalysisTable): AxisSeries[] {
  const numeric = table.columns.filter(c => c.type === 'number' || c.type === 'integer')
  if (numeric.length < 2) return []
  return [{ id: 's0', x: numeric[0].name, y: numeric[1].name }]
}

/** Axis/series are user selections, so these plotters can render ANY schema-v1 numerical tables. */
function ScatterChart({ table, series, diagonal }: { table: AnalysisTable; series: AxisSeries[]; diagonal: boolean }) {
  const columnIndices = new Map(table.columns.map((col, index) => [col.name, index]))
  const plots = series.map((s, idx) => {
    const xi = columnIndices.get(s.x) ?? -1
    const yi = columnIndices.get(s.y) ?? -1
    const points = xi < 0 || yi < 0 ? [] : table.rows.flatMap(row => {
      const x = finiteNumber(row[xi]); const y = finiteNumber(row[yi])
      return x === null || y === null ? [] : [{ x, y }]
    })
    // Deterministic thinning only for very large tables; all original rows remain stored.
    const step = Math.max(1, Math.ceil(points.length / MAX_RENDER_POINTS))
    return { ...s, color: PLOT_COLORS[idx % PLOT_COLORS.length], points: points.filter((_, i) => i % step === 0), total: points.length }
  })
  const validPlots = plots.filter(p => p.total > 0)
  if (!validPlots.length) return <div className="full-data-empty">Select numeric X and Y columns with finite values.</div>
  const allX = validPlots.flatMap(p => p.points.map(q => q.x))
  const allY = validPlots.flatMap(p => p.points.map(q => q.y))
  const [xLo, xHi] = domain(diagonal ? [...allX, ...allY] : allX)
  const [yLo, yHi] = domain(diagonal ? [...allX, ...allY] : allY)
  const px = (x: number) => LEFT + ((x - xLo) / (xHi - xLo)) * PLOT_WIDTH
  const py = (y: number) => TOP + (1 - (y - yLo) / (yHi - yLo)) * PLOT_HEIGHT
  const tickX = Array.from({ length: 5 }, (_, i) => xLo + (xHi - xLo) * (i / 4))
  const tickY = Array.from({ length: 5 }, (_, i) => yLo + (yHi - yLo) * (i / 4))
  const referenceStart = Math.max(xLo, yLo)
  const referenceEnd = Math.min(xHi, yHi)
  return <svg className="full-data-chart" viewBox={`0 0 ${WIDTH} ${HEIGHT}`} role="img" aria-label={`Scatter chart of ${table.title}`} xmlns="http://www.w3.org/2000/svg">
    <rect width={WIDTH} height={HEIGHT} fill="#10141d" />
    {tickX.map((t, i) => <g key={`x${i}`}><line x1={px(t)} x2={px(t)} y1={TOP} y2={TOP + PLOT_HEIGHT} stroke="#263349" strokeWidth="1" /><text x={px(t)} y={TOP + PLOT_HEIGHT + 24} textAnchor="middle" fill="#aabed2" fontSize="13">{fmt(t)}</text></g>)}
    {tickY.map((t, i) => <g key={`y${i}`}><line x1={LEFT} x2={LEFT + PLOT_WIDTH} y1={py(t)} y2={py(t)} stroke="#263349" strokeWidth="1" /><text x={LEFT - 10} y={py(t) + 4} textAnchor="end" fill="#aabed2" fontSize="13">{fmt(t)}</text></g>)}
    {diagonal && referenceEnd >= referenceStart && <line x1={px(referenceStart)} y1={py(referenceStart)} x2={px(referenceEnd)} y2={py(referenceEnd)} stroke="#94a3b8" strokeWidth="2" strokeDasharray="8 6" />}
    {validPlots.map(p => <g key={p.id} fill={p.color} opacity="0.72">{p.points.map((q, i) => <circle key={i} cx={px(q.x)} cy={py(q.y)} r="3.4"><title>{`${p.x}: ${fmt(q.x)}; ${p.y}: ${fmt(q.y)}`}</title></circle>)}</g>)}
    <line x1={LEFT} y1={TOP + PLOT_HEIGHT} x2={LEFT + PLOT_WIDTH} y2={TOP + PLOT_HEIGHT} stroke="#8095aa" />
    <line x1={LEFT} y1={TOP} x2={LEFT} y2={TOP + PLOT_HEIGHT} stroke="#8095aa" />
    <text x={LEFT + PLOT_WIDTH / 2} y={HEIGHT - 16} textAnchor="middle" fill="#dce8f5" fontSize="15">{validPlots.length === 1 ? labelFor(table, validPlots[0].x) : 'X value'}</text>
    <text x="20" y={TOP + PLOT_HEIGHT / 2} textAnchor="middle" fill="#dce8f5" fontSize="15" transform={`rotate(-90 20 ${TOP + PLOT_HEIGHT / 2})`}>{validPlots.length === 1 ? labelFor(table, validPlots[0].y) : 'Y value'}</text>
    <g transform={`translate(${LEFT + 14} ${TOP + 10})`}>{validPlots.map((p, i) => <g key={p.id} transform={`translate(0 ${i * 21})`}><circle cx="5" cy="-4" r="5" fill={p.color} /><text x="19" fill="#e0eaf5" fontSize="13">{`${p.y} vs ${p.x}`}</text></g>)}{diagonal && <g transform={`translate(0 ${validPlots.length * 21})`}><line x1="0" x2="14" y1="-4" y2="-4" stroke="#94a3b8" strokeDasharray="4 3" /><text x="19" fill="#e0eaf5" fontSize="13">y = x</text></g>}</g>
  </svg>
}

function HistogramChart({ table, category, values, mode, bins }: { table: AnalysisTable; category: string; values: string[]; mode: 'grouped' | 'frequency'; bins: number }) {
  const nameToIndex = new Map(table.columns.map((c, i) => [c.name, i]))
  const cols = values.map(name => ({ name, index: nameToIndex.get(name) ?? -1 })).filter(v => v.index >= 0)
  if (!cols.length) return <div className="full-data-empty">Select one or more numeric series.</div>
  let groups: Array<{ label: string; vals: number[] }> = []
  let legend = cols.map(x => x.name)
  let valueLabel = 'Value'
  if (mode === 'frequency') {
    const valuesList = table.rows.map(row => finiteNumber(row[cols[0].index])).filter((v): v is number => v !== null)
    if (valuesList.length) {
      let mn = Infinity, mx = -Infinity
      for (const value of valuesList) { if (value < mn) mn = value; if (value > mx) mx = value }
      const step = mx === mn ? 1 : (mx - mn) / bins
      const counts = Array.from({ length: bins }, () => 0)
      for (const v of valuesList) counts[Math.min(bins - 1, Math.floor((v - mn) / step))]++
      groups = counts.map((count, i) => ({ label: `${fmt(mn + i * step)}`, vals: [count] }))
    }
    legend = [cols[0].name]
    valueLabel = 'Frequency'
  } else {
    const ci = nameToIndex.get(category) ?? -1
    if (ci >= 0) {
      groups = table.rows.slice(0, 80).map((row, i) => ({
        label: row[ci] === null ? `(missing ${i + 1})` : String(row[ci]),
        vals: cols.map(col => finiteNumber(row[col.index]) ?? 0),
      }))
    }
  }
  if (!groups.length) return <div className="full-data-empty">This table has no values for the selected configuration.</div>
  const nSeries = mode === 'frequency' ? 1 : cols.length
  const maxY = Math.max(1e-12, ...groups.flatMap(g => g.vals.map(n => Math.max(0, n))))
  const minY = Math.min(0, ...groups.flatMap(g => g.vals))
  const yTop = maxY + 0.08 * (maxY - minY)
  const py = (v: number) => TOP + (1 - (v - minY) / (yTop - minY)) * PLOT_HEIGHT
  const barSlot = PLOT_WIDTH / groups.length
  const groupWidth = Math.max(1, barSlot * 0.78)
  const barWidth = Math.max(0.8, groupWidth / nSeries)
  const ticks = Array.from({ length: 5 }, (_, i) => minY + (yTop - minY) * i / 4)
  const stepLabel = Math.ceil(groups.length / 12)
  return <svg className="full-data-chart" viewBox={`0 0 ${WIDTH} ${HEIGHT}`} role="img" aria-label={`${mode === 'grouped' ? 'Grouped bar' : 'Histogram'} chart of ${table.title}`} xmlns="http://www.w3.org/2000/svg">
    <rect width={WIDTH} height={HEIGHT} fill="#10141d" />
    {ticks.map((t, i) => <g key={i}><line x1={LEFT} x2={LEFT + PLOT_WIDTH} y1={py(t)} y2={py(t)} stroke="#263349" /><text x={LEFT - 10} y={py(t) + 4} textAnchor="end" fill="#aabed2" fontSize="13">{fmt(t)}</text></g>)}
    {groups.map((g, gi) => <g key={gi}>{g.vals.map((v, si) => {
      const x = LEFT + gi * barSlot + (barSlot - groupWidth) / 2 + si * barWidth
      const top = py(Math.max(0, v)), bottom = py(Math.min(0, v))
      return <rect key={si} x={x} y={top} width={Math.max(0.75, barWidth - 1.2)} height={Math.max(0.5, bottom - top)} fill={PLOT_COLORS[si % PLOT_COLORS.length]} opacity="0.87"><title>{`${g.label}: ${legend[si]} = ${fmt(v)}`}</title></rect>
    })}{gi % stepLabel === 0 && <text x={LEFT + (gi + .5) * barSlot} y={TOP + PLOT_HEIGHT + 20} textAnchor="middle" fill="#aabed2" fontSize="11">{g.label.length > 13 ? `${g.label.slice(0, 12)}…` : g.label}</text>}</g>)}
    <line x1={LEFT} y1={py(0)} x2={LEFT + PLOT_WIDTH} y2={py(0)} stroke="#8095aa" />
    <text x={LEFT + PLOT_WIDTH / 2} y={HEIGHT - 17} textAnchor="middle" fill="#dce8f5" fontSize="15">{mode === 'frequency' ? labelFor(table, cols[0].name) : labelFor(table, category)}</text>
    <text x="20" y={TOP + PLOT_HEIGHT / 2} textAnchor="middle" transform={`rotate(-90 20 ${TOP + PLOT_HEIGHT / 2})`} fill="#dce8f5" fontSize="15">{valueLabel}</text>
    <g transform={`translate(${LEFT + 14} ${TOP + 10})`}>{legend.map((name, i) => <g key={name} transform={`translate(0 ${i * 21})`}><rect width="12" height="10" fill={PLOT_COLORS[i % PLOT_COLORS.length]} /><text x="20" y="10" fill="#e0eaf5" fontSize="13">{name}</text></g>)}</g>
  </svg>
}

type PersistedConfig = { resultId: string; tableId: string; series: AxisSeries[]; category: string; barValues: string[]; barMode: 'grouped' | 'frequency'; binCount: number; diagonal: boolean; showConfig: boolean }
function readConfig(plotId: string): Partial<PersistedConfig> {
  try { return JSON.parse(sessionStorage.getItem(`amc-analysis-plot-${plotId}`) || '{}') } catch { return {} }
}
function nextSeriesId() { return `s${Math.random().toString(36).slice(2, 10)}` }

function saveSvg(svg: SVGSVGElement, title: string) {
  const clone = svg.cloneNode(true) as SVGSVGElement
  clone.setAttribute('xmlns', 'http://www.w3.org/2000/svg')
  const blob = new Blob([new XMLSerializer().serializeToString(clone)], { type: 'image/svg+xml;charset=utf-8' })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = `${title.replace(/[^a-zA-Z0-9_-]+/g, '_').slice(0, 60)}.svg`
  a.click()
  setTimeout(() => URL.revokeObjectURL(url), 1500)
}

export default function AnalysisResultPlot({ plotId, kind, onRemove }: { plotId: string; kind: FullDataPlotKind; onRemove: () => void }) {
  const initialConfig = useRef(readConfig(plotId)).current
  const [summaries, setSummaries] = useState<AnalysisSummary[]>([])
  const [resultId, setResultId] = useState(initialConfig.resultId || '')
  const [result, setResult] = useState<AnalysisDetail | null>(null)
  const [tableId, setTableId] = useState(initialConfig.tableId || '')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [reload, setReload] = useState(0)
  const [series, setSeries] = useState<AxisSeries[]>(initialConfig.series || [])
  const [category, setCategory] = useState(initialConfig.category || '')
  const [barValues, setBarValues] = useState<string[]>(initialConfig.barValues || [])
  const [barMode, setBarMode] = useState<'grouped' | 'frequency'>(initialConfig.barMode || 'grouped')
  const [binCount, setBinCount] = useState(initialConfig.binCount || 12)
  const [diagonal, setDiagonal] = useState(initialConfig.diagonal || false)
  const [showConfig, setShowConfig] = useState(initialConfig.showConfig ?? true)
  const svgHost = useRef<HTMLDivElement>(null)
  useEffect(() => {
    try { sessionStorage.setItem(`amc-analysis-plot-${plotId}`, JSON.stringify({ resultId, tableId, series, category, barValues, barMode, binCount, diagonal, showConfig })) } catch { /* private/locked storage: still works without persistence */ }
  }, [plotId, resultId, tableId, series, category, barValues, barMode, binCount, diagonal, showConfig])

  useEffect(() => {
    const abort = new AbortController()
    setLoading(true); setError('')
    const readList = async () => {
      const response = await fetch(`${BACKEND}/analysis-results?limit=500`, { signal: abort.signal })
      if (!response.ok) throw new Error(`Cannot list analysis results (HTTP ${response.status})`)
      const data: { items?: AnalysisSummary[] } = await response.json()
      const items = Array.isArray(data.items) ? data.items : []
      if (abort.signal.aborted) return
      setSummaries(items)
      setResultId(previous => items.some(item => item.id === previous) ? previous : items[0]?.id ?? '')
      if (items.length === 0) setResult(null)
    }
    readList().catch(e => { if (!abort.signal.aborted) setError(e.message || String(e)) }).finally(() => { if (!abort.signal.aborted) setLoading(false) })
    return () => abort.abort()
  }, [reload])

  useEffect(() => {
    if (!resultId) { setResult(null); return }
    const abort = new AbortController()
    setResult(null); setLoading(true); setError('')
    fetch(`${BACKEND}/analysis-results/${encodeURIComponent(resultId)}`, { signal: abort.signal })
      .then(res => { if (!res.ok) throw new Error(`Cannot load analysis result (HTTP ${res.status})`); return res.json() as Promise<AnalysisDetail> })
      .then(data => { if (!abort.signal.aborted) { setResult(data); setTableId(previous => data.tables?.some(t => t.id === previous) ? previous : data.tables?.[0]?.id ?? '') } })
      .catch(e => { if (!abort.signal.aborted) setError(e.message || String(e)) })
      .finally(() => { if (!abort.signal.aborted) setLoading(false) })
    return () => abort.abort()
  }, [resultId, reload])

  const table = useMemo(() => result?.tables?.find(t => t.id === tableId) ?? null, [result, tableId])
  const numericCols = useMemo(() => table?.columns.filter(c => c.type === 'number' || c.type === 'integer') ?? [], [table])

  useEffect(() => {
    if (!table) return
    setSeries(previous => previous.length && previous.every(s => numericCols.some(c => c.name === s.x) && numericCols.some(c => c.name === s.y)) ? previous : closestInitialSeries(table))
    setCategory(previous => table.columns.some(c => c.name === previous) ? previous : table.columns.find(c => c.type === 'string')?.name || table.columns[0]?.name || '')
    setBarValues(previous => previous.length && previous.every(s => numericCols.some(c => c.name === s)) ? previous : numericCols.slice(0, 2).map(c => c.name))
  }, [table, numericCols])

  const changeSeries = useCallback((id: string, key: 'x' | 'y', value: string) => {
    setSeries(old => old.map(s => s.id === id ? { ...s, [key]: value } : s))
  }, [])
  const heading = kind === 'scatter-full' ? '2D Scatter · Full Data' : 'Histogram · Full Data'
  const source = summaries.find(s => s.id === resultId)
  return <div className="full-data-panel">
    <div className="card-title card-drag-handle full-data-title">
      <span className="plot-title-label">{heading}</span>
      <span className="full-data-badge">Analysis tables</span>
      <div className="full-data-actions" onMouseDown={e => e.stopPropagation()}>
        <button className="btn-icon" onClick={() => setShowConfig(v => !v)} title={showConfig ? 'Hide plot controls' : 'Show plot controls'}>{showConfig ? 'Hide controls' : 'Controls'}</button>
        <button className="btn-icon" onClick={() => setReload(v => v + 1)} title="Refresh saved analyses"><RefreshCw size={14} /></button>
        <button className="btn-icon" title="Download vector SVG" disabled={!table} onClick={() => { const svg = svgHost.current?.querySelector('svg'); if (svg) saveSvg(svg, `${result?.title || 'analysis'}_${table?.id || 'plot'}`) }}><Download size={14} /></button>
        <button className="btn-close" title="Remove plot" aria-label="Remove full-data plot" onClick={() => { try { sessionStorage.removeItem(`amc-analysis-plot-${plotId}`) } catch {} onRemove() }}>×</button>
      </div>
    </div>
    {showConfig && <div className="full-data-controls" onMouseDown={e => e.stopPropagation()}>
      <div className="full-data-control-row">
        <label>Analysis result <select value={resultId} onChange={e => setResultId(e.target.value)} disabled={!summaries.length}>{summaries.map(item => <option key={item.id} value={item.id}>{item.title} · {item.id.slice(0, 8)}</option>)}</select></label>
        <label>Result table <select value={tableId} onChange={e => setTableId(e.target.value)} disabled={!result}>{result?.tables?.map(t => <option key={t.id} value={t.id}>{t.title} ({t.rows.length})</option>)}</select></label>
        {kind === 'hist-full' && <label>Style <select value={barMode} onChange={e => setBarMode(e.target.value as 'grouped' | 'frequency')}><option value="grouped">Grouped bars</option><option value="frequency">Histogram</option></select></label>}
      </div>
      {kind === 'scatter-full' && <>
        {series.map((s, i) => <div className="full-data-control-row full-data-series-row" key={s.id}>
          <span className="full-data-series-indicator" style={{ background: PLOT_COLORS[i % PLOT_COLORS.length] }} />
          <label>X <select value={s.x} onChange={e => changeSeries(s.id, 'x', e.target.value)}>{numericCols.map(c => <option value={c.name} key={c.name}>{c.label || c.name}</option>)}</select></label>
          <label>Y <select value={s.y} onChange={e => changeSeries(s.id, 'y', e.target.value)}>{numericCols.map(c => <option value={c.name} key={c.name}>{c.label || c.name}</option>)}</select></label>
          <button className="btn-icon" onClick={() => setSeries(old => old.filter(o => o.id !== s.id))} title="Remove series"><Trash2 size={13} /></button>
        </div>)}
        <div className="full-data-inline"><button className="btn-action" disabled={numericCols.length < 2 || series.length >= 7} onClick={() => setSeries(old => [...old, { id: nextSeriesId(), x: numericCols[0].name, y: numericCols[1].name }])}><Plus size={13} /> Add X/Y series</button><label><input type="checkbox" checked={diagonal} onChange={e => setDiagonal(e.target.checked)} /> Reference y = x</label></div>
      </>}
      {kind === 'hist-full' && <div className="full-data-control-row">
        {barMode === 'grouped' && <label>Category <select value={category} onChange={e => setCategory(e.target.value)}>{table?.columns.map(c => <option key={c.name} value={c.name}>{c.label || c.name}</option>)}</select></label>}
        <label>Series <select multiple size={Math.min(4, Math.max(2, numericCols.length))} value={barValues} onChange={e => setBarValues(Array.from(e.target.selectedOptions, o => o.value))}>{numericCols.map(c => <option value={c.name} key={c.name}>{c.label || c.name}</option>)}</select></label>
        {barMode === 'frequency' && <label>Bins <input type="number" min="2" max="80" value={binCount} onChange={e => setBinCount(Math.max(2, Math.min(80, Number(e.target.value) || 12)))} /></label>}
      </div>}
    </div>}
    <div className="full-data-plot" ref={svgHost}>
      {error && <div className="full-data-empty">{error}. Check the backend and refresh.</div>}
      {!error && loading && <div className="full-data-empty">Loading saved analyses…</div>}
      {!error && !loading && !source && <div className="full-data-empty">No saved analysis results. Create an analysis result through a plugin or POST /analysis-results, then refresh.</div>}
      {!error && !loading && table && (kind === 'scatter-full' ? <ScatterChart table={table} series={series} diagonal={diagonal} /> : <HistogramChart table={table} category={category} values={barValues} mode={barMode} bins={binCount} />)}
    </div>
    <div className="full-data-footer"><span>{table ? `${table.rows.length.toLocaleString()} rows · ${table.columns.length} columns` : 'No table selected'}</span>{source && <span title={source.source?.datasetFingerprint || ''}>Source: {source.source?.datasetId || 'not specified'} · {source.createdAt?.slice(0, 10) || ''}</span>}{table && kind === 'scatter-full' && table.rows.length > MAX_RENDER_POINTS && <span>Large series may be thinned for display (full table preserved)</span>}{table && kind === 'hist-full' && barMode === 'grouped' && table.rows.length > 80 && <span>Grouped bars show first 80 rows</span>}</div>
  </div>
}
