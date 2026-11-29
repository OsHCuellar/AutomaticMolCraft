/** CSV serialization of general-purpose schema-v1 analysis tables.
 *  Result JSON remains the lossless interchange format; for spreadsheet safety,
 *  CSV text cells starting with formula characters are prefixed with an apostrophe.
 */
export type Cell = string | number | boolean | null
export type SavedAnalysisTable = {
  id: string
  title: string
  columns: Array<{ name: string; type: 'number' | 'integer' | 'string' | 'boolean'; label?: string; unit?: string }>
  rows: Cell[][]
}

/** Export every row, including rows hidden by the preview pagination. */
export function tableToCsv(table: SavedAnalysisTable): string {
  const escapeCell = (value: Cell, isText: boolean): string => {
    if (value === null) return ''
    let str = String(value)
    // Spreadsheet formula injection protection; stored/JSON data remain unchanged.
    if (isText && /^[\s\u0000-\u001f]*[=+\-@]/.test(str)) str = "'" + str
    return `"${str.replace(/"/g, '""')}"`
  }
  const headers = table.columns.map(c => escapeCell(c.name, true)).join(',')
  const body = table.rows.map(row => row.map((value, i) => escapeCell(value, table.columns[i].type === 'string')).join(','))
  return [headers, ...body].join('\r\n') + '\r\n'
}

