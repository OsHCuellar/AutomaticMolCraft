/* Minimal NumPy .npy v1 writer used to build standards-compliant descriptor .npz exports.
 * Supported dtypes: little-endian float32 matrices and Unicode string arrays.
 * No pickle or application-specific extension is required for Python to read these files.
 */
function npyHeader(descr: string, shape: number[]): Uint8Array {
  const shapeText = shape.length === 1 ? `${shape[0]},` : shape.join(', ')
  const base = `{'descr': '${descr}', 'fortran_order': False, 'shape': (${shapeText}), }`
  const headerSize = 10 // magic (6), version (2), header-length (2)
  const pad = (16 - (headerSize + base.length + 1) % 16) % 16
  const text = `${base}${' '.repeat(pad)}\n`
  if (text.length > 65535) throw new Error('NumPy header is too long')
  const out = new Uint8Array(headerSize + text.length)
  out.set([0x93, 78, 85, 77, 80, 89, 1, 0], 0)
  const view = new DataView(out.buffer)
  view.setUint16(8, text.length, true)
  for (let i = 0; i < text.length; i++) out[headerSize + i] = text.charCodeAt(i)
  return out
}

export function npyFloat32Matrix(values: Float32Array, rows: number, columns: number): Uint8Array {
  if (!Number.isSafeInteger(rows) || !Number.isSafeInteger(columns) || rows < 1 || columns < 1 || rows * columns !== values.length) {
    throw new Error('Invalid descriptor matrix dimensions')
  }
  const header = npyHeader('<f4', [rows, columns])
  const out = new Uint8Array(header.length + values.length * 4)
  out.set(header)
  const view = new DataView(out.buffer, header.length)
  for (let i = 0; i < values.length; i++) {
    if (!Number.isFinite(values[i])) throw new Error('Cannot export nonfinite descriptor components')
    view.setFloat32(i * 4, values[i], true)
  }
  return out
}

export function npyUnicodeStrings(strings: string[]): Uint8Array {
  if (!strings.length) throw new Error('Cannot export an empty string array')
  const codepoints = strings.map(s => Array.from(s, char => char.codePointAt(0)!))
  const maxLength = codepoints.reduce((longest, chars) => Math.max(longest, chars.length), 1)
  const header = npyHeader(`<U${maxLength}`, [strings.length])
  const out = new Uint8Array(header.length + 4 * maxLength * strings.length)
  out.set(header)
  const view = new DataView(out.buffer, header.length)
  codepoints.forEach((chars, i) => {
    chars.forEach((code, j) => view.setUint32((i * maxLength + j) * 4, code, true))
  })
  return out
}
