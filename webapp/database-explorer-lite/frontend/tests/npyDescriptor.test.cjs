/* node --test tests/npyDescriptor.test.cjs */
const { test } = require('node:test')
const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const ts = require('typescript')
const input = fs.readFileSync(path.resolve(__dirname, '../src/utils/npyDescriptor.ts'), 'utf8')
const js = ts.transpileModule(input, { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 } }).outputText
const mod = { exports: {} }
new Function('module', 'exports', js)(mod, mod.exports)
const { npyFloat32Matrix, npyUnicodeStrings } = mod.exports

test('NumPy writer emits valid version-1 headers and little-endian data', () => {
  const matrix = npyFloat32Matrix(new Float32Array([1.25, -2, 3, 4]), 2, 2)
  assert.equal(matrix[0], 0x93)
  assert.equal(Buffer.from(matrix.slice(1, 6)).toString(), 'NUMPY')
  assert.equal(matrix[6], 1)
  const len = new DataView(matrix.buffer).getUint16(8, true)
  const head = Buffer.from(matrix.slice(10, 10 + len)).toString()
  assert.ok(head.includes("'descr': '<f4'"))
  assert.ok(head.includes("'shape': (2, 2)"))
  assert.equal((10 + len) % 16, 0)
  const view = new DataView(matrix.buffer, 10 + len)
  assert.equal(view.getFloat32(0, true), 1.25)
  assert.equal(view.getFloat32(4, true), -2)
})

test('Unicode molecule IDs handle multibyte and emoji characters', () => {
  const bytes = npyUnicodeStrings(['mol_1', 'ethanol_Å', 'mol_🔬'])
  const len = new DataView(bytes.buffer).getUint16(8, true)
  const head = Buffer.from(bytes.slice(10, 10 + len)).toString()
  assert.match(head, /'descr': '<U\d+'/)
  assert.match(head, /'shape': \(3,\)/)
})

test('nonfinite floats and inconsistent matrix shapes are rejected', () => {
  assert.throws(() => npyFloat32Matrix(new Float32Array([1, NaN]), 1, 2), /nonfinite/)
  assert.throws(() => npyFloat32Matrix(new Float32Array([1, 2]), 2, 2), /dimensions/)
})
