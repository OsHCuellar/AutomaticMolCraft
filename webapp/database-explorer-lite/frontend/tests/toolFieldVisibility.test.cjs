/* node --test tests/toolFieldVisibility.test.cjs */
const { test } = require('node:test')
const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const ts = require('typescript')
const manifest = JSON.parse(fs.readFileSync(path.resolve(__dirname, '../../backend/tools/descriptor_import/manifest.json'), 'utf8'))
const source = fs.readFileSync(path.resolve(__dirname, '../src/utils/toolFieldVisibility.ts'), 'utf8')
const js = ts.transpileModule(source, { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 } }).outputText
const moduleWrapper = { exports: {} }
new Function('module', 'exports', js)(moduleWrapper, moduleWrapper.exports)
const { isToolFieldVisible } = moduleWrapper.exports
const fields = Object.fromEntries(manifest.inputs.map((field) => [field.key, field]))
const visible = (name, values) => isToolFieldVisible(fields[name].visibleWhen, values)
const file = (name) => ({ name })

test('Advanced options stay hidden until a descriptor file is selected', () => {
  const input = { matching: 'id' }
  for (const key of ['id_column','matrix_key','ids_key','allow_partial']) assert.equal(visible(key,input), false)
  assert.equal(visible('descriptor_file', input), true)
})

test('CSV with ID matching shows only CSV-specific ID options', () => {
  const input = { descriptor_file: file('spahm.CSV'), matching: 'id' }
  assert.equal(visible('id_column',input), true)
  assert.equal(visible('allow_partial',input), true)
  for (const key of ['matrix_key','ids_key','confirm_row_order']) assert.equal(visible(key,input), false)
})

test('CSV with row-order matching hides irrelevant ID and NPZ fields', () => {
  const input = { descriptor_file: file('data.csv'), matching: 'row_order' }
  assert.equal(visible('confirm_row_order',input), true)
  for (const key of ['id_column','matrix_key','ids_key','allow_partial']) assert.equal(visible(key,input), false)
})

test('NPZ with ID matching shows matrix key and IDs key, not CSV fields', () => {
  const input = { descriptor_file: file('spahm.nPz'), matching: 'id' }
  assert.equal(visible('matrix_key',input), true)
  assert.equal(visible('ids_key',input), true)
  assert.equal(visible('allow_partial',input), true)
  assert.equal(visible('id_column',input), false)
  assert.equal(visible('confirm_row_order',input), false)
})

test('NPZ with row order shows only matrix key and confirmation', () => {
  const input = { descriptor_file: file('data.npz'), matching: 'row_order' }
  assert.equal(visible('matrix_key',input), true)
  assert.equal(visible('confirm_row_order',input), true)
  for (const key of ['id_column','ids_key','allow_partial']) assert.equal(visible(key,input), false)
})

test('NPY does not display CSV/NPZ-specific fields, only row-order confirmation', () => {
  const input = { descriptor_file: file('matrix.npy'), matching: 'row_order' }
  assert.equal(visible('confirm_row_order',input), true)
  for (const key of ['id_column','matrix_key','ids_key','allow_partial']) assert.equal(visible(key,input), false)
})
