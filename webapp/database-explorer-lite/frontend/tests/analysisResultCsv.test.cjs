/* Run with: node --test tests/analysisResultCsv.test.cjs */
const { test } = require('node:test')
const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const ts = require('typescript')

const input = fs.readFileSync(path.resolve(__dirname, '../src/utils/analysisResultCsv.ts'), 'utf8')
const js = ts.transpileModule(input, { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 } }).outputText
const mod = { exports: {} }
new Function('module', 'exports', js)(mod, mod.exports)
const { tableToCsv } = mod.exports

const table = (columns, rows) => ({ id: 'test', title: 'Test', columns, rows })
const col = (name, type = 'number') => ({ name, type })

test('exports the complete table, not just the displayed page', () => {
  const data = table([col('feature', 'integer'), col('mi')], Array.from({ length: 123 }, (_, i) => [i, i / 10]))
  const result = tableToCsv(data)
  assert.equal(result.trimEnd().split('\r\n').length, 124)
  assert.ok(result.includes('"122","12.2"'))
})

test('quotes commas, double quotes and newlines in text fields', () => {
  const result = tableToCsv(table([col('label', 'string')], [['a,b'], ['say "hi"'], ['line\nfeed']]))
  assert.equal(result, '"label"\r\n"a,b"\r\n"say ""hi"""\r\n"line\nfeed"\r\n')
})

test('preserves negative numeric measurements while neutralizing formula-like text', () => {
  const result = tableToCsv(table([col('name', 'string'), col('energy')], [['=HYPERLINK("x")', -150.456], ['-cmd', -0.5], ['normal', 0.12345]]))
  assert.ok(result.includes('"\'=HYPERLINK(""x"")"'))
  assert.ok(result.includes('"\'-cmd"'))
  assert.ok(result.includes('"-150.456"'))
  assert.ok(result.includes('"-0.5"'))
})

test('exports null cells as empty fields without dropping boolean or zero cells', () => {
  const result = tableToCsv(table([col('index', 'integer'), col('flag', 'boolean'), col('text', 'string')], [[0, false, null], [1, true, '']]))
  assert.equal(result, '"index","flag","text"\r\n"0","false",\r\n"1","true",""\r\n')
})
