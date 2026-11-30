/** Shared contracts for the single Analysis Tools / Plug-in Tools workflow.
 * The existing Analysis Tools workflow remains the sole persisted workflow.
 */
export const PLUGIN_WORKFLOW_ADD_EVENT = 'molcraft:add-plugin-workflow-step'
export const PREVIOUS_WORKFLOW_DESCRIPTOR = '__previous_workflow_descriptor__'

export type PluginWorkflowDraft = {
  tool_id: string
  tool_name: string
  params: Record<string, any>
  outputKind?: string
  datasetFingerprint: string
  fileNames?: Record<string, string>
}

// The fingerprint describes molecule ID ordering, not descriptor values: descriptor-
// producing steps are expected to change the dataset without changing its identities.
export function datasetIdsFingerprint(ids: readonly string[]): string {
  let hash = 2166136261
  for (const rawId of ids) {
    const id = String(rawId)
    for (let i = 0; i < id.length; i++) {
      hash = Math.imul(hash ^ id.charCodeAt(i), 16777619)
    }
    hash = Math.imul(hash ^ 0, 16777619)
  }
  return `${ids.length}:${(hash >>> 0).toString(16)}`
}

export function defaultPluginPostAction(outputKind?: string): 'none' | 'apply' {
  return outputKind === 'add_columns' || outputKind === 'add_descriptor' ? 'apply' : 'none'
}

export function publishPluginWorkflowDraft(draft: PluginWorkflowDraft): void {
  window.dispatchEvent(new CustomEvent<PluginWorkflowDraft>(PLUGIN_WORKFLOW_ADD_EVENT, { detail: draft }))
}
