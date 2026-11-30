import React, { useEffect, useMemo, useState } from "react";
import { useStore } from "../store/store";
import type { Dataset } from "../models/dataModel";
import { getXYZ } from "../utils/xyzLoader";
import { buildXyzById } from "../utils/xyzLoader";
import { shallow } from "zustand/shallow";
import { BACKEND } from "../config";
import { isToolFieldVisible, type ToolFieldVisibilityCondition } from "../utils/toolFieldVisibility";
import { datasetIdsFingerprint, PREVIOUS_WORKFLOW_DESCRIPTOR, publishPluginWorkflowDraft } from "../utils/unifiedWorkflow";

const SERIALIZED_DATASET_CACHE: WeakMap<Dataset, any> = new WeakMap();
const EXTERNAL_TOOL_RUN_STORAGE_PREFIX = "molcraft.externalToolRun.";

type PersistedExternalToolRun = {
  toolId: string;
  toolName: string;
  startedAt: string;
  status: "queued" | "running" | "cancelled" | "completed" | "failed" | "interrupted";
  jobId?: string;
  message?: string;
  datasetSignature?: string;
  appliedAt?: string;

};

function storageKeyForTool(toolId: string) {
  return `${EXTERNAL_TOOL_RUN_STORAGE_PREFIX}${toolId}`;
}

function readPersistedRun(toolId: string): PersistedExternalToolRun | null {
  try {
    const raw = window.localStorage.getItem(storageKeyForTool(toolId));
    if (!raw) return null;
    const parsed = JSON.parse(raw);
    if (!parsed || parsed.toolId !== toolId) return null;
    return parsed as PersistedExternalToolRun;
  } catch {
    return null;
  }
}

function writePersistedRun(run: PersistedExternalToolRun) {
  try {
    window.localStorage.setItem(
      storageKeyForTool(run.toolId),
      JSON.stringify(run),
    );
  } catch {
    // Ignore storage failures.
  }
}

function clearPersistedRun(toolId: string) {
  try {
    window.localStorage.removeItem(storageKeyForTool(toolId));
  } catch {
    // Ignore storage failures.
  }
}

export type ToolInput = {
  key: string;
  label?: string;
  type:
    | "string"
    | "text"
    | "integer"
    | "float"
    | "boolean"
    | "select"
    | "multiselect"
    | "slider_int"
    | "slider_float"
    | "column"
    | "column_multi"
    | "column_numeric"
    | "descriptor"
    | "file"
    | "column_categorical"
    | "column_multi_numeric"
    | "column_multi_categorical";
  default?: any;
  required?: boolean;
  options?: Array<string | { value: string; label: string }>;
  min?: number;
  max?: number;
  step?: number;
  help?: string;
  accept?: string;
  /** Optional UI conditions; all conditions must match for the field to appear. */
  visibleWhen?: ToolFieldVisibilityCondition[];
};

export type ToolSpec = {
  id: string;
  name: string;
  description?: string;
  category?: string;
  inputs: ToolInput[];
  output?: any;
  hasRequirements?: boolean;
  manifestVersion?: number;
  needsXyz?: boolean;
};

type ToolRunResponse = {
  message?: string;
  warnings?: string[];
  addColumns?: {
    name: string;
    kind?: string;
    values: Array<number | string | null>;
  }[];
  removeColumns?: string[];
  addDescriptor?: {
    name: string;
    valuesById: Record<string, number[]>;
    dtype?: "float32";
    source?: { kind: "tool" | "file"; label?: string };
  };
  stats?: Record<string, any>;
};

type PluginJobStatus = {
  jobId: string;
  status: PersistedExternalToolRun["status"];
  toolId: string;
  toolName: string;
  createdAt?: string;
  startedAt?: string;
  finishedAt?: string;
  queuePosition?: number;
  message?: string;
  error?: string;
  logTail?: string;
  analysisResultIds?: string[];
};

// Detect accidental attempts to apply a job to a different compiled dataset.
// This is a consistency check, not a cryptographic security fingerprint.
function datasetSignature(ds: Dataset): string {
  const raw = JSON.stringify(serializeDataset(ds));
  let hash = 2166136261;
  for (let i = 0; i < raw.length; i += 1) {
    hash = Math.imul(hash ^ raw.charCodeAt(i), 16777619);
  }
  return `${raw.length}:${(hash >>> 0).toString(16)}`;
}

export default function ExternalToolPage({ tool, onOpenWorkflow }: { tool: ToolSpec; onOpenWorkflow?: () => void }) {
  //const source = useStore(s => s.source)
  //const ds = useStore(s => s.dataset)
  const source = useStore((s) => s.source);
  const datasetIdsLength = useStore((s) => s.dataset?.ids.length ?? 0);
  const allColumns = useStore(
    (s) =>
      s.dataset?.columnOrder && s.dataset.columnOrder.length
        ? s.dataset.columnOrder
        : s.dataset
          ? Object.keys(s.dataset.columns)
          : [],
    shallow,
  );
  const numericColumns = useStore(
    (s) => s.dataset?.meta.numericColumns ?? [],
    shallow,
  );
  const categoricalColumns = useStore(
    (s) => s.dataset?.meta.categoricalColumns ?? [],
    shallow,
  );
  const ds = useStore((s) => s.dataset);
  const descriptorNames = useMemo(() => Object.keys(ds?.descriptors || {}), [ds?.descriptors]);
  const addColumns = useStore((s) => s.addColumns);
  const addDescriptor = useStore((s) => s.addDescriptor);
  const removeColumns = useStore((s) => s.removeColumns);

  const [formValues, setFormValues] = useState<Record<string, any>>({});
  const visibleInputs = useMemo(
    () => (tool.inputs || []).filter((field) => isToolFieldVisible(field.visibleWhen, formValues)),
    [tool.inputs, formValues],
  );
  const [runBusy, setRunBusy] = useState(false);
  const [runMessage, setRunMessage] = useState("");
  const [runError, setRunError] = useState("");
  const [fieldErrors, setFieldErrors] = useState<Record<string, string>>({});
  const [runWarnings, setRunWarnings] = useState<string[]>([]);
  const [runStats, setRunStats] = useState<Record<string, any> | null>(null);
  const [jobStatus, setJobStatus] = useState<PluginJobStatus | null>(null);
  const [applying, setApplying] = useState(false);
  const [addingWorkflow, setAddingWorkflow] = useState(false);
  const [workflowMessage, setWorkflowMessage] = useState("");
  const [persistedRun, setPersistedRun] =
    useState<PersistedExternalToolRun | null>(() => readPersistedRun(tool.id));

  const serializedDataset = useMemo(() => {
    if (!ds) return null;
    return serializeDataset(ds);
  }, [ds]);

  useEffect(() => {
    const next: Record<string, any> = {};
    for (const field of tool.inputs || []) {
      if (field.default !== undefined) next[field.key] = field.default;
      else if (field.type === "boolean") next[field.key] = false;
      else if (["multiselect", "column_multi", "column_multi_numeric", "column_multi_categorical"].includes(field.type))
        next[field.key] = [];
      else next[field.key] = "";
    }
    setFormValues(next);
    setFieldErrors({});
    setRunMessage("");
    setRunError("");
    setRunWarnings([]);
    setRunStats(null);
    setWorkflowMessage("");

    // Earlier versions stored a running flag without a backend job ID.
    // Such flags cannot be resumed and must not lock the interface.
    const saved = readPersistedRun(tool.id);
    const restored = saved?.jobId ? saved : null;
    if (saved && !saved.jobId) clearPersistedRun(tool.id);
    setPersistedRun(restored);
    setRunBusy(Boolean(restored && (restored.status === "running" || restored.status === "queued")));
    setJobStatus(null);
  }, [tool.id]);

  const setFieldValue = React.useCallback((key: string, value: any) => {
    setFormValues((prev) => {
      if (Object.is(prev[key], value)) return prev;
      return { ...prev, [key]: value };
    });
    setFieldErrors((prev) => {
      if (!prev[key]) return prev;
      const next = { ...prev };
      delete next[key];
      return next;
    });
  }, []);

  // The job continues on the backend if the user switches workspaces or reloads.
  useEffect(() => {
    const jobId = persistedRun?.jobId;
    if (!jobId) return;
    let disposed = false;
    let timer: ReturnType<typeof setTimeout> | null = null;

    const poll = async () => {
      try {
        const response = await fetch(`${BACKEND}/tools/jobs/${jobId}`);
        const data = await response.json();
        if (!response.ok) throw new Error(data?.detail || `HTTP ${response.status}`);
        if (disposed) return;
        const status = data as PluginJobStatus;
        setJobStatus(status);
        const next: PersistedExternalToolRun = {
          ...readPersistedRun(tool.id)!,
          toolId: tool.id,
          toolName: tool.name,
          startedAt: status.startedAt || status.createdAt || new Date().toISOString(),
          status: status.status,
          jobId,
          message: status.message,
        };
        writePersistedRun(next);
        setPersistedRun(next);
        const busy = status.status === "running" || status.status === "queued";
        setRunBusy(busy);
        if (status.status === "completed") {
          setRunError("");
          setRunMessage(status.message || "Job completed. Apply the results to the current dataset below.");
        } else if (status.status === "failed" || status.status === "interrupted") {
          setRunError(status.error || `Job ${status.status}.`);
        } else if (status.status === "cancelled") {
          setRunError("Job cancelled.");
        }
        if (busy) timer = setTimeout(poll, 1500);
      } catch (error: any) {
        if (disposed) return;
        setRunError(`Cannot check plugin job: ${error?.message || String(error)}`);
        // The backend may be temporarily unavailable; retain the job ID and retry.
        timer = setTimeout(poll, 3000);
      }
    };
    void poll();
    return () => {
      disposed = true;
      if (timer) clearTimeout(timer);
    };
  }, [tool.id, persistedRun?.jobId]);

  const runTool = async () => {
    if (!ds) return;

    const errors: Record<string, string> = {};
    for (const field of visibleInputs) {
      const value = formValues[field.key];
      if (
        field.required &&
        (value === undefined || value === null || value === "" ||
          (Array.isArray(value) && value.length === 0))
      ) {
        errors[field.key] = "This field is required";
      } else if (field.type === "descriptor" && value === PREVIOUS_WORKFLOW_DESCRIPTOR) {
        errors[field.key] = "This reference is only available when running a workflow";
      } else if (field.type === "file" && value != null && value !== "" && !(value instanceof File)) {
        errors[field.key] = "Select a file";
      } else if (field.type === "integer" && value !== "" && !Number.isInteger(Number(value))) {
        errors[field.key] = "Must be an integer";
      } else if (field.type === "float" && value !== "" && isNaN(Number(value))) {
        errors[field.key] = "Must be a number";
      }
    }
    setFieldErrors(errors);
    if (Object.keys(errors).length > 0) {
      setRunMessage("Fix the highlighted fields before running.");
      return;
    }

    clearPersistedRun(tool.id);
    setPersistedRun(null);
    setRunBusy(true);
    setRunMessage("Preparing job input…");
    setRunError("");
    setRunWarnings([]);
    setRunStats(null);
    setJobStatus(null);

    try {
      const xyzById = tool.needsXyz ? await buildXyzById(ds, source) : {};
      const params: Record<string, any> = {};
      for (const field of visibleInputs) {
        if (formValues[field.key] !== undefined) params[field.key] = formValues[field.key];
      }
      for (const field of visibleInputs) {
        if (field.type !== "file") continue;
        const chosen = formValues[field.key];
        if (!(chosen instanceof File)) {
          if (field.required) throw new Error(`Choose a file for ${field.label || field.key}`);
          delete params[field.key];
          continue;
        }
        setRunMessage(`Uploading ${chosen.name}…`);
        const body = new FormData();
        body.append("file", chosen, chosen.name);
        const uploaded = await fetch(`${BACKEND}/tools/uploads`, { method: "POST", body });
        const uploadInfo = await uploaded.json();
        if (!uploaded.ok) throw new Error(uploadInfo?.detail || `File upload failed: HTTP ${uploaded.status}`);
        params[field.key] = uploadInfo.uploadId;
      }
      const payload = {
        dataset: { ...(serializedDataset || serializeDataset(ds)), xyzById },
        params,
      };
      const signature = datasetSignature(ds);
      const response = await fetch(`${BACKEND}/tools/${tool.id}/jobs`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data?.detail || `HTTP ${response.status}`);
      const status = data as PluginJobStatus;
      const persisted: PersistedExternalToolRun = {
        toolId: tool.id,
        toolName: tool.name,
        startedAt: status.createdAt || new Date().toISOString(),
        jobId: status.jobId,
        status: status.status,
        datasetSignature: signature,
      };
      writePersistedRun(persisted);
      setPersistedRun(persisted);
      setJobStatus(status);
      setRunMessage("Job queued. It will continue if you leave this page.");
    } catch (err: any) {
      setRunBusy(false);
      setRunMessage("");
      setRunError(err?.message || String(err));
    }
  };

  const addToWorkflow = async () => {
    if (!ds || addingWorkflow) return;
    const errors: Record<string, string> = {};
    for (const field of visibleInputs) {
      const value = formValues[field.key];
      if (field.required && (value == null || value === "" || (Array.isArray(value) && value.length === 0))) {
        errors[field.key] = "This field is required";
      } else if (field.type === "file" && !(value instanceof File) && value != null && value !== "") {
        errors[field.key] = "Select a file";
      } else if (field.type === "integer" && value !== "" && !Number.isInteger(Number(value))) {
        errors[field.key] = "Must be an integer";
      } else if (field.type === "float" && value !== "" && !Number.isFinite(Number(value))) {
        errors[field.key] = "Must be a number";
      }
    }
    setFieldErrors(errors);
    if (Object.keys(errors).length) {
      setWorkflowMessage("Correct the highlighted fields before adding this step.");
      return;
    }
    setAddingWorkflow(true);
    setWorkflowMessage("");
    try {
      const params: Record<string, any> = {};
      const fileNames: Record<string, string> = {};
      for (const field of visibleInputs) {
        const value = formValues[field.key];
        if (value !== undefined) params[field.key] = value;
        if (field.type !== "file") continue;
        if (!(value instanceof File)) {
          delete params[field.key];
          continue;
        }
        const body = new FormData();
        body.append("file", value, value.name);
        const resp = await fetch(`${BACKEND}/tools/uploads`, { method: "POST", body });
        const uploaded = await resp.json();
        if (!resp.ok) throw new Error(uploaded?.detail || `Upload failed: HTTP ${resp.status}`);
        params[field.key] = uploaded.uploadId;
        fileNames[field.key] = value.name;
      }
      // Emit a single event handled by the existing Analysis Tools workflow.
      // No File objects, dataset snapshots, or Python-specific paths enter localStorage.
      publishPluginWorkflowDraft({
        tool_id: tool.id,
        tool_name: tool.name,
        params,
        fileNames,
        outputKind: tool.output?.kind,
        datasetFingerprint: datasetIdsFingerprint(ds.ids.map(String)),
      });
      setWorkflowMessage(`${tool.name} added to the workflow in Analysis Tools.`);
    } catch (err: any) {
      setWorkflowMessage(`Cannot add workflow step: ${err?.message || String(err)}`);
    } finally {
      setAddingWorkflow(false);
    }
  };

  const cancelRun = async () => {
    const jobId = persistedRun?.jobId;
    if (!jobId) return;
    try {
      const response = await fetch(`${BACKEND}/tools/jobs/${jobId}`, { method: "DELETE" });
      const data = await response.json();
      if (!response.ok) throw new Error(data?.detail || `HTTP ${response.status}`);
      const next: PersistedExternalToolRun = { ...persistedRun!, status: data.status };
      writePersistedRun(next);
      setPersistedRun(next);
      setJobStatus(data);
      setRunBusy(false);
      setRunError("Job cancelled.");
    } catch (err: any) {
      setRunError(`Cancellation failed: ${err?.message || String(err)}`);
    }
  };

  const applyRun = async () => {
    const jobId = persistedRun?.jobId;
    if (!ds || !jobId || persistedRun?.status !== "completed") return;
    if (!persistedRun.datasetSignature || datasetSignature(ds) !== persistedRun.datasetSignature) {
      setRunError("The current dataset differs from the one submitted with this job. Reload the original dataset before applying the result.");
      return;
    }
    setApplying(true);
    setRunError("");
    try {
      const response = await fetch(`${BACKEND}/tools/jobs/${jobId}/result`);
      const data = await response.json();
      if (!response.ok) throw new Error(data?.detail || `HTTP ${response.status}`);
      const result = data as ToolRunResponse & { analysisResultIds?: string[] };
      if (result.addColumns?.length) addColumns(result.addColumns);
      const warnings = [...(result.warnings || [])];
      if (result.addDescriptor) {
        const out = addDescriptor({
          name: result.addDescriptor.name,
          valuesById: result.addDescriptor.valuesById,
          dtype: result.addDescriptor.dtype || "float32",
          source: result.addDescriptor.source || { kind: "tool", label: tool.name },
        });
        if (out.warning) warnings.push(out.warning);
      }
      // Source columns are removed only after the new descriptor was successfully added.
      if (result.removeColumns?.length) removeColumns(result.removeColumns);
      setRunWarnings(warnings);
      setRunStats(result.stats || null);
      const analysisCount = result.analysisResultIds?.length || 0;
      setRunMessage(`${result.message || `${tool.name} finished.`}${analysisCount ? ` ${analysisCount} analysis result(s) saved in the analysis-results store.` : ""}`);
      const next: PersistedExternalToolRun = {
        ...persistedRun, appliedAt: new Date().toISOString(),
      };
      writePersistedRun(next);
      setPersistedRun(next);
    } catch (err: any) {
      setRunError(`Could not apply result: ${err?.message || String(err)}`);
    } finally {
      setApplying(false);
    }
  };

  const clearStoredRun = () => {
    clearPersistedRun(tool.id);
    setPersistedRun(null);
    setJobStatus(null);
    setRunBusy(false);
    setRunMessage("");
    setRunError("");
  };

  return (
    <div style={{ display: "grid", gap: 12, padding: "0 10px 12px 10px" }}>
      <div className="card p-md">
        <div style={{ fontWeight: 800, marginBottom: 6 }}>{tool.name}</div>
        <div className="legend">{tool.description}</div>
        <div> &nbsp; </div>
        <div style={{ display: "grid", gap: 10 }}>
          {visibleInputs.map((field) => (
            <div
              key={field.key}
              className={fieldErrors[field.key] ? "field-invalid" : undefined}
            >
              <FieldRow
                field={field}
                value={formValues[field.key]}
                allColumns={allColumns}
                numericColumns={numericColumns}
                categoricalColumns={categoricalColumns}
                descriptorNames={[...descriptorNames, PREVIOUS_WORKFLOW_DESCRIPTOR]}
                setFieldValue={setFieldValue}
              />
              {fieldErrors[field.key] && (
                <div className="field-error" role="alert">
                  {fieldErrors[field.key]}
                </div>
              )}
            </div>
          ))}
        </div>

        <div
          style={{
            display: "flex",
            justifyContent: "flex-end",
            gap: 8,
            marginTop: 12,
          }}
        >
          {runBusy && persistedRun?.jobId ? <button onClick={cancelRun}>Cancel job</button> : null}
          {persistedRun?.status === "completed" && !persistedRun.appliedAt && tool.output?.kind !== "add_analysis" ? (
            <button onClick={applyRun} disabled={!ds || applying}>
              {applying ? "Applying…" : "Apply completed results"}
            </button>
          ) : null}
          <button onClick={addToWorkflow} disabled={!ds || addingWorkflow}>
            {addingWorkflow ? "Preparing…" : "Add to workflow"}
          </button>
          <button onClick={runTool} disabled={!ds || runBusy || applying}>
            {runBusy ? "Running…" : "Run tool"}
          </button>
        </div>

        {workflowMessage ? (
          <div className="notice" style={{ marginTop: 10 }}>
            {workflowMessage}
            {workflowMessage.includes("added to the workflow") && onOpenWorkflow ? (
              <> {" "}<button className="btn" onClick={onOpenWorkflow}>View workflow in Analysis Tools</button></>
            ) : null}
          </div>
        ) : null}

        {(runBusy || jobStatus || persistedRun?.status === "completed") ? (
          <div
            style={{
              marginTop: 10,
              border: "1px solid #2a4a6a",
              borderRadius: 8,
              padding: 8,
              background: "#101923",
            }}
          >
            <div style={{ fontWeight: 700, marginBottom: 4 }}>
              Background job · {jobStatus?.status || persistedRun?.status || "preparing"}
            </div>
            <div className="legend">
              {jobStatus?.queuePosition ? `Queue position: ${jobStatus.queuePosition}. ` : ""}
              {persistedRun?.jobId ? `Job ID: ${persistedRun.jobId}` : "Preparing input…"}
            </div>
            {persistedRun?.startedAt ? (
              <div className="legend" style={{ marginTop: 4 }}>
                Submitted: {new Date(persistedRun.startedAt).toLocaleString()}
              </div>
            ) : null}
            {persistedRun?.status === "completed" && persistedRun.appliedAt ? (
              <div className="legend" style={{ marginTop: 4 }}>
                Results applied: {new Date(persistedRun.appliedAt).toLocaleString()}
              </div>
            ) : null}
            {jobStatus?.analysisResultIds?.length ? (
              <div className="legend" style={{ marginTop: 4 }}>
                Stored analyses: {jobStatus.analysisResultIds.join(", ")}
              </div>
            ) : null}
            {jobStatus?.logTail ? (
              <details style={{ marginTop: 8 }}>
                <summary>Worker output</summary>
                <pre style={{ whiteSpace: "pre-wrap", maxHeight: 170, overflow: "auto" }}>
                  {jobStatus.logTail}
                </pre>
              </details>
            ) : null}
            {!runBusy && persistedRun?.jobId ? (
              <div style={{ display: "flex", justifyContent: "flex-end", marginTop: 8 }}>
                <button onClick={clearStoredRun}>Clear displayed job</button>
              </div>
            ) : null}
          </div>
        ) : null}

        {runMessage ? (
          <div
            style={{
              marginTop: 10,
              border: "1px solid #244b2c",
              borderRadius: 8,
              padding: 8,
              background: "#101b12",
            }}
          >
            <div style={{ fontWeight: 700, marginBottom: 4 }}>Result</div>
            <div className="legend">{runMessage}</div>
          </div>
        ) : null}

        {runError ? (
          <div
            style={{
              marginTop: 10,
              border: "1px solid #7a1d1d",
              borderRadius: 8,
              padding: 8,
              background: "#1d1111",
            }}
          >
            <div style={{ fontWeight: 700, marginBottom: 4, color: "#ffb4b4" }}>
              Error
            </div>
            <div className="legend">{runError}</div>
          </div>
        ) : null}

        {runWarnings.length > 0 ? (
          <div
            style={{
              marginTop: 10,
              border: "1px solid #7a5a1d",
              borderRadius: 8,
              padding: 8,
              background: "#1a1610",
            }}
          >
            <div style={{ fontWeight: 700, marginBottom: 6 }}>Warnings</div>
            <div style={{ display: "grid", gap: 4 }}>
              {runWarnings.map((w, i) => (
                <div key={`${i}-${w}`} className="legend">
                  {w}
                </div>
              ))}
            </div>
          </div>
        ) : null}

        {runStats && Object.keys(runStats).length > 0 ? (
          <div
            style={{
              marginTop: 10,
              border: "1px solid #223246",
              borderRadius: 8,
              padding: 8,
              background: "#0f141b",
            }}
          >
            <div style={{ fontWeight: 700, marginBottom: 6 }}>
              Run statistics
            </div>
            <div style={{ display: "grid", gap: 6 }}>
              {Object.entries(runStats).map(([k, v]) => (
                <div
                  key={k}
                  style={{
                    display: "grid",
                    gridTemplateColumns: "180px 1fr",
                    gap: 8,
                    alignItems: "start",
                  }}
                >
                  <div className="legend field-title">
                    {k}
                  </div>
                  <div className="legend">{String(v)}</div>
                </div>
              ))}
            </div>
          </div>
        ) : null}
      </div>
    </div>
  );
}

function serializeDataset(ds: Dataset) {
  const hit = SERIALIZED_DATASET_CACHE.get(ds);
  if (hit) return hit;

  const plainColumns: Record<string, any[]> = {};
  for (const [name, values] of Object.entries(ds.columns)) {
    plainColumns[name] = Array.from(values as any);
  }

  const out = {
    ids: ds.ids,
    columns: plainColumns,
    meta: ds.meta,
    descriptors: ds.descriptors || {},
  };

  SERIALIZED_DATASET_CACHE.set(ds, out);
  return out;
}

function normalizeOptions(
  options?: Array<string | { value: string; label: string }>,
) {
  return (options || []).map((opt) =>
    typeof opt === "string" ? { value: opt, label: opt } : opt,
  );
}

export const FieldRow = React.memo(function FieldRow({
  field,
  value,
  allColumns,
  numericColumns,
  categoricalColumns,
  descriptorNames,
  setFieldValue,
}: {
  field: ToolInput;
  value: any;
  allColumns: string[];
  numericColumns: string[];
  categoricalColumns: string[];
  descriptorNames: string[];
  setFieldValue: (key: string, value: any) => void;
}) {
  const onChange = React.useCallback(
    (nextValue: any) => setFieldValue(field.key, nextValue),
    [setFieldValue, field.key],
  );

  return (
    <ToolField
      field={field}
      value={value}
      columns={allColumns}
      numericColumns={numericColumns}
      categoricalColumns={categoricalColumns}
      descriptorNames={descriptorNames}
      onChange={onChange}
    />
  );
});

//function ToolField({
const ToolField = React.memo(function ToolField({
  field,
  value,
  columns,
  numericColumns,
  categoricalColumns,
  descriptorNames,
  onChange,
}: {
  field: ToolInput;
  value: any;
  columns: string[];
  numericColumns: string[];
  categoricalColumns: string[];
  descriptorNames: string[];
  onChange: (value: any) => void;
}) {
  const label = field.label || field.key;
  const commonStyle: React.CSSProperties = { width: "100%" };

  if (field.type === "file") {
    return (
      <label style={{ display: "grid", gap: 4 }}>
        <span>{label}</span>
        <input
          type="file"
          accept={field.accept || undefined}
          onChange={(event) => onChange(event.target.files?.[0] ?? null)}
          style={commonStyle}
        />
        {field.help && <span className="legend">{field.help}</span>}
      </label>
    );
  }

  if (field.type === "text") {
    return (
      <label style={{ display: "grid", gap: 4 }}>
        <span>{label}</span>
        <textarea
          value={String(value ?? "")}
          onChange={(e) => onChange(e.target.value)}
          rows={4}
          style={commonStyle}
        />
      </label>
    );
  }

  if (field.type === "boolean") {
    return (
      <label style={{ display: "flex", gap: 8, alignItems: "center" }}>
        <input
          type="checkbox"
          checked={Boolean(value)}
          onChange={(e) => onChange(e.target.checked)}
        />
        <span>{label}</span>
      </label>
    );
  }

  if (
    field.type === "select" ||
    field.type === "column" ||
    field.type === "column_numeric" ||
    field.type === "descriptor" ||
    field.type === "column_categorical"
  ) {
    let options;

    if (field.type === "descriptor") {
      options = descriptorNames.map((c) => ({ value: c, label: c === PREVIOUS_WORKFLOW_DESCRIPTOR
        ? "Descriptor from a previous workflow step" : c }));
    } else if (field.type === "column") {
      options = columns.map((c) => ({ value: c, label: c }));
    } else if (field.type === "column_numeric") {
      options = numericColumns.map((c) => ({ value: c, label: c }));
    } else if (field.type === "column_categorical") {
      options = categoricalColumns.map((c) => ({ value: c, label: c }));
    } else {
      options = normalizeOptions(field.options);
    }

    return (
      <label style={{ display: "grid", gap: 4 }}>
        <span>{label}</span>
        <select
          value={String(value ?? "")}
          onChange={(e) => onChange(e.target.value)}
          style={commonStyle}
        >
          <option value="">Select…</option>
          {options.map((opt) => (
            <option key={opt.value} value={opt.value}>
              {opt.label}
            </option>
          ))}
        </select>
        {field.help && <span className="legend">{field.help}</span>}
      </label>
    );
  }

  if (
    field.type === "multiselect" ||
    field.type === "column_multi" ||
    field.type === "column_multi_numeric" ||
    field.type === "column_multi_categorical"
  ) {
    let options;

    if (field.type === "column_multi") {
      options = columns.map((c) => ({ value: c, label: c }));
    } else if (field.type === "column_multi_numeric") {
      options = numericColumns.map((c) => ({ value: c, label: c }));
    } else if (field.type === "column_multi_categorical") {
      options = categoricalColumns.map((c) => ({ value: c, label: c }));
    } else {
      options = normalizeOptions(field.options);
    }

    const selected = new Set(Array.isArray(value) ? value.map(String) : []);

    return (
      <div style={{ display: "grid", gap: 4 }}>
        <span>{label}</span>
        <div
          style={{
            border: "1px solid #223246",
            borderRadius: 8,
            padding: 8,
            maxHeight: 140,
            overflow: "auto",
            display: "grid",
            gap: 4,
          }}
        >
          {options.map((opt) => (
            <label
              key={opt.value}
              style={{ display: "flex", gap: 8, alignItems: "center" }}
            >
              <input
                type="checkbox"
                checked={selected.has(opt.value)}
                onChange={(e) => {
                  const next = new Set(selected);
                  if (e.target.checked) next.add(opt.value);
                  else next.delete(opt.value);
                  onChange(Array.from(next));
                }}
              />
              <span>{opt.label}</span>
            </label>
          ))}
        </div>
        {Array.isArray(value) && value.length > 0 && (
          <span className="legend">Selected order: {value.join(", ")}</span>
        )}
        {field.help && <span className="legend">{field.help}</span>}
      </div>
    );
  }

  if (field.type === "slider_int" || field.type === "slider_float") {
    const min = field.min ?? 0;
    const max = field.max ?? 100;
    const step = field.step ?? (field.type === "slider_int" ? 1 : 0.1);
    const numericValue =
      value === "" || value == null ? (field.default ?? min) : Number(value);
    return (
      <label style={{ display: "grid", gap: 4 }}>
        <span>
          {label}: <b>{numericValue}</b>
        </span>
        <input
          type="range"
          min={min}
          max={max}
          step={step}
          value={numericValue}
          onChange={(e) => onChange(Number(e.target.value))}
        />
      </label>
    );
  }

  const inputType =
    field.type === "integer"
      ? "number"
      : field.type === "float"
        ? "number"
        : "text";
  const step =
    field.type === "integer" ? 1 : field.type === "float" ? "any" : undefined;
  return (
    <label style={{ display: "grid", gap: 4 }}>
      <span>{label}</span>
      <input
        type={inputType}
        step={step}
        value={String(value ?? "")}
        onChange={(e) => {
          if (field.type === "integer")
            onChange(
              e.target.value === "" ? "" : Number.parseInt(e.target.value, 10),
            );
          else if (field.type === "float")
            onChange(
              e.target.value === "" ? "" : Number.parseFloat(e.target.value),
            );
          else onChange(e.target.value);
        }}
        style={commonStyle}
      />
      {field.help ? <span className="legend">{field.help}</span> : null}
    </label>
  );
});
