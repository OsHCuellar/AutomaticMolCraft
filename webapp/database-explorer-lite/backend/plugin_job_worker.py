"""Child-process entry point used by plugin_jobs.py (not an HTTP server)."""
from __future__ import annotations

import json
import os
import sys
import traceback
import uuid
from pathlib import Path

from tool_runtime import discover_tools, run_tool


def main() -> int:
    if len(sys.argv) != 4:
        raise RuntimeError("Expected job ID, input path and result path")
    job_id, input_file, output_file = sys.argv[1:]
    if not job_id or not job_id.isalnum():
        raise RuntimeError("Invalid job ID")
    payload = json.loads(Path(input_file).read_text(encoding="utf-8"))
    status = json.loads((Path(input_file).parent / "status.json").read_text(encoding="utf-8"))
    tool_id = status["toolId"]
    tools, _ = discover_tools()
    spec = next((tool for tool in tools if tool.id == tool_id), None)
    if spec is None:
        raise RuntimeError(f"Plugin {tool_id} no longer exists")
    result = run_tool(spec, payload["dataset"], payload.get("params", {}))
    dest = Path(output_file)
    temp = dest.with_name(f".{dest.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temp.open("x", encoding="utf-8") as file:
            os.chmod(temp, 0o600)
            json.dump(result, file, ensure_ascii=False, allow_nan=False)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temp, dest)
    finally:
        temp.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(1)
