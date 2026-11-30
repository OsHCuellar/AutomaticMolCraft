/** Group plugins by the optional category declared in their manifests. */
export const DEFAULT_TOOL_CATEGORY = "Other Tools";

export type CategorizedTool = { id: string; category?: string };

export function groupToolsByCategory<T extends CategorizedTool>(tools: T[]): Array<{ name: string; tools: T[] }> {
  const groups = new Map<string, { name: string; tools: T[] }>();
  for (const tool of tools) {
    const supplied = (tool.category || "").trim();
    const name = supplied.toLocaleLowerCase() === DEFAULT_TOOL_CATEGORY.toLocaleLowerCase()
      ? DEFAULT_TOOL_CATEGORY
      : supplied || DEFAULT_TOOL_CATEGORY;
    const key = name.toLocaleLowerCase();
    const group = groups.get(key);
    if (group) group.tools.push(tool);
    else groups.set(key, { name, tools: [tool] });
  }
  return [...groups.values()].sort((a, b) => {
    if (a.name === DEFAULT_TOOL_CATEGORY) return 1;
    if (b.name === DEFAULT_TOOL_CATEGORY) return -1;
    return a.name.localeCompare(b.name);
  });
}

export function categoryStorageKey(name: string): string {
  return `molcraft.pluginCategory.${name.trim().toLocaleLowerCase()}`;
}
