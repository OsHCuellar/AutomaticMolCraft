/**
 * Generic, declarative display conditions for optional plugin input fields.
 * This is a presentation helper only: the backend still validates all inputs.
 */
export type ToolFieldVisibilityCondition = {
  field: string;
  equals?: string | number | boolean;
  fileExtensions?: string[];
};

export function isToolFieldVisible(
  conditions: ToolFieldVisibilityCondition[] | undefined,
  values: Record<string, unknown>,
): boolean {
  if (!conditions?.length) return true;
  return conditions.every((condition) => {
    const actual = values[condition.field];
    if (condition.equals !== undefined && actual !== condition.equals) return false;
    if (condition.fileExtensions) {
      const filename = actual && typeof actual === "object" && "name" in actual
        ? (actual as { name?: unknown }).name
        : undefined;
      if (typeof filename !== "string") return false;
      const suffix = filename.slice(filename.lastIndexOf(".")).toLowerCase();
      if (!condition.fileExtensions.some((ext) => ext.toLowerCase() === suffix)) return false;
    }
    return true;
  });
}
