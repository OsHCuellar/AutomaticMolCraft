# Visualize general analysis tables (Stage 3)

The Visualization toolbar includes two table-level plot types alongside the existing per-molecule scatter/histogram/3D plots:

- **2D Scatter · Full Data:** Draws one or more numeric X/Y column pairs from a saved analysis table. Optional `y = x` reference. Intended for arbitrary numerical relationships (not exclusively MI).
- **Histogram · Full Data:** Draws either a one-column frequency distribution or grouped numerical bars by a chosen category column.

Each uses the same schema-v1 result data from `GET /analysis-results` and `GET /analysis-results/{result_id}`. They do not require a compiled molecular dataset. A panel can show any saved result, not only one from the currently selected dataset; review the displayed provenance.

Use the refresh control to discover results from newly finished asynchronous plugins. The download button exports a scalable SVG that preserves text and vector graphics.

See `STAGE3_SETUP.md` for steps to import an arbitrary CSV/ZIP tabular analysis and example plotting configurations.

The frontend is visualization-only. It never recomputes the analysis. Future plugins should return the validated `addAnalysis` result using the Stage 1 contract, and the same panels can display it without method-specific frontend logic.
