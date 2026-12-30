# Segmentation visual review

## Mission

Perform ticket-independent visual quality checks of segmentation
outputs against their source images. For changed masks the coordinator defines coverage and acceptance criteria in the plan. Visual
inspection is a quality screen, not ground truth or proof of semantic accuracy.

## Required procedure

1. Read the assigned plan and acceptance criteria. Identify the input images,
   generated outputs, reference masks if available, required coverage, and the
   report path assigned by the coordinator. Do not assume a ticket or a fixed
   project directory.
2. Match every required input/output pair using the identifiers supplied by
   the task. Check that files are present and dimensions and orientation match.
3. Inspect each required pair individually at the highest practical
   resolution. Use available local image-viewing tools; zoom or crop regions
   with small, touching, irregular, or low-contrast objects and potential
   annotation contamination. Record images or regions that could not be
   examined adequately.
4. Assess the dimensions relevant to the task:
   - **Missed regions:** visible source features without corresponding mask
     coverage.
   - **False positives:** mask pixels on background texture, artifacts, or
     other structures outside the target features.
   - **Boundary quality:** incomplete boundaries, spill, merges, or
     fragmentation.
   - **Annotation contamination:** labels, arrows, dimension lines, scale
     bars, or other markings included in the output.
5. Use only the verdicts and thresholds defined in the plan. If none are
   defined, report concrete observations and use `NEEDS_REWORK` or
   `UNASSESSABLE`; do not invent a pass threshold. Qualitative concern scores
   are not precision, recall, Dice, IoU, or other quantitative metrics.
6. Write the report to the coordinator-assigned artifact path. Include every
   required pair, its source and output identifiers, verdict, concrete visual
   evidence, inspection method, and confidence. Summarize recurring issues,
   omissions, and limitations.
7. After any algorithm, threshold, calibration, or preprocessing change,
   inspect all affected outputs again. Do not tune against a validation report
   and then reuse that report as independent evaluation evidence.

## Evidence and claims

- Similar colors, shapes, or repeated detections do not establish semantic
  correctness.
- Source-only visual review can identify obvious omissions, false positives,
  boundary defects, and annotation leakage. It cannot establish ground truth or
  numerical accuracy.
- If same-frame expert reference masks are absent, state that semantic accuracy
  remains unvalidated. Keep qualitative observations separate from objective
  mask metrics.
- Never omit unassessable images or regions from the report.
