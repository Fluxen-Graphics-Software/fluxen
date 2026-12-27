---
name: agent-models
description: Select and record available model and reasoning settings for delegated MotionForge roles before dispatch or resume.
---

# Agent models

Use the active host's dispatch controls and the model assignment policy in
[delivery policy](../../delivery-policy.md#model-cost-policy). The root stays the coordinator. A role profile
expresses a preference that applies when the host supports it.

| Responsibility | Profile |
| --- | --- |
| Repository inventory, evidence collection, prescribed test runs | Economical |
| Scoped test or product implementation, routine trace interpretation | Engineering |
| Independent diagnosis, architecture, concurrency review, final technical judgment | Judgment |
| Cross-module optimization research or nontrivial algorithm alternatives | Deep judgment |
| Visual oracle and mask/edge comparison | Image-capable judgment |

For lightweight T0/T1 shared-checkout work, inherit the available model and effort unless a
different choice is explicitly needed; no separate model record is required.

For formal tasks:

1. Inspect which agent types, models, efforts, and context modes the current
   dispatcher advertises. Use authorized controls. Prefer the smallest
   adequate setting and retain the route's independent roles.
2. If overrides require fresh context, supply the exact role, source state,
   task and input paths, ownership, dependency receipts, and outputs from
   the [handoff assignment](../agent-handoffs/SKILL.md). Use inherited settings
   if no override is available and inheritance can do the assigned work.
3. Record the role, wave and round, requested profile, actual model/effort
   if confirmed, context mode, and fallback in the pipeline's `MODELS.md`.
   Mark inherited or unknown settings explicitly. Recheck on resume if the
   dispatcher or role changes. Use the same role for a scoped retry when
   independence permits.
