---
name: issue-evidence
description: Collect reproducible MotionForge bug evidence from supplied issues, QA reports, media, and connected CI or tracker logs.
---

# Issue and service evidence

1. Read the supplied issue, relevant discussion and attachments. Use the
   authorized read-only connection when available. Record which source and
   artifact each observation came from, device/backend and toolchain,
   exact inputs, steps, expected behavior, and observed result.
2. For CI, identify the exact revision, job and command. Separate setup
   errors, failures of the intended assertion, unavailable prerequisites,
   and local reproductions. Preserve the minimum log excerpt needed to
   explain the result and link it to the defect or acceptance ID.
3. Keep credentials and sensitive trace fields out of shell arguments,
   evidence and chat. Use existing credential handling. Capture redacted
   excerpts for handoffs and record unavailable evidence explicitly.
   External writes follow the user's authorization.
4. Hand the [test implementer](../../test-implementer.md) a bounded
   reproduction with a deterministic fixture or a description of the
   required device. Use synthetic input when it reproduces the same relevant
   behavior. Keep user recordings distinct from a reproduced result.
