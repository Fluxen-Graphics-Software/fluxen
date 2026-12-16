---
name: sapling-operations
description: Use before an explicitly authorized commit, push, merge, bookmark change, or other Sapling history or checkout mutation in MotionForge.
---

# Sapling operations

Follow the authorization and commit policy in [AGENTS.md](../../../AGENTS.md).
For isolated work, use [worktree](../worktree/SKILL.md).

- Inspect `sl status`, the exact task diff and base revision before changing
  state. Treat added files as tracked by Sapling, while selecting the
  task-owned file set explicitly at commit time.
- Use the required subject and body in a message file. Pass the intended
  files with `sl commit -l <message-file> <paths>` and verify the resulting
  changeset and full message.
- Before an authorized push, inspect `sl path`, resolve the intended revision
  and branch, and reconcile unexpected concurrent changes. Push that reviewed
  revision with `sl push --rev <revision> --to <branch>`. Use the destination
  established by the task or repository configuration.
- After a checkout, shelf restore, or history change, verify the working
  revision and inspect affected paths before resuming.
