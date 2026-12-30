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

## Local checkpoint and outgoing revisions

Keep checkout, commit, push and merge authorization separate. Do not squash
or rewrite unrelated history. Use the issue explicitly assigned to this work
or a single lowercase scope. Follow the [commit format](../../../AGENTS.md#commit-policy).
Keep the original base and continue outstanding gates after a local checkpoint.

For a requested push verify the actual destination node and each outgoing tip.
Inspect a clean checkout of the exact reviewed revision. Run
`TEST_BASE=<destination-node> make test-affected` through the launch owner.
If the base cannot be established use full applicable [test tiers](../../test-tiers.md).
Include the [boundary checks](../../boundary-audit.md) for scanned inputs and
release assets. Record native interaction scenarios separately from automated
checks. Reuse evidence only for identical source, features and environment.

In a Git-backed checkout verify the hook location and install the
[IDEF gate](../../../docs/architecture-map.md#outgoing-revisions) with
`python3 -B scripts/architecture_pre_push.py install`. Preserve the existing
hook chain. Check each trusted outgoing tip explicitly when using a transport
that may skip local hooks. Use the bounded runner with
`python3 -B scripts/architecture_pre_push.py check FULL_NODE`.
A working-copy correction cannot repair a committed snapshot. Stop on failure,
resolve the cause and check the new revision. Recheck destination and outgoing
identity before push and confirm the resulting destination afterwards.
