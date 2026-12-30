---
name: worktree
description: Use when a Fluxen task needs an isolated checkout and its scoped changes must return safely to the original working copy.
---

# Isolated checkout

Use this workflow after the user selects isolation. The original checkout
remains the integration target and the canonical audit root. Follow
[Sapling operations](../sapling-operations/SKILL.md) for checkout actions
and [coordination](../../coordination.md) for edit claims and check ownership.

1. Record the absolute source checkout, exact base revision, relevant
   working-copy status including unknown files, assigned paths, and an
   unused destination outside the original checkout. If the task depends
   on pending source edits, record those explicit inputs separately.
   Capture content identity, path type, executable bit, symlink target
   and absence for intentional removals. Use `sl log -r . -T '{node}\n'`
   and `sl status`. Choose a fresh destination if the proposed path exists.
   Never clean or reuse an existing checkout automatically.
2. Check `sl help worktree` and run the read-only `sl worktree list` in the
   original checkout. An advertised command can still reject the backing.
   When supported, use `sl worktree add <destination> --label <task-key> -r <base>`
   and verify the resulting revision and status. Where linked worktrees are
   unavailable, use a supported isolated checkout of the exact base when
   feasible. Apply the [repository VCS policy](../../../AGENTS.md) to any
   fallback and record the actual isolation used.
   If no supported method is available, report the limitation before
   proceeding. Check the exact parent and clean status first. Recheck
   the recorded source inputs and copy only the pending changes needed
   by this task, including unknown files and intentional removals. Verify
   this imported baseline before the first check. Keep its delta separate
   from task output.
3. Keep the audit in the original checkout. Give delegates absolute paths
   to their evidence directories. In isolation, record the full set of
   task-modified, added, moved, and deleted files, including unknown files.
   Inspect the complete final status and compare with the imported
   baseline. Include changes to previously unknown files. Exclude unchanged
   imports and generated data outside the assignment. Review every diff.
4. Compare each path with the base and current destination before transfer.
   Preserve binary contents, executable bits, and symlinks. Reconcile
   overlaps with a three-way comparison, preserving unrelated changes.
   Verify the integrated paths and applicable gates in the original
   checkout. Record the isolated path and transfer result. Follow the VCS
   policy for any history or cleanup action.

## Transfer and cleanup

Treat a rename as an addition plus removal. Verify both endpoints, parent
directories and current source state. Copy only task additions and edits.
Remove a path only when its current state matches the original baseline
and the task deleted it. Preserve unrelated edits, including edits made
after isolation. For conflicts leave the destination untouched until a
safe three-way resolution is available. Report unresolved paths and keep
the isolate accessible.

Review final source status, compare the transferred contents and modes
with the tested state and rerun affected checks only when integrated
inputs differ. Report the isolate path, transfer result and outstanding
conflicts. Leave the isolate for inspection. Cleanup requires a separate
explicit request, fresh status and confirmation that all intended work
was transferred. Never force removal to bypass pending changes. Isolation
grants no authority to commit, push or merge.
