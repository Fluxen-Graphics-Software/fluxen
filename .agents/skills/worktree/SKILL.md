---
name: worktree
description: Use when a MotionForge task needs an isolated checkout and its scoped changes must return safely to the original working copy.
---

# Isolated checkout

1. Record the absolute source checkout, exact base revision, relevant
   working-copy status including unknown files, assigned paths, and an
   unused destination outside the original checkout. If the task depends
   on pending source edits, record those explicit inputs separately.
2. Check `sl help worktree` and run the read-only `sl worktree list` in the
   original checkout. An advertised command can still reject the backing.
   When supported, use `sl worktree add <destination> --label <task-key> -r <base>`
   and verify the resulting revision and status. Where linked worktrees are
   unavailable, use a supported isolated checkout of the exact base when
   feasible. Apply the [repository VCS policy](../../../AGENTS.md) to any
   fallback and record the actual isolation used.
3. Keep the audit in the original checkout. Give delegates absolute paths
   to their evidence directories. In isolation, record the full set of
   task-modified, added, moved, and deleted files, including unknown files.
4. Compare each path with the base and current destination before transfer.
   Preserve binary contents, executable bits, and symlinks. Reconcile
   overlaps with a three-way comparison, preserving unrelated changes.
   Verify the integrated paths and applicable gates in the original
   checkout. Record the isolated path and transfer result. Follow the VCS
   policy for any history or cleanup action.
