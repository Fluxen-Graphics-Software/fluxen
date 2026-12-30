# Fluxen Studio redesign sessions

The user starts seven independent Codex chats in Fluxen and pastes one
prompt into each. The coordinating chat owns
the design decisions and the order of work. Studio S1 retains integration
and the shared check queue. Existing Studio and library assignments keep
their production files. The first round is private design and prototyping.

The [mandatory Fluxen boundary](../AGENTS.md#mandatory-fluxen-studio-boundary)
applies to every prompt. Prototype controls with fixtures. Route missing
engine operations to the library owner and require verified facade support
before integrating a functional path.

## Shared protocol

1. Read the [product roadmap](fluxen-studio-roadmap.md), then the sibling
   Studio AGENTS.md, docs/design.md, docs/sessions.md and docs/coordination.md.
   Use the Studio root for all work. Confirm pwd and sl root. Use the
   Studio scripts/coord.py wrapper with the exact task in your prompt.
   Run sync TASK, pulse and scripts/engine.py status with python3 -B.
   Check for duplicate owners and acknowledge messages. Never borrow a
   registration. Keep the Fluxen checkout read-only.
2. Inspect source, tests and available evidence. Work only inside your
   assigned ignored directory. Use pathless sync for private files. Write
   English artifacts. Keep status.md at the role root and put report.md,
   handoff.json and supporting files in r01. Include source identities,
   assumptions, proposed interfaces, test inputs, expected outcomes,
   actual evidence, limitations and the next dependency. Follow the
   Studio handoff convention. Mark unexecuted cases as pending.
3. No shared edits, manifests, launches or native captures in r01.
   Send proposed checks with exact commands, inputs and finite budgets
   to the coordinator for S1. No additional agents or external actions.
   Freeze the round at READY, resolve board duties and finish the session.
   Report progress in Russian in the visible chat. At intake identify the
   task and scope. At each milestone state what changed, the evidence and
   the next dependency. At handoff include the report path and any blocker.
4. Resume only on a coordinator message. Rejoin with the same task,
   read the latest decision and accepted inputs, and use a fresh round.
   Preserve all other work. If a dependency is missing, deliver independent
   work first and record the precise condition for resumption.

## Coordination and resumption

After manual launch, match each thread to its task and working directory.
The coordinator keeps the Codex thread IDs, accepted artifacts, decisions
and pending dependencies in the private session record. Check thread status
and read the actual reports before resuming anyone. Send a follow-up to
the existing user-launched Codex thread with the accepted inputs, new
scope and round. Record each resumption and summarize it in the lead chat.
A local board message alone cannot restart a closed chat.

| Ready condition | Follow-up |
| --- | --- |
| D2 and D3 publish their interfaces | Reconcile gesture ownership, coordinate units, input precedence and cancellation. Resume affected authors with conflicting traces. |
| D1 and D2 settle style and projection | Resume D4 with the accepted tokens and transform. Ask D1 to resolve missing states. |
| D5 and D6 agree on selection, time and the pinned output | Walk through one correction and export. Resume the owner of each unresolved transition. |
| D1–D6 deliver a coherent proposal | Resume D7 for independent review. Return reproducible failures to the responsible chat. |
| D7 accepts the contracts | Prepare the integration order with S1. Confirm stable inputs, exact ownership and test budgets before assigning production work. |

## Launch prompts

### D1 · Visual system

```text
You are D1, Visual system for Fluxen Studio. Read docs/studio-redesign-sessions.md and docs/fluxen-studio-roadmap.md in Fluxen. Follow the shared protocol and your row. Work only in sibling Studio .planning/redesign/D1/ with task studio-redesign-d1. Define the complete Studio visual language. Inventory every surface. Deliver a token table, state matrix and annotated layouts for Compose and Track at compact and large sizes. Include type, icons, spacing, contrast, focus and reduced motion. Give D4 and D6 measurable rules. Reply in Russian. Show progress in this chat after intake, at each decision or blocker and at handoff. Start r01 now. No production edits, builds, extra agents, commits or pushes. Report READY to the coordinating chat with paths, risks and next dependency. Leave a resumable handoff and finish.
```

### D2 · Graph camera

```text
You are D2, Graph camera for Fluxen Studio. Read docs/studio-redesign-sessions.md and docs/fluxen-studio-roadmap.md in Fluxen. Follow the shared protocol and your row. Work only in sibling Studio .planning/redesign/D2/ with task studio-redesign-d2. Audit canvas projection, fit, resize and Back. Design a uniform camera with pointer anchoring, pan, framing and interruption. Deliver isolated Rust math and deterministic test vectors for round trips, zoom clamps and shallow panels. Publish the transform contract for D3 and D4. Reply in Russian. Show progress in this chat after intake, at each decision or blocker and at handoff. Start r01 now. No production edits, builds, extra agents, commits or pushes. Report READY to the coordinating chat with paths, risks and next dependency. Leave a resumable handoff and finish.
```

### D3 · Graph gestures

```text
You are D3, Graph gestures for Fluxen Studio. Read docs/studio-redesign-sessions.md and docs/fluxen-studio-roadmap.md in Fluxen. Follow the shared protocol and your row. Work only in sibling Studio .planning/redesign/D3/ with task studio-redesign-d3. Design the gesture state machine for mouse and trackpad, pan, pinch, selection, node movement, wires and edge scrolling. Deliver a transition table and isolated Rust test fixtures for interruption, focus loss, undo and grouped moves. Specify camera inputs for D2. Reply in Russian. Show progress in this chat after intake, at each decision or blocker and at handoff. Start r01 now. No production edits, builds, extra agents, commits or pushes. Report READY to the coordinating chat with paths, risks and next dependency. Leave a resumable handoff and finish.
```

### D4 · Graph rendering

```text
You are D4, Graph rendering for Fluxen Studio. Read docs/studio-redesign-sessions.md and docs/fluxen-studio-roadmap.md in Fluxen. Follow the shared protocol and your row. Work only in sibling Studio .planning/redesign/D4/ with task studio-redesign-d4. Redesign cards, ports, wires, groups and the grid. Deliver annotated layouts at three zoom levels, geometry and picking rules, detail thresholds and dense graph cases. Use D1 tokens and D2 projection once accepted. Cover long names and overlapping targets. Reply in Russian. Show progress in this chat after intake, at each decision or blocker and at handoff. Start r01 now. No production edits, builds, extra agents, commits or pushes. Report READY to the coordinating chat with paths, risks and next dependency. Leave a resumable handoff and finish.
```

### D5 · Tracking workflow

```text
You are D5, Tracking workflow for Fluxen Studio. Read docs/studio-redesign-sessions.md and docs/fluxen-studio-roadmap.md in Fluxen. Follow the shared protocol and your row. Work only in sibling Studio .planning/redesign/D5/ with task studio-redesign-d5. Design the Track workspace from a lost point to an accepted correction. Trace Tracker, PlanarPin, analysis revisions, time and undo. Deliver a storyboard, node and action contracts, failure cases and a correction fixture. Define the handoff to D6. Include a future camera solve review. Reply in Russian. Show progress in this chat after intake, at each decision or blocker and at handoff. Start r01 now. No production edits, builds, extra agents, commits or pushes. Report READY to the coordinating chat with paths, risks and next dependency. Leave a resumable handoff and finish.
```

### D6 · Workspace and compositing

```text
You are D6, Workspace and compositing for Fluxen Studio. Read docs/studio-redesign-sessions.md and docs/fluxen-studio-roadmap.md in Fluxen. Follow the shared protocol and your row. Work only in sibling Studio .planning/redesign/D6/ with task studio-redesign-d6. Design Compose, Grade and Tools around a pinned Viewer. Map Inspector, timeline, scopes, menus, dialogs, shortcuts and layout restoration. Deliver annotated layouts and a full screen replacement walkthrough with explicit graph edits, A/B and Write. Coordinate with D1 and D5. Reply in Russian. Show progress in this chat after intake, at each decision or blocker and at handoff. Start r01 now. No production edits, builds, extra agents, commits or pushes. Report READY to the coordinating chat with paths, risks and next dependency. Leave a resumable handoff and finish.
```

### D7 · Independent UX verification

```text
You are D7, Independent UX verification for Fluxen Studio. Read docs/studio-redesign-sessions.md and docs/fluxen-studio-roadmap.md in Fluxen. Follow the shared protocol and your row. Work only in sibling Studio .planning/redesign/D7/ with task studio-redesign-d7. Independently audit the current graph UX. Deliver a reproducible native mouse and trackpad protocol, deterministic traces, baseline measurement definitions and an acceptance matrix. Include graph drift, latency, accidental edits, keyboard access, undo and unchanged output. Review D1–D6 when resumed. Reply in Russian. Show progress in this chat after intake, at each decision or blocker and at handoff. Start r01 now. No production edits, builds, extra agents, commits or pushes. Report READY to the coordinating chat with paths, risks and next dependency. Leave a resumable handoff and finish.
```

