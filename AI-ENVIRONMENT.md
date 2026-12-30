# Fluxen agent environment

Start with [AGENTS.md](AGENTS.md). Both assistant entry points share its route
selection and [local skill catalog](AGENTS.md#repository-skills). Inspect the
host's available tools, roles and model controls before assigning work.

| Capability | When to use it |
| --- | --- |
| Context7 | Current dependency APIs and supported versions |
| Serena | Source navigation, references and symbol changes |
| LLDB | Native failure analysis and stack inspection |
| Tavily | External research when required |
| Sequential Thinking | Optional decomposition of complex investigations |
| open-gsd/gsd-core | GSD planning and execution when installed |
| mattpocock/skills | Additional engineering, review and writing guidance when installed |

These are host capabilities. No personal configuration, tokens or global
installation is bundled. Prefer the actual tools available for the requested
operation. Record gaps that affect verification. Keep the four local
[pipelines](.agents/pipelines/README.md) usable without optional extensions.

Resolve the [role profile](.agents/skills/agent-models/SKILL.md) for each
assignment. When a named persona is unavailable, supply its role file and
specialist contract to a supported delegate. Record effective settings,
independence and [handoff evidence](.agents/skills/agent-handoffs/SKILL.md).
If dispatch is unavailable keep independent gates visibly pending.

Local coordination uses Python 3, Sapling and a shared user session directory.
Use the [launcher](.agents/coordination.md) for checks. Make recipes select
Cargo, native tools and device prerequisites according to the
[build contract](.agents/skills/build-system/SKILL.md). For native interaction
identify the actual process, terminal or window and required permissions.
For visual changes inspect the generated pixels using the
[visual oracle](.agents/skills/motionforge-visual-oracle/SKILL.md) and report
any unobserved cases. A headless gate alone cannot certify visual quality.
