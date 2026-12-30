# Shared check queue

Use [check_queue.py](../../../scripts/check_queue.py) from the original POSIX checkout for a wave of related work. Cargo, GPU, examples and any other queued checks share the [session launcher](../../coordination.md#launching-checks) lock across local checkouts. Only the coordinator dispatches. Direct commands outside this queue cannot see the lock.

## Prepare and submit

The coordinator groups compatible requirements into one command before agents subscribe. Use multiple Cargo packages or test filters together where appropriate. Separate incompatible feature sets, adapter policies, fixture versions and test stages. Give each command an immutable wave and batch name. Label its inputs with the source revision and a distinct working-copy or fixture snapshot. The coordinator verifies this label against the actual inputs before dispatch and on resume. Include required non-secret environment overrides directly in the argument vector using env. Requests and logs are readable by collaborators.

Each agent submits its subscription, then continues with independent work. The queue keeps one result per wave and batch and rejects conflicting inputs, timeouts and commands under the same name. Example in zsh or Bash from the repository root:

```sh
spec=(--wave patch-green --batch graph --input a1b13783c3ea-integrated1
      --timeout-seconds 300 -- cargo test -p fluxen --no-default-features --test segmented_execution)
python3 scripts/check_queue.py submit --subscriber graph-owner "${spec[@]}"
python3 scripts/check_queue.py submit --subscriber reviewer "${spec[@]}"
python3 scripts/check_queue.py status --wave patch-green
```

Wave, batch, input and subscriber labels start with an alphanumeric character and may also contain dots, underscores or hyphens.

## Dispatch and distribute

Once the inputs are ready, the coordinator reviews the request list, prioritizes prerequisites and repeats only the approved arguments. Each invocation runs one batch through [run_with_timeout.py](../../../scripts/run_with_timeout.py). No submitted command executes automatically.

```sh
python3 scripts/check_queue.py run "${spec[@]}"
python3 scripts/check_queue.py status --subscriber graph-owner
```

The returned JSON includes the subscriber list. Forward the verdict, elapsed time and evidence paths to each active subscriber. Agents resuming later can read the same results by subscriber. Inspect logs for skipped adapters or unrelated failures before accepting evidence. A zero exit alone establishes process success.

Requests and results persist under `.planning/fluxen-1-0/queue/<wave>/<batch>.json` alongside a combined output log. Exit 75 with a dispatcher-busy diagnostic leaves the request queued. Timeout 124 fails the gate. A rejected request exits 2. A dispatched command returns its own exit status and cannot be dispatched a second time. Use a fresh batch for any justified retry after correcting the cause.

## Interrupted dispatch

SIGINT and SIGTERM ask the bounded runner to terminate the command group. A forced shutdown may leave a running record. After confirming that the runner and descendants have stopped, repeat the original reviewed specification with `python3 scripts/check_queue.py abandon "${spec[@]}"`. The dispatcher refuses this transition while its lock is held. This marks the stale record interrupted, preserves the log and permits subsequent batches. No job retries on restart.
