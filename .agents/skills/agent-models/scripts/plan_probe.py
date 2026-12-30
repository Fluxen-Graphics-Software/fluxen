"""Report only the local Codex plan class."""

import asyncio
import json
import sys


def tier_for(plan):
    """Map individual subscription classes to policy without inferring a bill."""
    if plan in ("prolite", "pro", "promax"):
        return "pro"
    if plan == "plus":
        return "plus"
    return "unknown"


async def _account_plan():
    server = await asyncio.create_subprocess_exec(
        "codex", "app-server", "--stdio",
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )

    async def request(method, params, number=None):
        message = {"method": method, "params": params}
        if number is not None:
            message["id"] = number
        server.stdin.write(json.dumps(message).encode() + b"\n")
        await server.stdin.drain()
        if number is None:
            return
        while line := await server.stdout.readline():
            reply = json.loads(line)
            if reply.get("id") == number and "method" not in reply:
                return reply["result"]
        raise EOFError

    try:
        await request("initialize", {"clientInfo": {
            "name": "agent_plan_probe", "version": "1"
        }}, 1)
        await request("initialized", {})
        result = await request("account/read", {"refreshToken": False}, 2)
        account = result.get("account") or {}
        return account.get("planType") if account.get("type") == "chatgpt" else None
    finally:
        server.stdin.close()
        try:
            await asyncio.wait_for(server.wait(), timeout=2)
        except asyncio.TimeoutError:
            if server.returncode is None:
                server.kill()
            await server.wait()


def probe():
    """Return a sanitized tier, falling back to unknown when the CLI is unavailable."""
    try:
        plan = asyncio.run(asyncio.wait_for(_account_plan(), timeout=10))
    except (OSError, EOFError, ValueError, KeyError, AttributeError, TypeError, asyncio.TimeoutError):
        print("Codex plan lookup unavailable.", file=sys.stderr)
        plan = None
    return tier_for(plan)


if __name__ == "__main__":
    print(json.dumps({"tier": probe()}))
