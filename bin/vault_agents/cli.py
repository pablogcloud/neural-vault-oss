"""Local subcommands for bin/vault config. Never call the memory server here."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from . import catalog, profile, sources, wizard
from .routing import TASKS, analyze, classify


def register(sub):
    setup = sub.add_parser("setup", help="Review all subscriptions or import a confirmed local inventory")
    setup.add_argument("--inventory", type=Path, help="Merge confirmed plans by ID from local JSON")
    refresh = sub.add_parser("refresh", help="Recheck linked clients and optionally update scores or usage")
    report = sub.add_parser("report", help="Compare all linked plans and models for every task")
    route = sub.add_parser("route", help="Recommend a model without dispatching work or logging a prompt")
    route.add_argument("--task", choices=["auto", *TASKS], default="auto")
    route.add_argument("--stdin", action="store_true", help="Classify a short task description from stdin")
    unlink = sub.add_parser("unlink", help="Remove a local link without changing the provider account")
    unlink.add_argument("plan_id")
    for cmd in (setup, refresh):
        group = cmd.add_mutually_exclusive_group()
        group.add_argument("--catalog", type=Path, help="Read numeric rows from agent-config's aa-intelligence.json")
        group.add_argument("--agent-config", type=Path, help="Read only data/aa-intelligence.json in this checkout")
        group.add_argument("--public-catalog", action="store_true", help="Download public Arena scores and API list prices via LLMBenchmark.ai")
        cmd.add_argument("--usage", type=Path, help="Read agent-config usage-read JSON, matched by exact pool ID")
    for cmd in (report, route):
        cmd.add_argument("--producer-family", help="Exclude that family and unlabeled models from review")
    for cmd in (setup, refresh, report, route, unlink):
        cmd.add_argument("--json", action="store_true", help="Output JSON instead of tables")
        cmd.set_defaults(func=run, _no_config=True)


def _display(result, *, summary=False):
    if not result["plans"]:
        print("No linked plans. Run vault config setup on the machine with your agents.")
        return
    for plan in result["plans"]:
        used = plan["usedPercent"]
        usage = f"{used:g}% used" if used is not None else "no current meter"
        reset = plan["nextReset"] or "unknown"
        print(f"{plan['id']} | {plan['provider']} {plan['plan']} ({plan['billing']})"
              f" | {plan['pressure']}, {usage}, next reset {reset}")
        if plan["pressure"] == "unavailable":
            print("  Check this account and run vault config setup to confirm access and prices again.")
        if plan.get("monthly"):
            print(f"  USD {plan['monthly']:g}/month across {plan.get('tasksPerMonth', '?')} expected tasks")
        if summary:
            print(f"  {len(plan['models'])} linked model settings")
            continue
        for m in plan["models"]:
            label = m["id"] + ("/" + m["effort"] if m.get("effort") else "")
            print(f"  {label}: general {m.get('index', '?')}, coding {m.get('codingIndex', '?')}"
                  f" ({m.get('basis', 'manual')}, {m.get('asOf', 'undated')})")
    for seat, route in result["routes"].items():
        win = route["winner"]
        if win:
            choice = win["plan"] + " / " + win["model"]
            if win["effort"]:
                choice += " (" + win["effort"] + ")"
            value = "free" if win["free"] else f"{win['pointsPerDollar']:.2f} points/adjusted USD"
            print(f"{seat:9} -> {choice} | score {win['quality']:.2f} | USD {win['costUsd']:.5g} | {value}")
        else:
            reasons = sorted({reason for row in route["candidates"] for reason in row["reasons"]})
            print(f"{seat:9} -> no eligible model ({', '.join(reasons)})")
        if summary:
            continue
        for row in route["candidates"]:
            cost = "?" if row["costUsd"] is None else f"{row['costUsd']:.5g}"
            value = "free" if row["free"] else ("?" if row["pointsPerDollar"] is None else f"{row['pointsPerDollar']:.2f}")
            outcome = ", ".join(row["reasons"]) or ("recommended" if row is win else "eligible")
            offer = f", {row['discountPct']:g}% off" if row["discountPct"] else ""
            effort = f" ({row['effort']})" if row["effort"] else ""
            print(f"  {row['plan']} / {row['model']}{effort} | USD {cost}{offer} | {value} points/adjusted USD | {outcome}")
    if summary:
        print("Run vault config report for every model, its value and any exclusion reason.")
    print("\nEstimates only. Confirm availability before dispatch. No task has been sent.")
    if any(m.get("basis") == "arena" for p in result["plans"] for m in p["models"]):
        print(catalog.ATTRIBUTION)


def _setup(data, args, table):
    if args.inventory:
        incoming = profile.validate(profile.read_json(args.inventory))
        if not incoming["plans"]:
            raise ValueError("The inventory needs at least one confirmed plan.")
        merged = {p["id"].casefold(): p for p in data["plans"]}
        for plan in incoming["plans"]:
            if plan.get("source", "manual") != "manual" or any("catalogFields" in m for m in plan["models"]):
                raise ValueError("Import only manual plans. Link live clients interactively.")
            for model in plan["models"]:
                if table:
                    table.apply(model)
            merged[plan["id"].casefold()] = plan
        return {"version": 1, "plans": list(merged.values())}
    if args.json:
        raise ValueError("Use --inventory for non-interactive setup.")
    return wizard.enroll(data, table)


def _run(args):
    data = profile.load()
    command = args.config_command
    task = None
    if command in ("setup", "refresh"):
        table = None
        if args.agent_config:
            table = catalog.local_catalog(args.agent_config.expanduser() / "data" / "aa-intelligence.json")
        elif args.catalog:
            table = catalog.local_catalog(args.catalog)
        elif args.public_catalog:
            try:
                table = catalog.public_catalog()
            except sources.PROBE_ERRORS:
                raise ValueError("Public catalog unavailable. Retry later or use --catalog.") from None
        if command == "setup":
            data = _setup(data, args, table)
            if data is None:
                print("No changes. Link plans later with vault config setup.")
                return
        else:
            for plan in data["plans"]:
                sources.refresh(plan, native=True)
                if table:
                    for model in plan["models"]:
                        table.apply(model, refresh=True)
        if args.usage:
            sources.apply_usage(data, args.usage)
        profile.save(data)
    elif command == "unlink":
        kept = [p for p in data["plans"] if p["id"] != args.plan_id]
        if len(kept) == len(data["plans"]):
            raise ValueError("Unknown plan ID. Run vault config report.")
        data["plans"] = kept
        profile.save(data)
    else:
        if command == "route":
            task = args.task
            if task == "auto":
                text = sys.stdin.read(8193) if args.stdin else ""
                if not text.strip() or len(text) > 8192:
                    raise ValueError("Specify --task or pipe 1-8192 characters with --stdin.")
                task = classify(text)
        for plan in data["plans"]:
            sources.refresh(plan)  # local T3 cache only
    result = analyze(data, task=task, producer_family=getattr(args, "producer_family", None))
    if args.json:
        payload = result if not task else {"task": task, **result["routes"][task]}
        print(json.dumps(payload, allow_nan=False))
    else:
        _display(result, summary=command in ("setup", "refresh", "unlink"))
    if task and not result["routes"][task]["winner"]:
        raise SystemExit(3)


def run(args, _cfg):
    try:
        _run(args)
    except (EOFError, KeyboardInterrupt):
        print("Setup interrupted.", file=sys.stderr)
        raise SystemExit(2) from None
    except (OSError, ValueError) as exc:
        message = str(exc) if type(exc) is ValueError else "Cannot read or write the selected local files."
        print(f"vault config: {message}", file=sys.stderr)
        raise SystemExit(2) from None


def offer():
    run(argparse.Namespace(config_command="setup", inventory=None, catalog=None, agent_config=None, public_catalog=False,
                           usage=None, json=False), {})
