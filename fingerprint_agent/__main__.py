import argparse
import json
import sys
from pathlib import Path

from threadpoolctl import threadpool_limits

from .build import DEFAULT_ARTIFACTS, PROJECT, SEED, build, current_release
from .controller import VARIANTS
from .examples import attach_public_examples
from .planner import EndpointPlanner
from .server import serve
from .workbench import Workbench, load_report


def main():
    parser = argparse.ArgumentParser(prog="python -m fingerprint_agent")
    parser.add_argument("--artifacts", type=Path, default=DEFAULT_ARTIFACTS)
    parser.add_argument("--state-dir", type=Path, default=PROJECT / ".fingerprint")
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("build", help="Train tools, run development experiments and freeze a held-out report.")
    train.add_argument("--data", required=True, type=Path, help="Official competition ZIP or labelled CSV.")
    train.add_argument("--support", type=Path, default=PROJECT / "data/support.csv.gz")
    train.add_argument("--official-only", action="store_true")
    train.add_argument("--seed", type=int, default=SEED)
    web = sub.add_parser("serve", help="Start the local web demo.")
    web.add_argument("--port", type=int, default=8765)
    pred = sub.add_parser("attribute", help="Attribute a passage and display its tool trace.")
    source = pred.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument("--file", type=Path, help="UTF-8 text file")
    pred.add_argument("--budget", type=int, choices=range(1, 4), default=3)
    pred.add_argument("--variant", choices=VARIANTS, default="adaptive")
    exp = sub.add_parser("research", help="Run bounded experiments on development data.")
    exp.add_argument("--budget", type=int, default=3)
    exp.add_argument("--strategy", choices=("guided", "fixed", "no_memory", "llm"), default="guided")
    exp.add_argument("--start", choices=("balanced", "active"), default="balanced")
    for command in (web, exp):
        command.add_argument("--planner-url", help="OpenAI-compatible base URL, including /v1")
        command.add_argument("--planner-model", help="Model identifier for the configured endpoint")
    sub.add_parser("report", help="Print the frozen release report.")
    args = parser.parse_args()
    try:
        with threadpool_limits(limits=1):
            if args.command == "build":
                directory = build(args.data, None if args.official_only else args.support, args.artifacts, args.seed)
                attach_public_examples(args.data, directory)
                print(directory)
                return
            if args.command == "report":
                result = load_report(current_release(args.artifacts))
            else:
                url, model = getattr(args, "planner_url", None), getattr(args, "planner_model", None)
                if bool(url) != bool(model):
                    parser.error("--planner-url and --planner-model must be supplied together.")
                bench = Workbench(args.artifacts, args.state_dir, EndpointPlanner(url, model) if url else None)
                if args.command == "serve":
                    serve(bench, args.port)
                    return
                if args.command == "attribute":
                    text = args.file.read_text(encoding="utf-8-sig") if args.file else args.text
                    result = bench.attribute(text, args.budget, args.variant)
                else:
                    result = bench.experiment(args.budget, args.strategy, args.start)
            if not sys.stdout.isatty():
                sys.stdout.reconfigure(encoding="utf-8")
            print(json.dumps(result, ensure_ascii=False, indent=2))
    except (FileNotFoundError, ValueError, OSError) as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()
