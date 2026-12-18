"""Standalone offline CLI for Caligo (analyze, validate, generate, evaluate)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from caligo.analyzer.io import parse_csv_text, parse_json_payload
from caligo.analyzer.learner import learn_portable_model
from caligo.core.schema import GenerationPolicy, PortableModel, PrivacyPolicy
from caligo.evaluation.evaluator import evaluate_model_and_data
from caligo.generator.engine import generate_dataset
from caligo.privacy.engine import audit_portable_model


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="caligo", description="Caligo offline synthetic data CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_an = sub.add_parser("analyze", help="Learn a portable .caligo.yaml model from CSV or JSON")
    p_an.add_argument("--input", required=True, help="Input CSV or JSON file path")
    p_an.add_argument("--output", required=True, help="Output .caligo.yaml file path")
    p_an.add_argument("--model-id", default="learned_model")
    p_an.add_argument("--entity", default="records")
    p_an.add_argument("--profile", choices=["fidelity", "balanced", "privacy"], default="balanced")

    p_val = sub.add_parser("validate", help="Audit a portable model file with Model Sanitizer")
    p_val.add_argument("--model", required=True, help="Path to .caligo.yaml or .caligo.json")

    p_gen = sub.add_parser("generate", help="Generate deterministic synthetic data offline")
    p_gen.add_argument("--model", required=True, help="Path to .caligo.yaml or .caligo.json")
    p_gen.add_argument("--rows", type=int, default=100)
    p_gen.add_argument("--seed", type=int, default=42)
    p_gen.add_argument("--output", default="-", help="Output JSON path or '-' for stdout")

    p_ev = sub.add_parser("evaluate", help="Evaluate a portable model (offline or vs source JSON)")
    p_ev.add_argument("--model", required=True, help="Path to .caligo.yaml or .caligo.json")
    p_ev.add_argument("--source", default=None, help="Optional source JSON file for fidelity/privacy checks")
    p_ev.add_argument("--seed", type=int, default=42)

    args = parser.parse_args(argv)

    if args.cmd == "analyze":
        in_path = Path(args.input)
        text = in_path.read_text(encoding="utf-8")
        if in_path.suffix.lower() == ".csv":
            datasets = {args.entity: parse_csv_text(text)}
        else:
            datasets = parse_json_payload(text, default_entity=args.entity)
        policy = PrivacyPolicy.from_profile(args.profile)
        model = learn_portable_model(datasets, model_id=args.model_id, policy=policy)
        Path(args.output).write_text(
            yaml.safe_dump(model.model_dump(mode="json"), sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        print(json.dumps({"saved": args.output, "model_id": model.model_id, "digest": model.model_digest}, indent=2))
        return 0

    if args.cmd == "validate":
        raw = yaml.safe_load(Path(args.model).read_text(encoding="utf-8"))
        model = PortableModel.model_validate(raw)
        audit = audit_portable_model(model)
        print(json.dumps(audit, indent=2))
        return 0 if audit["passed"] else 1

    if args.cmd == "generate":
        raw = yaml.safe_load(Path(args.model).read_text(encoding="utf-8"))
        model = PortableModel.model_validate(raw)
        counts = {e: args.rows for e in model.entities}
        res = generate_dataset(model, GenerationPolicy(seed=args.seed, counts=counts))
        out_json = json.dumps(res, indent=2, ensure_ascii=False)
        if args.output == "-":
            print(out_json)
        else:
            Path(args.output).write_text(out_json, encoding="utf-8")
            print(json.dumps({"saved": args.output, "counts": res["counts"], "throughput_rps": res["throughput_rps"]}))
        return 0

    if args.cmd == "evaluate":
        raw = yaml.safe_load(Path(args.model).read_text(encoding="utf-8"))
        model = PortableModel.model_validate(raw)
        source_data = None
        if args.source:
            source_data = parse_json_payload(Path(args.source).read_text(encoding="utf-8"))
        report = evaluate_model_and_data(model, source_data=source_data, seed=args.seed)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0 if report["summary"]["overall_status"] == "PASS" else 1

    return 1


if __name__ == "__main__":
    sys.exit(main())
