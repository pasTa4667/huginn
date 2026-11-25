"""`kobalos` command line entry point."""

import argparse
import sys

from sqlalchemy import text


def _db_check(_: argparse.Namespace) -> int:
    from kobalos.db import get_engine

    with get_engine().connect() as conn:
        version = conn.execute(text("select version()")).scalar_one()
        vector = conn.execute(
            text("select extversion from pg_extension where extname = 'vector'")
        ).scalar()
    print(version)
    print(f"pgvector: {vector or 'NOT INSTALLED (run: uv run alembic upgrade head)'}")
    return 0


def _bpe_train(args: argparse.Namespace) -> int:
    from kobalos.tokenizer.training import train_text_file

    train_text_file(args.input, args.vocab_size, args.sample)
    return 0


def _bpe_train_hf(args: argparse.Namespace) -> int:
    from kobalos.tokenizer.training import train_huggingface_dataset

    run_dir = train_huggingface_dataset(
        output_root=args.output_root,
        max_rows=args.max_rows,
        vocab_size=args.vocab_size,
        revision=args.revision,
    )
    print(f"trained tokenizer artifact: {run_dir}")
    return 0


def _tariffs_fetch(args: argparse.Namespace) -> int:
    from kobalos.data.truth_social import fetch_archive

    try:
        snapshot = fetch_archive(output_root=args.output_root)
    except (OSError, ValueError) as exc:
        print(f"tariffs fetch: {exc}", file=sys.stderr)
        return 1
    print(f"preserved archive snapshot: {snapshot}")
    return 0


def _tariffs_prepare(args: argparse.Namespace) -> int:
    from kobalos.tariffs.dataset import prepare_candidates

    try:
        batch = prepare_candidates(args.snapshot, output_root=args.output_root)
    except (OSError, ValueError) as exc:
        print(f"tariffs prepare: {exc}", file=sys.stderr)
        return 1
    print(f"prepared candidate review batch: {batch}")
    print("Labels are blank. Review counts, exclusions, duplicates, and guide at checkpoint A.")
    return 0


def _tariffs_freeze(args: argparse.Namespace) -> int:
    import json

    from kobalos.tariffs.dataset import freeze_dataset

    try:
        dataset = freeze_dataset(
            args.labeling_directory,
            output_root=args.output_root,
            review_approved=args.approve_review,
        )
    except (OSError, ValueError) as exc:
        print(f"tariffs freeze: {exc}", file=sys.stderr)
        return 1
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    print(f"frozen chronological dataset: {dataset}")
    for split, counts in manifest["counts"].items():
        print(f"{split}: {json.dumps(counts, sort_keys=True)}")
    for warning in manifest["class_warnings"]:
        print(f"WARNING: {warning}")
    print(
        "Stop at checkpoint B: approve split assignments, counts, and limitations before training."
    )
    return 0


def _tariffs_smoke(args: argparse.Namespace) -> int:
    from kobalos.tariffs.model import run_smoke

    try:
        losses = run_smoke()
    except (ValueError, RuntimeError) as exc:
        print(f"tariffs smoke: {exc}", file=sys.stderr)
        return 1
    print("Tiny randomly initialized BERT, synthetic IDs, CPU; not a useful trained model.")
    print(" ".join(f"{name}={value:.6f}" for name, value in losses.items()))
    for name in ("encoder", "tariff_head", "impact_head"):
        print(f"{name}: finite nonzero gradients")
    return 0


def _tariffs_train(args: argparse.Namespace) -> int:
    import json

    from kobalos.tariffs.training import train_dataset

    try:
        result = train_dataset(
            args.dataset,
            output_root=args.output_root,
            checkpoint_b_approved=args.approve_checkpoint_b,
            smoke_steps=args.smoke_steps,
            inspect_truncation=args.inspect_truncation,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"tariffs train: {exc}", file=sys.stderr)
        return 1
    if args.inspect_truncation:
        print(json.dumps(result, indent=2))
    else:
        print(f"saved local training run: {result}")
    return 0


def _tariffs_predict(args: argparse.Namespace) -> int:
    import json

    from kobalos.tariffs.inference import predict

    try:
        result = predict(args.run, text=args.text)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"tariffs predict: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


def _tariffs_evaluate(args: argparse.Namespace) -> int:
    from kobalos.tariffs.evaluation import evaluate_run

    try:
        result = evaluate_run(
            args.run,
            dataset=args.dataset,
            split=args.split,
            output_root=args.output_root,
            checkpoint_c_approved=args.approve_checkpoint_c,
            final_test_approved=args.approve_final_test,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"tariffs evaluate: {exc}", file=sys.stderr)
        return 1
    print(f"saved local evaluation report: {result}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="kobalos")
    sub = parser.add_subparsers(dest="command", required=True)

    db = sub.add_parser("db", help="database utilities").add_subparsers(
        dest="db_command", required=True
    )
    db.add_parser("check", help="verify connectivity and pgvector").set_defaults(func=_db_check)

    bpe = sub.add_parser("bpe", help="tokenizer utilities").add_subparsers(
        dest="bpe_command", required=True
    )
    train = bpe.add_parser("train", help="train a BPE model on a text file")
    train.add_argument("input", help="path to a UTF-8 text file")
    train.add_argument("--vocab-size", type=int, default=1000)
    train.add_argument("--sample", type=int, default=5, help="words to round-trip as a demo")
    train.set_defaults(func=_bpe_train)

    train_hf = bpe.add_parser("train-hf", help="train on a Hugging Face dataset")
    train_hf.add_argument("--max-rows", type=int, default=1000)
    train_hf.add_argument("--vocab-size", type=int, default=8000)
    train_hf.add_argument("--revision", default="main", help="Hugging Face dataset revision")
    train_hf.add_argument("--output-root", default="data/tokenizer/runs")
    train_hf.set_defaults(func=_bpe_train_hf)

    tariffs = sub.add_parser("tariffs", help="local tariff-post experiment").add_subparsers(
        dest="tariffs_command", required=True
    )
    fetch = tariffs.add_parser(
        "fetch",
        help="preserve the pinned public archive (64 MiB limit, 30s socket timeout)",
        description="Preserve the approved public archive and provenance; no credentials needed.",
    )
    fetch.add_argument("--output-root", default="data/tariffs/sources")
    fetch.set_defaults(func=_tariffs_fetch)

    prepare = tariffs.add_parser(
        "prepare",
        help="export offline candidate CSVs and a draft labeling guide",
        description=(
            "Clean a verified local snapshot; export the earliest 300 provisional candidates, "
            "ordered replacements, and review audits. No network, labels, or approval."
        ),
    )
    prepare.add_argument("snapshot", help="directory containing archive.json and manifest.json")
    prepare.add_argument("--output-root", default="data/tariffs/labeling")
    prepare.set_defaults(func=_tariffs_prepare)

    freeze = tariffs.add_parser(
        "freeze",
        help="validate approved labels and preserve chronological 200/50/50 splits",
        description=(
            "Offline strict validation of unchanged context, labels, replacements, and duplicates. "
            "Publishes a unique local dataset; missing classes require checkpoint B review."
        ),
    )
    freeze.add_argument("labeling_directory", help="prepared batch with reviewed labeling CSVs")
    freeze.add_argument("--output-root", default="data/tariffs/datasets")
    freeze.add_argument(
        "--approve-review",
        action="store_true",
        help="attest checkpoint A and approval of labels, exclusions, and duplicate decisions",
    )
    freeze.set_defaults(func=_tariffs_freeze)

    smoke = tariffs.add_parser(
        "smoke",
        help="check two-head losses and gradients on a tiny random BERT (offline, CPU)",
        description=(
            "One backward pass with synthetic token IDs; no downloads, real posts, "
            "tokenizer, training run, or saved artifacts. This model is not useful for prediction."
        ),
    )
    smoke.set_defaults(func=_tariffs_smoke)

    tariff_train = tariffs.add_parser(
        "train",
        help="fine-tune pinned BERT on approved frozen data (CPU)",
        description=(
            "Download pinned public BERT weights/vocabulary if not cached; train on 200 posts, "
            "select on 50 validation posts only. Never evaluates the test split. "
            "Inspect truncation before a full run; checkpoint B approval is required."
        ),
    )
    tariff_train.add_argument("dataset", help="verified frozen 300-post dataset directory")
    tariff_train.add_argument("--output-root", default="data/tariffs/runs")
    tariff_train.add_argument(
        "--approve-checkpoint-b",
        action="store_true",
        help="attest split/label/class-limitations/model-default approval",
    )
    tariff_train.add_argument(
        "--smoke-steps", type=int, help="1–25 training-only updates; no validation selection"
    )
    tariff_train.add_argument(
        "--inspect-truncation",
        action="store_true",
        help="report train/validation truncated IDs/lengths; no updates or run",
    )
    tariff_train.set_defaults(func=_tariffs_train)

    predict = tariffs.add_parser(
        "predict",
        help="predict text with a selected local run (offline, CPU)",
        description=(
            "Load only saved model/tokenizer/settings; no network, database, or dataset access. "
            "Impact is shown only for predicted tariff posts. "
            "Scores are not calibrated market odds."
        ),
    )
    predict.add_argument("run", help="complete validation-selected fine-tune run directory")
    predict.add_argument(
        "--text",
        required=True,
        help="nonempty text, at most 65,536 characters; saved truncation applies",
    )
    predict.set_defaults(func=_tariffs_predict)

    evaluate = tariffs.add_parser(
        "evaluate",
        help="report local model/baseline classification metrics and PNGs (offline, CPU)",
        description=(
            "Evaluate a selected local run on matching frozen data using saved thresholds. "
            "Defaults to validation and requires checkpoint C approval. Test requires a "
            "separate final-test approval and is reserved once per frozen dataset, including "
            "failed attempts. No fitting, tuning, or automatic human approval."
        ),
    )
    evaluate.add_argument("run", help="complete validation-selected fine-tune run directory")
    evaluate.add_argument("--dataset", help="matching dataset directory; defaults to saved path")
    evaluate.add_argument("--split", choices=("validation", "test"), default="validation")
    evaluate.add_argument("--output-root", default="data/tariffs/reports")
    evaluate.add_argument(
        "--approve-checkpoint-c", action="store_true", help="attest model/artifact review approval"
    )
    evaluate.add_argument(
        "--approve-final-test",
        action="store_true",
        help="attest separate human approval of the one final held-out test action",
    )
    evaluate.set_defaults(func=_tariffs_evaluate)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
