"""`huginn` command line entry point."""

import argparse
import os
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager

from sqlalchemy import text


def _db_check(_: argparse.Namespace) -> int:
    from huginn.db import get_engine

    with get_engine().connect() as conn:
        version = conn.execute(text("select version()")).scalar_one()
        vector = conn.execute(
            text("select extversion from pg_extension where extname = 'vector'")
        ).scalar()
    print(version)
    print(f"pgvector: {vector or 'NOT INSTALLED (run: uv run alembic upgrade head)'}")
    return 0


def _bpe_train(args: argparse.Namespace) -> int:
    from huginn.tokenizer.training import train_text_file

    train_text_file(args.input, args.vocab_size, args.sample)
    return 0


def _bpe_train_hf(args: argparse.Namespace) -> int:
    from huginn.tokenizer.training import train_huggingface_dataset

    run_dir = train_huggingface_dataset(
        output_root=args.output_root,
        max_rows=args.max_rows,
        vocab_size=args.vocab_size,
        revision=args.revision,
    )
    print(f"trained tokenizer artifact: {run_dir}")
    return 0


def _tariffs_fetch(args: argparse.Namespace) -> int:
    from huginn.data.truth_social import fetch_archive

    try:
        snapshot = fetch_archive(output_root=args.output_root)
    except (OSError, ValueError) as exc:
        print(f"tariffs fetch: {exc}", file=sys.stderr)
        return 1
    print(f"preserved archive snapshot: {snapshot}")
    return 0


def _tariffs_prepare(args: argparse.Namespace) -> int:
    from huginn.tariffs.dataset import prepare_candidates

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

    from huginn.tariffs.dataset import freeze_dataset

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
    from huginn.tariffs.model import run_smoke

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

    from huginn.tariffs.training import train_dataset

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

    from huginn.tariffs.inference import predict

    try:
        result = predict(args.run, text=args.text)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"tariffs predict: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


def _tariffs_evaluate(args: argparse.Namespace) -> int:
    from huginn.tariffs.evaluation import evaluate_run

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


def _vehicles_evaluate(args: argparse.Namespace) -> int:
    from huginn.vehicles.evaluation import evaluate_run

    try:
        result = evaluate_run(
            args.run,
            dataset=args.dataset,
            split=args.split,
            output_root=args.output_root,
            approve_checkpoint_c=args.approve_checkpoint_c,
            approve_final_test=args.approve_final_test,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"vehicles evaluate: {exc}", file=sys.stderr)
        return 1
    print(result)
    return 0


def _vehicles_train(args: argparse.Namespace) -> int:
    from huginn.vehicles.training import train_dataset

    try:
        run = train_dataset(
            args.dataset,
            output_root=args.output_root,
            approve_checkpoint_b=args.approve_checkpoint_b,
            smoke_steps=args.smoke_steps,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"vehicles train: {exc}", file=sys.stderr)
        return 1
    print(run)
    return 0


def _vehicles_predict(args: argparse.Namespace) -> int:
    import json

    from huginn.vehicles.training import predict

    try:
        print(json.dumps(predict(args.run, args.image), allow_nan=False))
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"vehicles predict: {exc}", file=sys.stderr)
        return 1
    return 0


def _vehicles_freeze(args: argparse.Namespace) -> int:
    import json

    from huginn.vehicles.dataset import freeze_dataset

    try:
        frozen = freeze_dataset(
            args.labeling_directory,
            output_root=args.output_root,
            review_approved=args.approve_review,
            parent_dataset=args.parent_dataset,
        )
    except (OSError, ValueError) as exc:
        print(f"vehicles freeze: {exc}", file=sys.stderr)
        return 1
    manifest = json.loads((frozen / "manifest.json").read_text(encoding="utf-8"))
    print(f"frozen vehicle dataset: {frozen}")
    print(f"snapshot: {manifest['source']['snapshot_path']}")
    print(f"review batch: {manifest['labeling']['batch_id']}")
    print(f"holdout: {manifest['holdout']['holdout_id']}")
    for name, counts in manifest["counts"].items():
        print(f"{name}: {counts['total']} images; {counts['groups']} groups; {counts['classes']}")
    print("Stop at checkpoint B; training is not approved.")
    return 0


def _vehicles_prepare(args: argparse.Namespace) -> int:
    from huginn.vehicles.dataset import prepare_candidates

    try:
        batch = prepare_candidates(
            args.snapshot,
            candidate_count=args.candidate_count,
            seed=args.seed,
            output_root=args.output_root,
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"vehicles prepare: {exc}", file=sys.stderr)
        return 1
    print(f"prepared vehicle review batch: {batch}")
    print("Labels and duplicate decisions are blank. Stop at checkpoint A after visual review.")
    return 0


def _vehicles_import(args: argparse.Namespace) -> int:
    import json

    from huginn.vehicles.source import import_snapshot

    try:
        snapshot = import_snapshot(args.source, output_root=args.output_root)
    except (OSError, ValueError) as exc:
        print(f"vehicles import: {exc}", file=sys.stderr)
        return 1
    manifest = json.loads((snapshot / "manifest.json").read_text(encoding="utf-8"))
    print(f"preserved vehicle snapshot: {snapshot}")
    print(f"files: {manifest['file_count']}; bytes: {manifest['total_bytes']}")
    return 0


def _background_sample(args: argparse.Namespace) -> int:
    import json

    from huginn.vehicles.background_eval import sample_eval_set

    try:
        eval_set = sample_eval_set(args.snapshot, seed=args.seed, output_root=args.output_root)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"vehicles background sample: {exc}", file=sys.stderr)
        return 1
    manifest = json.loads((eval_set / "manifest.json").read_text(encoding="utf-8"))
    print(f"sampled evaluation set: {eval_set}")
    print(
        f"counts: {json.dumps(manifest['counts'])}; undecodable skipped: {manifest['undecodable']}"
    )
    return 0


def _background_reference(args: argparse.Namespace) -> int:
    from huginn.vehicles.background_eval import draft_references

    def log(line: str) -> None:
        print(line, file=sys.stderr, flush=True)

    try:
        references = draft_references(args.eval_set, threads=args.threads, log=log)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"vehicles background reference: {exc}", file=sys.stderr)
        return 1
    print(f"drafted teacher references: {references}")
    print(f"review sheets: {references / 'sheets'}")
    print(
        f"Stop: fill {references / 'review.csv'} with accepted or excluded (+ reason) "
        "for every row, judging each cutout on dark and light; never fix masks."
    )
    return 0


def _background_freeze(args: argparse.Namespace) -> int:
    import json

    from huginn.vehicles.background_eval import freeze_eval_set

    try:
        frozen = freeze_eval_set(args.eval_set, output_root=args.output_root)
    except (OSError, ValueError, KeyError) as exc:
        print(f"vehicles background freeze: {exc}", file=sys.stderr)
        return 1
    manifest = json.loads((frozen / "manifest.json").read_text(encoding="utf-8"))
    counts = manifest["counts"]
    print(f"frozen evaluation set: {frozen}")
    print(f"total: {json.dumps(counts['total'])}")
    for group in ("category", "tag"):
        for name, value in counts[group].items():
            print(f"{group} {name}: {json.dumps(value)}")
    for warning in manifest["warnings"]:
        print(f"WARNING: {warning}")
    return 0


def _background_benchmark(args: argparse.Namespace) -> int:
    from huginn.vehicles.background_eval import benchmark

    try:
        report = benchmark(
            args.frozen_set,
            candidates=args.candidates,
            threads=args.threads,
            output_root=args.output_root,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"vehicles background benchmark: {exc}", file=sys.stderr)
        return 1
    print(f"benchmark report: {report}")
    return 0


def _background_rescore(args: argparse.Namespace) -> int:
    from huginn.vehicles.background_eval import rescore

    try:
        report = rescore(args.report, output_root=args.output_root)
    except (OSError, ValueError, KeyError) as exc:
        print(f"vehicles background rescore: {exc}", file=sys.stderr)
        return 1
    print(f"rescored report: {report}")
    return 0


def _usability_prepare(args: argparse.Namespace) -> int:
    import json

    from huginn.vehicles.usability_data import prepare_batch

    try:
        batch = prepare_batch(
            args.snapshot,
            mining=args.mining,
            random_count=args.random,
            seed=args.seed,
            orientation_dataset=args.orientation_dataset,
            output_root=args.output_root,
        )
    except (OSError, ValueError, KeyError) as exc:
        print(f"vehicles usability prepare: {exc}", file=sys.stderr)
        return 1
    manifest = json.loads((batch / "manifest.json").read_text(encoding="utf-8"))
    print(f"review batch: {batch}")
    print(
        f"pool: {manifest['pool_size']} unique images; origins "
        f"{json.dumps(manifest['origin_counts'])}; excluded {len(manifest['exclusions'])}"
    )
    print(f"Stop: review {batch / 'sheets'} and fill {batch / 'review.csv'} (see the guide).")
    return 0


def _usability_freeze(args: argparse.Namespace) -> int:
    import json

    from huginn.vehicles.usability_data import freeze_dataset

    try:
        dataset = freeze_dataset(
            args.batch, approve_review=args.approve_review, output_root=args.output_root
        )
    except (OSError, ValueError, KeyError) as exc:
        print(f"vehicles usability freeze: {exc}", file=sys.stderr)
        return 1
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    print(f"usability dataset: {dataset}")
    for split, counts in manifest["counts"].items():
        reasons = {k: v for k, v in counts["reasons"].items() if v}
        print(
            f"{split}: {counts['rows']} rows, {counts['usable']} usable, "
            f"{counts['unusable']} unusable {json.dumps(reasons)}"
        )
    agreement = manifest["agreement"]
    print(
        f"agent/human agreement: labels {agreement['label']['agree']}/"
        f"{agreement['label']['rows']}, confusion {json.dumps(agreement['confusion'])}"
    )
    for warning in manifest["warnings"]:
        print(f"warning: {warning}")
    return 0


def _usability_synthesize(args: argparse.Namespace) -> int:
    import json

    from huginn.vehicles.usability_synthetic import synthesize

    try:
        synthetic = synthesize(
            args.dataset,
            per_reason=args.per_reason,
            eval_per_reason=args.eval_per_reason,
            minimum_eval=args.minimum_eval,
            seed=args.seed,
            output_root=args.output_root,
        )
    except (OSError, ValueError, KeyError) as exc:
        print(f"vehicles usability synthesize: {exc}", file=sys.stderr)
        return 1
    manifest = json.loads((synthetic / "manifest.json").read_text(encoding="utf-8"))
    print(f"synthetic set: {synthetic}")
    for split, counts in manifest["counts"].items():
        variant = manifest["split_variants"][split]
        print(f"{split} ({variant} variants): {json.dumps(counts)}")
    print(f"Stop: review the sample sheets in {synthetic / 'sheets'} before training.")
    return 0


def _usability_train(args: argparse.Namespace) -> int:
    import json

    from huginn.vehicles.usability_model import train_head

    try:
        run = train_head(
            args.dataset,
            args.synthetic,
            args.orientation_run,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            seed=args.seed,
            cache_root=args.cache_root,
            output_root=args.output_root,
        )
    except (OSError, ValueError, KeyError) as exc:
        print(f"vehicles usability train: {exc}", file=sys.stderr)
        return 1
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    print(f"usability run: {run}")
    print(f"selected epoch: {manifest['selected_epoch']}")
    print(json.dumps(manifest["validation"], indent=2))
    return 0


def _rate_text(rate: dict) -> str:
    if rate["rate"] is None:
        return f"{rate['rejected']}/{rate['total']} (undefined)"
    low, high = rate["wilson95"]
    return f"{rate['rejected']}/{rate['total']} = {rate['rate']:.2%} [{low:.2%}, {high:.2%}]"


def _usability_evaluate(args: argparse.Namespace) -> int:
    import json

    from huginn.vehicles.usability_model import evaluate

    try:
        report = evaluate(
            args.run,
            split=args.split,
            approve_final_test=args.approve_final_test,
            cache_root=args.cache_root,
            output_root=args.output_root,
        )
    except (OSError, ValueError, KeyError) as exc:
        print(f"vehicles usability evaluate: {exc}", file=sys.stderr)
        return 1
    result = json.loads((report / "report.json").read_text(encoding="utf-8"))
    metrics, baseline, bars = result["metrics"], result["baseline"], result["bars"]
    print(f"usability report: {report}")
    print(f"{result['split']}: {json.dumps(result['counts'])}, threshold {result['threshold']:.6f}")
    print(f"false rejection (real usable): {_rate_text(metrics['false_rejection'])}")
    print(f"recall (real + synthetic): {_rate_text(metrics['recall'])}")
    print(f"recall (real): {_rate_text(metrics['recall_real'])}")
    for reason, counts in metrics["recall_per_reason"].items():
        print(f"  {reason}: {_rate_text(counts['all'])}; real {_rate_text(counts['real'])}")
    print(
        f"baseline (detector rules, real): false rejection "
        f"{_rate_text(baseline['false_rejection'])}, recall {_rate_text(baseline['recall'])}"
    )
    verdict = lambda ok: "pass" if ok else "fail"  # noqa: E731
    print(
        f"bars: {verdict(bars['pass'])} (false rejection <= {bars['false_rejection']['bar']:.0%}: "
        f"{verdict(bars['false_rejection']['pass'])}; recall >= {bars['recall']['bar']:.0%}: "
        f"{verdict(bars['recall']['pass'])})"
    )
    for warning in result["warnings"]:
        print(f"warning: {warning}")
    print(f"error sheets: {report / 'errors'}")
    return 0


def _usability_predict(args: argparse.Namespace) -> int:
    import json

    from huginn.vehicles.usability_model import predict

    try:
        print(json.dumps(predict(args.run, args.image), allow_nan=False))
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(f"vehicles usability predict: {exc}", file=sys.stderr)
        return 1
    return 0


@contextmanager
def _keep_awake():
    """On macOS, hold a caffeinate assertion against idle and system sleep while we run.

    ``-w`` ends it with this process, even on a crash; its own session keeps Ctrl-C from
    reaching it. Closing the lid on battery still sleeps.
    """
    path = shutil.which("caffeinate") if sys.platform == "darwin" else None
    if path is None:
        yield
        return
    process = subprocess.Popen([path, "-i", "-s", "-w", str(os.getpid())], start_new_session=True)
    try:
        yield
    finally:
        process.terminate()
        process.wait()


class _SessionStop:
    """Ends a session before the next image (or ``what`` else it works on one by one): after
    Ctrl-C/SIGTERM, or once ``hours`` pass."""

    def __init__(self, hours: float | None, clock=time.time, what: str = "image"):
        self.clock, self.what, self.reason = clock, what, None
        self.deadline = None if hours is None else clock() + hours * 3600

    def request(self, signum, frame) -> None:
        if self.reason == "signal":
            raise KeyboardInterrupt
        self.reason = "signal"
        message = f"stopping after the current {self.what}; again to abort it"
        print(message, file=sys.stderr, flush=True)

    def __call__(self) -> str | None:
        if self.reason is None and self.deadline is not None and self.clock() >= self.deadline:
            return "hours"
        return self.reason


def _mask_teacher(args: argparse.Namespace) -> int:
    import signal

    from huginn.vehicles.mask_data import run_teacher

    def log(line: str) -> None:
        print(line, file=sys.stderr, flush=True)

    stop = _SessionStop(args.hours)
    signal.signal(signal.SIGINT, stop.request)
    signal.signal(signal.SIGTERM, stop.request)
    try:
        with _keep_awake():
            session = run_teacher(
                args.snapshot,
                args.exclude,
                args.usability_run,
                threads=args.threads,
                resume=args.resume,
                output_root=args.output_root,
                limit=args.limit,
                should_stop=stop,
                log=log,
            )
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(f"vehicles mask teacher: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("aborted; the unfinished image is redone on --resume", file=sys.stderr)
        return 130
    if session.finished:
        print(f"finished teacher run: {session.path}")
    else:
        print(f"session stopped ({session.stop}): {session.done}/{session.total} images done")
        print(f"continue with: huginn vehicles mask teacher --resume {session.teacher_id}")
    return 0


def _mask_prepare(args: argparse.Namespace) -> int:
    import json

    from huginn.vehicles.mask_data import prepare_review

    try:
        batch = prepare_review(args.teacher_run, seed=args.seed, output_root=args.output_root)
    except (OSError, ValueError, KeyError) as exc:
        print(f"vehicles mask prepare: {exc}", file=sys.stderr)
        return 1
    counts = json.loads((batch / "manifest.json").read_text(encoding="utf-8"))["counts"]
    print(f"review batch: {batch}")
    print(f"labels: {json.dumps(counts['label_sources'])}; checks: {json.dumps(counts['checks'])}")
    for split, part in counts["splits"].items():
        print(f"{split}: {part['images'] / counts['images']:.1%} {json.dumps(part)}")
    print(f"review: {json.dumps(counts['review'])}")
    print(f"Stop: review {batch / 'sheets'} and fill {batch / 'review.csv'} (see the guide).")
    return 0


def _mask_freeze(args: argparse.Namespace) -> int:
    import json

    from huginn.vehicles.mask_data import freeze_dataset

    try:
        dataset = freeze_dataset(
            args.batch,
            approve_review=args.approve_review,
            late_rejections=args.late_rejections,
            output_root=args.output_root,
        )
    except (OSError, ValueError, KeyError) as exc:
        print(f"vehicles mask freeze: {exc}", file=sys.stderr)
        return 1
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    counts, sample = manifest["counts"], manifest["sample"]
    print(f"mask dataset: {dataset}")
    for split, part in counts["splits"].items():
        print(f"{split}: {json.dumps(part)}")
    print(f"excluded: {json.dumps(counts['excluded'])}")
    print(f"sample: {sample['rejected']} of {sample['rows']} rejected")
    return 0


def _mask_backgrounds(args: argparse.Namespace) -> int:
    import json

    from huginn.vehicles.mask_backgrounds import collect

    try:
        batch = collect(
            places=args.places,
            seed=args.seed,
            output_root=args.output_root,
            report=lambda line: print(line, flush=True),
        )
    except (OSError, ValueError, KeyError) as exc:
        print(f"vehicles mask backgrounds: {exc}", file=sys.stderr)
        return 1
    manifest = json.loads((batch / "manifest.json").read_text(encoding="utf-8"))
    print(f"mask backgrounds: {batch}")
    for split, part in manifest["counts"].items():
        print(f"{split}: {json.dumps(part)}")
    print(f"Stop: look for vehicles in {batch / 'sheets'} and fill {batch / 'review.csv'}.")
    return 0


def _mask_synthesize(args: argparse.Namespace) -> int:
    import json

    from huginn.vehicles.mask_synthetic import synthesize

    try:
        synthetic = synthesize(
            args.dataset,
            backgrounds=args.backgrounds,
            per_background=args.per_background,
            validation_per_background=args.validation_per_background,
            seed=args.seed,
            output_root=args.output_root,
        )
    except (OSError, ValueError, KeyError) as exc:
        print(f"vehicles mask synthesize: {exc}", file=sys.stderr)
        return 1
    manifest = json.loads((synthetic / "manifest.json").read_text(encoding="utf-8"))
    print(f"mask composites: {synthetic}")
    for split, parts in manifest["counts"].items():
        images, shadows = (sum(p[key] for p in parts.values()) for key in ("images", "shadow"))
        cars = manifest["sources"][split]
        print(f"{split}: {images} composites, {shadows} with a shadow, from {cars} cutouts")
    print(f"Stop: look at {synthetic / 'sheets'} before training.")
    return 0


def _mask_train(args: argparse.Namespace) -> int:
    import json
    import signal
    from functools import partial

    from huginn.vehicles.mask_model import train_mask

    stop = _SessionStop(hours=None, what="batch")
    signal.signal(signal.SIGINT, stop.request)
    signal.signal(signal.SIGTERM, stop.request)
    try:
        with _keep_awake():
            run = train_mask(
                args.dataset,
                args.synthetic,
                args.usability_run,
                design=args.design,
                approve_checkpoint_b=args.approve_checkpoint_b,
                epochs=args.epochs,
                smoke_steps=args.smoke_steps,
                device=args.device,
                output_root=args.output_root,
                should_stop=stop,
                log=partial(print, flush=True),
            )
    except (OSError, ValueError, KeyError) as exc:
        print(f"vehicles mask train: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("aborted; nothing published", file=sys.stderr)
        return 130
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] == "smoke":
        print(f"smoke run, not usable for anything else: {run}")
        return 0
    epochs = manifest["epochs"]
    note = f" (stopped, {epochs['planned']} were planned)" if manifest["stopped"] else ""
    print(f"mask run: {run}")
    print(f"selected epoch {manifest['selected_epoch']} of {epochs['done']}{note}")
    print(f"validation loss {manifest['selected_validation_loss']:.5f}")
    return 0


def _thread_counts(value: str) -> list[int]:
    try:
        counts = [int(part) for part in value.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a list like 1,4,8: {value!r}") from None
    if not counts or min(counts) < 1:
        raise argparse.ArgumentTypeError("thread counts must be at least 1")
    return counts


def _mask_export(args: argparse.Namespace) -> int:
    import json

    from huginn.vehicles.mask_runtime import export_run

    try:
        with _keep_awake():
            bundle = export_run(
                args.run,
                output_root=args.output_root,
                cache_root=args.export_cache,
                log=lambda line: print(line, file=sys.stderr, flush=True),
            )
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(f"vehicles mask export: {exc}", file=sys.stderr)
        return 1
    print(f"mask export: {bundle}")
    parity = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))["parity"]
    if not parity["passed"]:
        failed = [c["runtime"] for c in parity["checks"] if not c["passed"]]
        print(f"doesn't match PyTorch, see summary.md: {', '.join(failed)}", file=sys.stderr)
    return 0 if parity["passed"] else 1


def _mask_evaluate(args: argparse.Namespace) -> int:
    import json

    from huginn.vehicles.mask_runtime import evaluate_run, final_test

    options = {
        "runtime_name": args.runtime,
        "threads": args.threads,
        "output_root": args.output_root,
        "cache_root": args.export_cache,
    }
    try:
        with _keep_awake():
            if args.split == "test":
                path = final_test(
                    args.run,
                    latency=args.latency,
                    approve_checkpoint_c=args.approve_checkpoint_c,
                    approve_final_test=args.approve_final_test,
                    **options,
                )
            elif args.latency or args.approve_checkpoint_c or args.approve_final_test:
                raise ValueError("--latency and the approvals belong to --split test")
            else:
                path = evaluate_run(args.run, **options)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(f"vehicles mask evaluate: {exc}", file=sys.stderr)
        return 1
    decision = json.loads((path / "report.json").read_text(encoding="utf-8"))["decision"]
    print(f"mask report: {path}")
    print("passes" if decision["passed"] else "fails: " + "; ".join(decision["failures"]))
    return 0


def _mask_budget(args: argparse.Namespace) -> int:
    from huginn.vehicles import mask_runtime
    from huginn.vehicles.mask_model import DESIGNS

    def log(line: str) -> None:
        print(line, file=sys.stderr, flush=True)

    runtimes = args.runtimes or list(mask_runtime.RUNTIMES)
    try:
        if args.run and args.designs:
            raise ValueError("--designs is for untrained decoders; a trained run has its own")
        if args.onnx and not args.run:
            raise ValueError("--onnx needs --run, the trained run it is a copy of")
        for name in runtimes:
            mask_runtime.check_runtime(name)  # fail before loading anything
        if args.run:
            factory, threshold, context = mask_runtime.trained_model(
                args.run, onnx=args.onnx, cache_root=args.export_cache
            )
            designs = [context["design"]]
        else:
            factory, threshold, context = mask_runtime.budget_model(
                args.usability_run, cache_root=args.export_cache
            )
            designs = args.designs or list(DESIGNS)
        with _keep_awake():
            destination = mask_runtime.budget(
                args.frozen_set,
                factory,
                usability_threshold=threshold,
                designs=designs,
                runtimes=runtimes,
                threads=args.threads,
                size=args.size,
                output_root=args.output_root,
                timeout=args.timeout,
                context=context,
                trained=bool(args.run),
                log=log,
            )
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(f"vehicles mask budget: {exc}", file=sys.stderr)
        return 1
    print(f"budget report: {destination}")
    return 0


def _add_mask_commands(vehicles) -> None:
    mask = vehicles.add_parser(
        "mask", help="vehicle mask head: labels, composites, training, latency budget (local only)"
    ).add_subparsers(dest="mask_command", required=True)
    budget = mask.add_parser(
        "budget",
        help="time untrained designs or a trained run on a frozen set's images",
        description=(
            "Each pair runs in a fresh process with explicit thread limits: 3 warm-up "
            "images, then one timed call per image through the timed path (decode, "
            "preprocess, forward, mask, WebP encode). Images only; nothing is scored. "
            "Unavailable runtimes and failed pairs are recorded; the others still run."
        ),
    )
    budget.add_argument("frozen_set", help="frozen background evaluation set")
    measured = budget.add_mutually_exclusive_group(required=True)
    measured.add_argument(
        "--usability-run", help="untrained designs on this run's frozen encoder and heads"
    )
    measured.add_argument("--run", help="a trained mask run")
    budget.add_argument(
        "--onnx", help="with --run: the file onnx-cpu opens, instead of a fresh export"
    )
    budget.add_argument("--threads", type=_thread_counts, default=[1, 4, 8], help="e.g. 1,4,8")
    budget.add_argument("--designs", nargs="+", help="untrained designs; default: all six")
    budget.add_argument("--runtimes", nargs="+", help="default: torch-cpu and onnx-cpu")
    budget.add_argument(
        "--size", type=int, default=400, help="longer side of the output in px (default 400)"
    )
    budget.add_argument("--timeout", type=float, default=900.0, help="seconds per pair")
    budget.add_argument("--export-cache", default="data/vehicles/mask/exports")
    budget.add_argument("--output-root", default="data/vehicles/mask/budget")
    budget.set_defaults(func=_mask_budget)
    teacher = mask.add_parser(
        "teacher",
        help="label every eligible snapshot image with the teacher, in resumable sessions",
        description=(
            "Masks are made exactly as the frozen references were. A session ends after "
            "--hours/--limit or Ctrl-C (finishing the current image); --resume continues "
            "it with identical settings. Published only once every image is done."
        ),
    )
    teacher.add_argument("snapshot", nargs="?", help="source snapshot (new run)")
    teacher.add_argument("--exclude", help="frozen background evaluation set (new run)")
    teacher.add_argument("--usability-run", help="usability run for the test splits (new run)")
    teacher.add_argument("--threads", type=int, help="ORT threads (default 8)")
    teacher.add_argument("--resume", metavar="TEACHER_ID", help="continue an unfinished run")
    teacher.add_argument("--hours", type=float, help="end the session after this long")
    teacher.add_argument("--limit", type=int, help="end the session after this many images")
    teacher.add_argument("--output-root", default="data/vehicles/mask/teacher")
    teacher.set_defaults(func=_mask_teacher)
    prepare = mask.add_parser(
        "prepare",
        help="turn a finished teacher run into a review batch: checks, splits, sheets",
        description=(
            "Every image gets a label (its clean real alpha or the teacher's mask), the "
            "automatic checks and a split. The review holds a seeded 200 plus every flagged "
            "mask. The teacher run is never modified."
        ),
    )
    prepare.add_argument("teacher_run", help="finished teacher run directory")
    prepare.add_argument("--seed", type=int, default=42)
    prepare.add_argument("--output-root", default="data/vehicles/mask/labeling")
    prepare.set_defaults(func=_mask_prepare)
    freeze = mask.add_parser(
        "freeze",
        help="validate a human-checked review and publish the mask dataset",
        description=(
            "Every review row must be checked. Rejected masks, look-alikes of frozen test "
            "images and images marked no_vehicle in the usability dataset are left out and "
            "listed with their reasons. The batch is never modified."
        ),
    )
    freeze.add_argument("batch", help="review batch directory")
    freeze.add_argument(
        "--approve-review",
        action="store_true",
        help="attest that a human checked every row of review.csv",
    )
    freeze.add_argument(
        "--late-rejections",
        metavar="CSV",
        help="labels found wrong after the review: name, reason, checked_by, checked_at",
    )
    freeze.add_argument("--output-root", default="data/vehicles/mask/datasets")
    freeze.set_defaults(func=_mask_freeze)
    backgrounds = mask.add_parser(
        "backgrounds",
        help="download photo backgrounds without vehicles for the composites",
        description=(
            "Cuts views from Poly Haven's 360-degree photos (CC0) and drops those where a "
            "detector sees a vehicle. About 25 MB of download per place; only the views are "
            "kept. Run it again to continue after a stop. A person then checks every view."
        ),
    )
    backgrounds.add_argument("--places", type=int, default=200)
    backgrounds.add_argument("--seed", type=int, default=42)
    backgrounds.add_argument("--output-root", default="data/vehicles/mask/backgrounds")
    backgrounds.set_defaults(func=_mask_backgrounds)
    synthesize = mask.add_parser(
        "synthesize",
        help="composite the dataset's real cutouts onto hard backgrounds, with exact labels",
        description=(
            "Backgrounds: off-white gradients, yellow banners, baked-in checkerboards, plain "
            "white, studios and photos. Light cars are also brightened until their panels are "
            "nearly as white as the background. Every second composite gets a ground shadow, "
            "which is never part of the label. Each split uses only its own images and photos. "
            "The dataset is never modified."
        ),
    )
    synthesize.add_argument("dataset", help="frozen mask dataset directory")
    synthesize.add_argument(
        "--backgrounds", required=True, help="photo backgrounds, checked by a person"
    )
    synthesize.add_argument("--per-background", type=int, default=500, help="train composites")
    synthesize.add_argument("--validation-per-background", type=int, default=100)
    synthesize.add_argument("--seed", type=int, default=42)
    synthesize.add_argument("--output-root", default="data/vehicles/mask/synthetic")
    synthesize.set_defaults(func=_mask_synthesize)
    train = mask.add_parser(
        "train",
        help="train one design's decoder on a mask dataset and its composites",
        description=(
            "Only the decoder is trained; the encoder and both existing heads stay as they "
            "are. Keeps the epoch with the lowest loss on real validation images. Takes hours on "
            "the CPU; Ctrl-C ends it and publishes the best epoch so far."
        ),
    )
    train.add_argument("dataset", help="frozen mask dataset directory")
    train.add_argument("--synthetic", required=True, help="composites of the same dataset")
    train.add_argument("--usability-run", required=True, help="usability run (encoder and head)")
    train.add_argument("--design", required=True, help="decoder design, e.g. w64e")
    train.add_argument("--epochs", type=int, default=20)
    train.add_argument(
        "--smoke-steps", type=int, help="2: check the machinery with two updates; not usable"
    )
    train.add_argument(
        "--device", choices=("cpu", "mps"), default="cpu", help="mps: the Mac's GPU, 7x faster"
    )
    train.add_argument(
        "--approve-checkpoint-b",
        action="store_true",
        help="attest that the dataset and the composite sheets were reviewed",
    )
    train.add_argument("--output-root", default="data/vehicles/mask/runs")
    train.set_defaults(func=_mask_train)
    export = mask.add_parser(
        "export",
        help="export a trained run as safetensors and ONNX, checked against PyTorch",
        description=(
            "Runs both files on all validation images next to PyTorch. The export is published "
            "even if one doesn't match; then the exit code is 1."
        ),
    )
    export.add_argument("run", help="trained mask run directory")
    export.add_argument("--output-root", default="data/vehicles/mask/models")
    export.add_argument("--export-cache", default="data/vehicles/mask/exports")
    export.set_defaults(func=_mask_export)
    evaluate = mask.add_parser(
        "evaluate",
        help="score a trained run on validation (repeatable) or on the test set (once, approved)",
        description=(
            "Scores the run's real validation images through the timed path, in a fresh "
            "process: quality and latency against the bars, worst-image sheets, and the "
            "decisions next to PyTorch's. The held-out composites are a group of their own. "
            "The exit code doesn't depend on the bars. --split test scores the frozen set "
            "instead: it needs both approvals, and reserves the set's one use before the model "
            "sees an image. A failed or interrupted test stays used."
        ),
    )
    evaluate.add_argument("run", help="trained mask run directory")
    evaluate.add_argument("--runtime", required=True, help="onnx-cpu or torch-cpu")
    evaluate.add_argument("--threads", type=int, default=4, help="default 4, as on the target")
    evaluate.add_argument("--split", choices=("validation", "test"), default="validation")
    evaluate.add_argument(
        "--latency",
        nargs="+",
        default=[],
        metavar="REPORT",
        help="test only: this run's budget reports from the target, for the latency verdict",
    )
    evaluate.add_argument(
        "--approve-checkpoint-c", action="store_true", help="test only: the run was selected"
    )
    evaluate.add_argument(
        "--approve-final-test",
        action="store_true",
        help="test only: the user approved the single use of the frozen set",
    )
    evaluate.add_argument("--output-root", default="data/vehicles/mask/reports")
    evaluate.add_argument("--export-cache", default="data/vehicles/mask/exports")
    evaluate.set_defaults(func=_mask_evaluate)


def _add_usability_commands(vehicles) -> None:
    from huginn.vehicles.usability_data import ORIENTATION_DATASET

    usability = vehicles.add_parser(
        "usability", help="vehicle image usability: review data, synthetic data, model"
    ).add_subparsers(dest="usability_command", required=True)
    prepare = usability.add_parser(
        "prepare",
        help="publish a review batch: pool, sheets and a blank review.csv",
        description=(
            "Pool (unique by SHA-256): every mining candidate, every orientation-dataset "
            "image and --random further seeded images. Inputs are never modified."
        ),
    )
    prepare.add_argument("snapshot", help="vehicle source snapshot directory")
    prepare.add_argument("--mining", required=True, help="mining run directory")
    prepare.add_argument("--random", type=int, default=1000)
    prepare.add_argument("--seed", type=int, default=42)
    prepare.add_argument("--orientation-dataset", default=str(ORIENTATION_DATASET))
    prepare.add_argument("--output-root", default="data/vehicles/usability/labeling")
    prepare.set_defaults(func=_usability_prepare)
    freeze = usability.add_parser(
        "freeze",
        help="validate the human-checked review.csv and publish a split usability dataset",
        description=(
            "Every row needs checked_by and a UTC checked_at. Orientation-dataset images keep "
            "their split; other groups are split 70/15/15. The batch is never modified."
        ),
    )
    freeze.add_argument("batch", help="review batch directory")
    freeze.add_argument(
        "--approve-review", action="store_true", help="confirm every row was checked"
    )
    freeze.add_argument("--output-root", default="data/vehicles/usability/datasets")
    freeze.set_defaults(func=_usability_freeze)
    synthesize = usability.add_parser(
        "synthesize",
        help="seeded synthetic unusable examples per split (held-out variants for eval)",
        description=(
            "train uses training variants; validation and test use disjoint held-out variants. "
            "Each split's items come only from that split's usable images."
        ),
    )
    synthesize.add_argument("dataset", help="frozen usability dataset directory")
    synthesize.add_argument("--per-reason", type=int, default=500, help="train items per reason")
    synthesize.add_argument("--eval-per-reason", type=int, default=60)
    synthesize.add_argument("--minimum-eval", type=int, default=50, help="spec minimum")
    synthesize.add_argument("--seed", type=int, default=42)
    synthesize.add_argument("--output-root", default="data/vehicles/usability/synthetic")
    synthesize.set_defaults(func=_usability_synthesize)
    train = usability.add_parser(
        "train", help="train a frozen-encoder head on CPU; select epoch and threshold on validation"
    )
    train.add_argument("dataset", help="frozen human-checked usability dataset")
    train.add_argument("--synthetic", required=True, help="approved split-safe synthetic set")
    train.add_argument(
        "--orientation-run", required=True, help="selected orientation run (read-only)"
    )
    train.add_argument("--epochs", type=int, default=30)
    train.add_argument("--batch-size", type=int, default=64)
    train.add_argument("--learning-rate", type=float, default=1e-3)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--cache-root", default="data/vehicles/usability/features")
    train.add_argument("--output-root", default="data/vehicles/usability/runs")
    train.set_defaults(func=_usability_train)
    evaluate = usability.add_parser(
        "evaluate",
        help="report a usability run on validation (repeatable) or test (once, approved)",
        description=(
            "Scores real and held-out synthetic images of the split at the run's threshold; "
            "reports rates with Wilson intervals, the detector-rule baseline, the SPEC bars "
            "and error sheets. --split test reserves the dataset's one test use first."
        ),
    )
    evaluate.add_argument("run", help="usability run directory")
    evaluate.add_argument("--split", choices=("validation", "test"), default="validation")
    evaluate.add_argument(
        "--approve-final-test",
        action="store_true",
        help="confirm the user approved the single test evaluation of this dataset",
    )
    evaluate.add_argument("--cache-root", default="data/vehicles/usability/features")
    evaluate.add_argument("--output-root", default="data/vehicles/usability/reports")
    evaluate.set_defaults(func=_usability_evaluate)
    predict = usability.add_parser(
        "predict",
        help="orientation + usability of one image from one CPU encoder pass (JSON)",
        description=(
            "Prints JSON: image, run_id, orientation (as `vehicles predict`) and usability "
            "(decision, unusable_score, threshold, reason_scores). Writes nothing."
        ),
    )
    predict.add_argument("run", help="usability run directory")
    predict.add_argument("--image", required=True, help="local image file")
    predict.set_defaults(func=_usability_predict)


def _add_background_commands(vehicles) -> None:
    background = vehicles.add_parser(
        "background", help="background-removal evaluation set and benchmark (local CPU)"
    ).add_subparsers(dest="background_command", required=True)
    sample = background.add_parser(
        "sample",
        help="copy a seeded, stratified, deduplicated evaluation set from a snapshot",
        description=(
            "Categories white/alpha/alpha_matte/other with targets 60/30/15/35. "
            "The snapshot is never modified; the new set is published under a unique id."
        ),
    )
    sample.add_argument("snapshot", help="vehicle source snapshot directory")
    sample.add_argument("--seed", type=int, default=42)
    sample.add_argument("--output-root", default="data/vehicles/background/eval-sets")
    sample.set_defaults(func=_background_sample)
    reference = background.add_parser(
        "reference",
        help="draft teacher reference masks, tags, review sheets and a blank review.csv",
        description=(
            "Runs the birefnet-general teacher (download ~1 GB on first use) on every sampled "
            "image flattened onto white. Writes <set>/references once; never overwrites."
        ),
    )
    reference.add_argument("eval_set", help="sampled evaluation set directory")
    reference.add_argument("--threads", type=int, default=8, help="ORT intra/inter-op threads")
    reference.set_defaults(func=_background_reference)
    freeze = background.add_parser(
        "freeze",
        help="validate the completed review and publish a frozen evaluation set",
        description=(
            "Every review.csv row needs accepted or excluded (+ reason). Verifies image and "
            "reference hashes and publishes a new frozen set; the draft set is not modified."
        ),
    )
    freeze.add_argument("eval_set", help="sampled set with reviewed references/review.csv")
    freeze.add_argument("--output-root", default="data/vehicles/background/eval-sets")
    freeze.set_defaults(func=_background_freeze)
    bench = background.add_parser(
        "benchmark",
        help="score candidates on a frozen set: quality, latency and peak RSS",
        description=(
            "Single-image CPU inference per candidate and thread count; quality against "
            "the frozen references. Local thread-limited latencies are estimates."
        ),
    )
    bench.add_argument("frozen_set", help="frozen evaluation set directory")
    bench.add_argument("--candidates", nargs="+", help="default: every allowlisted candidate")
    bench.add_argument("--threads", nargs="+", type=int, default=[2, 4])
    bench.add_argument("--output-root", default="data/vehicles/background/reports")
    bench.set_defaults(func=_background_benchmark)
    rescore = background.add_parser(
        "rescore",
        help="recompute metrics, decision, summary and sheets from a report's saved masks",
        description="No models run; latencies are reused. Publishes a new report id.",
    )
    rescore.add_argument("report", help="benchmark report directory")
    rescore.add_argument("--output-root", default="data/vehicles/background/reports")
    rescore.set_defaults(func=_background_rescore)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="huginn")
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

    vehicles = sub.add_parser(
        "vehicles", help="local vehicle-orientation experiment"
    ).add_subparsers(dest="vehicles_command", required=True)
    vehicle_import = vehicles.add_parser(
        "import",
        help="preserve an independent, verified local image snapshot",
        description=(
            "Copy all regular files without decoding, including malformed images. "
            "Reject overlapping trees, links, special files, and detected source changes. "
            "Check disk space and publish a unique snapshot without overwriting. "
            "Keep the source unchanged throughout import; no network or labeling."
        ),
    )
    vehicle_import.add_argument(
        "--source", required=True, help="local source directory (read-only)"
    )
    vehicle_import.add_argument("--output-root", default="data/vehicles/sources")
    vehicle_import.set_defaults(func=_vehicles_import)
    vehicle_prepare = vehicles.add_parser(
        "prepare", help="prepare bounded, unlabeled local contact sheets and review CSVs"
    )
    vehicle_prepare.add_argument("snapshot")
    vehicle_prepare.add_argument("--candidate-count", type=int, default=1200)
    vehicle_prepare.add_argument("--seed", type=int, default=42)
    vehicle_prepare.add_argument("--output-root", default="data/vehicles/labeling")
    vehicle_prepare.set_defaults(func=_vehicles_prepare)
    vehicle_freeze = vehicles.add_parser(
        "freeze", help="freeze checkpoint-A-approved labels and grouped 70/15/15 splits"
    )
    vehicle_freeze.add_argument("labeling_directory", help="fully reviewed local batch")
    vehicle_freeze.add_argument("--output-root", default="data/vehicles/datasets")
    vehicle_freeze.add_argument(
        "--approve-review", action="store_true", help="attest actual user checkpoint A approval"
    )
    vehicle_freeze.add_argument(
        "--parent-dataset", help="prior frozen dataset; required for a changed derived cohort"
    )
    vehicle_freeze.set_defaults(func=_vehicles_freeze)
    vehicle_train = vehicles.add_parser("train", help="train a checkpoint-B-approved CPU run")
    vehicle_train.add_argument("dataset")
    vehicle_train.add_argument("--approve-checkpoint-b", action="store_true")
    vehicle_train.add_argument(
        "--smoke-steps", type=int, choices=[2], help="train-only, unselected smoke run"
    )
    vehicle_train.add_argument("--output-root", default="data/vehicles/runs")
    vehicle_train.set_defaults(func=_vehicles_train)
    vehicle_predict = vehicles.add_parser("predict", help="predict one local image offline as JSON")
    vehicle_predict.add_argument("run")
    vehicle_predict.add_argument("--image", required=True)
    vehicle_predict.set_defaults(func=_vehicles_predict)
    vehicle_eval = vehicles.add_parser("evaluate", help="report on an explicitly approved split")
    vehicle_eval.add_argument("run")
    vehicle_eval.add_argument("--split", choices=["validation", "test"], default="validation")
    vehicle_eval.add_argument("--dataset", help="matching relocated frozen dataset")
    vehicle_eval.add_argument("--output-root", default="data/vehicles/reports")
    vehicle_eval.add_argument("--approve-checkpoint-c", action="store_true")
    vehicle_eval.add_argument(
        "--approve-final-test",
        action="store_true",
        help="separate approval; reserves one final test use before inference",
    )
    vehicle_eval.set_defaults(func=_vehicles_evaluate)
    _add_background_commands(vehicles)
    _add_usability_commands(vehicles)
    _add_mask_commands(vehicles)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
