"""`kobalos` command line entry point."""

import argparse
import sys
from pathlib import Path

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
    from kobalos_core.tokenizer import pre_tokenize_text, train_bpe

    words = pre_tokenize_text(Path(args.input).read_text(encoding="utf-8"))
    model = train_bpe(words, args.vocab_size)
    print(f"{model!r}: {len(words)} words -> {len(model.merges())} merges")
    sample = words[: args.sample]
    ids = model.encode(sample)
    print(f"sample {sample!r} -> {ids} -> {model.decode(ids)!r}")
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

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
