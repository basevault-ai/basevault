"""BaseVault CLI — headless front-end over the engine.

``basevault`` with no arguments opens the interactive session (plain
text is chat, verbs are slash commands); ``basevault <verb> …`` runs
one verb non-interactively for scripts and agents. Both frontends
dispatch the same verb layer in ``cli.verbs``.

The CLI operates on the app's primary vault and stamps
``BASEVAULT_AGENT=app`` so its runs are first-class app runs: run dirs
under ``~/.basevault/jobs/<type>/``, visible in the app's runs list, sharing
the same files/jobs manifests. When the app is running concurrently,
both front-ends write the same ledger — the one-active-job-per-file
supersede logic is the arbiter, same as two app actions racing.

``--new`` mints an isolated CLI session and binds to it; ``--session
<id>`` re-binds an existing one; no flag = the primary vault. See
``cli.sessions``.
"""
from __future__ import annotations

import argparse
import os
import sys


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="basevault",
        description="BaseVault headless front-end. "
                    "No verb → interactive session (plain text is chat; "
                    "/load, /status, … are the verbs).",
    )
    parser.add_argument("--mode", default=None,
                        help="pipeline mode (tee|local); defaults to the "
                             "app config's mode, else tee")
    parser.add_argument("--subject", default=None,
                        help="subject of interest; defaults to the app "
                             "config's subject")
    binding = parser.add_mutually_exclusive_group()
    binding.add_argument("--session", default=None, metavar="ID",
                         help="bind to an isolated CLI session (4-char "
                              "or full id) instead of the primary vault")
    binding.add_argument("--new", action="store_true",
                         help="mint a fresh isolated session (its dir is "
                              "a miniature ~/.basevault root) and bind "
                              "to it")
    sub = parser.add_subparsers(dest="verb")

    sub.add_parser("sessions", help="list CLI sessions")

    p = sub.add_parser("load", help="ingest file(s): fast→full; loading "
                                    "the same path again re-ingests "
                                    "incrementally")
    p.add_argument("paths", nargs="+", metavar="FILE")

    p = sub.add_parser("reload", help="replace a loaded file's content from "
                                      "another file and re-ingest the same "
                                      "path incrementally")
    p.add_argument("file", metavar="FILE", help="the already-loaded path")
    p.add_argument("--from", dest="source", required=True, metavar="SRC",
                   help="file whose bytes replace FILE's content")

    p = sub.add_parser("delete", help="delete a file from the vault")
    p.add_argument("file", metavar="FILE")

    sub.add_parser("status", help="files in vault + jobs with their logs")
    sub.add_parser("wait", help="block until the vault settles: ingestions "
                                "complete, then the consolidation (vault) job")
    sub.add_parser("pause", help="pause all in-flight jobs (resumable)")
    sub.add_parser("resume", help="resume all paused jobs")
    sub.add_parser("stop", help="cancel all in-flight jobs")

    p = sub.add_parser("chat", help="one chat turn against the vault")
    p.add_argument("message", nargs="+", help="the message text")

    return parser


def main(argv: list[str] | None = None) -> int:
    # First-class app run identity — set before any engine import so
    # every root resolution (logs, chats, jobs) lands on the app side.
    os.environ.setdefault("BASEVAULT_AGENT", "app")

    args = _build_parser().parse_args(argv)

    from cli import sessions

    session_dir = None
    if args.verb == "sessions":
        rows = sessions.list_sessions()
        for name, d in rows:
            print(f"{name[-4:]}  {name}  {d}")
        if not rows:
            print("no sessions — `basevault --new` mints one")
        return 0
    if args.new:
        _, session_dir = sessions.create()
        sessions.activate(session_dir)
        # The minted id is output even one-shot — the caller needs it
        # to address the session again.
        print(f"[session {session_dir.name[-4:]}] {session_dir.name}")
    elif args.session:
        session_dir = sessions.resolve(args.session)
        minted = False
        if session_dir is None:
            # No such session — mint one under this name so scripts/agents can
            # address sessions by meaningful (e.g. test) names, not just the
            # auto-minted ids. Reject only names that aren't valid ids.
            if not sessions.valid_id(args.session):
                print(f"basevault: {args.session!r} is not a valid session "
                      f"name (letters, digits, dashes)", file=sys.stderr)
                return 2
            _, session_dir = sessions.create(name=args.session)
            minted = True
        # Before any engine import or child spawn: in-process reads and
        # inherited subprocess envs must agree on the session's roots.
        sessions.activate(session_dir)
        # Banner for humans; a freshly-minted session announces its id even
        # one-shot (the caller may want to address it again).
        if args.verb is None or minted:
            print(f"[session {session_dir.name[-4:]}] {session_dir.name}")

    from cli import verbs

    if args.verb is None:
        from cli.repl import run_repl
        return run_repl(mode=args.mode, subject=args.subject,
                        session_dir=session_dir)
    if args.verb == "load":
        return verbs.load(args.paths, mode=args.mode, subject=args.subject)
    if args.verb == "reload":
        return verbs.reload_from(args.file, args.source, mode=args.mode,
                                 subject=args.subject)
    if args.verb == "delete":
        return verbs.delete(args.file)
    if args.verb == "status":
        return verbs.status()
    if args.verb == "wait":
        return verbs.wait(mode=args.mode, subject=args.subject)
    if args.verb == "pause":
        return verbs.pause()
    if args.verb == "resume":
        return verbs.resume()
    if args.verb == "stop":
        return verbs.stop()
    if args.verb == "chat":
        from cli.chat import ChatClient
        with ChatClient() as chat:
            reply = chat.turn(" ".join(args.message))
        return 0 if reply is not None else 1
    raise AssertionError(f"unhandled verb {args.verb!r}")


if __name__ == "__main__":
    sys.exit(main())
