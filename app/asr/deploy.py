from __future__ import annotations

"""Deploy Modal ASR containers (one class/image per model)."""

import argparse
import os
import subprocess
import sys

from app.asr.registry import MODELS, modal_models


def deploy_modal_app(*, model_id: str | None = None) -> int:
    """
    Deploy the Modal app (all per-model classes/images).
    Returns process exit code (0 = ok).
    """
    token_id = os.environ.get("MODAL_TOKEN_ID", "").strip()
    token_secret = os.environ.get("MODAL_TOKEN_SECRET", "").strip()
    if not token_id or not token_secret:
        print(
            "Set MODAL_TOKEN_ID and MODAL_TOKEN_SECRET in .env first.",
            file=sys.stderr,
        )
        return 1

    if model_id:
        spec = MODELS.get(model_id)
        if spec is None:
            print(f"Unknown model: {model_id}", file=sys.stderr)
            return 1
        if not spec.modal_cls:
            print(
                f"Model {model_id} is not Modal-deployable "
                "(e.g. Google STT uses the cloud API).",
                file=sys.stderr,
            )
            return 1
        print(
            f"Deploying Modal ASR app "
            f"(focus: {model_id} / {spec.modal_cls}; all model images publish together)…"
        )
    else:
        names = ", ".join(s.modal_cls or s.id for s in modal_models())
        print(f"Deploying Modal ASR containers: {names}")

    cmd = [sys.executable, "-m", "modal", "deploy", "-m", "app.asr.modal_app"]
    result = subprocess.run(cmd, env=os.environ.copy(), check=False)
    return result.returncode


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Deploy Modal ASR model containers"
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "Model id to deploy (default: all Modal-capable models). "
            "Example: whisper-large-v3"
        ),
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List Modal-capable models and exit",
    )
    return parser


def run(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.list:
        for spec in modal_models():
            ready = "ready" if spec.implemented else "stub"
            print(f"{spec.id:28s}  cls={spec.modal_cls:20s}  {ready}")
        print(f"(app={os.environ.get('ASR_MODAL_APP', 'audio-asr')})")
        return 0

    return deploy_modal_app(model_id=args.model)


def main() -> None:
    raise SystemExit(run())


if __name__ == "__main__":
    main()
