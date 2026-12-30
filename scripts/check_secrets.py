#!/usr/bin/env python3
"""
scripts/check_secrets.py
------------------------
Escàner lleuger sense dependències externes per evitar que es facin commits a Git o pujades
a Hugging Face amb tokens, claus d'API o fitxers de credencials.

Modes d'ús:
  python3 scripts/check_secrets.py --staged          # Revisa els fitxers a `git diff --cached` (pre-commit)
  python3 scripts/check_secrets.py --all             # Revisa tots els fitxers del repositori (CI)
  python3 scripts/check_secrets.py --dir <carpeta>   # Revisa una carpeta abans de pujar-la a Hugging Face
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

FORBIDDEN_FILENAMES = {
    ".env",
    "id_rsa",
    "id_ed25519",
    "credentials.json",
    "client_secret.json",
}

FORBIDDEN_EXTENSIONS = (".pem", ".key", ".p12", ".pfx")

# Patrons d'alta precisió per als tokens més habituals en fluxos ML / Cloud
SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("Hugging Face Token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("OpenAI / Anthropic API Key", re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{24,}\b")),
    ("GitHub Token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}\b")),
    ("GitHub Fine-Grained PAT", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{40,}\b")),
    ("AWS Access Key ID", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("Google Cloud / API Key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("Slack Token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{12,}\b")),
    (
        "Private Key Block",
        re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |PRIVATE )?PRIVATE KEY-----"),
    ),
]

PLACEHOLDER_SUBSTRINGS = (
    "hf_your",
    "hf_el_teu",
    "hf_example",
    "hf_xxx",
    "hf_0000",
    "sk-your",
    "sk-xxxx",
)

BINARY_SKIP_EXTENSIONS = (
    ".safetensors",
    ".bin",
    ".pt",
    ".pth",
    ".onnx",
    ".flac",
    ".wav",
    ".mp3",
    ".ogg",
    ".png",
    ".jpg",
    ".jpeg",
    ".pdf",
    ".tar",
    ".gz",
    ".zip",
    ".litertlm",
)

MAX_TEXT_BYTES = 5 * 1024 * 1024  # 5 MB per fitxer de text/config


def mask_secret(raw: str) -> str:
    if len(raw) <= 8:
        return "***"
    return f"{raw[:4]}...{raw[-3:]}"


def is_forbidden_path(rel_path: str) -> str | None:
    name = os.path.basename(rel_path)
    lower = name.lower()
    if lower in FORBIDDEN_FILENAMES:
        return f"Fitxer de credencials prohibit: {rel_path}"
    if lower.startswith(".env.") and lower != ".env.example":
        return f"Fitxer d'entorn prohibit: {rel_path}"
    if lower.endswith(FORBIDDEN_EXTENSIONS):
        return f"Clau privada prohibida: {rel_path}"
    return None


def scan_text_content(label_path: str, text: str) -> list[str]:
    findings: list[str] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        if "check-secrets: ignore" in line:
            continue
        for rule_name, pattern in SECRET_PATTERNS:
            for match in pattern.finditer(line):
                token = match.group(0)
                if any(ph in token.lower() for ph in PLACEHOLDER_SUBSTRINGS):
                    continue
                findings.append(
                    f"{label_path}:{line_no} -> Detectat {rule_name} ({mask_secret(token)})"
                )
    return findings


def scan_staged(repo_root: Path) -> list[str]:
    proc = subprocess.run(
        ["git", "diff", "--cached", "--name-only", "--diff-filter=ACM"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    staged_files = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    findings: list[str] = []

    for rel_path in staged_files:
        path_err = is_forbidden_path(rel_path)
        if path_err:
            findings.append(path_err)
            continue
        if rel_path.lower().endswith(BINARY_SKIP_EXTENSIONS):
            continue

        blob = subprocess.run(
            ["git", "show", f":{rel_path}"],
            cwd=repo_root,
            capture_output=True,
            check=False,
        )
        if blob.returncode != 0 or len(blob.stdout) > MAX_TEXT_BYTES or b"\x00" in blob.stdout[:4096]:
            continue
        text = blob.stdout.decode("utf-8", errors="replace")
        findings.extend(scan_text_content(rel_path, text))

    return findings


def scan_repo_all(repo_root: Path) -> list[str]:
    proc = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    files = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    findings: list[str] = []

    for rel_path in files:
        path_err = is_forbidden_path(rel_path)
        if path_err:
            findings.append(path_err)
            continue
        if rel_path.lower().endswith(BINARY_SKIP_EXTENSIONS):
            continue
        full_path = repo_root / rel_path
        if not full_path.is_file() or full_path.stat().st_size > MAX_TEXT_BYTES:
            continue
        raw = full_path.read_bytes()
        if b"\x00" in raw[:4096]:
            continue
        findings.extend(scan_text_content(rel_path, raw.decode("utf-8", errors="replace")))

    return findings


def scan_directory(target_dir: Path) -> list[str]:
    findings: list[str] = []
    for full_path in sorted(target_dir.rglob("*")):
        if not full_path.is_file():
            continue
        rel_path = str(full_path.relative_to(target_dir))
        if rel_path.startswith(".git/") or rel_path.startswith(".cache/"):
            continue
        path_err = is_forbidden_path(rel_path)
        if path_err:
            findings.append(path_err)
            continue
        if rel_path.lower().endswith(BINARY_SKIP_EXTENSIONS):
            continue
        if full_path.stat().st_size > MAX_TEXT_BYTES:
            continue
        raw = full_path.read_bytes()
        if b"\x00" in raw[:4096]:
            continue
        findings.extend(scan_text_content(rel_path, raw.decode("utf-8", errors="replace")))
    return findings


def main() -> int:
    parser = argparse.ArgumentParser(description="Verifica que no s'enviï cap secret o token.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--staged", action="store_true", help="Escaneja els fitxers staged a Git.")
    group.add_argument("--all", action="store_true", help="Escaneja tots els fitxers del repositori.")
    group.add_argument("--dir", type=Path, default=None, help="Escaneja una carpeta concreta.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent

    if args.dir is not None:
        findings = scan_directory(args.dir)
    elif args.all:
        findings = scan_repo_all(repo_root)
    else:
        findings = scan_staged(repo_root)

    if findings:
        print("\n❌ [BLOCKED] S'han detectat possibles secrets o credencials:", file=sys.stderr)
        for item in findings:
            print(f"  - {item}", file=sys.stderr)
        print(
            "\nElimina el secret abans de continuar (usa variables d'entorn com HF_TOKEN).\n",
            file=sys.stderr,
        )
        return 1

    print("✅ Cap secret detectat.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
