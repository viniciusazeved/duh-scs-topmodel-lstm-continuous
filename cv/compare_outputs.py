"""Compares output files by content, leaving out the keys that change on every run.

Some generators of numbers and tables rewrite tracked files and record when, where and with which packages they ran.
This script compares two files, or the same files under two folders, without those keys. Line endings are
normalised: several generators write with Path.write_text and no newline argument, which gives CRLF on Windows and LF
elsewhere.

Left out (VOLATILE_KEYS below; dotted paths from the root of a JSON document, where "*" matches any key and "[*]" any
list index):
    gerado_em                       time stamp (conta_parametros, descritivos_dados, estaticos_jg, s7_alinhamento)
    script                          absolute path of the generator (the same four and confere_gr4h_si)
    script_sha256                   SHA-256 of the generator (s7_alinhamento; changes with any edit of the script)
    fonte_ref                       absolute path of the GR4H metrics file (confere_gr4h_si)
    ambiente                        Python and package versions and platform (consolida_cv, s7_alinhamento)
    fontes.*.arquivo                absolute paths of the files read (descritivos_dados)
    bacias.*.h5_lidos[*].caminho    absolute paths of the HDF5 files read (s7_alinhamento)
    tempo_calibracao_s              GR4H calibration time in seconds (params.json of each fold, finaliza_gr4h_cv)
The same calibration time is also left out of the CSV, TSV and Markdown table columns named in VOLATILE_COLUMNS
(metricas_gr4h_cv.csv and RESUMO_GR4H.md) and of the "tempo_s=" line of params_r.txt (VOLATILE_LINE).
Absolute paths are also left out elsewhere: a JSON string, CSV cell or TSV cell that is an absolute path on both sides
is not compared, and absolute paths inside other text files are replaced by a marker before the comparison (in .tex
files only in the argument of a command that takes a file or a URL, in \\verb and in comments, because elsewhere
"\\\\" is a LaTeX line break).

Usage:
    python compare_outputs.py REFERENCE_FILE TEST_FILE
    python compare_outputs.py --referencia FOLDER --teste FOLDER --arquivos PATH [PATH ...]
    python compare_outputs.py --referencia FOLDER --teste FOLDER --lista FILE
    python compare_outputs.py --referencia REPO --teste WORKTREE --git-status
PATH is relative to both folders; FILE lists one such path per line. With --git-status the paths are those that
"git status --porcelain --ignored --untracked-files=all" reports as modified, added or new in the test folder, which
must be the top of a git working tree, except files under .venv and __pycache__ folders; a new file without a
counterpart in the reference folder is listed, not compared. JSON files are compared as parsed values, CSV and TSV
cell by cell, other text files (.md, .tex, .txt and similar) line by line, and any other file byte by byte.
Exit code: 0 if every compared file is equal, 1 if a file differs or is missing, 2 on a usage error.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import subprocess
import sys
from pathlib import Path

VOLATILE_KEYS = (
    "gerado_em",
    "script",
    "script_sha256",
    "fonte_ref",
    "ambiente",
    "fontes.*.arquivo",
    "bacias.*.h5_lidos[*].caminho",
    "tempo_calibracao_s",
)
VOLATILE_COLUMNS = {"tempo_calibracao_s", "Tempo (s)"}     # metricas_gr4h_cv.csv and RESUMO_GR4H.md
VOLATILE_LINE = re.compile(r"^(tempo_s=).*$")               # params_r.txt
VOLATILE = "<VOLATILE>"
MARKDOWN_RULE = re.compile(r"\|(?:\s*:?-+:?\s*\|)+\s*")     # the line under the header of a Markdown table
SKIPPED_PARTS = {".venv", "__pycache__"}                    # never listed by --git-status
TEXT_SUFFIXES = {".md", ".tex", ".txt", ".log", ".sha256", ".py", ".r", ".bib", ".cff", ".toml", ".yml", ".yaml"}
TABLE_SUFFIXES = {".csv": ",", ".tsv": "\t"}
ABSOLUTE = re.compile(
    r"^(?:[A-Za-z]:[\\/]"                                   # Windows drive
    r"|\\\\\?\\UNC\\[^\\\s]+\\[^\\\s]+"                     # extended UNC (\\?\UNC\server\share)
    r"|\\\\[?.]\\[A-Za-z]:\\"                               # extended or device drive path (\\?\C:\, \\.\C:\)
    r"|\\\\[A-Za-z0-9._$-]+\\[^\\\s{}\[\]]+(?:\\|$)"        # UNC (\\server\share), not the LaTeX \\
    r"|/[^/\s]+/)"
)
ABSOLUTE_IN_TEXT = re.compile(
    r"(?<![A-Za-z0-9])[A-Za-z]:[\\/][^\s`'\"<>|]*"          # Windows drive
    r"|(?<![\\\w])\\\\\?\\UNC\\[^\\\s`'\"<>|]+\\[^\\\s`'\"<>|]+[^\s`'\"<>|]*"  # extended UNC
    r"|(?<![\\\w])\\\\[?.]\\[A-Za-z]:\\[^\s`'\"<>|]*"      # extended or device drive path
    r"|(?<![\\\w])\\\\[A-Za-z0-9._$-]+\\[^\\\s`'\"<>|{}\[\]]+(?:\\[^\s`'\"<>|]*)?(?=[\s`'\"<>|]|$)"  # UNC
    r"|(?<![\w.:/])/(?:home|Users|mnt|media|tmp|root|opt|srv|scratch|data|work)/[^\s`'\"<>|]*"  # common POSIX roots
)
# In LaTeX "\\" is a line break, so "\\Total\textsuperscript{a}" is text: in .tex files paths are masked only where a
# path can stand, in the argument of a command that takes a file or a URL, in \verb and in comments.
TEX_PATH_ARGUMENT = re.compile(
    r"(\\(?:input|include|includegraphics|includepdf|lstinputlisting|verbatiminput|url|path|href"
    r"|bibliography|addbibresource)\*?\s*(?:\[[^\]]*\]\s*)?\{)([^{}]*)(\})"
)
TEX_VERB = re.compile(r"(\\verb\*?([^A-Za-z\s*]))(.*?)(\2)")
MARKER = "<ABSOLUTE_PATH>"


def _tokens(pattern: str) -> tuple[str, ...]:
    return tuple(re.findall(r"\[\*\]|[^.\[\]]+", pattern))


PATTERNS = tuple(_tokens(p) for p in VOLATILE_KEYS)


def is_volatile(path: tuple) -> bool:
    for pat in PATTERNS:
        if len(pat) == len(path) and all(
                (p == "[*]" and isinstance(t, int)) or (p == "*" and isinstance(t, str)) or p == t
                for p, t in zip(pat, path)):
            return True
    return False


def strip(x, path: tuple = ()):
    if isinstance(x, dict):
        return {k: strip(v, path + (k,)) for k, v in x.items() if not is_volatile(path + (k,))}
    if isinstance(x, list):
        return [strip(v, path + (i,)) for i, v in enumerate(x)]
    return x


def show_path(path: tuple) -> str:
    out = ""
    for t in path:
        out += f"[{t}]" if isinstance(t, int) else (f".{t}" if out else str(t))
    return out or "(root)"


def short(v) -> str:
    s = json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else repr(v)
    return s if len(s) <= 100 else s[:97] + "..."


class Report:
    def __init__(self, limit: int):
        self.limit = limit
        self.lines: list[str] = []
        self.count = 0

    def add(self, msg: str) -> None:
        self.count += 1
        if self.count <= self.limit:
            self.lines.append(msg)


def is_absolute(v) -> bool:
    return isinstance(v, str) and bool(ABSOLUTE.match(v))


def same_scalar(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
            return True
        return a == b
    return type(a) is type(b) and a == b


def compare_values(a, b, path: tuple, rep: Report) -> None:
    if isinstance(a, dict) and isinstance(b, dict):
        for k in a:
            if k not in b:
                rep.add(f"{show_path(path + (k,))}: only in the reference")
            else:
                compare_values(a[k], b[k], path + (k,), rep)
        for k in b:
            if k not in a:
                rep.add(f"{show_path(path + (k,))}: only in the test")
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            rep.add(f"{show_path(path)}: {len(a)} items in the reference, {len(b)} in the test")
        for i, (x, y) in enumerate(zip(a, b)):
            compare_values(x, y, path + (i,), rep)
    elif is_absolute(a) and is_absolute(b):
        return
    elif not same_scalar(a, b):
        rep.add(f"{show_path(path)}: reference {short(a)}, test {short(b)}")


def read_text(p: Path) -> str:
    return p.read_bytes().decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")


def compare_json(ref: Path, test: Path, rep: Report) -> None:
    compare_values(strip(json.loads(read_text(ref))), strip(json.loads(read_text(test))), (), rep)


def compare_table(ref: Path, test: Path, delimiter: str, rep: Report) -> None:
    a = list(csv.reader(io.StringIO(read_text(ref), newline=""), delimiter=delimiter))
    b = list(csv.reader(io.StringIO(read_text(test), newline=""), delimiter=delimiter))
    header = a[0] if a else []
    skip = {j for j, h in enumerate(header) if h in VOLATILE_COLUMNS}
    if len(a) != len(b):
        rep.add(f"{len(a)} rows in the reference, {len(b)} in the test")
    for i, (ra, rb) in enumerate(zip(a, b), 1):
        if len(ra) != len(rb):
            rep.add(f"row {i}: {len(ra)} cells in the reference, {len(rb)} in the test")
        for j, (x, y) in enumerate(zip(ra, rb)):
            if i > 1 and j in skip:
                continue
            if x != y and not (is_absolute(x) and is_absolute(y)):
                col = header[j] if j < len(header) and i > 1 else f"column {j + 1}"
                rep.add(f"row {i}, {col}: reference {short(x)}, test {short(y)}")


def tex_comment_start(line: str) -> int:
    """Index of the % that opens a LaTeX comment (one after an even number of backslashes), or len(line)."""
    for i, ch in enumerate(line):
        if ch == "%":
            j = i
            while j > 0 and line[j - 1] == "\\":
                j -= 1
            if (i - j) % 2 == 0:
                return i
    return len(line)


def mask_tex_paths(text: str) -> str:
    """Absolute paths of a LaTeX text masked only in path arguments, in \\verb and in comments."""
    def mask(s: str) -> str:
        return ABSOLUTE_IN_TEXT.sub(MARKER, s)

    out = []
    for line in text.split("\n"):
        cut = tex_comment_start(line)
        body = TEX_PATH_ARGUMENT.sub(lambda m: m.group(1) + mask(m.group(2)) + m.group(3), line[:cut])
        body = TEX_VERB.sub(lambda m: m.group(1) + mask(m.group(3)) + m.group(4), body)
        out.append(body + mask(line[cut:]))
    return "\n".join(out)


def mask_text(text: str, tex: bool = False) -> list[str]:
    """Lines of a text file with absolute paths, the volatile line and volatile Markdown table columns masked.

    With tex=True (.tex files) the paths are masked only where a path can stand (mask_tex_paths)."""
    lines = (mask_tex_paths(text) if tex else ABSOLUTE_IN_TEXT.sub(MARKER, text)).split("\n")
    out: list[str] = []
    skip: set[int] = set()
    for n, line in enumerate(lines):
        line = VOLATILE_LINE.sub(r"\g<1>" + VOLATILE, line)
        if line.lstrip().startswith("|"):
            cells = line.split("|")
            if n + 1 < len(lines) and MARKDOWN_RULE.fullmatch(lines[n + 1].strip()):
                skip = {j for j, c in enumerate(cells) if c.strip() in VOLATILE_COLUMNS}
            elif skip:
                line = "|".join(VOLATILE if j in skip else c for j, c in enumerate(cells))
        else:
            skip = set()
        out.append(line)
    return out


def compare_text(ref: Path, test: Path, rep: Report) -> None:
    tex = ref.suffix.lower() == ".tex"
    a = mask_text(read_text(ref), tex)
    b = mask_text(read_text(test), tex)
    if len(a) != len(b):
        rep.add(f"{len(a)} lines in the reference, {len(b)} in the test")
    for i, (x, y) in enumerate(zip(a, b), 1):
        if x != y:
            rep.add(f"line {i}: reference {short(x)}, test {short(y)}")


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def compare_files(ref: Path, test: Path, limit: int) -> Report:
    rep = Report(limit)
    suffix = ref.suffix.lower()
    try:
        if suffix == ".json":
            compare_json(ref, test, rep)
        elif suffix in TABLE_SUFFIXES:
            compare_table(ref, test, TABLE_SUFFIXES[suffix], rep)
        elif suffix in TEXT_SUFFIXES:
            compare_text(ref, test, rep)
        elif sha256(ref) != sha256(test):
            rep.add(f"bytes differ (sha256 {sha256(ref)[:16]}... and {sha256(test)[:16]}...)")
    except (UnicodeDecodeError, json.JSONDecodeError, csv.Error) as e:
        rep.add(f"could not read as {suffix or 'text'}: {e}")
    return rep


def git_status(test_root: Path) -> list[tuple[str, str]]:
    """(status, relative path) for every modified, added, deleted or new file of the test working tree."""
    r = subprocess.run(["git", "-C", str(test_root), "status", "--porcelain=v1", "-z", "--ignored",
                        "--untracked-files=all"], capture_output=True)
    if r.returncode != 0:
        raise SystemExit(f"git status failed in {test_root}: {r.stderr.decode(errors='replace').strip()}")
    entries = r.stdout.decode("utf-8").split("\0")
    out, i = [], 0
    while i < len(entries):
        e = entries[i]
        i += 1
        if not e:
            continue
        xy, rel = e[:2], e[3:]
        if xy[0] in "RC":
            i += 1                      # the original name of a rename or copy follows
        if SKIPPED_PARTS.intersection(rel.rstrip("/").split("/")):
            continue
        if xy == "??":
            out.append(("new, untracked", rel))
        elif xy == "!!":
            out.append(("new, ignored", rel))
        elif "D" in xy:
            out.append(("deleted", rel))
        else:
            out.append(("modified", rel))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Compare output files by content without the volatile keys "
                                             "(see the docstring).")
    ap.add_argument("files", nargs="*", help="REFERENCE_FILE TEST_FILE")
    ap.add_argument("--referencia", type=Path, help="reference folder")
    ap.add_argument("--teste", type=Path, help="test folder")
    ap.add_argument("--arquivos", nargs="+", default=[], help="paths relative to both folders")
    ap.add_argument("--lista", type=Path, help="file with one relative path per line")
    ap.add_argument("--git-status", action="store_true", help="the files that git status reports in the test folder")
    ap.add_argument("--max-diferencas", type=int, default=20, help="differences shown per file (default 20)")
    a = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass

    if a.files:
        if len(a.files) != 2 or a.referencia or a.teste or a.arquivos or a.lista or a.git_status:
            ap.error("give either two files or --referencia and --teste with a file selection")
        ref, test = Path(a.files[0]), Path(a.files[1])
        for p in (ref, test):
            if not p.is_file():
                ap.error(f"not a file: {p}")
        rep = compare_files(ref, test, a.max_diferencas)
        print(f"{'EQUAL' if rep.count == 0 else 'DIFFERENT'}  {ref}  {test}")
        for line in rep.lines:
            print(f"    {line}")
        if rep.count > len(rep.lines):
            print(f"    ... {rep.count - len(rep.lines)} more differences")
        return 0 if rep.count == 0 else 1

    if not (a.referencia and a.teste) or not (a.arquivos or a.lista or a.git_status):
        ap.error("folder mode needs --referencia, --teste and at least one of --arquivos, --lista, --git-status")
    selection: list[tuple[str, str]] = [("listed", p.replace("\\", "/")) for p in a.arquivos]
    if a.lista:
        for line in a.lista.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                selection.append(("listed", line.replace("\\", "/")))
    if a.git_status:
        selection += git_status(a.teste)
    seen: set[str] = set()
    counts = {"equal": 0, "different": 0, "missing": 0, "new, not compared": 0}
    for status, rel in selection:
        if rel in seen:
            continue
        seen.add(rel)
        ref, test = a.referencia / rel, a.teste / rel
        if status == "deleted" or (status in ("listed", "modified") and not test.is_file()):
            print(f"MISSING IN TEST  {rel}")
            counts["missing"] += 1
        elif not ref.is_file():
            if status.startswith("new"):
                print(f"NEW ({status[5:]})  {rel}")
                counts["new, not compared"] += 1
            else:
                print(f"MISSING IN REFERENCE  {rel}")
                counts["missing"] += 1
        else:
            rep = compare_files(ref, test, a.max_diferencas)
            if rep.count == 0:
                print(f"EQUAL  {rel}")
                counts["equal"] += 1
            else:
                print(f"DIFFERENT  {rel}")
                for line in rep.lines:
                    print(f"    {line}")
                if rep.count > len(rep.lines):
                    print(f"    ... {rep.count - len(rep.lines)} more differences")
                counts["different"] += 1
    print("; ".join(f"{k}: {v}" for k, v in counts.items()))
    return 0 if counts["different"] == 0 and counts["missing"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
