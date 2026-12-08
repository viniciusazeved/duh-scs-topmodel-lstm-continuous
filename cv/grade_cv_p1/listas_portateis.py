"""Writes portable retraining lists for executor.py from the published lists.

The published lists (listas/preto.json and listas/jg.json) stay as they ran: they define the grid that consolida_cv.py
expects and hold the absolute data paths of the machine where the grid ran. Running them again would append to the
published executor logs (runs/_executor_preto.log, runs/_executor_jg.log) and write into the published runs/ folder.
Retraining therefore uses only the lists written here:
- data_path points to the fold in this copy of the repository (absolute path), and the SHA-256 of each fold is
  checked against its folds.json;
- every output goes to runs_retreino/ instead of runs/ and i0/saida/;
- the I0 rows call i0/rodar_i0_portavel.py on the retrained checkpoints;
- the list name starts with "retreino_", so the executor log is runs/_executor_retreino_<...>.log.
Rows, ids, seeds, configurations and windows are those of the published lists; nothing else changes.

Usage (from cv/grade_cv_p1):
    python -B listas_portateis.py
        writes listas/portateis/retreino_preto.json and listas/portateis/retreino_jg.json (every row)
    python -B listas_portateis.py --so preto/fold_2021/LSTM_DUH_Topmodel_PeOnly/seed42 --epocas 2 --nome retreino_curto_preto
    python -B executor.py --lista listas/portateis/retreino_curto_preto.json
Options:
    --so ID      keep only the rows with this id (repeatable): <basin>/fold_<year>/<config>/seed<s>, or
                 i0/<basin>/fold_<year>/seed<s> for an I0 row, which needs the row it depends on
    --epocas N   pass "--epochs N" to the training and ABC rows (default: the trainer's 150)
    --nome NAME  write a single list, listas/portateis/NAME.json; NAME starts with "retreino_" and the rows must
                 belong to one basin (each basin runs on its own GPU class)
    --destino D  output folder (default listas/portateis, relative to this folder)
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import sys
from pathlib import Path, PureWindowsPath

HERE = Path(__file__).resolve().parent      # cv/grade_cv_p1
CV = HERE.parent                            # cv/, the copy of the recorded root
# Root of the grid as recorded in the published lists (no user name).
RECORDED_ROOT = PureWindowsPath(r"D:\Artigo_JOH\artigo_simulacao\nova_versao")
PUBLISHED = {"preto": "listas/preto.json", "jg": "listas/jg.json"}
TRAINING_TYPES = ("treino", "abc")          # rows that executor.py runs with treinar_cv.py or abc/treinar_abc.py
NEW_RUNS = "runs_retreino"
PREFIX = "retreino_"


class ListError(Exception):
    pass


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def in_copy(recorded: str) -> Path:
    """Maps a path under the recorded root to the same path under cv/."""
    w = PureWindowsPath(recorded)
    if not w.is_relative_to(RECORDED_ROOT):
        raise ListError(f"data_path outside the recorded root: {recorded}")
    return CV.joinpath(*w.relative_to(RECORDED_ROOT).parts)


def moved(rel: str, old: str, new: str, row_id: str) -> str:
    """Replaces the leading folder of a path relative to grade_cv_p1 (lists use forward slashes)."""
    if not rel.startswith(old + "/"):
        raise ListError(f"{row_id}: path {rel!r} does not start with {old}/")
    return new + rel[len(old):]


def i0_args(row: dict) -> list[str]:
    """Arguments of an I0 row: the published form, checked, then pointed to the wrapper and to runs_retreino/."""
    expected = ["i0/rodar_i0.py", "--bacia", str(row["bacia"]), "--ano", str(row["fold"]), "--seed", str(row["seed"]),
                "--runs", "runs", "--saida", "i0/saida"]
    if [str(a) for a in row["args"]] != expected:
        raise ListError(f"{row['id']}: unexpected command {row['args']}")
    return ["i0/rodar_i0_portavel.py", "--bacia", str(row["bacia"]), "--ano", str(row["fold"]),
            "--seed", str(row["seed"]), "--runs", NEW_RUNS, "--saida", f"{NEW_RUNS}/i0"]


def portable(row: dict, epochs: int | None, fold_ok: dict[Path, str]) -> dict:
    new = copy.deepcopy(row)
    kind = row.get("tipo", "treino")
    path = in_copy(row["data_path"])
    if path not in fold_ok:
        if not path.is_file():
            raise ListError(f"{row['id']}: fold not found in this copy: {path}")
        folds = json.loads((path.parent / "folds.json").read_text(encoding="utf-8"))
        expected = folds["folds"][str(row["fold"])]["arquivo"]["sha256"]
        if path.name != f"fold_{row['fold']}.h5" or sha256(path) != expected:
            raise ListError(f"{row['id']}: {path} is not the fold {row['fold']} of folds.json")
        fold_ok[path] = expected
    new["data_path"] = str(path)
    if kind in TRAINING_TYPES:
        new["saida"] = moved(row["saida"], "runs", NEW_RUNS, row["id"])
        if epochs is not None:
            extra = [str(a) for a in row.get("extra", [])]
            if "--epochs" in extra:
                raise ListError(f"{row['id']}: the published row already sets --epochs")
            new["extra"] = extra + ["--epochs", str(epochs)]
    elif kind == "cmd":
        new["args"] = i0_args(row)
        new["saida"] = moved(row["saida"], "i0/saida", f"{NEW_RUNS}/i0", row["id"])
        new["produto"] = moved(row["produto"], "i0/saida", f"{NEW_RUNS}/i0", row["id"])
        new["checkpoint"] = moved(row["checkpoint"], "runs", NEW_RUNS, row["id"])
    else:
        raise ListError(f"{row['id']}: unknown row type {kind!r}")
    return new


def write_json(path: Path, doc: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(doc, ensure_ascii=False, indent=1) + "\n")
    os.replace(tmp, path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Portable retraining lists for executor.py (see the docstring).")
    ap.add_argument("--so", action="append", default=None, metavar="ID", help="keep only this row id (repeatable)")
    ap.add_argument("--epocas", type=int, default=None, help="pass --epochs N to the training and ABC rows")
    ap.add_argument("--nome", default=None, help="name of a single list (starts with retreino_)")
    ap.add_argument("--destino", default="listas/portateis", help="output folder, relative to this folder")
    a = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass
    try:
        if a.epocas is not None and a.epocas < 1:
            raise ListError("--epocas must be a positive integer")
        if a.nome is not None and not re.fullmatch(re.escape(PREFIX) + r"[A-Za-z0-9_-]+", a.nome):
            raise ListError(f"--nome must start with {PREFIX} and use only letters, digits, '_' and '-'")
        sources, rows, origin = {}, {}, {}
        for basin, rel in PUBLISHED.items():
            src = HERE / rel
            sources[basin] = json.loads(src.read_text(encoding="utf-8"))
            origin[basin] = {"lista": rel, "sha256": sha256(src), "rodadas": len(sources[basin]["rodadas"])}
            for row in sources[basin]["rodadas"]:
                if row["id"] in rows:
                    raise ListError(f"repeated id {row['id']}")
                rows[row["id"]] = (basin, row)
        wanted = None
        if a.so:
            unknown = [i for i in a.so if i not in rows]
            if unknown:
                raise ListError(f"ids not in the published lists: {unknown}")
            wanted = set(a.so)
            for i in sorted(wanted):
                missing = [d for d in rows[i][1].get("depende_de", []) if d not in wanted]
                if missing:
                    raise ListError(f"{i} depends on {missing}; select them too (--so)")
        selected: dict[str, list[dict]] = {}
        for basin in PUBLISHED:
            chosen = [r for r in sources[basin]["rodadas"] if wanted is None or r["id"] in wanted]
            if chosen:
                selected[basin] = chosen
        if a.nome is not None and len(selected) != 1:
            raise ListError(f"--nome writes one list, but the rows belong to {sorted(selected)}: one basin per list")
        dest = Path(a.destino)
        dest = dest if dest.is_absolute() else HERE / dest
        dest.mkdir(parents=True, exist_ok=True)
        fold_ok: dict[Path, str] = {}
        for basin, chosen in selected.items():
            name = a.nome or f"{PREFIX}{basin}"
            src = sources[basin]
            doc = {"nome": name, "paralelo": src.get("paralelo", 1), "vram_padrao_mb": src.get("vram_padrao_mb"),
                   "origem": {**origin[basin], "so": sorted(wanted) if wanted else None, "epocas": a.epocas},
                   "rodadas": [portable(r, a.epocas, fold_ok) for r in chosen]}
            out = dest / f"{name}.json"
            write_json(out, doc)
            kinds: dict[str, int] = {}
            for r in chosen:
                kinds[r.get("tipo", "treino")] = kinds.get(r.get("tipo", "treino"), 0) + 1
            print(f"{out}: {len(chosen)} rows {kinds}; epochs {a.epocas or 'as published'}; "
                  f"executor log runs/_executor_{name}.log")
        print(f"folds checked against folds.json: {len(fold_ok)}")
    except ListError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
