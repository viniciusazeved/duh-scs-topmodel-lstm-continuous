"""Portable entry point for i0/rodar_i0.py: runs the I0 test from any copy of the repository.

rodar_i0.py is kept byte for byte as it ran (its SHA-256 is recorded in every i0.json). It reaches the folds
through an absolute path of the machine where the grid ran, and it checks that the data_path recorded in the
config.json of the checkpoint is the same file as the fold. This wrapper imports rodar_i0, replaces NV, PASTA_FOLDS
and mesmo_arquivo with their equivalents in this copy (cv/ takes the place of the recorded root) and calls
rodar_i0.main() with the same command-line arguments. The SHA-256 checks of the fold (against folds.json and the .done
of the executor) and of the vendored package are not changed.

Usage (from cv/grade_cv_p1, training environment):
    python -B i0/rodar_i0_portavel.py --bacia preto --ano 2021 --seed 42 --saida i0/saida_clone
    python -B i0/rodar_i0_portavel.py --so-caminhos [--bacia preto --ano 2021 --seed 42] [--runs runs]
With --so-caminhos the script hides the GPU, prints the resolved paths and runs only the file checks (SHA-256 of the
code, data_path of the checkpoint, SHA-256 of the fold); it loads no model and runs no inference.
Exit codes are those of rodar_i0.py: 0 ok, or i0.json already present and --refazer not given; 1 any other error
(recorded in i0_falhou.json); 2 the gate failed, that is, the evaluation of the trainer did not reproduce the
predictions of the checkpoint (portao_falhou.json), or a usage error of the command line; 3 a proof or control of
the I0 failed; 4 code, environment or data do not match; 5 incomplete checkpoint. With --so-caminhos: 0, 4 or 5.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path, PureWindowsPath

HERE = Path(__file__).resolve().parent      # cv/grade_cv_p1/i0
sys.path.insert(0, str(HERE))               # rodar_i0 is found also under "python -I"
CV = HERE.parents[1]                        # cv/, the copy of the recorded root
# Root of the grid as recorded in the published lists and in the config.json of every run (no user name).
RECORDED_ROOT = PureWindowsPath(r"D:\Artigo_JOH\artigo_simulacao\nova_versao")
ONLY_PATHS = "--so-caminhos"

if ONLY_PATHS in sys.argv[1:]:
    # path checks only: torch must not see a GPU ("-1", because an empty value unsets the variable on Windows)
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import rodar_i0 as R  # noqa: E402


def in_copy(p) -> Path:
    """Maps a path under the recorded root to the same path under cv/; any other path is returned unchanged."""
    w = PureWindowsPath(str(p))
    if w.is_relative_to(RECORDED_ROOT):
        return CV.joinpath(*w.relative_to(RECORDED_ROOT).parts)
    return Path(p)


def same_file(a, b) -> bool:
    """rodar_i0.mesmo_arquivo after mapping both paths into this copy."""
    return os.path.normcase(str(in_copy(a).resolve())) == os.path.normcase(str(in_copy(b).resolve()))


R.NV = in_copy(R.NV)
R.PASTA_FOLDS = {basin: in_copy(folder) for basin, folder in R.PASTA_FOLDS.items()}
R.mesmo_arquivo = same_file


def show_paths(argv: list[str]) -> int:
    """Resolved paths and file checks of rodar_i0.prepara (l. 180 to 212), without the dataset and the model."""
    ap = argparse.ArgumentParser(prog="rodar_i0_portavel.py --so-caminhos")
    ap.add_argument("--bacia", choices=sorted(R.PASTA_FOLDS))
    ap.add_argument("--ano", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--saida", default="i0/saida")
    ap.add_argument("--ignorar-done", action="store_true")
    a, _ = ap.parse_known_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass
    print(f"copy of the recorded root (NV): {R.NV} | exists {R.NV.is_dir()}")
    for basin, folder in R.PASTA_FOLDS.items():
        print(f"folds {basin}: {folder} | exists {folder.is_dir()}")
    print(f"rodar_i0.py: {Path(R.__file__).resolve()} | sha256 {R.sha256(Path(R.__file__))}")
    print(f"mesmo_arquivo replaced: {R.mesmo_arquivo is same_file} | CUDA visible: {R.torch.cuda.is_available()}")
    try:
        code = R.confere_codigo()
    except R.Falha as e:
        print(f"code check failed (exit {e.codigo}): {e}")
        return e.codigo
    print(f"vendored package: {code['pacote_ttd_scs_lstm']}")
    for name, sha in code["sha256"].items():
        print(f"  sha256 {name}: {sha}")
    if a.bacia is None or a.ano is None or a.seed is None:
        return 0
    if a.ano not in R.ANOS[a.bacia]:
        print(f"year {a.ano} is not a fold of {a.bacia} ({R.ANOS[a.bacia]})")
        return 4
    run_dir = R.caminho_da_grade(a.runs) / a.bacia / f"fold_{a.ano}" / R.CONFIG / f"seed{a.seed}"
    print(f"checkpoint: {run_dir}")
    missing = [n for n in ("config.json", "results.json", "predictions.npz", "best_model.pt")
               if not (run_dir / n).exists()]
    if not a.ignorar_done and not (run_dir / ".done").exists():
        missing.append(".done")
    if missing:
        print(f"incomplete checkpoint: missing {missing}")
        return 5
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    h5 = R.PASTA_FOLDS[a.bacia] / f"fold_{a.ano}.h5"
    same = R.mesmo_arquivo(cfg["data_path"], h5)
    print(f"data_path recorded: {cfg['data_path']}")
    print(f"data_path in this copy: {in_copy(cfg['data_path'])}")
    print(f"same file as {h5}: {same}")
    if not same:
        return 4
    sha_h5 = R.sha256(h5)
    folds_json = json.loads((R.PASTA_FOLDS[a.bacia] / "folds.json").read_text(encoding="utf-8"))
    sha_folds = folds_json["folds"][str(a.ano)]["arquivo"]["sha256"]
    done = run_dir / ".done"
    sha_done = json.loads(done.read_text(encoding="utf-8")).get("fold_sha256") if done.exists() else None
    print(f"fold sha256 {sha_h5} | folds.json {sha_folds} | .done {sha_done}")
    if sha_h5 != sha_folds or (sha_done is not None and sha_done != sha_h5):
        return 4
    out_dir = R.caminho_da_grade(a.saida) / a.bacia / f"fold_{a.ano}" / f"seed{a.seed}"
    print(f"output folder: {out_dir} | product exists {(out_dir / R.PRODUTO).exists()}")
    return 0


if __name__ == "__main__":
    if ONLY_PATHS in sys.argv[1:]:
        sys.exit(show_paths([x for x in sys.argv[1:] if x != ONLY_PATHS]))
    sys.exit(R.main())
