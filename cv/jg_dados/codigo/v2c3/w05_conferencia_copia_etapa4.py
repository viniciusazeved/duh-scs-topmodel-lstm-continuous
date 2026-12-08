"""V2c, passo w05: diff das cópias do código da etapa 4 e conferência da cópia do d03 (critérios 8.1 e 8.2 do
`../../chuva/v2c/CRITERIOS_V2C.md`).

O d03 copiado, apontado para a s1 (a V2 da etapa 3) e com saída temporária no scratchpad da sessão, tem de reproduzir
todos os conjuntos de dados do h5 base e dos 7 folds de ../../dataset/ (arrays iguais bit a bit; atributos iguais,
fora a hora de criação e o caminho do h5 base gravado nos folds). Depois a saída temporária é apagada.

    ..\\..\\ambiente\\.venv\\Scripts\\python.exe -I -B w05_conferencia_copia_etapa4.py <pasta temporária>
Saídas: ../../codigo/v2c/etapa4/DIFF_*.txt e ../../dataset_v2c/relatorio_conferencia_copia_etapa4.json.

Cópia para a V2c3 (item 7 do ../../chuva/v2c3/CRITERIOS_V2C3.md): as cópias da etapa 4 são as de codigo/v2c3/etapa4/
(iguais byte a byte às de codigo/v2c/etapa4/, conferido pelo SHA-256); o relatório vai para ../../dataset_v2c3/; a
pasta temporária fica dentro de ../../dataset_v2c3/ e é apagada no fim.
"""

from __future__ import annotations

import difflib
import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import h5py  # noqa: E402
import numpy as np  # noqa: E402

import v2c_lib as vl  # noqa: E402

E4 = vl.V2C_COD / "etapa4"
PY = vl.NV / "ambiente" / ".venv" / "Scripts" / "python.exe"
ORIG = vl.JG / "dataset"
SAIDA_REL = vl.JG / "dataset_v2c3"                # V2c3
IGNORA_ATTRS = {"created", "base"}


def diffs() -> dict:
    out = {}
    for nome in ("dataset_lib.py", "d03_monta_dataset.py", "d04_carga_folds.py", "d06_portao_dataset.py", "d07_manifesto.py"):
        a = (vl.COD / nome).read_text(encoding="utf-8").splitlines(keepends=True)
        b = (E4 / nome).read_text(encoding="utf-8").splitlines(keepends=True)
        dif = list(difflib.unified_diff(a, b, fromfile=f"codigo/{nome}", tofile=f"codigo/v2c3/etapa4/{nome}"))
        (E4 / f"DIFF_{nome[:-3]}.txt").write_text("".join(dif), encoding="utf-8")
        out[nome] = {"linhas_mudadas": int(sum(1 for x in dif if x[:1] in "+-" and x[:3] not in ("+++", "---"))),
                     "sha256_original": vl.sha256(vl.COD / nome), "sha256_copia": vl.sha256(E4 / nome),
                     "igual_a_copia_da_v2c": vl.sha256(E4 / nome) == vl.sha256(vl.COD / "v2c" / "etapa4" / nome)}  # V2c3
    return out


def attrs(o) -> dict:
    return {k: (v.decode() if isinstance(v, bytes) else (v.tolist() if isinstance(v, np.ndarray) else v))
            for k, v in o.attrs.items() if k not in IGNORA_ATTRS}


def compara(a: Path, b: Path) -> dict:
    ds_a, ds_b, at_a, at_b = {}, {}, {}, {}
    with h5py.File(a, "r") as fa, h5py.File(b, "r") as fb:
        fa.visititems(lambda n, o: ds_a.__setitem__(n, o) if isinstance(o, h5py.Dataset) else at_a.__setitem__(n, attrs(o)))
        fb.visititems(lambda n, o: ds_b.__setitem__(n, o) if isinstance(o, h5py.Dataset) else at_b.__setitem__(n, attrs(o)))
        iguais, dif = 0, []
        for n in sorted(set(ds_a) | set(ds_b)):
            if n not in ds_a or n not in ds_b:
                dif.append(f"{n}: só num dos arquivos")
                continue
            x, y = ds_a[n][...], ds_b[n][...]
            ok = x.dtype == y.dtype and x.shape == y.shape and (
                np.array_equal(x, y, equal_nan=True) if x.dtype.kind == "f" else np.array_equal(x, y))
            iguais += int(ok)
            if not ok:
                dif.append(n)
            if attrs(ds_a[n]) != attrs(ds_b[n]):
                dif.append(f"{n}: atributos")
        raiz_ok = attrs(fa) == attrs(fb)
    grupos_ok = at_a == at_b
    return {"conjuntos": len(ds_a), "iguais": iguais, "diferencas": dif, "atributos_raiz_iguais": bool(raiz_ok),
            "atributos_grupos_iguais": bool(grupos_ok), "passa": bool(not dif and raiz_ok and grupos_ok)}


def main() -> None:
    vl.inicia_log("w05")
    tmp = Path(sys.argv[1]).resolve()
    rel = {"inicio": vl.agora_local(), "criterios_sha256": vl.sha_criterios(), "pasta_temporaria": str(tmp)}
    rel["diffs"] = diffs()
    print("diffs:", rel["diffs"])
    if tmp.exists():
        shutil.rmtree(tmp)
    cmd = [str(PY), "-I", "-B", str(E4 / "d03_monta_dataset.py"), "--chuva", str(vl.CHUVA / "chuva_v2_62776800.h5"),
           "--saida", str(tmp), "--log", "_conferencia_s1"]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    rel["d03_copia_s1"] = {"retorno": r.returncode, "stdout_fim": r.stdout[-1500:], "stderr_fim": r.stderr[-1500:]}
    print(r.stdout[-1500:], r.stderr[-800:])
    if r.returncode != 0:
        vl.grava_json(SAIDA_REL / "relatorio_conferencia_copia_etapa4.json", rel)
        raise SystemExit("PARADA (critério 8.2): o d03 copiado falhou")
    comp = {"dataset_62776800_v2.h5": compara(ORIG / "dataset_62776800_v2.h5", tmp / "dataset_62776800_v2.h5")}
    for y in range(2017, 2024):
        comp[f"folds/fold_{y}.h5"] = compara(ORIG / "folds" / f"fold_{y}.h5", tmp / "folds" / f"fold_{y}.h5")
    fa = json.loads((ORIG / "folds" / "folds.json").read_text(encoding="utf-8"))
    fb = json.loads((tmp / "folds" / "folds.json").read_text(encoding="utf-8"))
    for x in (fa, fb):
        x.pop("origem", None)
        for v in x["folds"].values():
            v.pop("arquivo", None)
        x["base"].pop("arquivo", None), x["base"].pop("sha256", None), x["base"].pop("mb", None)
    comp["folds/folds.json (sem caminhos, SHA-256 e tamanhos)"] = {"passa": bool(fa == fb)}
    rel["comparacao"] = comp
    rel["passa"] = bool(all(v["passa"] for v in comp.values()))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "diferencas"} for k, v in comp.items()}, indent=1))
    print("passa:", rel["passa"])
    shutil.rmtree(tmp)
    rel["pasta_temporaria_apagada"] = not tmp.exists()
    rel["fim"] = vl.agora_local()
    vl.grava_json(SAIDA_REL / "relatorio_conferencia_copia_etapa4.json", rel)
    if not rel["passa"]:
        raise SystemExit("PARADA (critério 8.2): a cópia do d03 não reproduz o dataset da etapa 4")
    print("ok", rel["fim"])


if __name__ == "__main__":
    main()
