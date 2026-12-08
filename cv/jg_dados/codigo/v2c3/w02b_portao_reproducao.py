"""V2c3, passo w02b: portão de reprodução (item 2 do `../../chuva/v2c3/CRITERIOS_V2C3.md`). Código novo da V2c3.

O código copiado, sem a C3, tem de reproduzir bit a bit a V2c e a s2 de `../../chuva/v2c/`:
- saídas do w01 copiado (em ../../chuva/v2c3/): os mesmos bytes que as da V2c (parquet e CSV) e o mesmo relatório,
  fora a hora e o campo da regra;
- saídas do w02 copiado com --sem-c3 (na pasta temporária dada): nos dois h5, todos os conjuntos com o mesmo tipo, a
  mesma forma e os mesmos bytes, e os mesmos atributos, fora a hora de criação; o parquet da rede final e os CSV com os
  mesmos bytes; o relatório igual, fora a hora, a regra e o SHA-256 dos h5 (que muda com a hora de criação).
Se tudo passar, a pasta temporária é apagada. Se algo falhar, para e a pasta fica para exame.

    ..\\..\\..\\ambiente\\.venv\\Scripts\\python.exe -I -B w02b_portao_reproducao.py <pasta temporária>
Saída: ../../chuva/v2c3/relatorio_w02b_portao_reproducao.json.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import v2c_lib as vl  # noqa: E402

W01 = ["rede_item1_62776800.parquet", "meta_rede_v2c_62776800.parquet", "fonte_por_coluna_62776800.csv",
       "rede_por_ano_v2c.csv", "mudanca_fonte_por_ano.csv"]
W02 = ["rede_final_v2c_62776800.parquet", "marcacoes_qc_v2c_62776800.csv", "c2_testes_rede_item1.csv",
       "c2_corrigidos.csv", "c2_borda.csv", "teste_dia_rede_etapa3.csv"]
H5S = ["chuva_v2c_62776800.h5", "chuva_v2c_s2_62776800.h5"]


def arquivo(a: Path, b: Path) -> dict:
    r = {"sha256_v2c": vl.sha256(a), "sha256_copia": vl.sha256(b)}
    r["bytes_iguais"] = r["sha256_v2c"] == r["sha256_copia"]
    if a.suffix == ".parquet":
        x, y = pd.read_parquet(a), pd.read_parquet(b)
        r["tabela_igual"] = bool(x.equals(y) and list(x.columns) == list(y.columns) and (x.dtypes == y.dtypes).all())
    r["passa"] = bool(r["bytes_iguais"])
    return r


def atributos(o) -> dict:
    return {k: (v.decode() if isinstance(v, bytes) else (v.tolist() if isinstance(v, np.ndarray) else v))
            for k, v in o.attrs.items()}


def h5(a: Path, b: Path) -> dict:
    out = {"conjuntos": {}, "sha256_v2c": vl.sha256(a), "sha256_copia": vl.sha256(b)}
    with h5py.File(a, "r") as fa, h5py.File(b, "r") as fb:
        na, nb = sorted(fa.keys()), sorted(fb.keys())
        out["mesmos_conjuntos"] = na == nb
        for n in sorted(set(na) | set(nb)):
            if n not in fa or n not in fb:
                out["conjuntos"][n] = {"passa": False, "motivo": "só num dos arquivos"}
                continue
            x, y = fa[n][...], fb[n][...]
            ok = bool(x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes())
            out["conjuntos"][n] = {"dtype": str(x.dtype), "forma": list(x.shape), "bytes_iguais": ok,
                                   "atributos_iguais": atributos(fa[n]) == atributos(fb[n]),
                                   "passa": bool(ok and atributos(fa[n]) == atributos(fb[n]))}
        ra, rb = atributos(fa), atributos(fb)
        out["created"] = {"v2c": ra.pop("created", None), "copia": rb.pop("created", None)}
        out["atributos_raiz_iguais_fora_created"] = ra == rb
        out["atributos_diferentes"] = sorted(k for k in set(ra) | set(rb) if ra.get(k) != rb.get(k))
    out["passa"] = bool(out["mesmos_conjuntos"] and all(v["passa"] for v in out["conjuntos"].values())
                        and out["atributos_raiz_iguais_fora_created"])
    return out


def relatorio(a: Path, b: Path, ignora: set[str]) -> dict:
    x = json.loads(a.read_text(encoding="utf-8"))
    y = json.loads(b.read_text(encoding="utf-8"))
    chaves = sorted((set(x) | set(y)) - ignora)
    dif = [k for k in chaves if x.get(k) != y.get(k)]
    return {"chaves_comparadas": len(chaves), "ignoradas": sorted(ignora), "diferentes": dif, "passa": not dif}


def main() -> None:
    vl.inicia_log("w02b")
    tmp = Path(sys.argv[1]).resolve()
    rel = {"inicio": vl.agora_local(), "pasta_temporaria": str(tmp), "regra": vl.confere_regra()}
    rel["w01"] = {f: arquivo(vl.V2C / f, vl.V2C3 / f) for f in W01}
    rel["w01"]["relatorio_w01_rede.json"] = relatorio(vl.V2C / "relatorio_w01_rede.json",
                                                      vl.V2C3 / "relatorio_w01_rede.json", {"inicio", "fim", "regra"})
    rel["w02_sem_c3"] = {f: arquivo(vl.V2C / f, tmp / f) for f in W02}
    for f in H5S:
        rel["w02_sem_c3"][f] = h5(vl.V2C / f, tmp / f)
    rel["w02_sem_c3"]["relatorio_w02_construcao.json"] = relatorio(
        vl.V2C / "relatorio_w02_construcao.json", tmp / "relatorio_w02_construcao.json",
        {"inicio", "fim", "regra", "saida_v2c", "saida_s2"})
    for bloco in ("w01", "w02_sem_c3"):
        for k, v in rel[bloco].items():
            print(bloco, k, "passa" if v["passa"] else "FALHA", {kk: vv for kk, vv in v.items()
                                                                if kk not in ("conjuntos", "passa")})
    rel["passa"] = bool(all(v["passa"] for b in ("w01", "w02_sem_c3") for v in rel[b].values()))
    print("PORTÃO DE REPRODUÇÃO:", "passa" if rel["passa"] else "FALHA")
    if rel["passa"]:
        shutil.rmtree(tmp)
    rel["pasta_temporaria_apagada"] = not tmp.exists()
    rel["fim"] = vl.agora_local()
    vl.grava_json(vl.V2C3 / "relatorio_w02b_portao_reproducao.json", rel)
    if not rel["passa"]:
        raise SystemExit("PARADA (critério 2): o código copiado, sem a C3, não reproduz a V2c")
    print("ok", rel["fim"])


if __name__ == "__main__":
    main()
