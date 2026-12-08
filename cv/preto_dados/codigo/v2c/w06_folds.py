"""V2c_P, w06: folds do Preto com a V2c_P (critério 9 de ../../chuva_v2c/CRITERIOS_V2C_P.md), pelo código da etapa 4
copiado em etapa4/.

1. Conferência da cópia (9.1): o d03 copiado, apontado para a V2_P e com saída em ../../dataset_v2c/_conf_tmp/,
   reproduz bit a bit o h5 base e os 5 folds de ../../dataset/ (todos os conjuntos com o mesmo tipo, forma e bytes;
   atributos de raiz, de grupo e de conjunto iguais, fora created, base e criterios_sha256, este conferido pela
   mudança das 05:44) e o folds.json fora caminhos, SHA-256, tamanhos e criterios_sha256. Passou: a pasta é apagada.
2. dataset_v2c (9.2), em série: d03 (com a descrição da V2c_P), d06, d04 e d07.

    ..\\..\\..\\ambiente\\.venv\\Scripts\\python.exe -I -B w06_folds.py
Saída: relatorio_w06_folds.json nesta pasta (e os relatórios do d03, d04 e d06 em ../../dataset_v2c/).
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import h5py  # noqa: E402
import numpy as np  # noqa: E402

from chuva_comum import CHUVA, CHUVA_V2C, COD, NV, PRETO, agora_local, grava_json, inicia_log, sha256  # noqa: E402

PY = NV / "ambiente" / ".venv" / "Scripts" / "python.exe"
E4 = COD / "etapa4"
DATASET = PRETO / "dataset"
SAIDA = PRETO / "dataset_v2c"
TMP = SAIDA / "_conf_tmp"
H5_V2P = CHUVA / "chuva_v2_58585000.h5"
H5_V2C = CHUVA_V2C / "chuva_v2c_58585000.h5"
_L = (DATASET / "CRITERIOS_ETAPA4.sha256").read_text(encoding="utf-8").splitlines()
SHA_E4_ORIGINAL, SHA_E4_ATUAL = _L[0].split()[0], sha256(DATASET / "CRITERIOS_ETAPA4.md")
ARQS = ["dataset_58585000_v2.h5"] + [f"folds/fold_{y}.h5" for y in range(2021, 2026)]


def roda(script: str, extra: list[str]) -> dict:
    cmd = [str(PY), "-I", "-B", str(E4 / script), *extra]
    print(">>", script, " ".join(extra), agora_local())
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(r.stdout[-3000:])
    if r.stderr.strip():
        print("stderr:", r.stderr[-2000:])
    return {"script": script, "argumentos": extra, "retorno": r.returncode, "fim": agora_local()}


def at(v):
    return v.decode() if isinstance(v, bytes) else (v.tolist() if isinstance(v, np.ndarray) else
                                                     (v.item() if isinstance(v, np.generic) else v))


def compara(a: Path, b: Path) -> dict:
    """Todos os conjuntos (tipo, forma, bytes, atributos) e todos os atributos de grupo e de raiz."""
    out = {"conjuntos_diferentes": [], "atributos_diferentes": []}
    with h5py.File(a, "r") as fa, h5py.File(b, "r") as fb:
        na, nb = [], []
        fa.visititems(lambda n, o: na.append(n))
        fb.visititems(lambda n, o: nb.append(n))
        out["mesmas_chaves"] = sorted(na) == sorted(nb)
        out["n_objetos"] = len(nb)
        for n in nb:
            oa, ob = fa[n], fb[n]
            if isinstance(ob, h5py.Dataset):
                if not (oa.dtype == ob.dtype and oa.shape == ob.shape and oa[()].tobytes() == ob[()].tobytes()):
                    out["conjuntos_diferentes"].append(n)
            if {k: at(v) for k, v in oa.attrs.items()} != {k: at(v) for k, v in ob.attrs.items()}:
                out["atributos_diferentes"].append(n)
        fora = ("created", "base", "criterios_sha256")
        ra = {k: at(v) for k, v in fa.attrs.items() if k not in fora}
        rb = {k: at(v) for k, v in fb.attrs.items() if k not in fora}
        out["raiz_diferentes"] = sorted(k for k in set(ra) | set(rb) if ra.get(k) != rb.get(k))
        out["criterios_sha256"] = {"rodada": at(fa.attrs["criterios_sha256"]), "etapa4": at(fb.attrs["criterios_sha256"])}
    out["criterios_sha256"]["confere"] = bool(out["criterios_sha256"]["rodada"] == SHA_E4_ATUAL and
                                              out["criterios_sha256"]["etapa4"] == SHA_E4_ORIGINAL)
    out["passa"] = bool(out["mesmas_chaves"] and not out["conjuntos_diferentes"] and not out["atributos_diferentes"]
                        and not out["raiz_diferentes"] and out["criterios_sha256"]["confere"])
    return out


def limpa_json(j: dict) -> dict:
    j = json.loads(json.dumps(j))
    j.pop("origem", None)
    j.pop("criterios_sha256", None)
    for v in j["folds"].values():
        v.pop("arquivo", None)
    for k in ("arquivo", "sha256", "mb"):
        j["base"].pop(k, None)
    return j


def texto_aceitacao() -> dict:
    w4 = json.loads((CHUVA_V2C / "relatorio_w04_relatos.json").read_text(encoding="utf-8"))
    w1 = json.loads((CHUVA_V2C / "relatorio_w01_construcao.json").read_text(encoding="utf-8"))
    cor = "; ".join(f"{r['codigo']} {r['ano']} k={r['k_c2']}" for r in w1["c2"]["corrigidos"]) or "nenhum"
    ret = "; ".join(f"{r['codigo']} {r['dia']} {r['valor_mm']} mm" for r in w1["c3"]["lista_candidatos"] if r["sai"])
    desl = "; ".join(f"{r['codigo']} {r['ano']}" for r in w4["teste_dia_deslocados_rede_final"]) or "nenhum"
    acima = w4["sustentacao_anos_acima_do_limite"]["V2c_P"]
    return {"versao": "preto-v2c-2026-11-22",
            "precip_fonte": ("V2c_P do Preto (telemqc-preto-v2c-2026-11-22): regra de fonte, C2 e C3 da "
                             "REGRA_FONTE_E_C2_CHUVA.md de 22/11/2026 (item 1 sem caso no Preto; C2: " + cor + "; C3 "
                             "tirou " + ret + "); volume diario da rede convencional (IDW p=2), padrao horario da V1 "
                             "(telem QC em duas janelas, 2020 e P1), IMERG ou uniforme; " + w4["veredito_2021_2025"]["V2c_P"]
                             + " pelos criterios gravados da etapa 3 (A1 a A4 de 2021 a 2025, limites do P1); teste do "
                             "dia na rede final: deslocados so contra a V1 em " + desl + "; sustentacao (limite 0,102): "
                             + ("acima em " + ", ".join(map(str, acima)) if acima else "nenhum ano acima") + "; 2020 e "
                             "lead-in de forcante; NaN so em 2025-12-31 10:00 a 23:00 UTC; forcante principal do Preto "
                             "(a V2_P fica como registro)"),
            "pendencias": ("conferencia independente da V2c_P ainda nao feita; deslocados do teste do dia que restam "
                           "(" + desl + ") ficam como estao, decisao do Vinicius (item 4 da regra); IMERG de out a "
                           "dez/2025 provisional no GEE (entra no padrao de reserva da V2)")}


def main() -> None:
    inicia_log("w06")
    rel = {"inicio": agora_local(), "execucoes": []}
    if TMP.exists():
        raise SystemExit(f"PARADA: a pasta temporária {TMP} já existe")

    # 1. conferência da cópia com a V2_P
    rel["execucoes"].append(roda("d03_monta_dataset.py", ["--chuva", str(H5_V2P), "--saida", str(TMP), "--log", "_conf"]))
    conf = {a: compara(TMP / a, DATASET / a) for a in ARQS}
    ja = limpa_json(json.loads((TMP / "folds" / "folds.json").read_text(encoding="utf-8")))
    jb = limpa_json(json.loads((DATASET / "folds" / "folds.json").read_text(encoding="utf-8")))
    rel["conferencia_copia"] = {"arquivos": conf, "folds_json_igual_fora_caminhos_sha_tamanhos_e_criterios": ja == jb}
    rel["conferencia_copia"]["passa"] = bool(rel["execucoes"][-1]["retorno"] == 0 and all(v["passa"] for v in conf.values())
                                             and ja == jb)
    print("conferência da cópia:", {a: v["passa"] for a, v in conf.items()}, "| folds.json:", ja == jb,
          "| passa:", rel["conferencia_copia"]["passa"])
    if not rel["conferencia_copia"]["passa"]:
        grava_json(COD / "relatorio_w06_folds.json", rel)
        raise SystemExit("PARADA (critério 9.1): a cópia do d03 não reproduz o dataset da etapa 4")
    shutil.rmtree(TMP)
    rel["conferencia_copia"]["temporaria_apagada"] = str(TMP)

    # 2. dataset_v2c com a V2c_P
    desc = texto_aceitacao()
    dj = E4 / "descricao_v2c.json"
    dj.write_text(json.dumps(desc, indent=1, ensure_ascii=False), encoding="utf-8")
    rel["descricao"] = desc
    for script, extra in (("d03_monta_dataset.py", ["--chuva", str(H5_V2C), "--saida", str(SAIDA), "--descricao", str(dj)]),
                          ("d06_portao_dataset.py", ["--chuva", str(H5_V2C), "--saida", str(SAIDA)]),
                          ("d04_carga_folds.py", ["--saida", str(SAIDA)]),
                          ("d07_manifesto.py", ["--saida", str(SAIDA)])):
        log = [] if script == "d07_manifesto.py" else ["--log", "_v2c"]
        rel["execucoes"].append(roda(script, extra + log))
        if rel["execucoes"][-1]["retorno"] != 0:
            grava_json(COD / "relatorio_w06_folds.json", rel)
            raise SystemExit(f"PARADA: {script} falhou")
    d06 = json.loads((SAIDA / "relatorio_d06_portao.json").read_text(encoding="utf-8"))
    d04 = json.loads((SAIDA / "relatorio_d04_carga.json").read_text(encoding="utf-8"))
    rel["d06_passa"], rel["d04_passa"] = d06["passa"], d04["passa"]
    rel["fim"] = agora_local()
    grava_json(COD / "relatorio_w06_folds.json", rel)
    print("d06:", d06["passa"], "| d04:", d04["passa"], "| ok", rel["fim"])


if __name__ == "__main__":
    main()
