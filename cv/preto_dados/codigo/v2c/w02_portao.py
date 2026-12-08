"""V2c_P, w02: portão de reprodução (critério 2 de ../../chuva_v2c/CRITERIOS_V2C_P.md).

1. Roda `w01_construcao.py --sem-regra` com saída em ../../chuva_v2c/_portao_tmp/ e compara com ../chuva/ (etapa 3):
   cada conjunto do h5 com o mesmo tipo, forma e bytes; atributos de arquivo e de conjunto iguais, fora `created`; os
   sete CSV do v04 com os mesmos bytes; o relatório igual ao relatorio_v04_v1_v2.json, fora inicio, fim e saida.
2. Roda `w03_aceitacao.py` na V2_P com saída em ../../chuva_v2c/_portao_aceitacao_tmp/ e compara a chave `testes`
   com a do ../chuva/relatorio_v06_aceitacao.json e os quatro CSV com os mesmos bytes.
Se tudo passar, apaga as duas pastas temporárias; senão, para e deixa as pastas para exame.

    ..\\..\\..\\ambiente\\.venv\\Scripts\\python.exe -I -B w02_portao.py
Saída: ../../chuva_v2c/relatorio_w02_portao.json.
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

from chuva_comum import CHUVA, CHUVA_V2C, COD, NV, agora_local, grava_json, inicia_log, sha256  # noqa: E402

PY = NV / "ambiente" / ".venv" / "Scripts" / "python.exe"
TMP = CHUVA_V2C / "_portao_tmp"
TMP_A = CHUVA_V2C / "_portao_aceitacao_tmp"
CSV_V04 = ["marcacoes_qc", "qc_postos_ano", "telemetricos_por_ano", "c1_teste_convencionais", "fracao_volume_por_ano",
           "convencionais_por_ano", "v2_182_vs_p1_mensal"]
CSV_V06 = ["aceitacao_mensal", "aceitacao_anual", "aceitacao_jun_set", "vazao_anual"]
# mudança das 05:39 dos critérios: o SHA-256 do CRITERIOS_ETAPA3.md gravado na rodada é o do arquivo atual; o da V2_P,
# o do texto original (03:59, antes do registro de resultado das 04:08); os dois estão no CRITERIOS_ETAPA3.sha256
_LINHAS_SHA_E3 = (CHUVA / "CRITERIOS_ETAPA3.sha256").read_text(encoding="utf-8").splitlines()
SHA_CRIT_ORIGINAL = _LINHAS_SHA_E3[0].split()[0]
SHA_CRIT_ATUAL = sha256(CHUVA / "CRITERIOS_ETAPA3.md")
assert SHA_CRIT_ATUAL in [x.split()[0] for x in _LINHAS_SHA_E3 if x.strip()]


def roda(args: list[str]) -> dict:
    r = subprocess.run([str(PY), "-I", "-B", *args], cwd=str(COD), capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    print(r.stdout[-2500:])
    if r.stderr.strip():
        print("stderr:", r.stderr[-2500:])
    return {"comando": " ".join(args), "retorno": r.returncode, "stderr_fim": r.stderr[-600:]}


def at(v):
    return v.decode() if isinstance(v, bytes) else (v.tolist() if isinstance(v, np.ndarray) else v)


def compara_h5(a: Path, b: Path) -> dict:
    out = {"conjuntos": {}}
    with h5py.File(a, "r") as fa, h5py.File(b, "r") as fb:
        out["mesmas_chaves"] = sorted(fa.keys()) == sorted(fb.keys())
        for k in fb.keys():
            da, db = fa[k], fb[k]
            xa, xb = da[:], db[:]
            out["conjuntos"][k] = {"tipo": str(da.dtype) == str(db.dtype), "forma": da.shape == db.shape,
                                   "bytes": bool(xa.tobytes() == xb.tobytes()),
                                   "atributos": {kk: at(v) for kk, v in da.attrs.items()} ==
                                                {kk: at(v) for kk, v in db.attrs.items()},
                                   "compressao": da.compression == db.compression}
        fora = ("created", "criterios_sha256")         # mudança das 05:39 dos critérios: registros da hora da rodada
        aa = {k: at(v) for k, v in fa.attrs.items() if k not in fora}
        ab = {k: at(v) for k, v in fb.attrs.items() if k not in fora}
        out["atributos_de_arquivo_iguais_fora_created_e_criterios_sha256"] = aa == ab
        out["atributos_diferentes"] = sorted(k for k in set(aa) | set(ab) if aa.get(k) != ab.get(k))
        out["criterios_sha256"] = {"rodada": at(fa.attrs["criterios_sha256"]), "v2_p": at(fb.attrs["criterios_sha256"])}
    out["criterios_sha256"]["confere"] = bool(out["criterios_sha256"]["rodada"] == SHA_CRIT_ATUAL and
                                              out["criterios_sha256"]["v2_p"] == SHA_CRIT_ORIGINAL)
    out["passa"] = bool(out["mesmas_chaves"] and out["atributos_de_arquivo_iguais_fora_created_e_criterios_sha256"] and
                        out["criterios_sha256"]["confere"] and
                        all(all(v.values()) for v in out["conjuntos"].values()))
    return out


def main() -> None:
    inicia_log("w02")
    rel = {"inicio": agora_local()}
    for p in (TMP, TMP_A):
        if p.exists():
            raise SystemExit(f"PARADA: a pasta temporária {p} já existe")

    # 1. construção sem a regra
    rel["execucao_w01_sem_regra"] = roda(["w01_construcao.py", "--saida", str(TMP), "--sem-regra"])
    c = {"h5": compara_h5(TMP / "chuva_v2_58585000.h5", CHUVA / "chuva_v2_58585000.h5"),
         "csv": {n: bool((TMP / f"{n}_58585000.csv").read_bytes() == (CHUVA / f"{n}_58585000.csv").read_bytes())
                 for n in CSV_V04}}
    ra = json.loads((TMP / "relatorio_v04_v1_v2.json").read_text(encoding="utf-8"))
    rb = json.loads((CHUVA / "relatorio_v04_v1_v2.json").read_text(encoding="utf-8"))
    fora = ("inicio", "fim", "saida", "criterios_sha256_arquivo_atual")
    c["relatorio"] = {"chaves_iguais": sorted(ra) == sorted(rb),
                      "diferentes_fora_horas_e_saida": sorted(k for k in set(ra) | set(rb)
                                                              if k not in fora and ra.get(k) != rb.get(k)),
                      "criterios_sha256_arquivo_atual": {"rodada": ra["criterios_sha256_arquivo_atual"],
                                                         "v2_p": rb["criterios_sha256_arquivo_atual"]}}
    c["relatorio"]["criterios_sha256_confere"] = bool(ra["criterios_sha256_arquivo_atual"] == SHA_CRIT_ATUAL and
                                                      rb["criterios_sha256_arquivo_atual"] == SHA_CRIT_ORIGINAL)
    c["relatorio"]["passa"] = bool(c["relatorio"]["chaves_iguais"] and not c["relatorio"]["diferentes_fora_horas_e_saida"]
                                   and c["relatorio"]["criterios_sha256_confere"])
    c["sha256_h5"] = {"temporario": sha256(TMP / "chuva_v2_58585000.h5"), "v2_p": sha256(CHUVA / "chuva_v2_58585000.h5"),
                      "nota": "difere só pela hora gravada em created"}
    c["passa"] = bool(rel["execucao_w01_sem_regra"]["retorno"] == 0 and c["h5"]["passa"] and all(c["csv"].values())
                      and c["relatorio"]["passa"])
    rel["construcao"] = c
    print("portão da construção:", {"h5": c["h5"]["passa"], "csv": c["csv"], "relatorio": c["relatorio"],
                                    "passa": c["passa"]})

    # 2. aceitação na V2_P
    rel["execucao_w03_v2p"] = roda(["w03_aceitacao.py", "--chuva", str(CHUVA / "chuva_v2_58585000.h5"),
                                    "--saida", str(TMP_A), "--sufixo", "", "--log", "w03_portao"])
    ga = json.loads((TMP_A / "relatorio_w03_aceitacao.json").read_text(encoding="utf-8"))
    gb = json.loads((CHUVA / "relatorio_v06_aceitacao.json").read_text(encoding="utf-8"))
    a = {"testes_iguais": ga["testes"] == gb["testes"],
         "veredito_igual": ga["veredito_2021_2025"] == gb["veredito_2021_2025"],
         "csv": {n: bool((TMP_A / f"{n}_58585000.csv").read_bytes() == (CHUVA / f"{n}_58585000.csv").read_bytes())
                 for n in CSV_V06},
         "outras_chaves_diferentes": sorted(k for k in set(ga) | set(gb)
                                            if k not in ("inicio", "fim", "chuva_h5") and ga.get(k) != gb.get(k))}
    a["passa"] = bool(rel["execucao_w03_v2p"]["retorno"] == 0 and a["testes_iguais"] and a["veredito_igual"]
                      and all(a["csv"].values()))
    rel["aceitacao"] = a
    print("portão da aceitação:", a)

    rel["passa"] = bool(c["passa"] and a["passa"])
    if rel["passa"]:
        for p in (TMP, TMP_A):
            shutil.rmtree(p)
        rel["temporarias_apagadas"] = [str(TMP), str(TMP_A)]
    rel["fim"] = agora_local()
    grava_json(CHUVA_V2C / "relatorio_w02_portao.json", rel)
    print("PORTÃO DE REPRODUÇÃO:", "passa" if rel["passa"] else "NÃO PASSA")
    if not rel["passa"]:
        raise SystemExit("PARADA (critério 2.4): o portão de reprodução não passou")


if __name__ == "__main__":
    main()
