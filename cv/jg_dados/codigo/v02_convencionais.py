"""Etapa 3, passo v02: chuva diária dos convencionais da JG pela regra do P1 e tabela de metadados dos postos.

Critério 2.2 do `../chuva/CRITERIOS_V2_JG.md`. Brutos: HidroSerieChuva/v1 baixados pelo portão em 21/11/2026
(`portao_JG/dados/chuva_convencional/brutos/<codigo>.jsonl.gz`, um ano por chamada, 2016 a 2025), só leitura.
Regra do P1 (`origem/32_coletar_postos.py` com `origem/36_client_legacy.py`): os pontos diários de cada registro
mensal (Chuva_01 a Chuva_31) com valor ausente saem antes; entre os presentes do mesmo dia vale o de maior nível de
consistência (ordem (data, nível), fica o último); qualquer valor presente conta.
Conferência relatada: diferença contra o derivado do portão (que escolhia o nível antes de tirar os ausentes e exigia
valor não negativo).

    ..\\ambiente\\.venv\\Scripts\\python.exe -I v02_convencionais.py
Saídas em ../chuva/postos/: postos_series_62776800.parquet (codigo, data, chuva_mm, nivel),
postos_meta_62776800.parquet e .csv; relatório em ../chuva/relatorio_v02_convencionais.json.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from chuva_comum import CHUVA, PORTAO, agora_local, grava_json, inicia_log, itens, le_bruto, sha256  # noqa: E402

POSTOS = CHUVA / "postos"
BRUTOS_CONV = PORTAO / "dados" / "chuva_convencional" / "brutos"


def le_p1(cod: str) -> pd.DataFrame:
    from cabra_h.ana.models import _parse_optional_float
    arq = BRUTOS_CONV / f"{cod}.jsonl.gz"
    if not arq.exists():
        return pd.DataFrame(columns=["codigo", "data", "chuva_mm", "nivel"])
    pts = []
    for r in le_bruto(arq):
        if r["situacao"] != "ok":
            continue
        for x in itens(r["payload"]):
            base = pd.Timestamp(str(x.get("Data_Hora_Dado"))[:10])
            nivel = x.get("Nivel_Consistencia")
            nivel = int(nivel) if str(nivel).strip().isdigit() else 0
            for kk, v in x.items():
                m = re.fullmatch(r"Chuva_(\d\d)", kk)
                if not m:
                    continue
                d = int(m.group(1))
                if d > base.days_in_month:
                    continue
                val = _parse_optional_float(v)
                pts.append((base.replace(day=d), val, nivel))
    df = pd.DataFrame(pts, columns=["data", "chuva_mm", "nivel"])
    df = df.sort_values(["data", "nivel"], kind="stable")
    df = df[df.chuva_mm.notna()]                                   # P1: só pontos com valor
    df = df[~df.data.duplicated(keep="last")].sort_values("data")  # P1: fica o último (maior nível)
    df.insert(0, "codigo", cod)
    return df


def main() -> None:
    inicia_log("v02")
    rel = {"inicio": agora_local()}
    uni = pd.read_csv(POSTOS / "universo_pluviometros_62776800.csv", dtype={"codigo": str})
    uni["codigo"] = uni.codigo.str.zfill(8)
    partes = [le_p1(c) for c in uni.codigo]
    ser = pd.concat([p for p in partes if len(p)], ignore_index=True)
    ser = ser[(ser.data >= "2016-01-01") & (ser.data <= "2025-12-31")]
    ser.to_parquet(POSTOS / "postos_series_62776800.parquet", index=False)
    com = ser.groupby("codigo").size()
    rel["convencionais"] = {"codigos_com_serie": int(com.size), "dias_posto": int(len(ser)),
                            "negativos": int((ser.chuva_mm < 0).sum()),
                            "por_nivel": ser.nivel.value_counts().sort_index().to_dict()}
    print("convencionais:", rel["convencionais"])

    # conferência contra o derivado do portão
    dp = pd.read_parquet(PORTAO / "dados" / "derivados" / "chuva_convencional_diaria.parquet")
    dp = dp[dp.codigo.isin(set(uni.codigo)) & dp.valido][["codigo", "data", "chuva_mm"]]
    j = ser.merge(dp, on=["codigo", "data"], how="outer", suffixes=("_p1", "_portao"), indicator=True)
    ambos = j[j._merge == "both"]
    rel["conferencia_portao"] = {
        "dias_so_p1": int((j._merge == "left_only").sum()), "dias_so_portao": int((j._merge == "right_only").sum()),
        "dias_em_ambos": int(len(ambos)),
        "valores_diferentes": int((np.abs(ambos.chuva_mm_p1 - ambos.chuva_mm_portao) > 1e-9).sum()),
        "codigos_com_dias_so_p1": j[j._merge == "left_only"].groupby("codigo").size().to_dict()}
    print("conferência com o portão:", rel["conferencia_portao"])

    # metadados (todos os registros do universo; telemétrico vem da triagem do v01)
    tri = pd.read_csv(POSTOS / "triagem_telemetrica.csv", dtype={"codigo": str})
    tel = set(tri[tri.chuva_nao_nula > 0].codigo.str.zfill(8))
    meta = uni.rename(columns={"Estacao_Nome": "nome"}).copy()
    meta["tem_serie_diaria"] = meta.codigo.isin(set(com.index))
    meta["dias_serie_diaria"] = meta.codigo.map(com).fillna(0).astype(int)
    meta["telemetrico"] = meta.codigo.isin(tel)
    meta.to_parquet(POSTOS / "postos_meta_62776800.parquet", index=False)
    meta.to_csv(POSTOS / "postos_meta_62776800.csv", index=False, encoding="utf-8")
    sem_marca = meta[meta.tem_serie_diaria & (pd.to_numeric(meta.Tipo_Estacao_Pluviometro, errors="coerce") != 1)]
    rel["sem_marca_de_pluviometro_com_serie"] = sem_marca[["codigo", "nome", "Operadora_Sigla", "dist_km",
                                                           "dias_serie_diaria"]].to_dict(orient="records")
    anos = ser.assign(ano=ser.data.dt.year)
    rel["convencionais_por_ano"] = {
        "com_serie": anos.groupby("ano").codigo.nunique().to_dict(),
        "sem_marca": anos[anos.codigo.isin(set(sem_marca.codigo))].groupby("ano").codigo.nunique().to_dict()}
    rel["sha256"] = {p.name: sha256(p) for p in (POSTOS / "postos_series_62776800.parquet",
                                                 POSTOS / "postos_meta_62776800.parquet")}
    rel["fim"] = agora_local()
    grava_json(CHUVA / "relatorio_v02_convencionais.json", rel)
    print("ok", rel["fim"])


if __name__ == "__main__":
    main()
