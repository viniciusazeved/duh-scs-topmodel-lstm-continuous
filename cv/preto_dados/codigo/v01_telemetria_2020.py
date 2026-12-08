"""Etapa 3 do Preto, passo v01: universo, triagem e download da telemetria de 2020 (critérios 2.1 e 2.3).

- Universo: os 62 registros do postos_meta.parquet do P1 (cópia da tese); distância refeita ao polígono das 182
  unidades (EPSG 31983), só conferência contra a coluna dist_km.
- Triagem de 2020: janela de 2020-07-01 a 2020-07-31 (UTC), na forma do screening_telem.py do P1
  (origem/31_screening_telem.py): serie_telemetrica_adotada do cliente síncrono, telemétrico se algum chuva_mm não nulo.
- Download: os 27 telemétricos do P1 e os da triagem de 2020, pelo cliente do P1 (HidroWebClientAsync.baixar_varias,
  endpoint v1), de 2020-01-01 00:00 a 2021-01-08 00:00 UTC, cache bruto novo; série horária = soma dos chuva_mm não
  nulos por hora UTC (piso), como no origem/30_coletar_telem.py.
- Conferências relatadas, sem portão: semana de 2021 contra a série do P1; 2020 contra o cache do PUB (mesmo cliente,
  julho de 2026); julho de 2020 da triagem (cliente síncrono, código com zero à esquerda) contra o download (cliente
  assíncrono, código inteiro), medição a medição.

    ..\\..\\ambiente\\.venv\\Scripts\\python.exe -I -B v01_telemetria_2020.py
Saídas: ../chuva/postos/ (universo, triagem, série horária de 2020), ../chuva/brutos/ (telem_cache_2020/ e
triagem_2020.parquet) e ../chuva/relatorio_v01_telemetria_2020.json.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import asyncio  # noqa: E402
import threading  # noqa: E402
from concurrent.futures import ThreadPoolExecutor, as_completed  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

import geopandas as gpd  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from chuva_comum import (BRUTOS, CHUVA, ESTATICOS, TESE_QC, agora_local, cliente_sync, grava_json,  # noqa: E402
                         inicia_log, settings, sha256)

ORIG = TESE_QC / "dados_origem" / "postos_md"
POSTOS = CHUVA / "postos"
CACHE = BRUTOS / "telem_cache_2020"
INI = datetime(2020, 1, 1, tzinfo=timezone.utc)
FIM = datetime(2021, 1, 8, tzinfo=timezone.utc)
CORTE = pd.Timestamp("2021-01-01 00:00", tz="UTC")
PROBE = (datetime(2020, 7, 1, tzinfo=timezone.utc), datetime(2020, 7, 31, tzinfo=timezone.utc))
PUB_CACHE = Path(r"D:\PUB_Horario\data\telem_cache")
EPSG = 31983
_local = threading.local()


def universo() -> pd.DataFrame:
    meta = pd.read_parquet(ORIG / "postos_meta.parquet")
    meta["codigo"] = meta.codigo.astype(str).str.zfill(8)
    ot = gpd.read_file(ESTATICOS / "ottobacias_58585000.gpkg").to_crs(EPSG)
    poli = ot.geometry.union_all()
    pts = gpd.GeoSeries(gpd.points_from_xy(meta.lon.astype(float), meta.lat.astype(float)), crs=4326).to_crs(EPSG)
    meta["dist_km_182"] = pts.distance(poli).to_numpy() / 1000.0
    meta["dentro_182"] = meta.dist_km_182 <= 0.0
    meta["dif_dist_km"] = (meta.dist_km_182.round(1) - meta.dist_km).round(3)
    return meta


def cli_thread():
    if getattr(_local, "cli", None) is None:
        _local.cli = cliente_sync()
    return _local.cli


def triagem(cods: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Como o screening_telem.py do P1: uma janela, n_telem = medições com chuva_mm não nulo."""

    def tarefa(c: str):
        try:
            s = cli_thread().serie_telemetrica_adotada(c, PROBE[0], PROBE[1])
            return c, "ok", [(c, m.data_hora, m.chuva_mm) for m in s]
        except Exception as e:  # o P1 tratava erro como "sem telemetria"; aqui fica registrado
            return c, f"erro: {type(e).__name__}: {str(e)[:200]}", []

    linhas, meds = [], []
    with ThreadPoolExecutor(max_workers=3) as ex:
        for f in as_completed([ex.submit(tarefa, c) for c in cods]):
            c, sit, m = f.result()
            n = sum(1 for _, _, v in m if v is not None)
            linhas.append({"codigo": c, "situacao": sit, "medicoes": len(m), "n_telem": n})
            meds += m
    tri = pd.DataFrame(linhas).sort_values("codigo").reset_index(drop=True)
    med = pd.DataFrame(meds, columns=["codigo", "data_hora", "chuva_mm"])
    med["data_hora"] = pd.to_datetime(med.data_hora, utc=True)
    return tri, med


async def baixa(cods: list[str]) -> dict:
    from cabra_h.ana.client_rest_async import HidroWebClientAsync
    async with HidroWebClientAsync(settings=settings(), max_concurrent=6) as cli:
        return await cli.baixar_varias(cods, INI, FIM, cache_dir=CACHE,
                                       on_complete=lambda c, n, ch: print(f"  {c}: {n:7d} medições {'(cache)' if ch else ''}"))


def horaria(res: dict) -> pd.DataFrame:
    """Igual ao coletar_telem.py do P1: só chuva_mm não nulo, soma por hora UTC (piso)."""
    rows = []
    for cod, meds in res.items():
        for m in meds:
            if getattr(m, "chuva_mm", None) is not None:
                rows.append((cod, m.data_hora, float(m.chuva_mm)))
    df = pd.DataFrame(rows, columns=["codigo", "data_hora", "chuva_mm"])
    df["data_hora"] = pd.to_datetime(df["data_hora"], utc=True)
    return df.groupby(["codigo", df["data_hora"].dt.floor("h")])["chuva_mm"].sum().reset_index()


def horaria_cache(caminho: Path) -> pd.Series:
    d = pd.read_parquet(caminho)
    d = d[d.chuva_mm.notna()].copy()
    d["data_hora"] = pd.to_datetime(d.data_hora, utc=True)
    return d.groupby(d.data_hora.dt.floor("h")).chuva_mm.sum()


def compara(a: pd.Series, b: pd.Series) -> dict:
    j = pd.concat([a.rename("a"), b.rename("b")], axis=1)
    ambos = j.dropna()
    iguais = int((np.abs(ambos.a - ambos.b) <= 1e-9).sum())
    return {"horas_a": int(a.size), "horas_b": int(b.size), "em_comum": int(len(ambos)), "iguais": iguais,
            "frac_iguais": round(iguais / max(len(ambos), 1), 6), "so_em_a": int(j.b.isna().sum()),
            "so_em_b": int(j.a.isna().sum()), "soma_a_comum": round(float(ambos.a.sum()), 1),
            "soma_b_comum": round(float(ambos.b.sum()), 1)}


def main() -> None:
    inicia_log("v01")
    POSTOS.mkdir(parents=True, exist_ok=True)
    BRUTOS.mkdir(parents=True, exist_ok=True)
    rel = {"inicio": agora_local()}

    uni = universo()
    uni.to_csv(POSTOS / "universo_58585000.csv", index=False, encoding="utf-8")
    rel["universo"] = {"registros": int(len(uni)), "dentro_p1": int((uni.local == "dentro").sum()),
                       "dentro_182": int(uni.dentro_182.sum()),
                       "dentro_diferente": uni[(uni.local == "dentro") != uni.dentro_182].codigo.tolist(),
                       "max_abs_dif_dist_km": float(uni.dif_dist_km.abs().max()),
                       "fora_de_20km_pela_distancia_refeita": uni[uni.dist_km_182 > 20.0].codigo.tolist()}
    print("universo:", rel["universo"])

    tel_p1 = sorted(pd.read_parquet(ORIG / "postos_telem_series.parquet").codigo.astype(str).str.zfill(8).unique())
    print(f"triagem de 2020 ({agora_local()}): {len(uni)} registros, janela {PROBE[0].date()} a {PROBE[1].date()}")
    tri, med_tri = triagem(sorted(uni.codigo))
    tri["telemetrico_p1"] = tri.codigo.isin(tel_p1)
    tri.to_csv(POSTOS / "triagem_2020.csv", index=False)
    med_tri.to_parquet(BRUTOS / "triagem_2020.parquet", index=False)
    pos = sorted(tri[tri.n_telem > 0].codigo)
    erros = tri[tri.situacao != "ok"].codigo.tolist()
    rel["triagem_2020"] = {"janela_utc": [str(PROBE[0]), str(PROBE[1])], "com_chuva": pos, "erros": erros,
                           "com_chuva_fora_dos_27_do_p1": sorted(set(pos) - set(tel_p1)),
                           "dos_27_do_p1_sem_chuva_na_janela": sorted(set(tel_p1) - set(pos)),
                           "por_codigo": tri.set_index("codigo")[["situacao", "medicoes", "n_telem"]].to_dict(orient="index")}
    print("triagem: com chuva", len(pos), "| fora dos 27 do P1:", rel["triagem_2020"]["com_chuva_fora_dos_27_do_p1"],
          "| dos 27 sem chuva na janela:", rel["triagem_2020"]["dos_27_do_p1_sem_chuva_na_janela"], "| erros:", erros)
    if erros:
        print("ATENÇÃO: triagem com erro em", erros)

    alvo = sorted(set(tel_p1) | set(pos))
    print(f"download pelo cliente do P1 ({agora_local()}): {len(alvo)} postos, {INI} a {FIM}")
    res = asyncio.run(baixa(alvo))
    vazios = [c for c in alvo if not res.get(c)]
    dfh = horaria({c: m for c, m in res.items() if m})
    dfh.to_parquet(POSTOS / "postos_telem_series_2020.parquet", index=False)
    rede = sorted(dfh[dfh.data_hora < CORTE].codigo.unique())
    rel["download"] = {"fim": agora_local(), "postos_pedidos": alvo, "sem_medicao": vazios,
                       "postos_com_chuva": int(dfh.codigo.nunique()), "horas_posto": int(len(dfh)),
                       "primeira_hora": str(dfh.data_hora.min()), "ultima_hora": str(dfh.data_hora.max()),
                       "rede_2020": rede, "rede_2020_fora_dos_27_do_p1": sorted(set(rede) - set(tel_p1)),
                       "dos_27_sem_dado_em_2020": sorted(set(tel_p1) - set(rede)),
                       "horas_2020_por_posto": dfh[dfh.data_hora < CORTE].groupby("codigo").size().to_dict(),
                       "cache_sha256": {p.name: sha256(p) for p in sorted(CACHE.glob("*.parquet"))}}
    print("série horária:", {k: rel["download"][k] for k in ("postos_com_chuva", "horas_posto", "primeira_hora",
                                                             "ultima_hora")})
    print("rede de 2020:", len(rede), rede)
    print("dos 27 sem dado em 2020:", rel["download"]["dos_27_sem_dado_em_2020"])

    # conferência 1: semana de 2021 contra a série do P1 (cópia da tese)
    p1 = pd.read_parquet(ORIG / "postos_telem_series.parquet")
    p1["codigo"] = p1.codigo.astype(str).str.zfill(8)
    p1["data_hora"] = pd.to_datetime(p1.data_hora, utc=True)
    fim_sem = pd.Timestamp(FIM)
    comp1 = {}
    for c in tel_p1:
        a = dfh[(dfh.codigo == c) & (dfh.data_hora >= CORTE) & (dfh.data_hora < fim_sem)].set_index("data_hora").chuva_mm
        b = p1[(p1.codigo == c) & (p1.data_hora >= CORTE) & (p1.data_hora < fim_sem)].set_index("data_hora").chuva_mm
        comp1[c] = compara(a, b)
    tot = {k: sum(v[k] for v in comp1.values()) for k in ("em_comum", "iguais", "so_em_a", "so_em_b")}
    rel["conferencia_semana_2021_vs_p1"] = {"total": tot, "por_posto": comp1}
    print("semana de 2021, download novo (a) contra o P1 (b):", tot)

    # conferência 2: 2020 contra o cache do PUB
    comp2 = {}
    lim = (pd.Timestamp("2020-01-01", tz="UTC"), CORTE)
    for c in rede:
        p = PUB_CACHE / f"{c}.parquet"
        if not p.exists():
            comp2[c] = "sem cache no PUB"
            continue
        a = dfh[(dfh.codigo == c) & (dfh.data_hora >= lim[0]) & (dfh.data_hora < lim[1])].set_index("data_hora").chuva_mm
        b = horaria_cache(p)
        b = b[(b.index >= lim[0]) & (b.index < lim[1])]
        comp2[c] = compara(a, b)
    ok2 = [v for v in comp2.values() if isinstance(v, dict)]
    tot2 = {k: sum(v[k] for v in ok2) for k in ("em_comum", "iguais", "so_em_a", "so_em_b")}
    rel["conferencia_2020_vs_pub"] = {"total": tot2, "por_posto": comp2}
    print("2020, download novo (a) contra o cache do PUB (b):", tot2)

    # conferência 3: julho de 2020, triagem (cliente síncrono) contra o download (cliente assíncrono)
    comp3 = {}
    for c in sorted(set(pos) & set(res)):
        a = med_tri[(med_tri.codigo == c) & med_tri.chuva_mm.notna()].set_index("data_hora").chuva_mm
        mm = [(m.data_hora, m.chuva_mm) for m in res[c] if m.chuva_mm is not None]
        b = pd.Series({pd.Timestamp(t): v for t, v in mm}, dtype=float)
        if len(b):
            b.index = pd.to_datetime(b.index, utc=True)
            b = b[(b.index >= pd.Timestamp(PROBE[0])) & (b.index <= pd.Timestamp(PROBE[1]))]
        comp3[c] = compara(a, b)
    tot3 = {k: sum(v[k] for v in comp3.values()) for k in ("em_comum", "iguais", "so_em_a", "so_em_b")}
    rel["conferencia_julho_2020_triagem_vs_download"] = {"total": tot3, "por_posto": comp3}
    print("julho de 2020, medições da triagem (a) contra o download (b):", tot3)

    rel["fim"] = agora_local()
    grava_json(CHUVA / "relatorio_v01_telemetria_2020.json", rel)
    print("ok", rel["fim"])


if __name__ == "__main__":
    main()
