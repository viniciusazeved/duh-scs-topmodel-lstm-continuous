"""Etapa 3, passo v01: universo de pluviômetros, triagem da chuva telemétrica e download dos telemétricos da JG.

Critérios 2.1, 2.3, 2.4 e 2.5 do `../chuva/CRITERIOS_V2_JG.md`:
- universo: inventário do portão (SP e PR, 21/11/2026), pluviômetro ou tipo pluviométrico, a até 20 km da união das
  137 ottobacias (EPSG 31982);
- triagem: endpoint v2, até 10 códigos por chamada, 11 janelas de 30 dias (terminadas em 31/07 de 2016 a 2025 e em
  31/12/2025); telemétrico = algum Chuva_Adotada não nulo;
- download: cliente do P1 (`HidroWebClientAsync.baixar_varias`, endpoint v1), 2016-01-01 00:00 UTC a 2026-01-01
  00:00 UTC, cache bruto por posto; série horária = soma dos Chuva_Adotada não nulos por hora UTC (piso), como no
  `coletar_telem.py` do P1 (cópia em `origem/30_coletar_telem.py`);
- conferência com o cache bruto do PUB (mesmo cliente, julho de 2026) e, como relato, o pluviômetro do 62776800 contra
  o do 02148186 (mesmo local).

    ..\\ambiente\\.venv\\Scripts\\python.exe -I v01_telemetria.py
Saídas: ../chuva/brutos/ (triagem_v2.jsonl.gz, telem_cache/), ../chuva/postos/ (universo, série horária) e
../chuva/relatorio_v01_telemetria.json.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timezone

import geopandas as gpd
import numpy as np
import pandas as pd

from chuva_comum import (BRUTOS, CHUVA, EP_TELEM_V2, ESTATICOS, PORTAO, GravadorBruto, agora_local, chama, cliente_sync,
                         grava_json, inicia_log, itens, le_bruto, settings, sha256)

INI = datetime(2016, 1, 1, tzinfo=timezone.utc)
FIM = datetime(2026, 1, 1, tzinfo=timezone.utc)
SONDAS = [date(a, 7, 31) for a in range(2016, 2026)] + [date(2025, 12, 31)]
POSTOS = CHUVA / "postos"
PUB_CACHE = r"D:\PUB_Horario\data\telem_cache"
_local = threading.local()


def universo() -> pd.DataFrame:
    inv = pd.read_parquet(PORTAO / "dados" / "inventario" / "inventario_SP_PR.parquet")
    sel = inv[((inv.Tipo_Estacao_Pluviometro == "1") | (inv.Tipo_Estacao == "Pluviometrica"))
              & inv.lat.notna() & inv.lon.notna()].copy()
    sel["codigo"] = sel.codigo.astype(str).str.zfill(8)
    ot = gpd.read_file(ESTATICOS / "ottobacias_62776800.gpkg").to_crs(31982)
    poli = ot.geometry.union_all()
    pts = gpd.GeoDataFrame(sel, geometry=gpd.points_from_xy(sel.lon.astype(float), sel.lat.astype(float)),
                           crs=4326).to_crs(31982)
    sel["dist_km"] = pts.geometry.distance(poli).to_numpy() / 1000.0
    sel = sel[sel.dist_km <= 20.0].copy()
    sel["dentro"] = sel.dist_km <= 0.0
    cols = ["codigo", "Estacao_Nome", "Tipo_Estacao", "Tipo_Estacao_Pluviometro", "Tipo_Estacao_Telemetrica",
            "Operadora_Sigla", "Operando", "lat", "lon", "dist_km", "dentro", "Data_Periodo_Pluviometro_Inicio",
            "Data_Periodo_Pluviometro_Fim", "Data_Periodo_Telemetrica_Inicio", "Data_Periodo_Telemetrica_Fim"]
    out = pd.DataFrame(sel[cols]).sort_values(["dist_km", "codigo"])
    dup = out.codigo.duplicated(keep=False)
    if dup.any():
        print("códigos repetidos no inventário (fica o primeiro):", sorted(out[dup].codigo.unique()))
    return out.drop_duplicates("codigo").reset_index(drop=True)


def cli_thread():
    if getattr(_local, "cli", None) is None:
        _local.cli = cliente_sync()
    return _local.cli


def triagem(cods: list[str]) -> pd.DataFrame:
    caminho = BRUTOS / "triagem_v2.jsonl.gz"
    grupos = [cods[i:i + 10] for i in range(0, len(cods), 10)]
    feitos = set()
    if caminho.exists():
        for r in le_bruto(caminho):
            if r["situacao"] == "ok":
                feitos.add((r["params"]["Codigos_Estacoes"], r["params"]["Data de Busca (yyyy-MM-dd)"]))
    g = GravadorBruto(caminho)
    tarefas = [(",".join(gr), d.isoformat()) for gr in grupos for d in SONDAS if (",".join(gr), d.isoformat()) not in feitos]
    print(f"triagem: {len(grupos)} grupos x {len(SONDAS)} janelas; {len(tarefas)} chamadas pendentes")

    def tarefa(t):
        params = {"Codigos_Estacoes": t[0], "Tipo Filtro Data": "DATA_LEITURA", "Data de Busca (yyyy-MM-dd)": t[1],
                  "Range Intervalo de busca": "DIAS_30"}
        sit, pay = chama(cli_thread(), EP_TELEM_V2, params)
        g.grava(EP_TELEM_V2, params, sit, pay)
        return t, sit, len(itens(pay))

    erros = 0
    with ThreadPoolExecutor(max_workers=3) as ex:
        for k, f in enumerate(as_completed([ex.submit(tarefa, t) for t in tarefas]), 1):
            t, sit, n = f.result()
            if sit != "ok":
                erros += 1
                print("  ERRO", t[1], t[0][:40], sit[:120])
            if k % 20 == 0:
                print(f"  {k}/{len(tarefas)}")
    from cabra_h.ana.models import _parse_optional_float
    # O v2 devolve a série de um pluviômetro telemétrico com o código da estação fluviométrica do mesmo local
    # (ec06: pedindo 02148060, volta 62776580). A chuva é atribuída ao código pedido no mesmo ponto do inventário
    # (até 300 m; havendo mais de um, o de mesmo nome).
    inv = pd.read_parquet(PORTAO / "dados" / "inventario" / "inventario_SP_PR.parquet")
    inv["codigo"] = inv.codigo.astype(str).str.zfill(8)
    inv = inv.drop_duplicates("codigo").set_index("codigo")
    pts = gpd.GeoSeries(gpd.points_from_xy(inv.lon.astype(float), inv.lat.astype(float)), index=inv.index,
                        crs=4326).to_crs(31982)
    atribuicao, nao_atrib, dist_inv = {}, set(), {}

    def atribui(ret: str, pedidos: list[str]) -> str | None:
        if ret in pedidos:
            return ret
        if (ret, tuple(pedidos)) in atribuicao:
            return atribuicao[(ret, tuple(pedidos))]
        alvo = None
        if ret in pts.index:
            nome = str(inv.at[ret, "Estacao_Nome"]).strip()
            cand = [q for q in pedidos if q in pts.index and pts[q].distance(pts[ret]) <= 300.0]
            if len(cand) > 1:
                mesmo = [q for q in cand if str(inv.at[q, "Estacao_Nome"]).strip() == nome]
                cand = mesmo if len(mesmo) == 1 else cand
            if not cand:  # coordenadas do inventário divergentes: mesmo nome entre os pedidos
                cand = [q for q in pedidos if q in inv.index and str(inv.at[q, "Estacao_Nome"]).strip() == nome]
                if len(cand) == 1:
                    dist_inv[(ret, cand[0])] = round(float(pts[cand[0]].distance(pts[ret]) / 1000.0), 3)
            alvo = cand[0] if len(cand) == 1 else None
        atribuicao[(ret, tuple(pedidos))] = alvo
        if alvo is None:
            nao_atrib.add(ret)
        return alvo

    linhas = []
    for r in le_bruto(caminho):
        if r["situacao"] != "ok":
            continue
        pedidos = r["params"]["Codigos_Estacoes"].split(",")
        for it in itens(r["payload"]):
            v = _parse_optional_float(it.get("Chuva_Adotada"))
            ret = str(it.get("codigoestacao")).zfill(8)
            linhas.append({"codigo": atribui(ret, pedidos), "codigo_devolvido": ret,
                           "janela": r["params"]["Data de Busca (yyyy-MM-dd)"], "chuva_nao_nula": v is not None})
    df = pd.DataFrame(linhas)
    mapa = df.dropna(subset=["codigo"]).groupby("codigo").codigo_devolvido.agg(lambda s: ",".join(sorted(set(s))))
    print("códigos devolvidos pelo v2 e atribuídos:", mapa.to_dict())
    if nao_atrib:
        print("ATENÇÃO, códigos devolvidos sem atribuição:", sorted(nao_atrib))
    df = df.dropna(subset=["codigo"])
    res = df.groupby("codigo").agg(registros=("chuva_nao_nula", "size"), chuva_nao_nula=("chuva_nao_nula", "sum"),
                                   janelas_com_chuva=("janela", lambda s: 0)).reset_index() if len(df) else pd.DataFrame()
    if len(df):
        jan = df[df.chuva_nao_nula].groupby("codigo").janela.nunique()
        res["janelas_com_chuva"] = res.codigo.map(jan).fillna(0).astype(int)
        res["codigo_devolvido_v2"] = res.codigo.map(mapa)
    print(f"triagem: {erros} chamadas com erro; não atribuídos: {sorted(nao_atrib)}")
    if dist_inv:
        print("atribuídos pelo nome (coordenadas divergentes no inventário, km):",
              {f"{a}->{b}": v for (a, b), v in dist_inv.items()})
    res.attrs["atribuidos_pelo_nome_km"] = {f"{a}->{b}": v for (a, b), v in dist_inv.items()}
    return res


async def baixa(cods: list[str]) -> dict:
    from cabra_h.ana.client_rest_async import HidroWebClientAsync
    async with HidroWebClientAsync(settings=settings(), max_concurrent=6) as cli:
        return await cli.baixar_varias(cods, INI, FIM, cache_dir=BRUTOS / "telem_cache",
                                       on_complete=lambda c, n, ch: print(f"  {c}: {n:7d} medições {'(cache)' if ch else ''}"))


def horaria(res: dict) -> pd.DataFrame:
    """Igual ao coletar_telem.py do P1: só Chuva_Adotada não nulo, soma por hora UTC (piso)."""
    rows = []
    for cod, meds in res.items():
        for m in meds:
            if getattr(m, "chuva_mm", None) is not None:
                rows.append((cod, m.data_hora, float(m.chuva_mm)))
    df = pd.DataFrame(rows, columns=["codigo", "data_hora", "chuva_mm"])
    df["data_hora"] = pd.to_datetime(df["data_hora"], utc=True)
    return df.groupby(["codigo", df["data_hora"].dt.floor("h")])["chuva_mm"].sum().reset_index()


def horaria_cache(caminho) -> pd.DataFrame:
    d = pd.read_parquet(caminho)
    d = d[d.chuva_mm.notna()].copy()
    d["data_hora"] = pd.to_datetime(d.data_hora, utc=True)
    return d.groupby(d.data_hora.dt.floor("h")).chuva_mm.sum()


def main() -> None:
    inicia_log("v01")
    POSTOS.mkdir(parents=True, exist_ok=True)
    BRUTOS.mkdir(parents=True, exist_ok=True)
    rel = {"inicio": agora_local()}

    uni = universo()
    uni.to_csv(POSTOS / "universo_pluviometros_62776800.csv", index=False, encoding="utf-8")
    p20 = pd.read_parquet(PORTAO / "dados" / "chuva_convencional" / "postos_20km.parquet")
    p20 = set(p20[p20.bacia == "JG"].codigo.astype(str).str.zfill(8))
    rel["universo"] = {"registros": int(len(uni)), "dentro": int(uni.dentro.sum()),
                       "marca_pluviometro": int((uni.Tipo_Estacao_Pluviometro == "1").sum()),
                       "so_no_universo": sorted(set(uni.codigo) - p20), "so_no_portao": sorted(p20 - set(uni.codigo))}
    print("universo:", rel["universo"])

    tri = triagem(sorted(uni.codigo))
    tri.to_csv(POSTOS / "triagem_telemetrica.csv", index=False)
    tel = sorted(tri[tri.chuva_nao_nula > 0].codigo) if len(tri) else []
    tel = [c for c in tel if c in set(uni.codigo)]
    rel["triagem"] = {"chamadas": len(SONDAS) * int(np.ceil(len(uni) / 10)), "codigos_com_resposta": int(len(tri)),
                      "telemetricos": tel, "atribuidos_pelo_nome_km": tri.attrs.get("atribuidos_pelo_nome_km", {}),
                      "por_codigo": tri.set_index("codigo")[["registros", "chuva_nao_nula", "janelas_com_chuva"]]
                      .to_dict(orient="index") if len(tri) else {}}
    print("telemétricos pela triagem:", tel)

    print(f"download completo pelo cliente do P1 ({agora_local()})")
    res = asyncio.run(baixa(tel))
    vazios = [c for c in tel if not res.get(c)]
    if vazios:
        print("ATENÇÃO, postos sem medição no download completo:", vazios)
    dfh = horaria({c: m for c, m in res.items() if m})
    dfh.to_parquet(POSTOS / "postos_telem_series_62776800.parquet", index=False)
    rel["download"] = {"fim": agora_local(), "postos": int(dfh.codigo.nunique()), "horas_posto": int(len(dfh)),
                       "primeira_hora": str(dfh.data_hora.min()), "ultima_hora": str(dfh.data_hora.max()),
                       "sem_medicao": vazios,
                       "cache_sha256": {p.name: sha256(p) for p in sorted((BRUTOS / "telem_cache").glob("*.parquet"))}}
    print("série horária:", {k: rel["download"][k] for k in ("postos", "horas_posto", "primeira_hora", "ultima_hora")})

    # conferência com o cache do PUB (mesmo cliente, julho de 2026), horas de 2016-01-01 a 2025-08-31 UTC
    from pathlib import Path
    comp = {}
    for c in sorted(dfh.codigo.unique()):
        p = Path(PUB_CACHE) / f"{c}.parquet"
        if not p.exists():
            comp[c] = "sem cache no PUB"
            continue
        a = dfh[dfh.codigo == c].set_index("data_hora").chuva_mm
        b = horaria_cache(p)
        lim = (pd.Timestamp("2016-01-01", tz="UTC"), pd.Timestamp("2025-09-01", tz="UTC"))
        a = a[(a.index >= lim[0]) & (a.index < lim[1])]
        b = b[(b.index >= lim[0]) & (b.index < lim[1])]
        j = pd.concat([a.rename("novo"), b.rename("pub")], axis=1)
        ambos = j.dropna()
        iguais = int((np.abs(ambos.novo - ambos.pub) <= 1e-9).sum())
        comp[c] = {"horas_novo": int(a.size), "horas_pub": int(b.size), "horas_em_comum": int(len(ambos)),
                   "iguais": iguais, "frac_iguais": round(iguais / max(len(ambos), 1), 6),
                   "so_no_novo": int(j.pub.isna().sum()), "so_no_pub": int(j.novo.isna().sum()),
                   "soma_novo_comum": round(float(ambos.novo.sum()), 1), "soma_pub_comum": round(float(ambos.pub.sum()), 1)}
        print(c, comp[c])
    rel["conferencia_pub"] = comp

    # relato: pluviômetro do 62776800 (fluviométrico, v2 do portão) contra o 02148186 (mesmo local)
    lt = pd.read_parquet(PORTAO / "dados" / "telemetria" / "telem_JG_longo.parquet",
                         columns=["codigoestacao", "Data_Hora_Medicao", "Chuva_Adotada"])
    lt = lt[(lt.codigoestacao.astype(str).str.zfill(8) == "62776800")].copy()
    from cabra_h.ana.models import _parse_optional_datetime, _parse_optional_float
    lt["t"] = lt.Data_Hora_Medicao.map(_parse_optional_datetime)
    lt["v"] = lt.Chuva_Adotada.map(_parse_optional_float)
    lt = lt[lt.v.notna() & lt.t.notna()]
    if len(lt) and "02148186" in set(dfh.codigo):
        f = lt.groupby(pd.to_datetime(lt.t, utc=True).dt.floor("h")).v.sum()
        g = dfh[dfh.codigo == "02148186"].set_index("data_hora").chuva_mm
        jj = pd.concat([f.rename("f62776800"), g.rename("p02148186")], axis=1).dropna()
        rel["fluvio_62776800_vs_02148186"] = {"horas_em_comum": int(len(jj)),
                                              "iguais": int((np.abs(jj.f62776800 - jj.p02148186) <= 1e-9).sum()),
                                              "soma_62776800": round(float(jj.f62776800.sum()), 1),
                                              "soma_02148186": round(float(jj.p02148186.sum()), 1)}
        print("62776800 x 02148186:", rel["fluvio_62776800_vs_02148186"])
    rel["fim"] = agora_local()
    grava_json(CHUVA / "relatorio_v01_telemetria.json", rel)
    print("ok", rel["fim"])


if __name__ == "__main__":
    main()
