"""Extracao por grupo de projecao (mudanca das 03:08 do forcantes/CRITERIOS_ETAPA2.md).

A forcantes_lib.py (igual a da JG) empilha as imagens do mes numa pilha so (toBands) e faz um reduceRegions, que o GEE
calcula na projecao da primeira banda. Em jan/2024 o ERA5-Land muda de grade no meio do mes (origem em x de -180,05
para -360,05), e a pilha unica reamostra as bandas da outra grade; perto da borda de pixel, o ponto do centroide cai no
pixel vizinho (explora/xf03 e xf04). Aqui, as imagens do mes sao agrupadas pela projecao (crs e transform) e cada
grupo e uma pilha propria, reduzida na sua projecao, com o mesmo redutor, a mesma escala e a mesma FeatureCollection.
O resto e o da biblioteca: formato longo do CSV do P1 (cob, t em ms, mean), json do mes com indice, instante, versao e
status de cada imagem (mais a projecao), cache por mes e repeticao em caso de erro (copia da extrai_meses).
Num mes com uma projecao so, a pilha e a mesma da _extrai_mes da biblioteca."""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import forcantes_lib as fl

import pandas as pd


def _chave_projecao(crs, transform) -> str:
    return f"{crs} " + " ".join(str(transform).split())


def imagens_do_mes(asset: str, banda: str, ano: int, mes: int) -> pd.DataFrame:
    """Indice, instante, versao, status e projecao (crs e transform da banda) de cada imagem do mes."""
    import ee
    ini = ee.Date.fromYMD(ano, mes, 1)
    col = ee.ImageCollection(asset).select(banda).filterDate(ini, ini.advance(1, "month"))
    pares = ee.List(col.iterate(
        lambda img, acc: ee.List(acc).add([img.get("system:index"), img.get("system:time_start"), img.get("system:version"),
                                           img.get("status"), img.select(banda).projection().crs(),
                                           img.select(banda).projection().transform()]), ee.List([]))).getInfo()
    d = pd.DataFrame(pares, columns=["indice", "t", "versao", "status", "crs", "transform"])
    d["indice"] = d["indice"].astype(str)
    d["t"] = d["t"].astype("int64")
    d["projecao"] = [_chave_projecao(c, t) for c, t in zip(d["crs"], d["transform"])]
    return d


def _extrai_mes_por_projecao(asset: str, banda: str, fc, escala: int, ano: int, mes: int):
    import ee
    ini = ee.Date.fromYMD(ano, mes, 1)
    col = ee.ImageCollection(asset).select(banda).filterDate(ini, ini.advance(1, "month"))
    ims = imagens_do_mes(asset, banda, ano, mes)
    partes = []
    for proj, g in ims.groupby("projecao", sort=False):
        sub = col.filter(ee.Filter.inList("system:index", list(g["indice"])))
        red = sub.toBands().reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=escala)
        out = red.map(lambda f: ee.Feature(None, f.toDictionary()))
        tab = ee.data.computeFeatures({"expression": out, "fileFormat": "PANDAS_DATAFRAME"})
        t_por_indice = dict(zip(g["indice"], g["t"]))
        bandas = [c for c in tab.columns if c.endswith("_" + banda)]
        longo = tab.melt(id_vars=["cob"], value_vars=bandas, var_name="banda", value_name="mean")
        idx = longo["banda"].str[: -(len(banda) + 1)]
        if set(idx) != set(g["indice"]):
            raise RuntimeError(f"pilha do grupo sem todas as imagens em {ano}-{mes:02d}")
        longo["t"] = idx.map(t_por_indice)
        partes.append(longo[["cob", "t", "mean"]])
    longo = pd.concat(partes, ignore_index=True)
    if longo["t"].isna().any():
        raise RuntimeError(f"banda sem instante em {ano}-{mes:02d}")
    longo["t"] = longo["t"].astype("int64")
    longo["cob"] = longo["cob"].astype(str)
    longo["mean"] = pd.to_numeric(longo["mean"], errors="coerce").astype("float64")
    imagens = [{"indice": r.indice, "t": int(r.t), "versao": r.versao, "status": r.status, "projecao": r.projecao}
               for r in ims.itertuples()]
    return longo.sort_values(["t", "cob"], ignore_index=True), imagens


def extrai_meses_por_projecao(produto: tuple[str, str], fc, escala: int, meses: list[tuple[int, int]], destino: Path,
                              workers: int = 4, log=print) -> dict:
    """Copia da extrai_meses da biblioteca com _extrai_mes_por_projecao no lugar de _extrai_mes. Devolve
    {AAAA-MM: n_imagens}; o json do mes guarda tambem o numero de projecoes do mes."""
    destino.mkdir(parents=True, exist_ok=True)
    asset, banda = produto
    feitos = {}

    def tarefa(ano, mes):
        arq = destino / f"{ano}-{mes:02d}.parquet"
        meta = destino / f"{ano}-{mes:02d}.json"
        if arq.exists() and meta.exists():
            return ano, mes, json.loads(meta.read_text(encoding="utf-8"))["n_imagens"], "cache"
        espera = 10
        for tentativa in range(6):
            try:
                df, imagens = _extrai_mes_por_projecao(asset, banda, fc, escala, ano, mes)
                n_img = len(imagens)
                df.to_parquet(arq, index=False)
                meta.write_text(json.dumps({"n_imagens": n_img, "linhas": len(df), "gravado": fl.agora(),
                                            "asset": asset, "banda": banda, "escala": escala,
                                            "forma": "uma pilha por projecao (forcantes_proj.py)",
                                            "n_projecoes": len({i["projecao"] for i in imagens}),
                                            "imagens": imagens}), encoding="utf-8")
                return ano, mes, n_img, f"ok ({tentativa + 1}a tentativa)"
            except Exception as e:  # noqa: BLE001
                log(f"  {ano}-{mes:02d}: erro na tentativa {tentativa + 1}: {type(e).__name__}: {str(e)[:200]}")
                time.sleep(espera)
                espera = min(espera * 2, 120)
        raise RuntimeError(f"{ano}-{mes:02d} falhou em 6 tentativas")

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(tarefa, a, m) for a, m in meses]
        for fu in as_completed(futs):
            ano, mes, n_img, st = fu.result()
            feitos[f"{ano}-{mes:02d}"] = n_img
            log(f"  {destino.name} {ano}-{mes:02d}: {n_img} imagens, {st}")
    return feitos


def varre_projecoes(produto: tuple[str, str], meses: list[tuple[int, int]], workers: int = 4) -> dict:
    """Numero de projecoes distintas por mes e o periodo de cada uma (so metadados)."""
    asset, banda = produto
    out = {}

    def tarefa(a, m):
        for tentativa in range(6):
            try:
                d = imagens_do_mes(asset, banda, a, m)
                g = d.groupby("projecao")["t"].agg(["count", "min", "max"])
                return a, m, {k: {"imagens": int(r["count"]), "de": str(pd.to_datetime(r["min"], unit="ms", utc=True)),
                                  "ate": str(pd.to_datetime(r["max"], unit="ms", utc=True))} for k, r in g.iterrows()}
            except Exception:  # noqa: BLE001
                time.sleep(10 * (tentativa + 1))
        raise RuntimeError(f"varredura {a}-{m:02d} falhou")

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fu in as_completed([ex.submit(tarefa, a, m) for a, m in meses]):
            a, m, r = fu.result()
            out[f"{a}-{m:02d}"] = r
    return dict(sorted(out.items()))
