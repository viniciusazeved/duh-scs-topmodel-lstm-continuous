"""Degrau 1, passo s06: informativo (ii), estações automáticas do INMET a até 20 km da JG (critério 8.2 do
`../../chuva/degrau1/CRITERIOS_DEGRAU1.md`). Sem veredito e sem mudar regra ou série.

Arquivos anuais de https://portal.inmet.gov.br/uploads/dadoshistoricos/<ano>.zip (2016 a 2023), baixados para uma
pasta nova e vazia do scratchpad (dado não confiável); só os CSV das estações a até 20 km são copiados para
`brutos/inmet/<ano>/`. Leitura só como texto (CSV).

    ..\\..\\ambiente\\.venv\\Scripts\\python.exe -I -B s06_inmet.py <pasta_zip_no_scratchpad>
Saídas em ../../chuva/degrau1/: inmet_anual_62776800.csv e relatorio_s06_inmet.json.
"""

from __future__ import annotations

import io
import re
import sys
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import geopandas as gpd  # noqa: E402
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import requests  # noqa: E402
from shapely.geometry import Point  # noqa: E402

import deg1_lib as dl  # noqa: E402

URL = "https://portal.inmet.gov.br/uploads/dadoshistoricos/{ano}.zip"
UA = {"User-Agent": "Mozilla/5.0 (compatible; research-client)"}
ANOS = range(2016, 2024)
TZ = pd.Timedelta(hours=3)


def baixa(ano: int, pasta: Path) -> dict:
    destino = pasta / f"{ano}.zip"
    if destino.exists() and zipfile.is_zipfile(destino):
        return {"ano": ano, "arquivo": str(destino), "bytes": destino.stat().st_size, "sha256": dl.sha256(destino),
                "situacao": "ok (já baixado)"}
    ultimo = ""
    for k in range(3):
        try:
            with requests.get(URL.format(ano=ano), headers=UA, timeout=(30, 300), stream=True) as r:
                if r.status_code != 200:
                    ultimo = f"HTTP {r.status_code}"
                else:
                    with open(destino, "wb") as f:
                        for b in r.iter_content(1 << 20):
                            f.write(b)
                    if zipfile.is_zipfile(destino):
                        return {"ano": ano, "arquivo": str(destino), "bytes": destino.stat().st_size,
                                "sha256": dl.sha256(destino), "situacao": "ok", "hora_utc": dl.agora_utc()}
                    ultimo = "arquivo baixado não é zip"
        except Exception as e:  # noqa: BLE001
            ultimo = f"{type(e).__name__}: {str(e)[:200]}"
        time.sleep(10 * (k + 1))
    return {"ano": ano, "situacao": f"erro: {ultimo}"}


def cabecalho(txt: str) -> dict:
    h = {}
    for linha in txt.splitlines()[:10]:
        p = linha.split(";")
        if len(p) >= 2 and p[0].strip().endswith(":"):
            h[p[0].strip().rstrip(":").upper()] = p[1].strip()
    def num(k):
        for kk, v in h.items():
            if kk.startswith(k):
                try:
                    return float(v.replace(",", "."))
                except ValueError:
                    return np.nan
        return np.nan
    cod = next((v for k, v in h.items() if k.startswith("CODIGO")), None)
    nome = next((v for k, v in h.items() if k.startswith("ESTAC") or k.startswith("ESTAÇ")), None)
    return {"codigo": cod, "nome": nome, "lat": num("LATITUDE"), "lon": num("LONGITUDE")}


def le_csv(txt: str) -> pd.Series:
    linhas = txt.splitlines()
    i0 = next(i for i, l in enumerate(linhas) if l.upper().startswith("DATA") and "HORA" in l.upper())
    cab = [c.strip() for c in linhas[i0].split(";")]
    jp = next(j for j, c in enumerate(cab) if c.upper().startswith("PRECIPITA"))
    reg = []
    for l in linhas[i0 + 1:]:
        p = l.split(";")
        if len(p) <= jp or not p[0].strip():
            continue
        dt = p[0].strip().replace("/", "-")
        hh = re.sub(r"\D", "", p[1])[:4].ljust(4, "0")
        try:
            t = pd.Timestamp(f"{dt} {hh[:2]}:{hh[2:]}")
        except ValueError:
            continue
        v = p[jp].strip().replace(",", ".")
        try:
            x = float(v)
        except ValueError:
            x = np.nan
        reg.append((t, x))
    s = pd.Series([x for _, x in reg], index=pd.DatetimeIndex([t for t, _ in reg]), dtype=float)
    s = s[~s.index.duplicated(keep="first")].sort_index()
    s = s.mask((s < 0) | (s > 305) | (s == -9999))
    # rótulo do INMET = fim da hora (UTC); na grade, a hora que começa 1 h antes
    s.index = (s.index - pd.Timedelta(hours=1)).tz_localize("UTC")
    return s


def main() -> None:
    dl.inicia_log("s06")
    pasta = Path(sys.argv[1])
    pasta.mkdir(parents=True, exist_ok=True)
    rel = {"inicio": dl.agora_local(), "downloads": []}
    ot = gpd.read_file(dl.ESTATICOS / "ottobacias_62776800.gpkg").to_crs(dl.EPSG)
    colc = next(c for c in ot.columns if c.lower().startswith("cobacia"))
    ot["cob"] = ot[colc].astype(str)
    poly = ot.geometry.union_all()
    estacoes, series = {}, {}
    for ano in ANOS:
        info = baixa(ano, pasta)
        rel["downloads"].append(info)
        print(ano, info)
        if not str(info["situacao"]).startswith("ok"):
            continue
        with zipfile.ZipFile(info["arquivo"]) as z:
            for nome in z.namelist():
                if not nome.upper().endswith(".CSV"):
                    continue
                with z.open(nome) as f:
                    topo = f.read(2000).decode("latin-1", errors="replace")
                h = cabecalho(topo)
                if not (np.isfinite(h["lat"]) and np.isfinite(h["lon"])):
                    continue
                p = gpd.GeoSeries([Point(h["lon"], h["lat"])], crs=4326).to_crs(dl.EPSG).iloc[0]
                dist = p.distance(poly) / 1000
                if dist > 20:
                    continue
                bruto = z.read(nome)
                saida = dl.BRUTOS / "inmet" / str(ano) / Path(nome).name
                saida.parent.mkdir(parents=True, exist_ok=True)
                saida.write_bytes(bruto)
                dentro = ot[ot.contains(p)]
                if len(dentro):
                    cob, fora = dentro.cob.iloc[0], False
                else:
                    cob, fora = ot.loc[ot.distance(p).idxmin(), "cob"], True
                if not h["nome"]:
                    h["nome"] = Path(nome).name.split("_")[4] if len(Path(nome).name.split("_")) > 4 else None
                # cada arquivo anual vale com as coordenadas do próprio cabeçalho (critério 8.2)
                estacoes[f"{h['codigo']}|{ano}"] = {**h, "ano": ano, "arquivo": Path(nome).name,
                                                    "dist_km": round(float(dist), 2), "ottobacia": cob,
                                                    "ottobacia_mais_proxima_fora": fora}
                series.setdefault(h["codigo"], []).append(le_csv(bruto.decode("latin-1", errors="replace")))
                print(f"   {ano} {nome} -> {h['codigo']} {h['nome']} ({h['lat']}, {h['lon']}) a {dist:.1f} km")
    rel["estacoes"] = estacoes
    # registro das coordenadas de todos os anos das estações escolhidas (mesmo dos anos fora dos 20 km)
    coords = {}
    for ano in ANOS:
        z = pasta / f"{ano}.zip"
        if not z.exists():
            continue
        with zipfile.ZipFile(z) as zz:
            for nome in zz.namelist():
                for cod in {k.split("|")[0] for k in estacoes}:
                    if f"_{cod}_" in nome:
                        with zz.open(nome) as f:
                            h = cabecalho(f.read(2000).decode("latin-1", errors="replace"))
                        p = gpd.GeoSeries([Point(h["lon"], h["lat"])], crs=4326).to_crs(dl.EPSG).iloc[0]
                        coords[f"{cod}|{ano}"] = {"lat": h["lat"], "lon": h["lon"],
                                                  "dist_km": round(float(p.distance(poly) / 1000), 2)}
    rel["coordenadas_por_ano"] = coords
    if not estacoes:
        rel["resultado"] = "nenhuma estação a até 20 km, ou portal sem resposta"
        dl.grava_json(dl.D1 / "relatorio_s06_inmet.json", rel)
        print(rel["resultado"])
        return

    with h5py.File(dl.ESTATICOS / "estaticos_62776800.h5", "r") as f:
        ordem = [x.decode() if isinstance(x, bytes) else str(x) for x in f["ottobacia/cobacia"][:]]
    arqs = {"V2_etapa3": (dl.CHUVA / "chuva_v2_62776800.h5", "precipitation"),
            "V1_etapa3": (dl.CHUVA / "chuva_v2_62776800.h5", "precipitation_v1"),
            "V2_deg1": (dl.D1 / "chuva_v2_deg1_62776800.h5", "precipitation"),
            "V1_deg1": (dl.D1 / "chuva_v2_deg1_62776800.h5", "precipitation_v1")}
    gr = {}
    for k, (arq, ds) in arqs.items():
        with h5py.File(arq, "r") as f:
            grade = pd.to_datetime(f["timestamps"][:].astype("int64"), unit="s", utc=True)
            gr[k] = pd.DataFrame(f[ds][:], index=grade, columns=ordem)
    linhas = []
    for cod, lst in series.items():
        s = pd.concat(lst)
        s = s[~s.index.duplicated(keep="first")].sort_index()
        for ano in ANOS:
            if f"{cod}|{ano}" not in estacoes:
                continue
            e = estacoes[f"{cod}|{ano}"]
            cob = e["ottobacia"]
            idx_ano = pd.date_range(pd.Timestamp(f"{ano}-01-01") + TZ, pd.Timestamp(f"{ano + 1}-01-01") + TZ,
                                    freq="h", inclusive="left", tz="UTC")
            sa = s.reindex(idx_ano)
            val = sa.notna()
            r = {"codigo": cod, "nome": e["nome"], "ano": ano, "dist_km": e["dist_km"], "ottobacia": cob,
                 "fora_do_poligono": e["ottobacia_mais_proxima_fora"], "horas_validas": int(val.sum()),
                 "cobertura": round(float(val.mean()), 4), "INMET_mm": round(float(sa.sum()), 1)}
            for k, df in gr.items():
                x = df[cob].reindex(idx_ano[val.to_numpy()])
                r[f"{k}_mm"] = round(float(np.nansum(x.to_numpy())), 1)
                r[f"{k}_horas_nan"] = int(x.isna().sum())
                r[f"{k}_sobre_INMET"] = round(float(np.nansum(x.to_numpy()) / sa.sum()), 3) if sa.sum() > 0 else None
            r["cobertura_ok"] = bool(r["cobertura"] >= 0.8)
            linhas.append(r)
    t = pd.DataFrame(linhas)
    t.to_csv(dl.D1 / "inmet_anual_62776800.csv", index=False)
    rel["anual"] = t.replace({np.nan: None}).to_dict(orient="records")
    leit = {}
    for cod, g in t.groupby("codigo"):
        g = g.set_index("ano")
        if 2020 not in g.index or not g.at[2020, "cobertura_ok"]:
            leit[cod] = "2020 sem cobertura de 80%; leitura não se aplica"
            continue
        outros = g[(g.index != 2020) & g.cobertura_ok]["V2_etapa3_sobre_INMET"].dropna()
        if outros.empty:
            leit[cod] = "sem outros anos com cobertura de 80%"
            continue
        v20 = g.at[2020, "V2_etapa3_sobre_INMET"]
        leit[cod] = {"V2_etapa3_sobre_INMET_2020": v20, "faixa_outros_anos": [float(outros.min()), float(outros.max())],
                     "leitura": ("aponta excesso próprio da V2 em 2020 no ponto" if v20 > outros.max() else
                                 "não aponta excesso próprio da V2 em 2020 no ponto" if v20 >= outros.min() else
                                 "V2 de 2020 abaixo da faixa dos outros anos")}
        v20d = g.at[2020, "V2_deg1_sobre_INMET"]
        od = g[(g.index != 2020) & g.cobertura_ok]["V2_deg1_sobre_INMET"].dropna()
        leit[cod]["V2_deg1_sobre_INMET_2020"] = v20d
        leit[cod]["faixa_outros_anos_deg1"] = [float(od.min()), float(od.max())]
    rel["leitura_fixada"] = leit
    rel["fim"] = dl.agora_local()
    dl.grava_json(dl.D1 / "relatorio_s06_inmet.json", rel)
    pd.set_option("display.width", 250)
    print(t[["codigo", "ano", "cobertura", "INMET_mm", "V2_etapa3_mm", "V2_deg1_mm", "V1_etapa3_mm", "V1_deg1_mm",
             "V2_etapa3_sobre_INMET", "V2_deg1_sobre_INMET", "V1_etapa3_sobre_INMET"]].to_string(index=False))
    print("leitura:", leit)
    print("ok", rel["fim"])


if __name__ == "__main__":
    main()
