"""Degrau 1 da ordem de recuo da chuva V2 da JG: V2 com os convencionais do SP Águas (SIBH) que não repetem posto da
ANA. Biblioteca do degrau (critérios em `../../chuva/degrau1/CRITERIOS_DEGRAU1.md`).

Não edita nada da etapa 3: `chuva_lib.py` e `v04_v1_v2_jg.py` são importados só para leitura (rodar sempre com
`python -I -B`, para não gravar __pycache__ na pasta da etapa 3). Escreve só em `chuva/degrau1/` e `codigo/degrau1/`.
Os arquivos do SIBH (metadados e medições) são dado não confiável: lidos só como JSON, nunca executados.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd

D1COD = Path(__file__).resolve().parent              # .../jg_dados/codigo/degrau1
COD = D1COD.parent                                   # .../jg_dados/codigo (etapa 3, só leitura)
JG = COD.parent                                      # .../jg_dados
CHUVA = JG / "chuva"                                 # etapa 3, só leitura
D1 = CHUVA / "degrau1"                               # saídas do degrau
BRUTOS = D1 / "brutos"
ESTATICOS = JG / "estaticos"
FORCANTES = JG / "forcantes"
PORTAO = Path(r"D:\Artigo_JOH\artigo_simulacao\revisao_joh\rodada1_2026-11-17\portao_JG")
INVENTARIO = PORTAO / "dados" / "inventario" / "inventario_SP_PR.parquet"
META_SIBH = BRUTOS / "meta_sibh_2026-11-21" / "prefixes_plu_all.json"   # cópia congelada do arquivo de 21/11/2026
EPSG = 31982
RAIO_KM = 20.0
DONO = "SP ÁGUAS"
SUFIXOS_MESMO_POSTO = ("R", "M", "T")   # critério 3.2: sufixos da ANA que marcam o mesmo posto do DAEE
RAIO_REPETE_M = 200.0
CONFLITO_KM = 5.0
MAX_DIARIO = 1825.0                    # critério 5.2: recorde mundial de 24 h (mm)
CAP_H = 305.0

if str(COD) not in sys.path:
    sys.path.insert(0, str(COD))


class Tee:
    def __init__(self, caminho: Path) -> None:
        caminho.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(caminho, "a", encoding="utf-8")
        self.out = sys.stdout

    def write(self, s: str) -> int:
        self.out.write(s)
        self.f.write(s)
        self.f.flush()
        return len(s)

    def flush(self) -> None:
        self.out.flush()
        self.f.flush()


def inicia_log(nome: str) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stdout = Tee(D1COD / f"logs_{nome}.txt")
    print(f"\n===== {nome} iniciado em {agora_local()} =====")


def agora_local() -> str:
    return datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")


def agora_utc() -> str:
    return datetime.now(tz=timezone.utc).isoformat(timespec="seconds")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def grava_json(caminho: Path, obj: Any) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    caminho.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str), encoding="utf-8")


# ------------------------------------------------------------------ universo e casamento (critérios 2 e 3)

def poligono_jg():
    ot = gpd.read_file(ESTATICOS / "ottobacias_62776800.gpkg").to_crs(EPSG)
    return ot.geometry.union_all()


def universo(meta_json: Path = META_SIBH) -> gpd.GeoDataFrame:
    """Pluviômetros do dono SP Águas a até 20 km do polígono da JG (critério 2)."""
    sib = pd.json_normalize(json.loads(Path(meta_json).read_text(encoding="utf-8")))
    sib = sib[(sib["station_owner.name"] == DONO) & (sib["station_type.name"] == "Pluviométrico")].copy()
    sib["lat"] = pd.to_numeric(sib["station.latitude"], errors="coerce")
    sib["lon"] = pd.to_numeric(sib["station.longitude"], errors="coerce")
    sib = sib[sib.lat.notna() & sib.lon.notna()]
    g = gpd.GeoDataFrame(sib, geometry=gpd.points_from_xy(sib.lon, sib.lat), crs=4326).to_crs(EPSG)
    g["dist_km"] = g.geometry.distance(poligono_jg()) / 1000.0
    g = g[g.dist_km <= RAIO_KM].copy()
    g["prefixo"] = g.prefix.astype(str).str.strip().str.upper()
    g["dentro"] = g.dist_km <= 0
    return g.sort_values("prefixo").reset_index(drop=True)


def inventario_ana() -> gpd.GeoDataFrame:
    """Registros do inventário da ANA (portão, SP e PR) com pluviômetro ou do tipo pluviométrico (critério 3.1)."""
    inv = pd.read_parquet(INVENTARIO)
    inv["codigo"] = inv.codigo.astype(str).str.zfill(8)
    plu = inv[(pd.to_numeric(inv.Tipo_Estacao_Pluviometro, errors="coerce") == 1) | (inv.Tipo_Estacao == "Pluviometrica")]
    plu = plu[plu.lat.notna() & plu.lon.notna()].copy()
    gi = gpd.GeoDataFrame(plu, geometry=gpd.points_from_xy(plu.lon.astype(float), plu.lat.astype(float)),
                          crs=4326).to_crs(EPSG)
    gi["adic"] = gi.Codigo_Adicional.astype(str).str.strip().str.upper()
    return gi.reset_index(drop=True)


def casamento(u: gpd.GeoDataFrame, gi: gpd.GeoDataFrame, rede_ana: set[str]) -> pd.DataFrame:
    """Classifica cada posto do universo (critério 3): repete (prefixo exato, prefixo com sufixo R/M/T, ou a até 200 m),
    conflito de localização (prefixo casado a mais de 5 km) ou novo. `rede_ana`: códigos da rede convencional da ANA
    depois da C1 (as séries que a V2 da etapa 3 usa)."""
    linhas = []
    for _, p in u.iterrows():
        d = gi.geometry.distance(p.geometry)
        exato = gi.index[gi.adic == p.prefixo]
        sufixo = gi.index[gi.adic.isin([p.prefixo + s for s in SUFIXOS_MESMO_POSTO])]
        perto = gi.index[d <= RAIO_REPETE_M]
        cas = []
        for tipo, idx in (("prefixo_exato", exato), ("prefixo_sufixo", sufixo), ("ate_200m", perto)):
            for i in idx:
                cas.append({"codigo": gi.at[i, "codigo"], "tipo": tipo, "dist_m": float(d[i]),
                            "nome_ana": gi.at[i, "Estacao_Nome"], "adic": gi.at[i, "adic"],
                            "operadora": gi.at[i, "Operadora_Sigla"], "na_rede": gi.at[i, "codigo"] in rede_ana})
        # um código casado por mais de uma via fica com a de maior prioridade (exato, sufixo, 200 m)
        vistos, cas_u = set(), []
        for c in cas:
            if c["codigo"] not in vistos:
                vistos.add(c["codigo"])
                cas_u.append(c)
        conflito = [c for c in cas_u if c["tipo"] != "ate_200m" and c["dist_m"] > CONFLITO_KM * 1000]
        if conflito:
            classe = "conflito_de_localizacao"
        elif cas_u:
            classe = "repete"
        else:
            classe = "novo"
        na_rede = [c for c in cas_u if c["na_rede"]]
        coluna = None
        if classe == "repete":
            # coluna da ANA que recebe a continuação: exato, depois sufixo, depois o mais próximo a até 200 m
            ordem = {"prefixo_exato": 0, "prefixo_sufixo": 1, "ate_200m": 2}
            na_rede_ord = sorted(na_rede, key=lambda c: (ordem[c["tipo"]], c["dist_m"]))
            coluna = na_rede_ord[0]["codigo"] if na_rede_ord else f"SIBH_{p.prefixo}"
        elif classe == "novo":
            coluna = f"SIBH_{p.prefixo}"
        linhas.append({
            "sibh_id": int(p.id), "prefixo": p.prefixo, "nome": p["station.name"], "intervalo_min": p.measurement_gap,
            "fonte": p.data_source, "status": p.operation_status, "ini_operacao": p.date_start_operation,
            "fim_operacao": p.date_end_operation, "criado": str(p.created_at)[:10],
            "ultima_medicao_meta": str(p.date_last_measurement)[:19], "lat": float(p.lat), "lon": float(p.lon),
            "dist_km": round(float(p.dist_km), 3), "dentro": bool(p.dentro), "classe": classe, "coluna": coluna,
            "casados": ";".join(f"{c['codigo']}({c['tipo']},{c['dist_m']:.0f} m{',rede' if c['na_rede'] else ''})"
                                for c in cas_u),
            "casados_na_rede": ";".join(c["codigo"] for c in na_rede),
            "d_ana_mais_prox_m": round(float(d.min()), 0), "ana_mais_prox": gi.at[d.idxmin(), "codigo"],
        })
    return pd.DataFrame(linhas)


# ------------------------------------------------------------------ brutos (jsonl.gz, um registro por pedido)

class GravadorBruto:
    def __init__(self, caminho: Path) -> None:
        caminho.parent.mkdir(parents=True, exist_ok=True)
        self.caminho = caminho

    def grava(self, reg: dict[str, Any]) -> None:
        with gzip.open(self.caminho, "at", encoding="utf-8") as f:
            f.write(json.dumps(reg, ensure_ascii=False) + "\n")


def le_bruto(caminho: Path) -> list[dict[str, Any]]:
    regs = []
    if not caminho.exists():
        return regs
    with gzip.open(caminho, "rt", encoding="utf-8") as f:
        for linha in f:
            linha = linha.strip()
            if linha:
                regs.append(json.loads(linha))
    return regs
