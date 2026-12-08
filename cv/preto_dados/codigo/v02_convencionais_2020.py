"""Etapa 3 do Preto, passo v02: convencionais de 2020 (critério 2.4).

Fonte principal: a cópia da tese (postos_series.parquet da coleta do P1), que já traz 2020. Complemento pelo
HidroSerieChuva/v1 (REST), um pedido por posto e janela (2019-12-01 a 2019-12-31 e 2020-01-01 a 2020-12-31), para os 62
registros do universo, no formato de pedido do s04b do portão (origem/44_s04b_chuva_convencional.py). Valor diário pela
regra do P1, como no v02 da JG (origem/jg_v02_convencionais.py): valor ausente sai antes; entre os presentes do mesmo
dia vale o de maior nível de consistência (ordem (data, nível), fica o último). Só entra no posto-dia de 2019-12-01 a
2020-12-31 que falte na cópia; onde as duas fontes têm valor, vale a cópia, e a concordância é relatada.

    ..\\..\\ambiente\\.venv\\Scripts\\python.exe -I -B v02_convencionais_2020.py
Saídas: ../chuva/brutos/chuva_convencional_rest/<codigo>.jsonl.gz, ../chuva/postos/postos_series_rest_2020.parquet,
../chuva/postos/convencionais_complemento_2020.parquet e ../chuva/relatorio_v02_convencionais_2020.json.
"""

from __future__ import annotations

import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from chuva_comum import (BRUTOS, CHUVA, EP_CHUVA, TESE_QC, GravadorBruto, agora_local, chama, cliente_sync,  # noqa: E402
                         grava_json, inicia_log, itens, le_bruto, sha256)

ORIG = TESE_QC / "dados_origem" / "postos_md"
POSTOS = CHUVA / "postos"
BRUTOS_CONV = BRUTOS / "chuva_convencional_rest"
JANELAS = [("2019-12-01", "2019-12-31"), ("2020-01-01", "2020-12-31")]
D0, D1 = pd.Timestamp("2019-12-01"), pd.Timestamp("2020-12-31")
_local = threading.local()


def cli_thread():
    if getattr(_local, "cli", None) is None:
        _local.cli = cliente_sync()
    return _local.cli


def params(cod: str, ini: str, fim: str) -> dict:
    return {"Código da Estação": cod, "Tipo Filtro Data": "DATA_LEITURA",
            "Data Inicial (yyyy-MM-dd)": ini, "Data Final (yyyy-MM-dd)": fim}


def baixa(cod: str) -> str:
    caminho = BRUTOS_CONV / f"{cod}.jsonl.gz"
    feitos = set()
    if caminho.exists():
        feitos = {r["params"]["Data Inicial (yyyy-MM-dd)"] for r in le_bruto(caminho) if r["situacao"] == "ok"}
    g = GravadorBruto(caminho)
    n_it, err = 0, 0
    for ini, fim in JANELAS:
        if ini in feitos:
            continue
        p = params(cod, ini, fim)
        sit, pay = chama(cli_thread(), EP_CHUVA, p)
        g.grava(EP_CHUVA, p, sit, pay)
        if sit == "ok":
            n_it += len(itens(pay))
        else:
            err += 1
            print(f"  ERRO {cod} {ini}: {sit[:160]}")
    return f"{cod}: {n_it} registros mensais, {err} erros"


def le_p1(cod: str) -> pd.DataFrame:
    """Regra do P1 (igual ao le_p1 do v02 da JG)."""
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
    BRUTOS_CONV.mkdir(parents=True, exist_ok=True)
    rel = {"inicio": agora_local()}
    meta = pd.read_parquet(ORIG / "postos_meta.parquet")
    cods = sorted(meta.codigo.astype(str).str.zfill(8))
    print(f"HidroSerieChuva: {len(cods)} registros x {len(JANELAS)} janelas")
    with ThreadPoolExecutor(max_workers=3) as ex:
        for k, f in enumerate(as_completed([ex.submit(baixa, c) for c in cods]), 1):
            r = f.result()
            if k % 10 == 0 or "erro" in r and not r.endswith(" 0 erros"):
                print(f"  {r} ({k}/{len(cods)})")
    erros = {}
    for c in cods:
        for r in le_bruto(BRUTOS_CONV / f"{c}.jsonl.gz"):
            if r["situacao"] != "ok":
                erros.setdefault(c, []).append(r["params"]["Data Inicial (yyyy-MM-dd)"])
    ok_jan = {c: {r["params"]["Data Inicial (yyyy-MM-dd)"] for r in le_bruto(BRUTOS_CONV / f"{c}.jsonl.gz")
                  if r["situacao"] == "ok"} for c in cods}
    sem_ok = [c for c in cods if len(ok_jan[c]) < len(JANELAS)]
    rel["download"] = {"fim": agora_local(), "pedidos": len(cods) * len(JANELAS), "erros_registrados": erros,
                       "postos_sem_todas_as_janelas_ok": sem_ok}
    print("postos sem todas as janelas ok:", sem_ok)

    rest = pd.concat([p for p in (le_p1(c) for c in cods) if len(p)], ignore_index=True)
    rest = rest[(rest.data >= D0) & (rest.data <= D1)].reset_index(drop=True)
    rest.to_parquet(POSTOS / "postos_series_rest_2020.parquet", index=False)
    rel["rest"] = {"postos_com_dado": int(rest.codigo.nunique()), "dias_posto": int(len(rest)),
                   "negativos": int((rest.chuva_mm < 0).sum()), "por_nivel": rest.nivel.value_counts().sort_index().to_dict(),
                   "dias_por_posto": rest.groupby("codigo").size().to_dict()}
    print("REST:", {k: v for k, v in rel["rest"].items() if k != "dias_por_posto"})

    ps = pd.read_parquet(ORIG / "postos_series.parquet")
    ps["codigo"] = ps.codigo.astype(str).str.zfill(8)
    ps["data"] = pd.to_datetime(ps.data)
    cp = ps[(ps.data >= D0) & (ps.data <= D1)][["codigo", "data", "chuva_mm"]]
    j = cp.merge(rest[["codigo", "data", "chuva_mm", "nivel"]], on=["codigo", "data"], how="outer",
                 suffixes=("_copia", "_rest"), indicator=True)
    ambos = j[j._merge == "both"].copy()
    ambos["dif"] = (ambos.chuva_mm_rest - ambos.chuva_mm_copia).abs()
    por = {}
    for c, g in j.groupby("codigo"):
        a = g[g._merge == "both"]
        d = (a.chuva_mm_rest - a.chuva_mm_copia).abs()
        por[c] = {"so_copia": int((g._merge == "left_only").sum()), "so_rest": int((g._merge == "right_only").sum()),
                  "ambos": int(len(a)), "iguais_0p1mm": int((d <= 0.1).sum()), "iguais_exatos": int((d <= 1e-9).sum()),
                  "soma_copia_comum": round(float(a.chuva_mm_copia.sum()), 1),
                  "soma_rest_comum": round(float(a.chuva_mm_rest.sum()), 1)}
    rel["copia_vs_rest"] = {"dias_posto_ambos": int(len(ambos)), "iguais_0p1mm": int((ambos.dif <= 0.1).sum()),
                            "iguais_exatos": int((ambos.dif <= 1e-9).sum()),
                            "so_copia": int((j._merge == "left_only").sum()),
                            "so_rest": int((j._merge == "right_only").sum()),
                            "maiores_diferencas": ambos.nlargest(15, "dif")[["codigo", "data", "chuva_mm_copia", "chuva_mm_rest",
                                                                             "nivel"]].astype(str).to_dict(orient="records"),
                            "por_posto": por}
    print("cópia contra REST, 2019-12-01 a 2020-12-31:", {k: v for k, v in rel["copia_vs_rest"].items()
                                                         if k not in ("por_posto", "maiores_diferencas")})

    comp = j[j._merge == "right_only"][["codigo", "data", "chuva_mm_rest", "nivel"]].rename(
        columns={"chuva_mm_rest": "chuva_mm"}).sort_values(["codigo", "data"]).reset_index(drop=True)
    comp["fonte"] = "HidroSerieChuva"
    comp.to_parquet(POSTOS / "convencionais_complemento_2020.parquet", index=False)
    rede_copia = set(cp.codigo)
    rel["complemento"] = {"dias_posto": int(len(comp)), "postos": comp.groupby("codigo").size().to_dict(),
                          "postos_novos_na_rede_de_2020": sorted(set(comp.codigo) - rede_copia),
                          "dias_2020_por_posto_depois": pd.concat([cp, comp[["codigo", "data", "chuva_mm"]]]).query(
                              "data >= '2020-01-01'").groupby("codigo").size().to_dict()}
    print("complemento:", {k: v for k, v in rel["complemento"].items() if k != "dias_2020_por_posto_depois"})
    rel["sha256"] = {p.name: sha256(p) for p in (POSTOS / "postos_series_rest_2020.parquet",
                                                 POSTOS / "convencionais_complemento_2020.parquet")}
    rel["fim"] = agora_local()
    grava_json(CHUVA / "relatorio_v02_convencionais_2020.json", rel)
    print("ok", rel["fim"])


if __name__ == "__main__":
    main()
