"""Degrau 1, passo s01b: download da base histórica diária do SP Águas pela rota `historical_measurements` do SIBH
(mudança de 2026-11-22 01:55 no `../../chuva/degrau1/CRITERIOS_DEGRAU1.md`), para os 90 postos do universo, um posto
por vez, página a página (50 linhas mensais) até `qtd_total`. Também a conferência da rota abandonada (item 5 da
mudança): o mês da última medição dos 29 postos com última medição nos metadados, pela `measurements/grouped`.

Dado não confiável: o texto de cada resposta vai inteiro para `brutos/sibh_historico.jsonl.gz`; nada é executado.
Retoma de onde parou.

    ..\\..\\ambiente\\.venv\\Scripts\\python.exe -I -B s01b_baixa_historico.py
Saídas: brutos/sibh_historico.jsonl.gz, brutos/sibh_grouped_conferencia.jsonl.gz, relatorio_s01b_download.json.
"""

from __future__ import annotations

import json
import sys
import time
from calendar import monthrange
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402
import requests  # noqa: E402

import deg1_lib as dl  # noqa: E402

BASE = "https://cth.daee.sp.gov.br/sibh/api/v1/"
UA = {"User-Agent": "Mozilla/5.0 (compatible; research-client)", "Accept": "application/json"}
ESPERA = 0.5
TIMEOUT = 120
ESPERAS_ERRO = (5, 10, 20)
PAGINA = 50
BRUTO = dl.BRUTOS / "sibh_historico.jsonl.gz"
GRUP = dl.BRUTOS / "sibh_grouped_conferencia.jsonl.gz"


def get(sess: requests.Session, rota: str, params: list) -> dict:
    ultimo = ""
    for k in range(len(ESPERAS_ERRO) + 1):
        try:
            r = sess.get(BASE + rota, params=params, headers=UA, timeout=TIMEOUT)
            if r.status_code == 200:
                js = json.loads(r.text)
                if not isinstance(js, dict) or "json" not in js:
                    raise ValueError("resposta sem a chave json")
                return {"rota": rota, "params": params, "hora_utc": dl.agora_utc(), "situacao": "ok", "http": 200,
                        "texto": r.text}
            ultimo = f"HTTP {r.status_code}: {r.text[:200]}"
        except Exception as e:  # noqa: BLE001
            ultimo = f"{type(e).__name__}: {str(e)[:200]}"
        if k < len(ESPERAS_ERRO):
            time.sleep(ESPERAS_ERRO[k])
    return {"rota": rota, "params": params, "hora_utc": dl.agora_utc(), "situacao": f"erro:{ultimo}", "http": None,
            "texto": None}


def main() -> None:
    dl.inicia_log("s01b")
    rel = {"inicio": dl.agora_local()}
    u = pd.read_csv(dl.D1 / "universo_sibh_62776800.csv")
    sess = requests.Session()
    g = dl.GravadorBruto(BRUTO)
    feitos = {}
    for r in dl.le_bruto(BRUTO):
        if r.get("situacao") == "ok":
            p = dict(r["params"])
            feitos[(p["search"], int(p["start"]))] = r
    resumo = {}
    falhas = []
    for pref in u.prefixo:
        start, total, linhas = 0, None, []
        while True:
            chave = (pref, start)
            if chave in feitos:
                reg = feitos[chave]
            else:
                params = [("format", "json"), ("type", "2"), ("search", pref), ("start", str(start)),
                          ("length", str(PAGINA))]
                reg = get(sess, "historical_measurements", params)
                g.grava({**reg, "prefixo": pref})
                time.sleep(ESPERA)
                if reg["situacao"] != "ok":
                    falhas.append({"prefixo": pref, "start": start, "situacao": reg["situacao"][:150]})
                    print(f"falha {pref} start {start}: {reg['situacao'][:120]}")
                    break
            js = json.loads(reg["texto"])["json"]
            total = int(js.get("qtd_total") or 0)
            d = js.get("data") or []
            linhas += d
            start += PAGINA
            if not d or start >= total:
                break
        exatas = [x for x in linhas if str(x.get("station_prefix", "")).strip().upper() == pref]
        anos = sorted({int(x["year"]) for x in exatas})
        rec = [x for x in exatas if (int(x["year"]), int(x["month"])) >= (2015, 12)]
        resumo[pref] = {"qtd_total": total, "linhas": len(linhas), "linhas_prefixo_exato": len(exatas),
                        "outros_prefixos": sorted({str(x.get("station_prefix")) for x in linhas} - {pref})[:5],
                        "primeiro_ano": anos[0] if anos else None, "ultimo_ano": anos[-1] if anos else None,
                        "meses_desde_2015_12": len(rec)}
        print(pref, resumo[pref])
    rel["por_posto"] = resumo
    rel["falhas"] = falhas

    # conferência da rota abandonada (item 5 da mudança)
    gg = dl.GravadorBruto(GRUP)
    conf = []
    for _, x in u[u.ultima_medicao_meta.astype(str).str[:2] == "20"].iterrows():
        t = pd.Timestamp(str(x.ultima_medicao_meta)[:19])
        ult = monthrange(t.year, t.month)[1]
        params = [("format", "json"), ("station_prefix_ids[]", str(int(x.sibh_id))),
                  ("start_date", f"{t.year:04d}-{t.month:02d}-01 00:00"),
                  ("end_date", f"{t.year:04d}-{t.month:02d}-{ult:02d} 23:59"), ("group_type", "hour")]
        reg = get(sess, "measurements/grouped", params)
        gg.grava({**reg, "prefixo": x.prefixo})
        n = len(json.loads(reg["texto"]).get("json") or []) if reg["situacao"] == "ok" else None
        conf.append({"prefixo": x.prefixo, "mes": f"{t:%Y-%m}", "registros": n, "situacao": reg["situacao"][:40]})
        time.sleep(ESPERA)
    rel["conferencia_grouped"] = conf
    print("conferência da rota grouped (mês da última medição):", conf)
    rel["sha256"] = {p.name: dl.sha256(p) for p in (BRUTO, GRUP) if p.exists()}
    rel["fim"] = dl.agora_local()
    dl.grava_json(dl.D1 / "relatorio_s01b_download.json", rel)
    print("ok", rel["fim"])


if __name__ == "__main__":
    main()
