"""Degrau 1, passo s01: download das medições dos 90 pluviômetros do SP Águas do universo (critérios 2, 4.1 e 9.1 do
`../../chuva/degrau1/CRITERIOS_DEGRAU1.md`), mês a mês, de 2015-12 a 2026-01, `group_type=hour`.

Dado não confiável: cada resposta é gravada inteira, como texto, em `brutos/sibh_medicoes.jsonl.gz`; nada é executado.
Retoma de onde parou (pula os pedidos já gravados com situação "ok").

    ..\\..\\ambiente\\.venv\\Scripts\\python.exe -I -B s01_baixa_sibh.py
Saídas: brutos/sibh_medicoes.jsonl.gz, brutos/sibh_verificacao_lote.jsonl.gz,
brutos/meta_sibh_<data>/station_prefixes_pluviometricas.json e relatorio_s01_download.json.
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
LOTE = 10
ESPERA = 0.5
TIMEOUT = 120
ESPERAS_ERRO = (5, 10, 20)
MESES = [p for p in pd.period_range("2015-12", "2026-01", freq="M")]
BRUTO = dl.BRUTOS / "sibh_medicoes.jsonl.gz"
VERIF = dl.BRUTOS / "sibh_verificacao_lote.jsonl.gz"


def janela(mes: pd.Period) -> tuple[str, str]:
    ult = monthrange(mes.year, mes.month)[1]
    return f"{mes.year:04d}-{mes.month:02d}-01 00:00", f"{mes.year:04d}-{mes.month:02d}-{ult:02d} 23:59"


def pede(sess: requests.Session, ids: list[int], mes: pd.Period) -> dict:
    ini, fim = janela(mes)
    params = [("format", "json")] + [("station_prefix_ids[]", str(i)) for i in ids] + [
        ("start_date", ini), ("end_date", fim), ("group_type", "hour")]
    ultimo = ""
    for k in range(len(ESPERAS_ERRO) + 1):
        try:
            r = sess.get(BASE + "measurements/grouped", params=params, headers=UA, timeout=TIMEOUT)
            if r.status_code == 200:
                txt = r.text
                js = json.loads(txt)          # só para validar que é JSON
                if not isinstance(js, dict) or "json" not in js:
                    raise ValueError("resposta sem a chave json")
                return {"ids": ids, "mes": str(mes), "params": params, "hora_utc": dl.agora_utc(), "situacao": "ok",
                        "http": 200, "texto": txt}
            ultimo = f"HTTP {r.status_code}: {r.text[:200]}"
        except Exception as e:  # noqa: BLE001
            ultimo = f"{type(e).__name__}: {str(e)[:200]}"
        if k < len(ESPERAS_ERRO):
            time.sleep(ESPERAS_ERRO[k])
    return {"ids": ids, "mes": str(mes), "params": params, "hora_utc": dl.agora_utc(), "situacao": f"erro:{ultimo}",
            "http": None, "texto": None}


def registros(reg: dict) -> list[dict]:
    if reg.get("situacao") != "ok" or not reg.get("texto"):
        return []
    return list(json.loads(reg["texto"]).get("json") or [])


def chave(x: dict) -> tuple:
    return (x.get("station_prefix_id"), x.get("date"), x.get("value"), x.get("qtd_measurements"), x.get("max_value"))


def main() -> None:
    dl.inicia_log("s01")
    rel = {"inicio": dl.agora_local()}
    u = pd.read_csv(dl.D1 / "universo_sibh_62776800.csv")
    ids = [int(i) for i in u.sibh_id]
    pref = dict(zip(u.sibh_id.astype(int), u.prefixo))
    sess = requests.Session()

    # 0. metadados novos, só conferência (critério 2.1)
    pasta = dl.BRUTOS / f"meta_sibh_{pd.Timestamp.now():%Y-%m-%d}"
    pasta.mkdir(parents=True, exist_ok=True)
    try:
        r = sess.get(BASE + "station_prefixes", params={"pluviometricas": "true"}, headers=UA, timeout=TIMEOUT)
        (pasta / "station_prefixes_pluviometricas.json").write_text(r.text, encoding="utf-8")
        rel["metadados_novos"] = {"http": r.status_code, "bytes": len(r.content), "hora_utc": dl.agora_utc()}
    except Exception as e:  # noqa: BLE001
        rel["metadados_novos"] = {"erro": f"{type(e).__name__}: {str(e)[:200]}"}
    print("metadados novos:", rel["metadados_novos"])
    time.sleep(ESPERA)

    # 1. teste do pedido em lote: dois postos num pedido contra cada um sozinho (mês 2017-06)
    teste_ids = [i for i in ids if pref[i] in ("C5-011", "C5-042")]
    mes_t = pd.Period("2017-06", freq="M")
    lote = pede(sess, teste_ids, mes_t)
    sozinhos = [pede(sess, [i], mes_t) for i in teste_ids]
    gv = dl.GravadorBruto(VERIF)
    gv.grava({**lote, "papel": "teste_lote"})
    for s in sozinhos:
        gv.grava({**s, "papel": "teste_sozinho"})
    a = sorted(map(chave, registros(lote)))
    b = sorted(map(chave, [x for s in sozinhos for x in registros(s)]))
    lote_ok = (lote["situacao"] == "ok") and all(s["situacao"] == "ok" for s in sozinhos) and a == b
    rel["teste_lote"] = {"ids": teste_ids, "mes": str(mes_t), "registros_lote": len(a), "registros_sozinhos": len(b),
                         "iguais": a == b, "usa_lote": bool(lote_ok and len(a) > 0)}
    print("teste do lote:", rel["teste_lote"])
    tam = LOTE if rel["teste_lote"]["usa_lote"] else 1

    # 2. download, com retomada
    feitos = {(tuple(r["ids"]), r["mes"]) for r in dl.le_bruto(BRUTO) if r.get("situacao") == "ok"}
    lotes = [ids[k:k + tam] for k in range(0, len(ids), tam)]
    g = dl.GravadorBruto(BRUTO)
    falhas = []
    n = 0
    for passada in (1, 2):
        alvo = [(lt, m) for lt in lotes for m in MESES if (tuple(lt), str(m)) not in feitos] if passada == 1 else falhas
        falhas_novas = []
        for lt, m in alvo:
            reg = pede(sess, lt, m)
            g.grava({**reg, "passada": passada})
            n += 1
            if reg["situacao"] == "ok":
                feitos.add((tuple(lt), str(m)))
                rr = registros(reg)
                estranhos = {x.get("station_prefix_id") for x in rr} - set(lt)
                if estranhos:
                    print(f"AVISO {m} lote {lt[0]}: postos fora do pedido na resposta {sorted(estranhos)[:5]}")
            else:
                falhas_novas.append((lt, m))
                print(f"falha {m} lote {lt[0]}..: {reg['situacao'][:120]}")
            if n % 50 == 0:
                print(f"{dl.agora_local()} pedidos {n}, falhas na passada {passada}: {len(falhas_novas)}")
            time.sleep(ESPERA)
        falhas = falhas_novas
        if not falhas:
            break
    rel["pedidos_feitos_nesta_execucao"] = n
    rel["falhas_finais"] = [{"ids": lt, "mes": str(m)} for lt, m in falhas]
    rel["tamanho_do_lote"] = tam

    # 3. conferência do lote: primeiro e último mês com dado de cada posto, pedidos só para ele
    por_posto: dict[int, dict[str, list]] = {}
    for reg in dl.le_bruto(BRUTO):
        for x in registros(reg):
            por_posto.setdefault(int(x["station_prefix_id"]), {}).setdefault(reg["mes"], []).append(chave(x))
    conf = []
    if tam > 1:
        for pid, meses in sorted(por_posto.items()):
            for mm in sorted({min(meses), max(meses)}):
                s = pede(sess, [pid], pd.Period(mm, freq="M"))
                gv.grava({**s, "papel": "conferencia_lote"})
                igual = sorted(map(chave, registros(s))) == sorted(set(meses[mm]))
                conf.append({"id": pid, "prefixo": pref.get(pid), "mes": mm, "iguais": bool(igual),
                             "situacao": s["situacao"][:40]})
                time.sleep(ESPERA)
    rel["conferencia_lote"] = conf
    rel["conferencia_lote_todos_iguais"] = all(c["iguais"] for c in conf) if conf else None
    rel["postos_com_registro"] = {pref.get(pid, str(pid)): {"meses": len(m), "primeiro": min(m), "ultimo": max(m),
                                                            "registros": sum(len(v) for v in m.values())}
                                  for pid, m in sorted(por_posto.items())}
    print("postos com registro:", len(por_posto))
    for k, v in rel["postos_com_registro"].items():
        print("  ", k, v)
    print("conferência do lote, todos iguais:", rel["conferencia_lote_todos_iguais"])
    rel["sha256_bruto"] = dl.sha256(BRUTO) if BRUTO.exists() else None
    rel["fim"] = dl.agora_local()
    dl.grava_json(dl.D1 / "relatorio_s01_download.json", rel)
    print("ok", rel["fim"])


if __name__ == "__main__":
    main()
