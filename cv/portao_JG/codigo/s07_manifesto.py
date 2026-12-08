"""Passo 5: manifesto dos brutos baixados (dados/MANIFESTO_BRUTOS.csv) e das saídas (saida/MANIFESTO_SAIDA.csv).

Para cada .jsonl.gz de dados/: caminho, tamanho, sha256, endpoints, chamadas (total, ok, com erro), itens recebidos,
primeira e última janela pedida e hora da primeira e da última chamada. Sem credencial em nenhum campo.
"""

from __future__ import annotations

import hashlib

import pandas as pd

from comum import DADOS, SAIDA, configura_log, itens, le_bruto, log


def sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def janela(params: dict) -> str:
    for k in ("Data Inicial (yyyy-MM-dd)", "Data de Busca (yyyy-MM-dd)"):
        if k in params:
            return str(params[k])
    return ",".join(f"{k}={v}" for k, v in params.items())


def main() -> None:
    configura_log("s07_manifesto")
    linhas = []
    for p in sorted(DADOS.rglob("*.jsonl.gz")):
        regs = le_bruto(p)
        eps = sorted({r["endpoint"] for r in regs})
        js = [janela(r["params"]) for r in regs]
        linhas.append({"arquivo": str(p.relative_to(DADOS.parent)).replace("\\", "/"), "bytes": p.stat().st_size,
                       "sha256": sha256(p), "endpoints": ";".join(eps), "chamadas": len(regs),
                       "chamadas_ok": sum(r["situacao"] == "ok" for r in regs),
                       "chamadas_erro": sum(r["situacao"] != "ok" for r in regs),
                       "itens": sum(len(itens(r["payload"])) for r in regs if r["situacao"] == "ok"),
                       "janela_min": min(js) if js else None, "janela_max": max(js) if js else None,
                       "primeira_chamada_utc": min(r["hora_utc"] for r in regs) if regs else None,
                       "ultima_chamada_utc": max(r["hora_utc"] for r in regs) if regs else None})
    for p in sorted(list(DADOS.rglob("*.parquet")) + list(DADOS.rglob("*.json"))):
        if p.suffix == ".json" or p.suffix == ".parquet":
            linhas.append({"arquivo": str(p.relative_to(DADOS.parent)).replace("\\", "/"), "bytes": p.stat().st_size,
                           "sha256": sha256(p), "endpoints": "derivado ou documentação da API"})
    man = pd.DataFrame(linhas)
    man.to_csv(DADOS / "MANIFESTO_BRUTOS.csv", index=False, encoding="utf-8")
    sai = [{"arquivo": f"saida/{p.name}", "bytes": p.stat().st_size, "sha256": sha256(p)}
           for p in sorted(SAIDA.glob("*")) if p.name != "MANIFESTO_SAIDA.csv"]
    pd.DataFrame(sai).to_csv(SAIDA / "MANIFESTO_SAIDA.csv", index=False, encoding="utf-8")
    g = man[man.arquivo.str.endswith(".jsonl.gz")].copy()
    g["pasta"] = g.arquivo.str.split("/").str[1]
    log.info("resumo por pasta:\n%s", g.groupby("pasta")[["chamadas", "chamadas_ok", "chamadas_erro", "itens",
                                                           "bytes"]].sum().to_string())


if __name__ == "__main__":
    main()
