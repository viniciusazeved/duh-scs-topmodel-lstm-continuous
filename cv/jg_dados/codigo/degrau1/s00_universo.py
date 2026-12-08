"""Degrau 1, passo s00 (só metadados, antes de qualquer série do SIBH): congela a cópia do arquivo de prefixos do SIBH
de 21/11/2026 (dado não confiável, só leitura) e aplica os critérios 2 e 3 (universo e casamento com a ANA).

    ..\\..\\ambiente\\.venv\\Scripts\\python.exe -I -B s00_universo.py <prefixes_plu_all.json de 21/11/2026>
Saídas em ../../chuva/degrau1/: brutos/meta_sibh_2026-11-21/prefixes_plu_all.json (cópia byte a byte, com SHA-256),
universo_sibh_62776800.csv e relatorio_s00_universo.json.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

import deg1_lib as dl  # noqa: E402


def main() -> None:
    dl.inicia_log("s00")
    origem = Path(sys.argv[1])
    dl.META_SIBH.parent.mkdir(parents=True, exist_ok=True)
    if not dl.META_SIBH.exists():
        shutil.copyfile(origem, dl.META_SIBH)
    rel = {"inicio": dl.agora_local(), "origem": str(origem), "sha256_origem": dl.sha256(origem),
           "sha256_copia": dl.sha256(dl.META_SIBH)}
    assert rel["sha256_origem"] == rel["sha256_copia"], "cópia diferente da origem"
    rel4 = json.loads((dl.CHUVA / "relatorio_v04_v1_v2.json").read_text(encoding="utf-8"))
    rede = set(rel4["c1"]["convencionais"])
    rel["rede_ana_depois_c1"] = sorted(rede)
    u = dl.universo()
    gi = dl.inventario_ana()
    t = dl.casamento(u, gi, rede)
    t.to_csv(dl.D1 / "universo_sibh_62776800.csv", index=False, encoding="utf-8")
    pd.set_option("display.width", 260)
    pd.set_option("display.max_rows", 200)
    print(f"universo: {len(t)} postos, {int(t.dentro.sum())} dentro; inventário da ANA: {len(gi)} registros")
    print(t[["prefixo", "nome", "intervalo_min", "status", "ultima_medicao_meta", "dist_km", "classe", "coluna",
             "casados"]].to_string(index=False))
    rel["n_universo"] = int(len(t))
    rel["n_dentro"] = int(t.dentro.sum())
    rel["por_classe"] = t.classe.value_counts().to_dict()
    rel["por_intervalo"] = {str(k): int(v) for k, v in t.intervalo_min.value_counts().items()}
    com_med = t[t.ultima_medicao_meta.str[:2] == "20"]
    rel["com_ultima_medicao_nos_metadados"] = com_med[["prefixo", "classe", "coluna", "ultima_medicao_meta"]].to_dict(
        orient="records")
    rel["fim"] = dl.agora_local()
    dl.grava_json(dl.D1 / "relatorio_s00_universo.json", rel)
    print("por classe:", rel["por_classe"])
    print("com última medição nos metadados:", len(com_med))
    print(com_med[["prefixo", "nome", "classe", "coluna", "ultima_medicao_meta", "casados"]].to_string(index=False))
    print("ok", rel["fim"])


if __name__ == "__main__":
    main()
