"""V2c, passo w04: SHA-256 das três forçantes (critério 7 do `../../chuva/v2c/CRITERIOS_V2C.md`) e conferência do
formato dos dois h5 novos contra o h5 da etapa 3 (mesmos conjuntos, tipos e formas).

    ..\\..\\ambiente\\.venv\\Scripts\\python.exe -I -B w04_hashes.py
Saídas em ../../chuva/v2c/: SHA256_FORCANTES.txt e relatorio_w04_hashes.json.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import h5py  # noqa: E402

import v2c_lib as vl  # noqa: E402

F = {"V2c (principal)": vl.V2C / "chuva_v2c_62776800.h5",
     "s1 (V2 da etapa 3, sem copia)": vl.CHUVA / "chuva_v2_62776800.h5",
     "s2 (V2c sem os quatro postos do sul no volume)": vl.V2C / "chuva_v2c_s2_62776800.h5"}


def estrutura(p: Path) -> dict:
    out = {}
    with h5py.File(p, "r") as f:
        f.visititems(lambda n, o: out.__setitem__(n, (str(o.dtype), tuple(o.shape))) if isinstance(o, h5py.Dataset) else None)
    return out


def main() -> None:
    vl.inicia_log("w04")
    rel = {"inicio": vl.agora_local(), "criterios_sha256": vl.sha_criterios()}
    h = {k: vl.sha256(p) for k, p in F.items()}
    man = {}
    for linha in (vl.CHUVA / "MANIFESTO.tsv").read_text(encoding="utf-8").splitlines():
        partes = linha.split("\t")
        if len(partes) >= 3:
            man[partes[0]] = partes[-1]
    s1_man = next((v for k, v in man.items() if k.endswith("chuva_v2_62776800.h5") and "/" not in k), None)
    rel["sha256"] = h
    rel["s1_confere_com_manifesto_da_etapa3"] = bool(s1_man == h["s1 (V2 da etapa 3, sem copia)"])
    e3 = estrutura(F["s1 (V2 da etapa 3, sem copia)"])
    rel["formato_igual_ao_da_etapa3"] = {k: bool(estrutura(p) == e3) for k, p in F.items()}
    print(h)
    print("s1 confere com o MANIFESTO da etapa 3:", rel["s1_confere_com_manifesto_da_etapa3"], s1_man)
    print("formato:", rel["formato_igual_ao_da_etapa3"])
    linhas = [f"# SHA-256 das tres forcantes da JG, gravado em {vl.agora_local()} pelo w04_hashes.py, antes de qualquer run",
              f"# regra: {vl.REGRA} (texto original {vl.REGRA_SHA_ORIGINAL}; com a emenda {vl.REGRA_SHA_COMPLETO})",
              f"# criterios: {vl.CRIT} ({vl.sha_criterios()})"]
    for k, p in F.items():
        linhas.append(f"{h[k]}  {p}  {k}")
    (vl.V2C / "SHA256_FORCANTES.txt").write_text("\n".join(linhas) + "\n", encoding="utf-8")
    rel["fim"] = vl.agora_local()
    vl.grava_json(vl.V2C / "relatorio_w04_hashes.json", rel)
    print("ok", rel["fim"])


if __name__ == "__main__":
    main()
