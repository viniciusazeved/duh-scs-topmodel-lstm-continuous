"""V2c, passo w06: h5 base e 7 folds da JG com a V2c (../../dataset_v2c/) e com a s2 (../../dataset_s2/), pelo código
da etapa 4 copiado em etapa4/ (critério 8.3 do `../../chuva/v2c/CRITERIOS_V2C.md`): d03, d06, d04 e d07, em série.
Os três atributos descritivos do d03 (precip_fonte, versao, pendencias) saem do relatorio_w03_aceitacao.json.

    ..\\..\\ambiente\\.venv\\Scripts\\python.exe -I -B w06_folds.py

Cópia para a V2c3 (item 7 do ../../chuva/v2c3/CRITERIOS_V2C3.md): os alvos são a V2c3 (../../dataset_v2c3/) e a s2 da
V2c3 (../../dataset_s2c3/); as descrições saem do relatorio_w03_aceitacao.json da V2c3; os logs levam _v2c3 e _s2c3.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import v2c_lib as vl  # noqa: E402

E4 = vl.V2C_COD / "etapa4"
PY = vl.NV / "ambiente" / ".venv" / "Scripts" / "python.exe"


def texto_falhas(fl: list[dict]) -> str:
    partes = []
    for t in ("A1", "A2", "A3", "A4", "3.7"):
        x = [f"{r['quando']} {r['valor']}" for r in fl if r["teste"] == t]
        if x:
            partes.append(f"{t} ({'; '.join(x)})")
    nd = sum(1 for r in fl if r["teste"] == "teste do dia")
    if nd:
        partes.append(f"teste do dia ({nd} posto-anos deslocados em um dos dois testes)")
    return ", ".join(partes) if partes else "nenhuma"


def main() -> None:
    vl.inicia_log("w06")
    w3 = json.loads((vl.V2C3 / "relatorio_w03_aceitacao.json").read_text(encoding="utf-8"))
    pend_resto = ("TWI do Preto (d2082522 ou rasters do CABra-H, etapa 1); cauda do Tc da JG (etapa 1); fuso da vazao do "
                  "Preto no P1 (hora local com rotulo de UTC, etapa 4)")
    sus = w3.get("sustentacao_anos_acima_do_limite_v2c3", [])
    sus_txt = ("; sustentacao (emenda das 03:28): anos acima de 0,102: " + ", ".join(str(a) for a in sus)
               if sus else "; sustentacao (emenda das 03:28): nenhum ano acima de 0,102")
    desc = {
        "v2c3": {"versao": "jg-v2c3-2026-11-22",
                 "precip_fonte": ("V2c3 da JG (telemqc-jg-v2c3-2026-11-22): regra de fonte (SP Aguas com copia no SIBH "
                                  "lido do SIBH; copia da ANA fora), C2 e C3 (REGRA_FONTE_E_C2_CHUVA.md de 22/11/2026, "
                                  "emenda das 04:11); volume diario da rede convencional (IDW p=2), padrao horario da V1 "
                                  "(telem QC), IMERG ou uniforme. Falhas na aceitacao de 2016 a 2023: "
                                  + texto_falhas(w3["falhas_v2c3"]) + sus_txt + "; aceitar as falhas e decisao do "
                                  "Vinicius; forcante principal da regra (s1 e s2 sao sensibilidades)"),
                 "pendencias": "chuva V2c3 com falhas listadas e decisao do Vinicius pendente; " + pend_resto},
        "s2c3": {"versao": "jg-v2c3-s2-2026-11-22",
                 "precip_fonte": ("s2 da JG sobre a V2c3 (telemqc-jg-v2c3-s2-2026-11-22): a V2c3 sem os postos 02247196, "
                                  "02247182, 02247198 e 02247197 so no volume diario (QC, V1, C2 e C3 iguais aos da "
                                  "V2c3); sensibilidade com retreino do item 5 da regra, nunca principal; dias com menos "
                                  "de 3 convencionais ficam NaN (2024 e 2025); aceitacao so como informacao: "
                                  + texto_falhas(w3["falhas_s2c3_so_informacao"])),
                 "pendencias": "s2 e sensibilidade; NaN da chuva em 2024 e 2025 (fora da vazao); " + pend_resto},
    }
    alvo = {"v2c3": (vl.V2C3 / "chuva_v2c3_62776800.h5", vl.JG / "dataset_v2c3"),
            "s2c3": (vl.V2C3 / "chuva_v2c3_s2_62776800.h5", vl.JG / "dataset_s2c3")}
    rel = {"inicio": vl.agora_local(), "descricoes": desc, "execucoes": []}
    for nome, (h5, saida) in alvo.items():
        saida.mkdir(parents=True, exist_ok=True)
        dj = vl.V2C_COD / "etapa4" / f"descricao_{nome}.json"
        dj.write_text(json.dumps(desc[nome], indent=1, ensure_ascii=False), encoding="utf-8")
        for script, extra in (("d03_monta_dataset.py", ["--chuva", str(h5), "--saida", str(saida), "--descricao", str(dj)]),
                              ("d06_portao_dataset.py", ["--chuva", str(h5), "--saida", str(saida)]),
                              ("d04_carga_folds.py", ["--saida", str(saida)])):
            cmd = [str(PY), "-I", "-B", str(E4 / script), *extra, "--log", f"_{nome}"]
            print(">>", nome, script, vl.agora_local())
            r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
            print(r.stdout[-3000:])
            if r.stderr.strip():
                print("stderr:", r.stderr[-2000:])
            rel["execucoes"].append({"alvo": nome, "script": script, "retorno": r.returncode, "fim": vl.agora_local()})
            if r.returncode != 0:
                vl.grava_json(vl.V2C_COD / "relatorio_w06_folds.json", rel)
                raise SystemExit(f"PARADA: {script} falhou em {nome}")
    rel["fim"] = vl.agora_local()
    vl.grava_json(vl.V2C_COD / "relatorio_w06_folds.json", rel)
    print("ok", rel["fim"])


if __name__ == "__main__":
    main()
