"""V2c_P, c00: cópia do código reaproveitado (critério 1 de ../../chuva_v2c/CRITERIOS_V2C_P.md).

    ..\\..\\..\\ambiente\\.venv\\Scripts\\python.exe -I -B c00_copia.py copiar
        1.2 cópias byte a byte (chuva_lib.py e chuva_preto.py; origem_jg/c3_lib.py);
        1.3 cópia de partida das cópias editadas (só se o destino ainda não existe; a edição vem depois, à mão);
        1.4 módulos com cópias por função (diag_lib.py, c2_lib.py, fonte_lib.py): o texto de cada função e de cada
            constante é tirado do arquivo de origem pelo ast, sem edição.
    ..\\..\\..\\ambiente\\.venv\\Scripts\\python.exe -I -B c00_copia.py registrar
        COPIA_ORIGEM.tsv (origem, SHA-256 da origem, destino, SHA-256 do destino, tipo), DIFF_<arquivo>.txt de cada
        cópia editada, conferência por AST das cópias por função e relatorio_c00_copia.json.
Os originais são só lidos.
"""
from __future__ import annotations

import ast
import difflib
import hashlib
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
AQUI = Path(__file__).resolve().parent              # .../preto_dados/codigo/v2c
COD = AQUI.parent                                   # .../preto_dados/codigo (só leitura)
NV = COD.parents[1]                                 # .../nova_versao
JG_COD = NV / "jg_dados" / "codigo"

BYTE = [(COD / "chuva_lib.py", AQUI / "chuva_lib.py"),
        (COD / "chuva_preto.py", AQUI / "chuva_preto.py"),
        (COD / "origem" / "jg_dataset_lib.py", AQUI / "origem" / "jg_dataset_lib.py"),
        (JG_COD / "v2c3" / "c3_lib.py", AQUI / "origem_jg" / "c3_lib.py")]
EDITADAS = [(COD / "chuva_comum.py", AQUI / "chuva_comum.py"),
            (COD / "v04_v1_v2_preto.py", AQUI / "w01_construcao.py"),
            (COD / "v06_aceitacao.py", AQUI / "w03_aceitacao.py"),
            (COD / "v07_conferencias.py", AQUI / "w05_conferencias.py"),
            (COD / "dataset_lib.py", AQUI / "etapa4" / "dataset_lib.py"),
            (COD / "d03_monta_dataset.py", AQUI / "etapa4" / "d03_monta_dataset.py"),
            (COD / "d04_carga_folds.py", AQUI / "etapa4" / "d04_carga_folds.py"),
            (COD / "d06_portao_dataset.py", AQUI / "etapa4" / "d06_portao_dataset.py"),
            (COD / "d07_manifesto.py", AQUI / "etapa4" / "d07_manifesto.py")]
POR_FUNCAO = {
    AQUI / "diag_lib.py": {
        "origem": JG_COD / "degrau1" / "diag_dia" / "dd01_diag_dia.py",
        "doc": ("Funções do diagnóstico do dia trocado (jg_dados/codigo/degrau1/diag_dia/dd01_diag_dia.py), copiadas sem "
                "edição\npelo c00_copia.py (critério 1.4 de ../../chuva_v2c/CRITERIOS_V2C_P.md): o texto de cada função e "
                "de cada constante saiu\ndo arquivo de origem pelo ast, e o AST foi conferido igual."),
        "imports": ["import geopandas as gpd", "import numpy as np", "import pandas as pd", "", "import chuva_lib as cl"],
        "constantes": ["KS", "MIN_DIAS", "MIN_HORAS"],
        "funcoes": ["ottobacia_do_posto", "referencias", "testa", "pesos", "peso_por_classe", "resumo"]},
    AQUI / "c2_lib.py": {
        "origem": JG_COD / "v2c" / "v2c_lib.py",
        "doc": ("Funções da C2 da V2c da JG (jg_dados/codigo/v2c/v2c_lib.py), copiadas sem edição pelo c00_copia.py "
                "(critério 1.4 de\n../../chuva_v2c/CRITERIOS_V2C_P.md): o texto de cada função saiu do arquivo de "
                "origem pelo ast, e o AST foi conferido igual."),
        "imports": ["import numpy as np", "import pandas as pd"],
        "constantes": [],
        "funcoes": ["junta_testes", "aplica_c2", "contagem_classes"]},
    AQUI / "fonte_lib.py": {
        "origem": JG_COD / "degrau1" / "deg1_lib.py",
        "doc": ("Casamento dos itens 3.2 e 3.3 do degrau 1 da JG (jg_dados/codigo/degrau1/deg1_lib.py), copiado sem "
                "edição pelo\nc00_copia.py (critério 1.4 de ../../chuva_v2c/CRITERIOS_V2C_P.md): o texto da função e "
                "das constantes saiu do arquivo\nde origem pelo ast, e o AST foi conferido igual."),
        "imports": ["import geopandas as gpd", "import numpy as np", "import pandas as pd"],
        "constantes": ["SUFIXOS_MESMO_POSTO", "RAIO_REPETE_M", "CONFLITO_KM"],
        "funcoes": ["casamento"]},
}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def nos(origem: Path) -> tuple[str, dict[str, ast.AST]]:
    txt = origem.read_text(encoding="utf-8")
    arv = ast.parse(txt)
    out = {}
    for n in arv.body:
        if isinstance(n, ast.FunctionDef):
            out[n.name] = n
        elif isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            out[n.targets[0].id] = n
    return txt, out


def gera_modulo(destino: Path, cfg: dict) -> None:
    txt, nn = nos(cfg["origem"])
    partes = ['"""' + cfg["doc"] + '\n"""', "", "from __future__ import annotations", "", *cfg["imports"], ""]
    for c in cfg["constantes"]:
        partes.append(ast.get_source_segment(txt, nn[c]))
    for f in cfg["funcoes"]:
        partes += ["", "", ast.get_source_segment(txt, nn[f])]
    destino.write_text("\n".join(partes) + "\n", encoding="utf-8")


def copiar() -> None:
    for o, d in BYTE:
        d.parent.mkdir(parents=True, exist_ok=True)
        if not d.exists():
            shutil.copyfile(o, d)
        print("byte a byte:", d.relative_to(AQUI), sha256(o) == sha256(d))
    for o, d in EDITADAS:
        d.parent.mkdir(parents=True, exist_ok=True)
        if not d.exists():
            shutil.copyfile(o, d)
            print("cópia de partida:", d.relative_to(AQUI))
        else:
            print("já existe (não sobrescrito):", d.relative_to(AQUI))
    for d, cfg in POR_FUNCAO.items():
        gera_modulo(d, cfg)
        print("por função:", d.name, cfg["funcoes"], cfg["constantes"])


def registrar() -> None:
    agora = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")
    lin = [f"# gerado em {agora} por c00_copia.py", "origem\tsha256_origem\tdestino\tsha256_destino\ttipo"]
    rel = {"hora": agora, "byte_a_byte": {}, "editadas": {}, "por_funcao": {}}
    for o, d in BYTE:
        igual = sha256(o) == sha256(d)
        rel["byte_a_byte"][d.relative_to(AQUI).as_posix()] = {"origem": str(o), "igual": igual}
        lin.append(f"{o}\t{sha256(o)}\t{d.relative_to(AQUI).as_posix()}\t{sha256(d)}\tbyte a byte ({'igual' if igual else 'DIFERENTE'})")
    for o, d in EDITADAS:
        a = o.read_text(encoding="utf-8").splitlines(keepends=True)
        b = d.read_text(encoding="utf-8").splitlines(keepends=True)
        diff = "".join(difflib.unified_diff(a, b, fromfile=str(o.relative_to(COD.parent)),
                                            tofile=str(d.relative_to(COD.parent))))
        arq = AQUI / f"DIFF_{d.relative_to(AQUI).as_posix().replace('/', '_').replace('.py', '')}.txt"
        arq.write_text(diff, encoding="utf-8")
        rel["editadas"][d.relative_to(AQUI).as_posix()] = {"origem": str(o), "diff": arq.name,
                                                          "linhas_mudadas": sum(1 for x in diff.splitlines()
                                                                                if x[:1] in "+-" and x[:3] not in ("+++", "---"))}
        lin.append(f"{o}\t{sha256(o)}\t{d.relative_to(AQUI).as_posix()}\t{sha256(d)}\teditada (diff em {arq.name})")
    for d, cfg in POR_FUNCAO.items():
        _, n_o = nos(cfg["origem"])
        _, n_d = nos(d)
        conf = {k: ast.dump(n_o[k]) == ast.dump(n_d[k]) for k in cfg["constantes"] + cfg["funcoes"]}
        rel["por_funcao"][d.name] = {"origem": str(cfg["origem"]), "ast_igual": conf, "todas_iguais": all(conf.values())}
        lin.append(f"{cfg['origem']}\t{sha256(cfg['origem'])}\t{d.name}\t{sha256(d)}\tpor função ({', '.join(cfg['constantes'] + cfg['funcoes'])}; AST {'igual' if all(conf.values()) else 'DIFERENTE'})")
    (AQUI / "COPIA_ORIGEM.tsv").write_text("\n".join(lin) + "\n", encoding="utf-8")
    (AQUI / "relatorio_c00_copia.json").write_text(json.dumps(rel, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rel, indent=1, ensure_ascii=False))
    ok = all(v["igual"] for v in rel["byte_a_byte"].values()) and all(v["todas_iguais"] for v in rel["por_funcao"].values())
    print("cópias conferidas:", ok)
    if not ok:
        raise SystemExit("PARADA: cópia diferente da origem")


if __name__ == "__main__":
    {"copiar": copiar, "registrar": registrar}[sys.argv[1]]()
