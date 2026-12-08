"""Etapa 3 do Preto, passo 0 (critérios 0.1 a 0.4 do chuva/CRITERIOS_ETAPA3.md).

(1) 0.3: copia, sem editar, para codigo/origem/ o código de referência da chuva V2 (tese e P1; as mesmas origens e os
    mesmos nomes da etapa 3 da JG) e os scripts da etapa 3 da JG que esta etapa replica (prefixo jg_), com o SHA-256 da
    origem e da cópia; nas fontes da tese e do P1, confere o SHA-256 da origem contra o registrado em
    jg_dados/codigo/origem/ORIGEM.md. Copia o cliente da ANA do jg_dados/codigo/vendor/cabra_h para codigo/vendor/,
    conferindo cada arquivo contra o SHA-256 da cópia registrado na JG.
(2) 0.1: codigo/chuva_lib.py = cópia byte a byte da jg_dados/codigo/chuva_lib.py.
(3) 0.2: gera codigo/chuva_comum.py a partir da jg_dados/codigo/chuva_comum.py trocando só a docstring e o bloco de
    constantes de caminho, e confere por AST que o resto do módulo é igual ao da JG.
(4) 0.4: SHA-256 das entradas da tese contra jg_dados/chuva/relatorio_v03_reproducao_preto.json.
Grava codigo/origem/ORIGEM_ETAPA3.md (ORIGEM.md e ORIGEM_ETAPA2.md ficam como estão) e chuva/relatorio_c03_entradas.json.
Os originais ficam intocados (só leitura).

    ..\\..\\ambiente\\.venv\\Scripts\\python.exe -I -B c03_copiar_origem_etapa3.py
"""
import ast
import difflib
import hashlib
import json
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
AQUI = Path(__file__).resolve().parent
DEST = AQUI / "origem"
PRETO = AQUI.parent
CHUVA = PRETO / "chuva"
JG_COD = Path(r"D:\Artigo_JOH\artigo_simulacao\nova_versao\jg_dados\codigo")
JG_ORIGEM_MD = JG_COD / "origem" / "ORIGEM.md"
JG_V03 = JG_COD.parent / "chuva" / "relatorio_v03_reproducao_preto.json"
TESE_QC = Path(r"D:\Tese\experimentos\chuva_qc")
PORTAO_COD = Path(r"D:\Artigo_JOH\artigo_simulacao\revisao_joh\rodada1_2026-11-17\portao_JG\codigo")

FONTES_REF = [
    ("27_idw_telem.py", "IDW dinamico por hora da V1 (tese, conferido contra o h5 do P1)",
     r"D:\Tese\experimentos\chuva_qc\scripts\idw_telem.py"),
    ("28_qc_postos.py", "QC por regra R0 a R4 (tese)", r"D:\Tese\experimentos\chuva_qc\scripts\qc_postos.py"),
    ("29_aceitacao.py", "Aceitacao A1 a A4 da V2 (tese)", r"D:\Tese\experimentos\chuva_qc\scripts\aceitacao.py"),
    ("30_coletar_telem.py", "Coleta da telemetria horaria do P1 (cliente async, soma por hora)",
     r"D:\TTD_SCS_LSTM\big_ablacao\scripts\coletar_telem.py"),
    ("31_screening_telem.py", "Triagem dos postos com chuva telemetrica no P1 (base da triagem de 2020)",
     r"D:\TTD_SCS_LSTM\big_ablacao\scripts\screening_telem.py"),
    ("32_coletar_postos.py", "Coleta dos convencionais do P1 (universo de 20 km e serie diaria)",
     r"D:\TTD_SCS_LSTM\big_ablacao\scripts\coletar_postos.py"),
    ("33_montar_dataset_mswep_area.py", "MSWEP por area no P1 (celulas de 0,1 grau x ottobacias)",
     r"D:\TTD_SCS_LSTM\big_ablacao\scripts\montar_dataset_mswep_area.py"),
    ("34_gee_series.py", "Series do GEE na bacia do Preto (CHIRPS e ERA5-Land) da tese",
     r"D:\Tese\experimentos\chuva_qc\diagnostico_2026-10-05\fonte\gee_series.py"),
    ("36_client_legacy.py", "Cliente legado do CaBRA_H (ordem bruto e consistido do P1)",
     r"<CABRA_H_ROOT>\src\cabra_h\ana\client_legacy.py"),
    ("42_01_vazao_eda.py", "Vazao horaria do P1 (resample('h').mean() do CSV de 15 min)",
     r"D:\Artigo_JOH\repo_paper1_continuous\scripts\data_prep\notebooks\01_vazao_eda.py"),
    ("44_s04b_chuva_convencional.py", "Download dos convencionais do portao (HidroSerieChuva, uma janela por pedido)",
     str(PORTAO_COD / "s04b_chuva_convencional.py")),
]
FONTES_JG = [
    ("jg_chuva_lib.py", "JG etapa 3: biblioteca da V1 e da V2 (copiada byte a byte como chuva_lib.py)", "chuva_lib.py"),
    ("jg_chuva_comum.py", "JG etapa 3: utilidades (base da chuva_comum.py do Preto)", "chuva_comum.py"),
    ("jg_c03_copiar_origem_etapa3.py", "JG etapa 3: copia do codigo de referencia (base deste c03)", "c03_copiar_origem_etapa3.py"),
    ("jg_v01_telemetria.py", "JG etapa 3: triagem e download da telemetria (base do v01)", "v01_telemetria.py"),
    ("jg_v02_convencionais.py", "JG etapa 3: regra do P1 nos convencionais do REST (base do v02)", "v02_convencionais.py"),
    ("jg_v03_reproduz_preto.py", "JG etapa 3: portao 4.7 no Preto (base do v03)", "v03_reproduz_preto.py"),
    ("jg_v04_v1_v2_jg.py", "JG etapa 3: QC, V1, V2 e h5 (base do v04)", "v04_v1_v2_jg.py"),
    ("jg_v05_grades_gee.py", "JG etapa 3: CHIRPS e ERA5-Land no GEE (base do v05)", "v05_grades_gee.py"),
    ("jg_v05b_mswep.py", "JG etapa 3: MSWEP local na bacia (base do v05b)", "v05b_mswep.py"),
    ("jg_v06_aceitacao.py", "JG etapa 3: aceitacao A1 a A4 (base do v06)", "v06_aceitacao.py"),
    ("jg_v08_relatorio.py", "JG etapa 3: relatorio da aceitacao (base do v07)", "v08_relatorio.py"),
    ("jg_v09_manifesto.py", "JG etapa 3: manifesto (base do v08)", "v09_manifesto.py"),
    ("jg_dataset_lib.py", "JG etapa 4: vazao_horaria_bruta (vazao do A4, convencao utc)", "dataset_lib.py"),
    ("jg_ec11_convencao_mesmo_codigo_preto.py", "JG etapa 3: C1 nos pares de mesmo codigo do Preto",
     r"explora_chuva\ec11_convencao_mesmo_codigo_preto.py"),
]
VENDOR_ARQS = ["__init__.py", "logging.py", r"ana\__init__.py", r"ana\client_legacy.py", r"ana\client_rest_async.py",
               r"ana\client_rest.py", r"ana\models.py", r"ana\settings.py"]


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


agora = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")
rel = {"inicio": agora}
falhas = []

# ------------------------------------------------------------------------------------------- 0.3, fontes
texto_jg = JG_ORIGEM_MD.read_text(encoding="utf-8")
reg_jg: dict[str, str] = {}
for ln in texto_jg.splitlines():
    m = re.match(r"\| `([^`]+)` \| [^|]+ \| `([^`]+)` \| `([0-9a-f]{64})` \|", ln)
    if m:
        reg_jg[m.group(2)] = m.group(3)
linhas = [
    "# Código de origem copiado sem edição (etapa 3 do Preto)",
    "",
    f"Cópias feitas em {agora} por `c03_copiar_origem_etapa3.py`. Nenhum original foi alterado. A última coluna "
    "compara o SHA-256 da origem com o registrado em `jg_dados/codigo/origem/ORIGEM.md` (seções das etapas 3 e 4 da "
    "JG), quando a JG copiou a mesma fonte. O `ORIGEM.md` (etapa 1) e o `ORIGEM_ETAPA2.md` desta pasta ficam como estão.",
    "",
    "| Cópia | Papel | Origem | SHA-256 da origem | Cópia igual | SHA-256 igual ao registrado na JG |",
    "|---|---|---|---|---|---|",
]
rel["fontes"] = []
for nome, papel, src in FONTES_REF + [(n, p, str(JG_COD / s)) for n, p, s in FONTES_JG]:
    s = Path(src)
    d = DEST / nome
    shutil.copy2(s, d)
    hs, hd = sha(s), sha(d)
    rj = reg_jg.get(str(s))
    cmp_jg = "sem registro" if rj is None else ("sim" if rj == hs else "NÃO")
    obrigatorio = nome[:2].isdigit() and not nome.startswith("44_")
    if hs != hd or cmp_jg == "NÃO" or (obrigatorio and rj is None):
        falhas.append(nome)
    linhas.append(f"| `{nome}` | {papel} | `{s}` | `{hs}` | {'sim' if hs == hd else 'NÃO'} | {cmp_jg} |")
    rel["fontes"].append({"copia": nome, "origem": str(s), "sha256": hs, "copia_igual": hs == hd, "registro_jg": cmp_jg})
    print(nome, hs[:12], "cópia igual:", hs == hd, "JG:", cmp_jg)

# ------------------------------------------------------------------------------------------- 0.3, cliente da ANA
reg_vendor: dict[str, str] = {}
# só a tabela do cliente da ANA da etapa 3 da JG (a da etapa 4, do pacote do P1, também tem um `__init__.py`)
trecho = texto_jg.split("Cliente da ANA (`../vendor/cabra_h`", 1)[1].split("\n## ", 1)[0]
for ln in trecho.splitlines():
    m = re.match(r"\| `([^`]+)` \| `([0-9a-f]{64})` \| `([0-9a-f]{64})` \| ", ln)
    if m and m.group(1) in VENDOR_ARQS:
        reg_vendor[m.group(1)] = m.group(3)          # SHA-256 da cópia da JG
linhas += ["", "Cliente da ANA (`../vendor/cabra_h`, copiado de `jg_dados/codigo/vendor/cabra_h`; credencial lida em "
           "tempo de execução do `.env` original do CaBRA_H, sem cópia). A JG registrou, para cada arquivo, o SHA-256 "
           "do original no G: e o da cópia dela (o `settings.py` dela difere do original só numa linha de docstring).", "",
           "| Arquivo | SHA-256 da cópia da JG (registro) | SHA-256 desta cópia | Igual ao registro |", "|---|---|---|---|"]
rel["vendor"] = []
for r in VENDOR_ARQS:
    o = JG_COD / "vendor" / "cabra_h" / r
    d = AQUI / "vendor" / "cabra_h" / r
    d.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(o, d)
    hd = sha(d)
    ok = reg_vendor.get(r) == hd
    if not ok:
        falhas.append("vendor/" + r)
    linhas.append(f"| `{r}` | `{reg_vendor.get(r)}` | `{hd}` | {'sim' if ok else 'NÃO'} |")
    rel["vendor"].append({"arquivo": r, "sha256": hd, "igual_ao_registro_jg": ok})
    print("vendor", r, hd[:12], ok)

# ------------------------------------------------------------------------------------------- 0.1, chuva_lib.py
src_lib = JG_COD / "chuva_lib.py"
dst_lib = AQUI / "chuva_lib.py"
shutil.copy2(src_lib, dst_lib)
lib_igual = sha(src_lib) == sha(dst_lib)
if not lib_igual:
    falhas.append("chuva_lib.py")
rel["chuva_lib"] = {"origem": str(src_lib), "sha256_origem": sha(src_lib), "sha256_copia": sha(dst_lib),
                    "igual": lib_igual}
print("chuva_lib.py igual à da JG:", lib_igual, sha(dst_lib)[:12])

# ------------------------------------------------------------------------------------------- 0.2, chuva_comum.py
src_c = JG_COD / "chuva_comum.py"
txt = src_c.read_text(encoding="utf-8")
mod = ast.parse(txt)
doc_no = mod.body[0]
assert isinstance(doc_no, ast.Expr) and isinstance(doc_no.value, ast.Constant), "docstring da JG não encontrada"
doc_jg = "\n".join(txt.splitlines()[: doc_no.end_lineno])
doc_preto = '''"""Utilidades da etapa 3 do Preto (chuva V2 do 58585000): caminhos, cliente da ANA, gravação de brutos, log e hash.

Cópia da jg_dados/codigo/chuva_comum.py (etapa 3 da JG) em que só mudam esta docstring e o bloco de constantes de
caminho (a bacia, sem o portão da JG, mais o endpoint dos convencionais); o resto do módulo é igual ao da JG, conferido
por AST no c03_copiar_origem_etapa3.py.

O cliente da ANA é a cópia do CaBRA_H em `vendor/` (ver `origem/ORIGEM_ETAPA3.md`), o mesmo código que baixou a
telemetria do P1. A credencial é lida em tempo de execução do `.env` original do CaBRA_H, sem cópia, impressão ou
gravação do valor.
"""'''
const_jg = '''COD = Path(__file__).resolve().parent
JG = COD.parent                                   # .../nova_versao/jg_dados
NV = JG.parent                                    # .../nova_versao
CHUVA = JG / "chuva"
BRUTOS = CHUVA / "brutos"
INTER = CHUVA / "_intermediarios"
ESTATICOS = JG / "estaticos"
FORCANTES = JG / "forcantes"
PORTAO = Path(r"D:\\Artigo_JOH\\artigo_simulacao\\revisao_joh\\rodada1_2026-11-17\\portao_JG")
ENV_CRED = Path(r"<CABRA_H_ROOT>\\.env")
TESE_QC = Path(r"D:\\Tese\\experimentos\\chuva_qc")
EP_TELEM_V2 = "/HidroinfoanaSerieTelemetricaAdotada/v2"'''
const_preto = '''COD = Path(__file__).resolve().parent
PRETO = COD.parent                                # .../nova_versao/preto_dados
NV = PRETO.parent                                 # .../nova_versao
CHUVA = PRETO / "chuva"
BRUTOS = CHUVA / "brutos"
INTER = CHUVA / "_intermediarios"
ESTATICOS = PRETO / "estaticos"
FORCANTES = PRETO / "forcantes"
JG_DADOS = NV / "jg_dados"                        # só leitura (registros e h5 da JG)
ENV_CRED = Path(r"<CABRA_H_ROOT>\\.env")
TESE_QC = Path(r"D:\\Tese\\experimentos\\chuva_qc")
EP_TELEM_V2 = "/HidroinfoanaSerieTelemetricaAdotada/v2"
EP_CHUVA = "/HidroSerieChuva/v1"'''
assert txt.count(doc_jg) == 1, "docstring da JG não encontrada no texto"
assert txt.count(const_jg) == 1, "bloco de constantes da JG não encontrado"
novo = txt.replace(doc_jg, doc_preto, 1).replace(const_jg, const_preto, 1)
dst_c = AQUI / "chuva_comum.py"
dst_c.write_text(novo, encoding="utf-8", newline="")
TROCADAS = {"JG", "PRETO", "NV", "CHUVA", "ESTATICOS", "FORCANTES", "PORTAO", "JG_DADOS", "EP_CHUVA"}


def corpo(t: str) -> list[str]:
    out = []
    for i, n in enumerate(ast.parse(t).body):
        if i == 0 and isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str):
            continue
        if isinstance(n, ast.Assign) and all(isinstance(a, ast.Name) and a.id in TROCADAS for a in n.targets):
            continue
        out.append(ast.dump(n, include_attributes=False))
    return out


a_jg, a_pr = corpo(txt), corpo(novo)
iguais_ast = a_jg == a_pr
funcs_jg = sorted(n.name for n in ast.parse(txt).body if isinstance(n, (ast.FunctionDef, ast.ClassDef)))
funcs_pr = sorted(n.name for n in ast.parse(novo).body if isinstance(n, (ast.FunctionDef, ast.ClassDef)))
diff = list(difflib.unified_diff(txt.splitlines(), novo.splitlines(), "jg_dados/codigo/chuva_comum.py",
                                 "preto_dados/codigo/chuva_comum.py", lineterm="", n=0))
print("chuva_comum.py: AST igual fora da docstring e das constantes:", iguais_ast, "| funções e classes:", len(funcs_pr),
      funcs_jg == funcs_pr)
if not iguais_ast or funcs_jg != funcs_pr:
    falhas.append("chuva_comum.py (AST)")
rel["chuva_comum"] = {"origem": str(src_c), "sha256_origem": sha(src_c), "sha256_gerada": sha(dst_c),
                      "comandos_comparados": len(a_pr), "ast_igual": iguais_ast, "funcoes_e_classes": funcs_pr,
                      "mesmas_funcoes": funcs_jg == funcs_pr}
linhas += [
    "",
    "## Bibliotecas (critérios 0.1 e 0.2)",
    "",
    f"- `../chuva_lib.py`: cópia byte a byte de `{src_lib}`; SHA-256 da origem `{sha(src_lib)}`, da cópia "
    f"`{sha(dst_lib)}`; iguais: {'sim' if lib_igual else 'NÃO'}.",
    f"- `../chuva_comum.py`: gerada a partir de `{src_c}` (SHA-256 `{sha(src_c)}`), trocando só a docstring e o bloco de "
    f"constantes de caminho. SHA-256 da gerada: `{sha(dst_c)}`. Conferência por AST: os {len(a_pr)} comandos de nível "
    f"de módulo restantes (importações, `os.environ`, `sys.path`, as {len(funcs_pr)} funções e classes e as constantes "
    "não trocadas `COD`, `BRUTOS`, `INTER`, `ENV_CRED`, `TESE_QC` e `EP_TELEM_V2`) são iguais aos da JG: "
    f"{'sim' if iguais_ast else 'NÃO'}; mesmas funções e classes: {'sim' if funcs_jg == funcs_pr else 'NÃO'}.",
    "",
    "Diff completo da `chuva_comum.py` (só linhas trocadas):",
    "",
    "```diff",
    *diff,
    "```",
]
(DEST / "ORIGEM_ETAPA3.md").write_text("\n".join(linhas) + "\n", encoding="utf-8")

# ------------------------------------------------------------------------------------------- 0.4, entradas da tese
reg_v03 = json.loads(JG_V03.read_text(encoding="utf-8"))["sha256_entradas"]
rel["entradas_tese"] = {}
for relp, h in reg_v03.items():
    p = TESE_QC / relp
    s = sha(p)
    rel["entradas_tese"][relp] = {"sha256": s, "igual_ao_v03_da_jg": s == h}
    if s != h:
        falhas.append(relp)
    print(relp, s[:12], s == h)
for relp in (r"dados_origem\postos_md\screening_telem.parquet",):
    rel["entradas_tese"][relp] = {"sha256": sha(TESE_QC / relp), "igual_ao_v03_da_jg": "sem registro no v03"}
manif = {}
for ln in (TESE_QC / "dados_origem" / "MANIFESTO_ORIGEM.tsv").read_text(encoding="utf-8", errors="replace").splitlines():
    p = ln.split("\t")
    if len(p) == 3 and len(p[2]) == 64:
        manif[p[0]] = p[2]
s_scr = rel["entradas_tese"][r"dados_origem\postos_md\screening_telem.parquet"]["sha256"]
rel["entradas_tese"][r"dados_origem\postos_md\screening_telem.parquet"]["igual_ao_MANIFESTO_ORIGEM_da_tese"] = \
    s_scr == manif.get("postos_md/screening_telem.parquet")
s_copia = sha(PRETO / "dataset_58585000_telemqc.h5")
rel["entradas_tese"]["preto_dados/dataset_58585000_telemqc.h5"] = {
    "sha256": s_copia, "igual_ao_da_tese": s_copia == reg_v03[r"saida\dataset_58585000_telemqc.h5"]}
rel["falhas"] = falhas
rel["passa"] = not falhas
rel["fim"] = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")
CHUVA.mkdir(parents=True, exist_ok=True)
(CHUVA / "relatorio_c03_entradas.json").write_text(json.dumps(rel, indent=1, ensure_ascii=False), encoding="utf-8")
print("falhas:", falhas if falhas else "nenhuma")
print("ok")
