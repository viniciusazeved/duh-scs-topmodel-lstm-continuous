"""Etapa 2 do Preto, passo 0 (criterios 0a a 0c do forcantes/CRITERIOS_ETAPA2.md).

(1) 0a: copia, sem editar, para codigo/origem/ o codigo do P1 usado ou replicado nas forcantes (as mesmas origens da
    etapa 2 da JG, com os mesmos nomes, porque a biblioteca carrega 22_ e 23_ pelo nome) e os scripts da etapa 2 da
    JG que esta etapa replica (prefixo jg_), com o SHA-256 da origem e da copia; nas fontes do P1, confere o SHA-256
    da origem contra o registrado em jg_dados/codigo/origem/ORIGEM.md.
(2) 0b: gera codigo/forcantes_lib.py a partir da jg_dados/codigo/forcantes_lib.py trocando so a docstring e o bloco
    de constantes, e confere por AST que todo o resto do modulo e igual ao da JG.
(3) 0c: SHA-256 dos arquivos lidos sem editar contra os registros (etapa 2 da JG e MANIFESTO da etapa 1 do Preto).
Grava codigo/origem/ORIGEM_ETAPA2.md (o ORIGEM.md da etapa 1 fica como esta) e forcantes/relatorio_c02_entradas.json.
Os originais ficam intocados (so leitura)."""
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
FORC = PRETO / "forcantes"
JG_COD = Path(r"D:\Artigo_JOH\artigo_simulacao\nova_versao\jg_dados\codigo")
JG_ORIGEM_MD = JG_COD / "origem" / "ORIGEM.md"
JG_F02C = JG_COD.parent / "forcantes" / "relatorio_f02c_proveniencia_p1.json"
MANIF_E1 = PRETO / "estaticos" / "MANIFESTO.tsv"

FONTES_P1 = [
    ("22_calcular_pet_otto.py", "PET Hargreaves-Samani por ottobacia do P1 (gerou o pet do h5); ra_mm e norm_cod carregadas pela biblioteca",
     r"D:\TTD_SCS_LSTM\big_ablacao\scripts\calcular_pet_otto.py"),
    ("23_exportar_precip_gee.py", "Extracao GEE por ottobacia do P1: build_fc carregada pela biblioteca",
     r"D:\TTD_SCS_LSTM\encruzilhada\scripts\exportar_precip_gee.py"),
    ("24_consolidar_precip_area_md.py", "IMERG por area (escala 1000 m) com reserva no centroide (h5 do IMERG da V2)",
     r"D:\TTD_SCS_LSTM\big_ablacao\scripts\consolidar_precip_area_md.py"),
    ("25_montar_dataset_precip.py", "Agregacao 30 min para 1 h do IMERG (versao do centroide)",
     r"D:\TTD_SCS_LSTM\big_ablacao\scripts\montar_dataset_precip.py"),
    ("26_constroi_forcante.py", "Uso do IMERG como padrao horario de reserva na V2",
     r"D:\Tese\experimentos\chuva_qc\scripts\constroi_forcante.py"),
]
FONTES_JG = [
    ("jg_forcantes_lib.py", "JG etapa 2: biblioteca (base da forcantes_lib.py do Preto)", "forcantes_lib.py"),
    ("jg_c02_copiar_origem_etapa2.py", "JG etapa 2: copia do codigo do P1 (base deste c02)", "c02_copiar_origem_etapa2.py"),
    ("jg_f01_reproduz_pet_preto.py", "JG etapa 2: E1a (base do G1 do f02)", "f01_reproduz_pet_preto.py"),
    ("jg_f02_reproduz_gee_preto.py", "JG etapa 2: E1b e E1c (base do f01 e do G2 do f02)", "f02_reproduz_gee_preto.py"),
    ("jg_f02b_e1c_versoes.py", "JG etapa 2: E1c nas imagens que o GEE nao trocou (base do G2 e do G3 do f02)", "f02b_e1c_versoes.py"),
    ("jg_f02c_proveniencia_p1.py", "JG etapa 2: SHA-256 dos arquivos do P1 lidos (base do 0c)", "f02c_proveniencia_p1.py"),
    ("jg_f03_extrai_jg.py", "JG etapa 2: extracao da JG (base do f03)", "f03_extrai_jg.py"),
    ("jg_f04_etp_jg.py", "JG etapa 2: ETP da JG (base do f04)", "f04_etp_jg.py"),
    ("jg_f05_imerg_jg.py", "JG etapa 2: IMERG da JG (base do f05)", "f05_imerg_jg.py"),
    ("jg_f06_monta_forcantes.py", "JG etapa 2: montagem do h5 (base do f06)", "f06_monta_forcantes.py"),
]


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


agora = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")
rel = {"inicio": agora}
falhas = []

# ------------------------------------------------------------------------------------------- 0a
reg_jg: dict[str, str] = {}
for ln in JG_ORIGEM_MD.read_text(encoding="utf-8").splitlines():
    m = re.match(r"\| `([^`]+)` \| [^|]+ \| `([^`]+)` \| `([0-9a-f]{64})` \|", ln)
    if m:
        reg_jg[m.group(2)] = m.group(3)
linhas = [
    "# Código de origem copiado sem edição (etapa 2 do Preto)",
    "",
    f"Cópias feitas em {agora} por `c02_copiar_origem_etapa2.py`. Nenhum original foi alterado. A última coluna "
    "compara o SHA-256 da origem com o registrado em `jg_dados/codigo/origem/ORIGEM.md` (seção da etapa 2 da JG), "
    "quando a JG copiou a mesma fonte. O `ORIGEM.md` desta pasta (etapa 1) fica como está.",
    "",
    "| Cópia | Papel | Origem | SHA-256 da origem | Cópia igual | SHA-256 igual ao registrado na JG |",
    "|---|---|---|---|---|---|",
]
rel["0a"] = []
for nome, papel, src in FONTES_P1 + [(n, p, str(JG_COD / s)) for n, p, s in FONTES_JG]:
    s = Path(src)
    d = DEST / nome
    shutil.copy2(s, d)
    hs, hd = sha(s), sha(d)
    rj = reg_jg.get(str(s))
    cmp_jg = "sem registro" if rj is None else ("sim" if rj == hs else "NÃO")
    if hs != hd or cmp_jg == "NÃO" or (nome[:2].isdigit() and rj is None):
        falhas.append(nome)
    linhas.append(f"| `{nome}` | {papel} | `{s}` | `{hs}` | {'sim' if hs == hd else 'NÃO'} | {cmp_jg} |")
    rel["0a"].append({"copia": nome, "origem": str(s), "sha256": hs, "copia_igual": hs == hd, "registro_jg": cmp_jg})
    print(nome, hs[:12], "copia igual:", hs == hd, "JG:", cmp_jg)

# ------------------------------------------------------------------------------------------- 0b
src_lib = JG_COD / "forcantes_lib.py"
txt = src_lib.read_text(encoding="utf-8")
mod = ast.parse(txt)
doc_no = mod.body[0]
assert isinstance(doc_no, ast.Expr) and isinstance(doc_no.value, ast.Constant), "docstring da JG nao encontrada"
doc_jg = "\n".join(txt.splitlines()[: doc_no.end_lineno])
corpo_doc_jg = ast.get_docstring(mod, clean=False)
doc_preto = '"""' + (
    "Funcoes comuns da etapa 2 do Preto (ETP e IMERG do 58585000), no metodo do P1.\n"
    "\n"
    "Copia da jg_dados/codigo/forcantes_lib.py (etapa 2 da JG) em que so mudam esta docstring e o bloco de constantes\n"
    "(caminhos da bacia); o resto do modulo e igual ao da JG, conferido por AST no c02_copiar_origem_etapa2.py. Nesta\n"
    "copia, ordem_jg() e areas_jg() leem H5_EST, que aqui e o estaticos_58585000.h5 (182 unidades da etapa 1), e\n"
    "GPKG_PRETO continua sendo o gpkg das 245 pecas do P1 (portoes G1 e G2).\n"
    "\n"
) + corpo_doc_jg.split("\n\n", 1)[1].replace("(ver ORIGEM.md, secao da etapa 2)", "(ver ORIGEM_ETAPA2.md)").replace(
    "conferida no Preto (criterios E1b e E1c)", "conferida nas 245 pecas do P1 (portoes G1 e G2 desta etapa)") + '"""'
const_jg = '''RAIZ = el.RAIZ
JG = el.JG
ORIGEM = el.ORIGEM
FORC = JG / "forcantes"
BRUTOS = FORC / "brutos"
GPKG_JG = JG / "estaticos" / "ottobacias_62776800.gpkg"
H5_EST = JG / "estaticos" / "estaticos_62776800.h5"'''
const_preto = '''RAIZ = el.RAIZ
PRETO = el.PRETO
COD = el.COD
ORIGEM = el.ORIGEM
FORC = PRETO / "forcantes"
BRUTOS = FORC / "brutos"
GPKG_UNIDADES = PRETO / "estaticos" / "ottobacias_58585000.gpkg"  # 182 unidades da etapa 1 do Preto
H5_EST = PRETO / "estaticos" / "estaticos_58585000.h5"  # lido por ordem_jg() e areas_jg() nesta copia'''
assert txt.count(doc_jg) == 1, "docstring da JG nao encontrada no texto"
assert txt.count(const_jg) == 1, "bloco de constantes da JG nao encontrado"
novo = txt.replace(doc_jg, doc_preto, 1).replace(const_jg, const_preto, 1)
dst_lib = AQUI / "forcantes_lib.py"
dst_lib.write_text(novo, encoding="utf-8", newline="")

TROCADAS = {"RAIZ", "JG", "ORIGEM", "FORC", "BRUTOS", "GPKG_JG", "H5_EST", "PRETO", "COD", "GPKG_UNIDADES"}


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
funcs_jg = sorted(n.name for n in ast.parse(txt).body if isinstance(n, ast.FunctionDef))
funcs_pr = sorted(n.name for n in ast.parse(novo).body if isinstance(n, ast.FunctionDef))
diff = list(difflib.unified_diff(txt.splitlines(), novo.splitlines(), "jg_dados/codigo/forcantes_lib.py",
                                 "preto_dados/codigo/forcantes_lib.py", lineterm="", n=0))
print("biblioteca: AST igual fora da docstring e das constantes:", iguais_ast, "| funcoes:", len(funcs_pr), funcs_jg == funcs_pr)
if not iguais_ast or funcs_jg != funcs_pr:
    falhas.append("forcantes_lib.py (AST)")
rel["0b"] = {"origem": str(src_lib), "sha256_origem": sha(src_lib), "sha256_gerada": sha(dst_lib),
             "comandos_comparados": len(a_pr), "ast_igual": iguais_ast, "funcoes": funcs_pr, "mesmas_funcoes": funcs_jg == funcs_pr}

linhas += [
    "",
    "## Biblioteca parametrizada (`../forcantes_lib.py`, critério 0b)",
    "",
    f"Gerada por este script a partir de `{src_lib}` (SHA-256 `{sha(src_lib)}`), trocando só a docstring e o bloco de "
    f"constantes dos caminhos da bacia. SHA-256 da biblioteca gerada: `{sha(dst_lib)}`. Conferência por AST: os {len(a_pr)} "
    f"comandos de nível de módulo restantes (importações, as {len(funcs_pr)} funções e as demais constantes, inclusive "
    f"`GPKG_PRETO`, `H5_V2`, `H5_IMERG_V2`, `CSV_P1`, produtos e escalas) são iguais aos da JG: {'sim' if iguais_ast else 'NÃO'}; "
    f"mesmas funções: {'sim' if funcs_jg == funcs_pr else 'NÃO'}. A biblioteca importa a `estaticos_lib.py` desta pasta "
    "(etapa 1 do Preto), que define `RAIZ`, `PRETO`, `COD` e `ORIGEM`.",
    "",
    "Diff completo (só linhas trocadas):",
    "",
    "```diff",
    *diff,
    "```",
]
(DEST / "ORIGEM_ETAPA2.md").write_text("\n".join(linhas) + "\n", encoding="utf-8")

# ------------------------------------------------------------------------------------------- 0c
reg_f02c = json.loads(JG_F02C.read_text(encoding="utf-8"))["arquivos"]
manif = {}
for ln in MANIF_E1.read_text(encoding="utf-8").splitlines():
    p = ln.split("\t")
    if len(p) == 3 and len(p[2]) == 64:
        manif[p[0]] = p[2]
entradas = {
    r"D:\Tese\experimentos\chuva_qc\saida\dataset_58585000_telemqc.h5": reg_f02c,
    r"D:\Tese\experimentos\chuva_qc\dados_origem\produtos\dataset_58585000_imerg.h5": reg_f02c,
    r"D:\TTD_SCS_LSTM\data\processed\ottobacias_tc.gpkg": reg_f02c,
}
rel["0c"] = {}
for p, reg in entradas.items():
    s = sha(Path(p))
    rel["0c"][p] = {"sha256": s, "igual_ao_registro_jg": s == reg.get(p)}
    if s != reg.get(p):
        falhas.append(p)
for nome in ("estaticos_58585000.h5", "ottobacias_58585000.gpkg"):
    s = sha(PRETO / "estaticos" / nome)
    rel["0c"][f"estaticos/{nome}"] = {"sha256": s, "igual_ao_manifesto_etapa1": s == manif.get(nome)}
    if s != manif.get(nome):
        falhas.append(nome)
s_copia = sha(PRETO / "dataset_58585000_telemqc.h5")
rel["0c"]["preto_dados/dataset_58585000_telemqc.h5"] = {"sha256": s_copia,
                                                         "igual_ao_da_tese": s_copia == rel["0c"][r"D:\Tese\experimentos\chuva_qc\saida\dataset_58585000_telemqc.h5"]["sha256"]}
for k, v in rel["0c"].items():
    print(k, v)
rel["falhas"] = falhas
rel["passa"] = not falhas
rel["fim"] = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")
FORC.mkdir(parents=True, exist_ok=True)
(FORC / "relatorio_c02_entradas.json").write_text(json.dumps(rel, indent=1, ensure_ascii=False), encoding="utf-8")
print("falhas:", falhas if falhas else "nenhuma")
print("ok")
