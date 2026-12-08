"""Etapa 1 do Preto, passo 0 (criterios 0b e 0c).

(1) Copia, sem editar, o codigo de referencia usado ou replicado na etapa para codigo/origem/, com o SHA-256 da
    origem e da copia; nas fontes que a etapa 1 da JG ja tinha copiado, confere o SHA-256 da origem contra o
    registrado em jg_dados/codigo/origem/ORIGEM.md.
(2) Gera codigo/estaticos_lib.py a partir da jg_dados/codigo/estaticos_lib.py trocando so a docstring e o bloco de
    constantes, e confere por AST que todo o resto do modulo (funcoes e demais constantes) e igual ao da JG.
(3) Grava codigo/origem/ORIGEM.md com as tabelas e o diff da biblioteca.
Os originais ficam intocados (so leitura)."""
import ast
import difflib
import hashlib
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
AQUI = Path(__file__).resolve().parent
DEST = AQUI / "origem"
DEST.mkdir(parents=True, exist_ok=True)
JG_COD = Path(r"D:\Artigo_JOH\artigo_simulacao\nova_versao\jg_dados\codigo")
JG_ORIGEM_MD = JG_COD / "origem" / "ORIGEM.md"

# (nome da copia, papel, origem). Os nomes 01, 06 a 11 e 21 sao os mesmos da origem/ da JG, porque a biblioteca
# carrega 01_twi.py e 11_crs_utils.py pelo nome.
FONTES = [
    ("01_twi.py", "P1 TWI (funcoes; carregado pela biblioteca)", r"D:\Artigo_JOH\repo_paper1_continuous\scripts\data_prep\twi\twi.py"),
    ("06_calculate_tc_manning.py", "Tc Manning do P1", r"D:\Tensor_Hydro\ttd_scs_lstm\scripts\calculate_tc_manning.py"),
    ("07_process_lulc.py", "LULC do P1 (reclassificacao em 7 classes)", r"D:\Tensor_Hydro\ttd_scs_lstm\scripts\process_lulc.py"),
    ("08_download_lulc_mapbiomas.py", "LULC do P1 (download MapBiomas C9)", r"D:\Tensor_Hydro\ttd_scs_lstm\scripts\download_lulc_mapbiomas.py"),
    ("09_19_ottobacias_clip.py", "CABra-H: recorte das ottobacias", r"<CABRA_H_ROOT>\scripts\19_ottobacias_clip.py"),
    ("10_20_ottobacias_merge.py", "CABra-H: fusao das ottobacias", r"<CABRA_H_ROOT>\scripts\20_ottobacias_merge.py"),
    ("11_crs_utils.py", "CABra-H: area em UTM por fuso (carregado pela biblioteca)", r"<CABRA_H_ROOT>\src\cabra_h\geo\crs_utils.py"),
    ("21_train.py", "Treinador do P1 (linhas de leitura do grupo ottobacia)", r"D:\Tese\experimentos\mclstm_p3\piloto_ssm\train.py"),
    ("jg_estaticos_lib.py", "JG etapa 1: biblioteca (base da estaticos_lib.py do Preto)", str(JG_COD / "estaticos_lib.py")),
    ("jg_j01_ottobacias.py", "JG etapa 1: unidades pela regra do CABra-H (base do e01)", str(JG_COD / "j01_ottobacias.py")),
    ("jg_j02_cn.py", "JG etapa 1: CN (base do e02)", str(JG_COD / "j02_cn.py")),
    ("jg_j03_tc_preto.py", "JG etapa 1: conferencias 3b e 3c no Preto (base do 3b do e03)", str(JG_COD / "j03_tc_preto.py")),
    ("jg_j03b_tc_p1_receita.py", "JG etapa 1: receita do P1 com o roteamento do WhiteboxTools (base do 3a do e03)", str(JG_COD / "j03b_tc_p1_receita.py")),
    ("jg_j05_tc_jg.py", "JG etapa 1: Tc base e Manning da JG (base do 3c e 3d do e03)", str(JG_COD / "j05_tc_jg.py")),
    ("jg_j06_twi.py", "JG etapa 1: TWI e cobertura (base do e04)", str(JG_COD / "j06_twi.py")),
    ("jg_j07_monta.py", "JG etapa 1: montagem do h5 e alternativas do Preto (base do e04 e do e05)", str(JG_COD / "j07_monta.py")),
    ("jg_j08_conferencias.py", "JG etapa 1: conferencias finais (base do e06)", str(JG_COD / "j08_conferencias.py")),
]


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# SHA-256 das origens registrado pela JG
reg_jg: dict[str, str] = {}
for ln in JG_ORIGEM_MD.read_text(encoding="utf-8").splitlines():
    m = re.match(r"\| `([^`]+)` \| [^|]+ \| `([^`]+)` \| `([0-9a-f]{64})` \|", ln)
    if m:
        reg_jg[m.group(2)] = m.group(3)

agora = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")
linhas = [
    "# Código de origem copiado sem edição (etapa 1 do Preto)",
    "",
    f"Cópias feitas em {agora} por `c00_copiar_origem.py`. Nenhum original foi alterado. A última coluna compara o "
    "SHA-256 da origem com o registrado em `jg_dados/codigo/origem/ORIGEM.md` (etapa 1 da JG), quando a JG copiou a mesma fonte.",
    "",
    "| Cópia | Papel | Origem | SHA-256 da origem | Cópia igual | SHA-256 igual ao registrado na JG |",
    "|---|---|---|---|---|---|",
]
falhas = []
for nome, papel, src in FONTES:
    s = Path(src)
    d = DEST / nome
    shutil.copy2(s, d)
    hs, hd = sha(s), sha(d)
    rj = reg_jg.get(str(s))
    cmp_jg = "sem registro" if rj is None else ("sim" if rj == hs else "NÃO")
    if hs != hd or cmp_jg == "NÃO":
        falhas.append(nome)
    linhas.append(f"| `{nome}` | {papel} | `{s}` | `{hs}` | {'sim' if hs == hd else 'NÃO'} | {cmp_jg} |")
    print(nome, hs[:12], "copia igual:", hs == hd, "JG:", cmp_jg)

# ------------------------------------------------------------------------------------------- biblioteca parametrizada
src_lib = JG_COD / "estaticos_lib.py"
txt = src_lib.read_text(encoding="utf-8")
doc_jg = '''"""Funcoes comuns da etapa 1 (estaticos da JG e conferencias no Preto).

As regras replicam, sem mudar parametro, o codigo de origem copiado em codigo/origem (ver ORIGEM.md):
- ottobacias: CABra-H 19_ottobacias_clip.py e 20_ottobacias_merge.py;
- TWI: o proprio twi.py do P1 (carregado da copia, mesmo SHA-256 do original);
- Tc: Maidment modificado do th2/06_calculate_tc.py (candidata M1 do criterio 3a);
- Manning: process_lulc.py e calculate_tc_manning.py do P1.
"""'''
doc_preto = '''"""Funcoes comuns da etapa 1 do Preto (estaticos do 58585000 nas 182 unidades).

Copia da jg_dados/codigo/estaticos_lib.py (etapa 1 da JG) em que so mudam esta docstring e o bloco de constantes
(caminhos e codigo da bacia); o resto do modulo e igual ao da JG, conferido por AST no c00_copiar_origem.py.
As regras replicam, sem mudar parametro, o codigo de origem copiado em codigo/origem (ver ORIGEM.md):
- ottobacias: CABra-H 19_ottobacias_clip.py e 20_ottobacias_merge.py;
- TWI: o proprio twi.py do P1 (carregado da copia, mesmo SHA-256 do original);
- Tc: receita do P1 (notebook ArcGIS), funcao tc_p1, com o roteamento D8 do WhiteboxTools;
- Manning: process_lulc.py e calculate_tc_manning.py do P1.
"""'''
const_jg = '''RAIZ = Path(r"D:\\Artigo_JOH\\artigo_simulacao\\nova_versao")
JG = RAIZ / "jg_dados"
COD_JG = "62776800"
ORIGEM = JG / "codigo" / "origem"'''
const_preto = '''RAIZ = Path(r"D:\\Artigo_JOH\\artigo_simulacao\\nova_versao")
PRETO = RAIZ / "preto_dados"
COD = "58585000"
EPSG_BACIA = 31983
ORIGEM = PRETO / "codigo" / "origem"'''
assert txt.count(doc_jg) == 1, "docstring da JG nao encontrada"
assert txt.count(const_jg) == 1, "bloco de constantes da JG nao encontrado"
novo = txt.replace(doc_jg, doc_preto).replace(const_jg, const_preto)
dst_lib = AQUI / "estaticos_lib.py"
dst_lib.write_text(novo, encoding="utf-8", newline="")

# AST: tudo igual, menos a docstring e as atribuicoes do bloco de constantes
TROCADAS = {"RAIZ", "JG", "COD_JG", "ORIGEM", "PRETO", "COD", "EPSG_BACIA"}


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
diff = list(difflib.unified_diff(txt.splitlines(), novo.splitlines(), "jg_dados/codigo/estaticos_lib.py", "preto_dados/codigo/estaticos_lib.py", lineterm="", n=0))
print("biblioteca: AST igual fora da docstring e das constantes:", iguais_ast, "| funcoes:", len(funcs_pr), funcs_jg == funcs_pr)
if not iguais_ast or funcs_jg != funcs_pr:
    falhas.append("estaticos_lib.py (AST)")

linhas += [
    "",
    "## Biblioteca parametrizada (`../estaticos_lib.py`, critério 0c)",
    "",
    f"Gerada por este script a partir de `{src_lib}` (SHA-256 `{sha(src_lib)}`), trocando só a docstring e o bloco de "
    f"constantes. SHA-256 da biblioteca gerada: `{sha(dst_lib)}`. Conferência por AST: os {len(a_pr)} comandos de nível de "
    f"módulo restantes (as {len(funcs_pr)} funções e as demais constantes) são iguais aos da JG: {'sim' if iguais_ast else 'NÃO'}; "
    f"mesmas funções: {'sim' if funcs_jg == funcs_pr else 'NÃO'}.",
    "",
    "Diff completo (só linhas trocadas):",
    "",
    "```diff",
    *diff,
    "```",
]
(DEST / "ORIGEM.md").write_text("\n".join(linhas) + "\n", encoding="utf-8")
print("falhas:", falhas if falhas else "nenhuma")
print("ok")
