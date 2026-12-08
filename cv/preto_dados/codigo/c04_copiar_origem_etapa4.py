"""Etapa 4 do Preto, passo 0 (critérios 0.5, 2.1 e 4.1 do dataset/CRITERIOS_ETAPA4.md).

(1) Copia, sem editar, para codigo/origem/ o código de referência da montagem do dataset (detector de pulsos e regra
    da máscara do estudo de pulsos, regra dos folds da tese e montagem do h5 base do P1; as mesmas origens e os mesmos
    nomes da etapa 4 da JG) e os scripts da etapa 4 da JG que esta etapa replica (prefixo jg_), com o SHA-256 da
    origem e da cópia; nas fontes de referência, confere o SHA-256 da origem contra o registrado em
    jg_dados/codigo/origem/ORIGEM.md (seção da etapa 4). Confere as cópias já feitas nas etapas 1 e 3
    (21_train.py, 42_01_vazao_eda.py e jg_dataset_lib.py).
(2) Copia o pacote do P1 que o treinador importa (ttd_scs_lstm, do vendor do mclstm_p3) para codigo/vendor/,
    conferindo cada arquivo contra o SHA-256 registrado na JG e o conteúdo contra o src/ttd_scs_lstm do repositório
    do P1 a menos do fim de linha.
(3) Gera codigo/dataset_lib.py a partir da jg_dados/codigo/dataset_lib.py trocando só a docstring, o bloco de
    constantes (caminhos, código da bacia, períodos) e as duas funções que leem o bruto da JG (leituras_15min, que lê o
    parquet do portão da JG, e vazao_alvo, que corta o defeito de 2017 da JG); confere por AST que o resto do módulo
    (vazao_horaria_bruta, detector, máscara, grade, log e hash) é igual ao da JG.
Grava codigo/origem/ORIGEM_ETAPA4.md (ORIGEM.md, ORIGEM_ETAPA2.md e ORIGEM_ETAPA3.md ficam como estão) e
dataset/relatorio_c04_origem.json. Os originais ficam intocados (só leitura).

    ..\\..\\ambiente\\.venv\\Scripts\\python.exe -I -B c04_copiar_origem_etapa4.py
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
VENDOR = AQUI / "vendor"
PRETO = AQUI.parent
DATASET = PRETO / "dataset"
JG_COD = Path(r"D:\Artigo_JOH\artigo_simulacao\nova_versao\jg_dados\codigo")
JG_ORIGEM_MD = JG_COD / "origem" / "ORIGEM.md"
PULSOS = Path(r"D:\Artigo_JOH\artigo_simulacao\revisao_joh\rodada1_2026-11-17\portao_JG\usinas_pulsos\codigo")
REPO_P1 = Path(r"D:\Artigo_JOH\repo_paper1_continuous")
FONTES_REF = [
    ("37_pulsos_comum.py", "Detector de pulsos (regra fixada em 21/11/2026; FATOR 1,5, J 3, margem 1)",
     PULSOS / "pulsos_comum.py"),
    ("39_u13_pulsos.py", "Rodada principal do estudo de pulsos (mascara_de, J e margem; uniao dos eventos)",
     PULSOS / "u13_pulsos.py"),
    ("41_monta_folds.py", "Regra dos folds por ano civil do Preto (cv_anual)",
     Path(r"D:\Tese\experimentos\cv_anual\scripts\monta_folds.py")),
    ("43_05_dataset_creation.py", "Montagem do h5 base do P1 (chaves, tipos, atributos, splits)",
     REPO_P1 / "scripts" / "data_prep" / "notebooks" / "05_dataset_creation.py"),
]
FONTES_JG = [
    ("jg_c04_copiar_origem_etapa4.py", "JG etapa 4: copia do codigo de referencia (base deste c04)",
     "c04_copiar_origem_etapa4.py"),
    ("jg_d01_vazao_jg.py", "JG etapa 4: vazao-alvo (base do d01)", "d01_vazao_jg.py"),
    ("jg_d02_pulsos_jg.py", "JG etapa 4: mascara de pulsos (base do d02)", "d02_pulsos_jg.py"),
    ("jg_d03_monta_dataset.py", "JG etapa 4: h5 base e folds (base do d03)", "d03_monta_dataset.py"),
    ("jg_d04_carga_folds.py", "JG etapa 4: checagem de carga (base do d04)", "d04_carga_folds.py"),
    ("jg_d05_pulsos_preto.py", "JG etapa 4: mascara do Preto na serie do P1 (excursoes; base do descritivo do d02)",
     "d05_pulsos_preto.py"),
    ("jg_d06_portao_dataset.py", "JG etapa 4: portao do dataset (base do d06)", "d06_portao_dataset.py"),
    ("jg_d07_manifesto.py", "JG etapa 4: manifesto (base do d07)", "d07_manifesto.py"),
]
JA_COPIADOS = [  # (cópia nesta pasta, origem, etapa em que foi copiada)
    ("21_train.py", Path(r"D:\Tese\experimentos\mclstm_p3\piloto_ssm\train.py"), "etapa 1"),
    ("42_01_vazao_eda.py", REPO_P1 / "scripts" / "data_prep" / "notebooks" / "01_vazao_eda.py", "etapa 3"),
    ("jg_dataset_lib.py", JG_COD / "dataset_lib.py", "etapa 3"),
]
P1_VENDOR = Path(r"D:\Tese\experimentos\mclstm_p3\vendor\ttd_scs_lstm")
P1_REPO_SRC = REPO_P1 / "src" / "ttd_scs_lstm"
P1_ARQS = ["__init__.py", r"data\__init__.py", r"data\dataset.py", r"data\temporal.py", r"models\__init__.py",
           r"models\models.py", r"models\topmodel_diff.py"]


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha_sem_cr(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


agora = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")
rel = {"inicio": agora}
falhas = []

# ------------------------------------------------------------------------------------------- (1) fontes
texto_jg = JG_ORIGEM_MD.read_text(encoding="utf-8")
trecho4 = texto_jg.split("## Etapa 4 (dataset e pulsos)", 1)[1]
reg_jg: dict[str, str] = {}
for ln in trecho4.splitlines():
    m = re.match(r"\| `([^`]+)` \| [^|]+ \| `([^`]+)` \| `([0-9a-f]{64})` \|", ln)
    if m:
        reg_jg[m.group(2)] = m.group(3)
linhas = [
    "# Código de origem copiado sem edição (etapa 4 do Preto)",
    "",
    f"Cópias feitas em {agora} por `c04_copiar_origem_etapa4.py`. Nenhum original foi alterado. A última coluna "
    "compara o SHA-256 da origem com o registrado em `jg_dados/codigo/origem/ORIGEM.md` (seção da etapa 4 da JG), "
    "quando a JG copiou a mesma fonte. O `37_pulsos_comum.py` é importado da própria cópia pela `../dataset_lib.py`; o "
    "`21_train.py` (etapa 1) é carregado como módulo pelo d04 para usar a classe `AblationDataset` do treinador; os "
    "demais são registro do que foi replicado. O `ORIGEM.md`, o `ORIGEM_ETAPA2.md` e o `ORIGEM_ETAPA3.md` desta pasta "
    "ficam como estão.",
    "",
    "| Cópia | Papel | Origem | SHA-256 da origem | Cópia igual | SHA-256 igual ao registrado na JG |",
    "|---|---|---|---|---|---|",
]
rel["fontes"] = []
for nome, papel, src in FONTES_REF + [(n, p, JG_COD / s) for n, p, s in FONTES_JG]:
    s = Path(src)
    d = DEST / nome
    shutil.copy2(s, d)
    hs, hd = sha(s), sha(d)
    rj = reg_jg.get(str(s))
    cmp_jg = "sem registro" if rj is None else ("sim" if rj == hs else "NÃO")
    obrigatorio = nome[:2].isdigit()
    if hs != hd or cmp_jg == "NÃO" or (obrigatorio and rj is None):
        falhas.append(nome)
    linhas.append(f"| `{nome}` | {papel} | `{s}` | `{hs}` | {'sim' if hs == hd else 'NÃO'} | {cmp_jg} |")
    rel["fontes"].append({"copia": nome, "origem": str(s), "sha256": hs, "copia_igual": hs == hd, "registro_jg": cmp_jg})
    print(nome, hs[:12], "cópia igual:", hs == hd, "JG:", cmp_jg)

linhas += ["", "Cópias de etapas anteriores, conferidas de novo contra a origem:", "",
           "| Cópia | Origem | Etapa | SHA-256 da origem | SHA-256 da cópia | Iguais |", "|---|---|---|---|---|---|"]
rel["ja_copiados"] = []
for nome, src, etapa in JA_COPIADOS:
    hs, hd = sha(src), sha(DEST / nome)
    if hs != hd:
        falhas.append(nome)
    linhas.append(f"| `{nome}` | `{src}` | {etapa} | `{hs}` | `{hd}` | {'sim' if hs == hd else 'NÃO'} |")
    rel["ja_copiados"].append({"copia": nome, "origem": str(src), "sha256_origem": hs, "sha256_copia": hd,
                               "iguais": hs == hd})
    print(nome, "(", etapa, ") igual à origem:", hs == hd)

# ------------------------------------------------------------------------------------------- (2) pacote do P1
reg_vendor: dict[str, str] = {}
trecho_v = trecho4.split("Pacote do P1 (`../vendor/ttd_scs_lstm`", 1)[1]
for ln in trecho_v.splitlines():
    m = re.match(r"\| `([^`]+)` \| `([0-9a-f]{64})` \| `([0-9a-f]{64})` \| ", ln)
    if m and m.group(1) in P1_ARQS:
        reg_vendor[m.group(1)] = m.group(2)           # SHA-256 da origem (mclstm_p3) registrado na JG
linhas += ["", "Pacote do P1 (`../vendor/ttd_scs_lstm`, copiado do vendor do mclstm_p3, que o treinador importa). A JG "
           "registrou o SHA-256 de cada arquivo da origem; a última coluna compara o conteúdo com o `src/ttd_scs_lstm` "
           "do repositório do P1 ignorando o fim de linha (o repositório guarda CRLF):", "",
           "| Arquivo | SHA-256 da origem (mclstm_p3) | SHA-256 da cópia | Cópia igual | Igual ao registro da JG | "
           "Igual ao repositório do P1 sem CR |", "|---|---|---|---|---|---|"]
rel["vendor"] = []
for r in P1_ARQS:
    o = P1_VENDOR / r
    d = VENDOR / "ttd_scs_lstm" / r
    d.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(o, d)
    ho, hd = sha(o), sha(d)
    ok_reg = reg_vendor.get(r) == ho
    igual_repo = sha_sem_cr(o) == sha_sem_cr(P1_REPO_SRC / r)
    if ho != hd or not ok_reg or not igual_repo:
        falhas.append("vendor/" + r)
    linhas.append(f"| `{r}` | `{ho}` | `{hd}` | {'sim' if ho == hd else 'NÃO'} | {'sim' if ok_reg else 'NÃO'} | "
                  f"{'sim' if igual_repo else 'NÃO'} |")
    rel["vendor"].append({"arquivo": r, "sha256_origem": ho, "sha256_copia": hd, "igual_ao_registro_jg": ok_reg,
                          "igual_ao_repositorio_p1_sem_cr": igual_repo})
    print("vendor", r, ho[:12], ho == hd, "JG:", ok_reg, "repo:", igual_repo)

# ------------------------------------------------------------------------------------------- (3) dataset_lib.py
src_l = JG_COD / "dataset_lib.py"
txt = src_l.read_text(encoding="utf-8")
mod = ast.parse(txt)
doc_no = mod.body[0]
assert isinstance(doc_no, ast.Expr) and isinstance(doc_no.value, ast.Constant), "docstring da JG não encontrada"
doc_jg = "\n".join(txt.splitlines()[: doc_no.end_lineno])
doc_preto = '''"""Utilidades da etapa 4 do Preto (dataset do 58585000): caminhos, grade, log, hash, vazão horária e detector.

Critérios em `../dataset/CRITERIOS_ETAPA4.md`. Cópia da jg_dados/codigo/dataset_lib.py (etapa 4 da JG) em que só mudam
esta docstring, o bloco de constantes (caminhos, código da bacia e períodos) e as duas funções que leem o bruto da JG:
`leituras_15min` lê aqui o CSV de 15 min do P1 como o `01_vazao_eda.py` (células 2 e 3), em vez do parquet do portão
da JG, e `vazao_alvo` não tem o corte do defeito de 2017 da JG (não há defeito registrado no 58585000) nem o caminho
`p1_literal` (ADENDO, item 1). O resto do módulo, inclusive a `vazao_horaria_bruta` (carimbo da ANA lido como UTC-3
fixo, média das leituras válidas da hora UTC, rótulo no início da hora) e o detector de pulsos (a cópia sem edição
`origem/37_pulsos_comum.py`, carregada por caminho), é igual ao da JG, conferido por AST no c04_copiar_origem_etapa4.py.
"""'''
const_jg = '''COD = Path(__file__).resolve().parent
JG = COD.parent                                   # .../nova_versao/jg_dados
NV = JG.parent                                    # .../nova_versao
DATASET = JG / "dataset"
FOLDS = DATASET / "folds"
PULSOS_JG = DATASET / "pulsos"
PRETO = NV / "preto_dados"
PULSOS_PRETO = PRETO / "pulsos"
ESTATICOS_H5 = JG / "estaticos" / "estaticos_62776800.h5"
FORCANTES_H5 = JG / "forcantes" / "forcantes_62776800.h5"
CHUVA_H5 = JG / "chuva" / "chuva_v2_62776800.h5"
PRETO_H5 = PRETO / "dataset_58585000_telemqc.h5"
PRETO_TWI_NPZ = PRETO / "twi_attrs_58585000_corrigido_percentual.npz"
PRETO_FOLD_CONTROLE = Path(r"D:\\Tese\\experimentos\\cv_anual\\data_qc\\fold_2022.h5")
PORTAO = Path(r"D:\\Artigo_JOH\\artigo_simulacao\\revisao_joh\\rodada1_2026-11-17\\portao_JG")
TELEM_LONGO = PORTAO / "dados" / "telemetria" / "telem_JG_longo.parquet"
HORARIO_PORTAO = PORTAO / "dados" / "derivados" / "horario.parquet"
MASCARA_ESTUDO = PORTAO / "usinas_pulsos" / "saida" / "pulsos_mascara_horaria.csv"
CRITERIOS = DATASET / "CRITERIOS_ETAPA4.md"

CODIGO = "62776800"
T0_GRADE = pd.Timestamp("2016-01-01 00:00")       # UTC ingênuo
T1_GRADE = pd.Timestamp("2025-12-31 23:00")
T0_VAZAO = pd.Timestamp("2017-01-01 00:00")
T1_VAZAO = pd.Timestamp("2023-12-31 23:00")
DEFEITO_UTC = (pd.Timestamp("2017-03-13 01:00"), pd.Timestamp("2017-04-05 15:00"))   # inclusive (critério 1.3)
ANOS_VAZAO = list(range(2017, 2024))
FATOR, J, MARGEM = 1.5, 3, 1                      # critério 2.1
LOCAL_UTC_H = 3                                   # carimbo da ANA em UTC-3 fixo'''
const_preto = '''COD = Path(__file__).resolve().parent
PRETO = COD.parent                                # .../nova_versao/preto_dados
NV = PRETO.parent                                 # .../nova_versao
DATASET = PRETO / "dataset"
FOLDS = DATASET / "folds"
PULSOS_PRETO = DATASET / "pulsos"                 # máscara desta etapa (vazão em UTC)
PULSOS_ANTIGA = PRETO / "pulsos"                  # máscara da série do P1 (d05 da JG), só leitura
ESTATICOS_H5 = PRETO / "estaticos" / "estaticos_58585000.h5"
FORCANTES_H5 = PRETO / "forcantes" / "forcantes_58585000.h5"
CHUVA_H5 = PRETO / "chuva" / "chuva_v2_58585000.h5"
PRETO_H5 = PRETO / "dataset_58585000_telemqc.h5"  # h5 do P1 com a V2, só leitura
PRETO_TWI_NPZ = PRETO / "twi_attrs_58585000_corrigido_percentual.npz"
PRETO_FOLD_CONTROLE = Path(r"D:\\Tese\\experimentos\\cv_anual\\data_qc\\fold_2022.h5")
CSV_VAZAO = Path(r"D:\\TTD_SCS_LSTM\\data\\raw\\vazao\\58585000-MANUEL DUARTE.csv")
JG_DATASET = NV / "jg_dados" / "dataset"          # só leitura (chaves e tipos da JG)
CRITERIOS = DATASET / "CRITERIOS_ETAPA4.md"

CODIGO = "58585000"
T0_GRADE = pd.Timestamp("2020-01-01 00:00")       # UTC ingênuo
T1_GRADE = pd.Timestamp("2025-12-31 23:00")
T0_VAZAO = pd.Timestamp("2021-01-01 00:00")
T1_VAZAO = pd.Timestamp("2025-12-31 23:00")
ANOS_VAZAO = list(range(2021, 2026))
FATOR, J, MARGEM = 1.5, 3, 1                      # critério 2.1
LOCAL_UTC_H = 3                                   # carimbo da ANA em UTC-3 fixo'''
FUNCOES_TROCADAS = ("leituras_15min", "vazao_alvo")
fun_preto = {
    "leituras_15min": '''def leituras_15min(codigo: str = CODIGO) -> pd.DataFrame:
    """Leituras de 15 min do CSV do P1, lido como no 01_vazao_eda.py (células 2 e 3), com o carimbo local (UTC-3 fixo)
    e o UTC; vazão e nível por pd.to_numeric(errors='coerce'), sem filtro de sinal; repetido fica o primeiro."""
    if codigo != CODIGO:
        raise ValueError(codigo)
    df = pd.read_csv(CSV_VAZAO, sep=";", encoding="latin-1", decimal=",", low_memory=False)
    df.columns = ["data", "hora", "chuva_mm", "nivel_cm", "vazao_m3s", "extra"]
    t_loc = pd.to_datetime(df["data"] + " " + df["hora"], format="%d/%m/%Y %H:%M:%S")
    d = pd.DataFrame({"t_loc": t_loc.to_numpy(),
                      "q": pd.to_numeric(df["vazao_m3s"].astype(str).str.strip(), errors="coerce").to_numpy(np.float64),
                      "h": pd.to_numeric(df["nivel_cm"].astype(str).str.strip(), errors="coerce").to_numpy(np.float64)})
    n0 = len(d)
    d = d.drop_duplicates("t_loc", keep="first").sort_values("t_loc").reset_index(drop=True)
    d.attrs["repetidos_removidos"] = n0 - len(d)
    d["t_utc"] = d.t_loc + pd.Timedelta(hours=LOCAL_UTC_H)
    return d''',
    "vazao_alvo": '''def vazao_alvo(convencao: str = "utc") -> tuple[pd.DataFrame, dict]:
    """Vazão-alvo na grade inteira (critérios 1.1 a 1.3): NaN fora de 2021 a 2025; sem corte de defeito (não há defeito
    de sensor registrado no 58585000). Só a convenção utc (ADENDO, item 1: sem p1_literal)."""
    if convencao != "utc":
        raise ValueError(convencao)
    d = leituras_15min()
    h = vazao_horaria_bruta(d, convencao)
    grade = grade_utc()
    s = h.reindex(grade)
    out = pd.DataFrame({"vazao_m3s": s.vazao.astype(float), "n_leituras": s.n_leit.fillna(0).astype(int)},
                       index=grade)
    fora = (grade < T0_VAZAO) | (grade > T1_VAZAO)
    info = {"repetidos_removidos": int(d.attrs["repetidos_removidos"]), "leituras": int(len(d)),
            "leituras_com_vazao": int(np.isfinite(d.q).sum()),
            "horas_com_vazao_na_grade_fora_do_periodo_antes_do_corte": int(out.vazao_m3s[fora].notna().sum())}
    out.loc[fora, "vazao_m3s"] = np.nan
    return out, info''',
}
assert txt.count(doc_jg) == 1, "docstring da JG não encontrada no texto"
assert txt.count(const_jg) == 1, "bloco de constantes da JG não encontrado"
novo = txt.replace(doc_jg, doc_preto, 1).replace(const_jg, const_preto, 1)
linhas_txt = novo.splitlines()
for nome in FUNCOES_TROCADAS:                      # troca o texto de cada função inteira (def até a última linha)
    no = [n for n in ast.parse(novo).body if isinstance(n, ast.FunctionDef) and n.name == nome]
    assert len(no) == 1, nome
    a, b = no[0].lineno - 1, no[0].end_lineno
    linhas_txt = novo.splitlines()
    novo = "\n".join(linhas_txt[:a] + fun_preto[nome].splitlines() + linhas_txt[b:]) + ("\n" if novo.endswith("\n") else "")
dst_l = AQUI / "dataset_lib.py"
dst_l.write_text(novo, encoding="utf-8", newline="")
TROCADAS = {"JG", "PRETO", "NV", "DATASET", "FOLDS", "PULSOS_JG", "PULSOS_PRETO", "PULSOS_ANTIGA", "ESTATICOS_H5",
            "FORCANTES_H5", "CHUVA_H5", "PRETO_H5", "PRETO_TWI_NPZ", "PRETO_FOLD_CONTROLE", "PORTAO", "TELEM_LONGO",
            "HORARIO_PORTAO", "MASCARA_ESTUDO", "CSV_VAZAO", "JG_DATASET", "CRITERIOS", "CODIGO", "T0_GRADE",
            "T1_GRADE", "T0_VAZAO", "T1_VAZAO", "DEFEITO_UTC", "ANOS_VAZAO"}


def corpo(t: str) -> list[str]:
    out = []
    for i, n in enumerate(ast.parse(t).body):
        if i == 0 and isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str):
            continue
        if isinstance(n, ast.Assign) and all(isinstance(a, ast.Name) and a.id in TROCADAS for a in n.targets):
            continue
        if isinstance(n, ast.FunctionDef) and n.name in FUNCOES_TROCADAS:
            continue
        out.append(ast.dump(n, include_attributes=False))
    return out


a_jg, a_pr = corpo(txt), corpo(novo)
iguais_ast = a_jg == a_pr
funcs_jg = sorted(n.name for n in ast.parse(txt).body if isinstance(n, (ast.FunctionDef, ast.ClassDef)))
funcs_pr = sorted(n.name for n in ast.parse(novo).body if isinstance(n, (ast.FunctionDef, ast.ClassDef)))
nomes_mantidos = [n.name for n in ast.parse(novo).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))
                  and n.name not in FUNCOES_TROCADAS]
const_mantidas = [a.id for n in ast.parse(novo).body if isinstance(n, ast.Assign) for a in n.targets
                  if isinstance(a, ast.Name) and a.id not in TROCADAS]
diff = list(difflib.unified_diff(txt.splitlines(), novo.splitlines(), "jg_dados/codigo/dataset_lib.py",
                                 "preto_dados/codigo/dataset_lib.py", lineterm="", n=0))
print("dataset_lib.py: AST igual fora da docstring, das constantes e das 2 funções trocadas:", iguais_ast,
      "| funções e classes:", len(funcs_pr), funcs_jg == funcs_pr)
if not iguais_ast or funcs_jg != funcs_pr:
    falhas.append("dataset_lib.py (AST)")
rel["dataset_lib"] = {"origem": str(src_l), "sha256_origem": sha(src_l), "sha256_gerada": sha(dst_l),
                      "comandos_comparados": len(a_pr), "ast_igual": iguais_ast, "funcoes_e_classes": funcs_pr,
                      "mesmas_funcoes": funcs_jg == funcs_pr, "funcoes_trocadas": list(FUNCOES_TROCADAS),
                      "funcoes_iguais_a_jg": nomes_mantidos, "constantes_nao_trocadas": const_mantidas}
linhas += [
    "",
    "## Biblioteca da etapa 4 (`../dataset_lib.py`)",
    "",
    f"Gerada a partir de `{src_l}` (SHA-256 `{sha(src_l)}`), trocando só a docstring, o bloco de constantes (caminhos, "
    "código da bacia e períodos; sai o `DEFEITO_UTC` da JG, entram `PULSOS_ANTIGA`, `CSV_VAZAO` e `JG_DATASET`) e as "
    "duas funções que leem o bruto da JG: `leituras_15min` (na JG, o parquet do portão; aqui, o CSV de 15 min do P1, "
    "lido como no `01_vazao_eda.py`) e `vazao_alvo` (na JG, com o corte do defeito de 2017 e o caminho `p1_literal`; "
    f"aqui, sem os dois). SHA-256 da gerada: `{sha(dst_l)}`. Conferência por AST: os {len(a_pr)} comandos de nível de "
    f"módulo restantes (importações, as funções e classes {', '.join('`' + n + '`' for n in nomes_mantidos)} e as "
    f"constantes não trocadas {', '.join('`' + n + '`' for n in const_mantidas)}) são iguais aos da JG: "
    f"{'sim' if iguais_ast else 'NÃO'}; mesmas funções e classes: {'sim' if funcs_jg == funcs_pr else 'NÃO'}.",
    "",
    "Diff completo da `dataset_lib.py` (só linhas trocadas):",
    "",
    "```diff",
    *diff,
    "```",
]
(DEST / "ORIGEM_ETAPA4.md").write_text("\n".join(linhas) + "\n", encoding="utf-8")
rel["falhas"] = falhas
rel["passa"] = not falhas
rel["fim"] = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")
DATASET.mkdir(parents=True, exist_ok=True)
(DATASET / "relatorio_c04_origem.json").write_text(json.dumps(rel, indent=1, ensure_ascii=False), encoding="utf-8")
print("falhas:", falhas if falhas else "nenhuma")
print("ok")
