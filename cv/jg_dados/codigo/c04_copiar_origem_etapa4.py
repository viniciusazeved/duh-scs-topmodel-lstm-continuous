"""Etapa 4: copia, sem editar, o código de referência da montagem do dataset para codigo/origem/ (detector de pulsos,
séries do estudo de pulsos, série horária do portão, regra dos folds do Preto e a vazão e a montagem do h5 do P1) e o
pacote do P1 que o treinador importa (ttd_scs_lstm, do vendor do mclstm_p3) para codigo/vendor/, com o SHA-256 da
origem e da cópia, e acrescenta uma seção ao codigo/origem/ORIGEM.md (as seções das etapas 1 a 3 ficam como estão).
Os originais ficam intocados (só leitura).

O vendor do mclstm_p3 é o pacote do P1: cada arquivo tem o mesmo conteúdo do src/ttd_scs_lstm do repositório do P1
(repo_paper1_continuous) a menos do fim de linha (CRLF no repositório). Aqui se confere isso arquivo a arquivo.
"""
import hashlib
import shutil
import sys
from datetime import datetime
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
COD = Path(__file__).resolve().parent
DEST = COD / "origem"
VENDOR = COD / "vendor"

PULSOS = Path(r"D:\Artigo_JOH\artigo_simulacao\revisao_joh\rodada1_2026-11-17\portao_JG\usinas_pulsos\codigo")
PORTAO = Path(r"D:\Artigo_JOH\artigo_simulacao\revisao_joh\rodada1_2026-11-17\portao_JG\codigo")
REPO_P1 = Path(r"D:\Artigo_JOH\repo_paper1_continuous")
FONTES = [
    (37, "Detector de pulsos (regra fixada em 21/11/2026; FATOR 1,5, J 3, margem 1)", PULSOS / "pulsos_comum.py"),
    (38, "Series do estudo de pulsos (hora local, trecho antigo do defeito de 2017)", PULSOS / "series.py"),
    (39, "Rodada principal do estudo de pulsos (mascara_de, J e margem)", PULSOS / "u13_pulsos.py"),
    (40, "Serie horaria do portao (UTC-3 fixo para UTC, media das leituras validas na hora)", PORTAO / "s05a_horario.py"),
    (41, "Regra dos folds por ano civil do Preto (cv_anual)", Path(r"D:\Tese\experimentos\cv_anual\scripts\monta_folds.py")),
    (42, "Vazao horaria do P1 (resample('h').mean() do CSV de 15 min)",
     REPO_P1 / "scripts" / "data_prep" / "notebooks" / "01_vazao_eda.py"),
    (43, "Montagem do h5 base do P1 (chaves, tipos, atributos, splits)",
     REPO_P1 / "scripts" / "data_prep" / "notebooks" / "05_dataset_creation.py"),
]
TREINADOR = (Path(r"D:\Tese\experimentos\mclstm_p3\piloto_ssm\train.py"), DEST / "21_train.py")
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


linhas = ["", "## Etapa 4 (dataset e pulsos)", "",
          f"Cópias feitas em {datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S %z')} por "
          "`c04_copiar_origem_etapa4.py`, sem edição. O `37_pulsos_comum.py` é importado da própria cópia pelos "
          "scripts d02 e d05; o `21_train.py` (etapa 1) é carregado como módulo pelo d04 para usar a classe "
          "`AblationDataset` do treinador; os demais são registro do que foi replicado (regra da hora, regra dos "
          "folds, chaves e atributos do h5 do P1).", "",
          "| Cópia | Papel | Origem | SHA-256 da origem | Cópia igual |", "|---|---|---|---|---|"]
for i, papel, s in FONTES:
    d = DEST / f"{i:02d}_{s.name}"
    shutil.copy2(s, d)
    hs, hd = sha(s), sha(d)
    linhas.append(f"| `{d.name}` | {papel} | `{s}` | `{hs}` | {'sim' if hs == hd else 'NÃO'} |")
    print(d.name, hs[:12], hs == hd)

s, d = TREINADOR
hs, hd = sha(s), sha(d)
linhas += ["", f"Conferência do `21_train.py` (copiado na etapa 1): SHA-256 da origem `{hs}`, da cópia `{hd}`, "
           f"{'iguais' if hs == hd else 'DIFERENTES'}.", ""]
print("21_train.py igual a origem:", hs == hd)

linhas += ["Pacote do P1 (`../vendor/ttd_scs_lstm`, copiado do vendor do mclstm_p3, que o treinador importa). A última "
           "coluna compara o conteúdo com o `src/ttd_scs_lstm` do repositório do P1 ignorando o fim de linha (o "
           "repositório guarda CRLF):", "",
           "| Arquivo | SHA-256 da origem (mclstm_p3) | SHA-256 da cópia | Cópia igual | Igual ao repositório do P1 sem CR |",
           "|---|---|---|---|---|"]
for rel in P1_ARQS:
    o = P1_VENDOR / rel
    d = VENDOR / "ttd_scs_lstm" / rel
    d.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(o, d)
    ho, hd = sha(o), sha(d)
    igual_repo = sha_sem_cr(o) == sha_sem_cr(P1_REPO_SRC / rel)
    linhas.append(f"| `{rel}` | `{ho}` | `{hd}` | {'sim' if ho == hd else 'NÃO'} | {'sim' if igual_repo else 'NÃO'} |")
    print(rel, ho[:12], ho == hd, "repo:", igual_repo)

orig = DEST / "ORIGEM.md"
texto = orig.read_text(encoding="utf-8")
if "## Etapa 4 (dataset e pulsos)" in texto:
    texto = texto.split("\n## Etapa 4 (dataset e pulsos)")[0].rstrip("\n") + "\n"
orig.write_text(texto + "\n".join(linhas) + "\n", encoding="utf-8")
print("ok")
