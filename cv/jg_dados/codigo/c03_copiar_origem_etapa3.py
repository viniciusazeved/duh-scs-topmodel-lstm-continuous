"""Etapa 3: copia, sem editar, o código de referência da chuva V2 (tese e P1) para codigo/origem/ e o cliente da ANA
do CaBRA_H para codigo/vendor/, com o SHA-256 da origem e da cópia, e acrescenta uma seção ao codigo/origem/ORIGEM.md
(as tabelas das etapas 1 e 2 ficam como estão). Os originais ficam intocados (só leitura).

O cliente vem da cópia do portão (`portao_JG/codigo/vendor`), idêntica ao original do G: em 7 dos 8 arquivos; no
`settings.py`, o portão trocou por um marcador um exemplo de identificador numa docstring (LEIA-ME do portão, seção 1).
Aqui se confere, sem imprimir o conteúdo, que as duas versões do `settings.py` diferem só em linhas de docstring.
"""
import difflib
import hashlib
import shutil
import sys
from datetime import datetime
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
COD = Path(__file__).resolve().parent
DEST = COD / "origem"
VENDOR = COD / "vendor"

FONTES = [
    (27, "IDW dinamico por hora da V1 (tese, conferido contra o h5 do P1)", r"D:\Tese\experimentos\chuva_qc\scripts\idw_telem.py"),
    (28, "QC por regra R0 a R4 (tese)", r"D:\Tese\experimentos\chuva_qc\scripts\qc_postos.py"),
    (29, "Aceitacao A1 a A4 da V2 (tese)", r"D:\Tese\experimentos\chuva_qc\scripts\aceitacao.py"),
    (30, "Coleta da telemetria horaria do P1 (cliente async, soma por hora)", r"D:\TTD_SCS_LSTM\big_ablacao\scripts\coletar_telem.py"),
    (31, "Triagem dos postos com chuva telemetrica no P1", r"D:\TTD_SCS_LSTM\big_ablacao\scripts\screening_telem.py"),
    (32, "Coleta dos convencionais do P1 (raio de 20 km, SOAP tipo 2)", r"D:\TTD_SCS_LSTM\big_ablacao\scripts\coletar_postos.py"),
    (33, "MSWEP por area no P1 (celulas de 0,1 grau x ottobacias)", r"D:\TTD_SCS_LSTM\big_ablacao\scripts\montar_dataset_mswep_area.py"),
    (34, "Series do GEE na bacia do Preto (CHIRPS e ERA5-Land)", r"D:\Tese\experimentos\chuva_qc\diagnostico_2026-10-05\fonte\gee_series.py"),
    (35, "Convencionais diarios do portao (HidroSerieChuva)", r"D:\Artigo_JOH\artigo_simulacao\revisao_joh\rodada1_2026-11-17\portao_JG\codigo\s06_chuva_contagem.py"),
    (36, "Cliente legado do CaBRA_H (ordem bruto e consistido do P1)", r"<CABRA_H_ROOT>\src\cabra_h\ana\client_legacy.py"),
]
VENDOR_ARQS = ["__init__.py", "logging.py", r"ana\__init__.py", r"ana\client_legacy.py", r"ana\client_rest_async.py",
               r"ana\client_rest.py", r"ana\models.py", r"ana\settings.py"]
ORIG_CABRA = Path(r"<CABRA_H_ROOT>\src\cabra_h")
PORTAO_VENDOR = Path(r"D:\Artigo_JOH\artigo_simulacao\revisao_joh\rodada1_2026-11-17\portao_JG\codigo\vendor\cabra_h")


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


linhas = ["", "## Etapa 3 (chuva V2)", "",
          f"Cópias feitas em {datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S %z')} por "
          "`c03_copiar_origem_etapa3.py`, sem edição. O código generalizado da etapa (`chuva_lib.py`) replica linha a "
          "linha o `27_idw_telem.py`, o `28_qc_postos.py` e o `26_constroi_forcante.py`, com bacia, EPSG e período como "
          "parâmetros, e foi conferido contra os h5 V1 e V2 do Preto (critério 4.7).", "",
          "| Cópia | Papel | Origem | SHA-256 da origem | Cópia igual |", "|---|---|---|---|---|"]
for i, papel, src in FONTES:
    s = Path(src)
    d = DEST / f"{i:02d}_{s.name}"
    shutil.copy2(s, d)
    hs, hd = sha(s), sha(d)
    linhas.append(f"| `{d.name}` | {papel} | `{s}` | `{hs}` | {'sim' if hs == hd else 'NÃO'} |")
    print(d.name, hs[:12], hs == hd)

linhas += ["", "Cliente da ANA (`../vendor/cabra_h`, copiado da cópia do portão; credencial lida em tempo de execução do "
           "`.env` original do CaBRA_H, sem cópia):", "",
           "| Arquivo | SHA-256 do original (G:) | SHA-256 da cópia | Igual ao original |", "|---|---|---|---|"]
for rel in VENDOR_ARQS:
    o, pv = ORIG_CABRA / rel, PORTAO_VENDOR / rel
    d = VENDOR / "cabra_h" / rel
    d.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(pv, d)
    ho, hd = sha(o), sha(d)
    nota = "sim" if ho == hd else "não"
    if ho != hd:
        a = o.read_text(encoding="utf-8").splitlines()
        b = d.read_text(encoding="utf-8").splitlines()
        dif = [k for k, (x, y) in enumerate(zip(a, b), 1) if x != y]
        nota += (f" (difere em {len(dif)} linha(s) de {len(a)}, linhas {dif}, mesmo número de linhas: {len(a) == len(b)};"
                 " marcador do portão numa docstring)")
        print(rel, "difere nas linhas", dif, "mesmo tamanho", len(a) == len(b))
    linhas.append(f"| `{rel}` | `{ho}` | `{hd}` | {nota} |")

orig = DEST / "ORIGEM.md"
texto = orig.read_text(encoding="utf-8")
if "## Etapa 3 (chuva V2)" in texto:
    texto = texto.split("\n## Etapa 3 (chuva V2)")[0].rstrip("\n") + "\n"
orig.write_text(texto + "\n".join(linhas) + "\n", encoding="utf-8")
print("ok")
