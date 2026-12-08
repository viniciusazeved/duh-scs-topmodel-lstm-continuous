"""Etapa 2: copia, sem editar, o codigo do P1 usado ou replicado nas forcantes (ETP e IMERG) para codigo/origem/,
com o SHA-256 da origem e da copia, e acrescenta uma secao ao codigo/origem/ORIGEM.md (a tabela da etapa 1 fica
como esta). Os originais ficam intocados (so leitura)."""
import hashlib
import shutil
import sys
from datetime import datetime
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
DEST = Path(__file__).resolve().parent / "origem"

FONTES = [
    (22, "PET Hargreaves-Samani por ottobacia do P1 (gerou o pet do h5)",
     r"D:\TTD_SCS_LSTM\big_ablacao\scripts\calcular_pet_otto.py"),
    (23, "Extracao GEE por ottobacia (t2m, IMERG, ERA5-Land): build_fc e reduzir",
     r"D:\TTD_SCS_LSTM\encruzilhada\scripts\exportar_precip_gee.py"),
    (24, "IMERG por area (escala 1000 m) com reserva no centroide (h5 do IMERG da V2)",
     r"D:\TTD_SCS_LSTM\big_ablacao\scripts\consolidar_precip_area_md.py"),
    (25, "Agregacao 30 min para 1 h do IMERG (versao do centroide)",
     r"D:\TTD_SCS_LSTM\big_ablacao\scripts\montar_dataset_precip.py"),
    (26, "Uso do IMERG como padrao horario de reserva na V2",
     r"D:\Tese\experimentos\chuva_qc\scripts\constroi_forcante.py"),
]


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


linhas = [
    "",
    "## Etapa 2 (ETP e IMERG)",
    "",
    f"Cópias feitas em {datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S %z')} por `c02_copiar_origem_etapa2.py`, "
    "sem edição. As funções `ra_mm` e `norm_cod` do `22_calcular_pet_otto.py` e `build_fc` do `23_exportar_precip_gee.py` "
    "são carregadas da própria cópia pelo `forcantes_lib.py`; o resto foi replicado linha a linha e conferido no Preto "
    "(critérios E1a a E1c).",
    "",
    "| Cópia | Papel | Origem | SHA-256 da origem | Cópia igual |",
    "|---|---|---|---|---|",
]
for i, papel, src in FONTES:
    s = Path(src)
    d = DEST / f"{i:02d}_{s.name}"
    shutil.copy2(s, d)
    hs, hd = sha(s), sha(d)
    linhas.append(f"| `{d.name}` | {papel} | `{s}` | `{hs}` | {'sim' if hs == hd else 'NÃO'} |")
    print(d.name, hs[:12], hs == hd)
orig = DEST / "ORIGEM.md"
texto = orig.read_text(encoding="utf-8")
if "## Etapa 2 (ETP e IMERG)" in texto:
    texto = texto.split("\n## Etapa 2 (ETP e IMERG)")[0].rstrip("\n") + "\n"
orig.write_text(texto + "\n".join(linhas) + "\n", encoding="utf-8")
print("ok")
