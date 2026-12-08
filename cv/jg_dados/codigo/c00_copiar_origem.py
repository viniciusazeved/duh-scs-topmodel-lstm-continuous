"""Copia, sem editar, o codigo de referencia usado ou replicado na etapa 1 para codigo/origem/, com o SHA-256 da
origem e da copia, e grava codigo/origem/ORIGEM.md. Os originais ficam intocados (so leitura)."""
import hashlib
import shutil
import sys
from datetime import datetime
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
DEST = Path(__file__).resolve().parent / "origem"
DEST.mkdir(parents=True, exist_ok=True)

FONTES = [
    ("P1 TWI (funcoes)", r"D:\Artigo_JOH\repo_paper1_continuous\scripts\data_prep\twi\twi.py"),
    ("P1 TWI (script com o defeito de unidade)", r"D:\Artigo_JOH\repo_paper1_continuous\scripts\data_prep\twi\01_compute_twi.py"),
    ("TWI corrigido do Preto (gerou o npz d2082522)", r"D:\Artigo_JOH\artigo_simulacao\zenodo_v110\_inventario_2026-10-14\lacuna_2\twi_verif.py"),
    ("Rasters do TWI do P1 (preparar_terreno)", r"D:\Neural-HBV-TTD\src\neural_hbv_ttd\physics\flow_paths.py"),
    ("Tc Maidment modificado (TensorHydro 2.0)", r"D:\Tensor_Hydro\th2\scripts\06_calculate_tc.py"),
    ("Tc Manning do P1", r"D:\Tensor_Hydro\ttd_scs_lstm\scripts\calculate_tc_manning.py"),
    ("LULC do P1 (reclassificacao em 7 classes)", r"D:\Tensor_Hydro\ttd_scs_lstm\scripts\process_lulc.py"),
    ("LULC do P1 (download MapBiomas C9)", r"D:\Tensor_Hydro\ttd_scs_lstm\scripts\download_lulc_mapbiomas.py"),
    ("CABra-H: recorte das ottobacias", r"<CABRA_H_ROOT>\scripts\19_ottobacias_clip.py"),
    ("CABra-H: fusao das ottobacias", r"<CABRA_H_ROOT>\scripts\20_ottobacias_merge.py"),
    ("CABra-H: area em UTM por fuso", r"<CABRA_H_ROOT>\src\cabra_h\geo\crs_utils.py"),
    ("CABra-H: rasters WBT e Tc (ADR 0007)", r"<CABRA_H_ROOT>\scripts\23_tc_base_maidment.py"),
    ("CABra-H: Maidment", r"<CABRA_H_ROOT>\src\cabra_h\geo\maidment.py"),
    ("CABra-H: Manning", r"<CABRA_H_ROOT>\src\cabra_h\geo\manning.py"),
    ("CABra-H: agregacao do Tc por ottobacia", r"<CABRA_H_ROOT>\scripts\26_tc_agregar_ottobacia.py"),
    ("CABra-H: TWI por ottobacia (graus)", r"<CABRA_H_ROOT>\scripts\51_twi_ottobacia.py"),
    ("TTD A+: CN por ottobacia consolidada", r"D:\TTD_SCS_LSTM\scripts\cn_aplus.py"),
    ("TTD A+: Tc por ottobacia", r"D:\TTD_SCS_LSTM\scripts\tc_manning_aplus.py"),
    ("TTD A+: TWI por ottobacia", r"D:\TTD_SCS_LSTM\scripts\twi_aplus.py"),
    ("TTD A+: montagem do h5", r"D:\TTD_SCS_LSTM\scripts\build_dataset_aplus.py"),
    ("Treinador do P1 (chaves lidas)", r"D:\Tese\experimentos\mclstm_p3\piloto_ssm\train.py"),
]


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


linhas = [
    "# Código de origem copiado sem edição",
    "",
    f"Cópias feitas em {datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S %z')} por `c00_copiar_origem.py`. "
    "Nenhum original foi alterado; as cópias servem de registro do que foi lido, usado ou replicado na etapa 1. "
    "Os nomes ganham um prefixo numérico para não colidir (há dois `twi`).",
    "",
    "| Cópia | Papel | Origem | SHA-256 da origem | Cópia igual |",
    "|---|---|---|---|---|",
]
for i, (papel, src) in enumerate(FONTES, 1):
    s = Path(src)
    d = DEST / f"{i:02d}_{s.name}"
    shutil.copy2(s, d)
    hs, hd = sha(s), sha(d)
    linhas.append(f"| `{d.name}` | {papel} | `{s}` | `{hs}` | {'sim' if hs == hd else 'NÃO'} |")
    print(d.name, hs[:12], hs == hd)
(DEST / "ORIGEM.md").write_text("\n".join(linhas) + "\n", encoding="utf-8")
print("ok")
