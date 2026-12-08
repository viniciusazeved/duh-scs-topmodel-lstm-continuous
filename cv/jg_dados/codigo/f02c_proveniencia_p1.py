"""Etapa 2, f02c: SHA-256 dos arquivos do P1 lidos (sem editar) nas reproducoes E1a a E1c, para registro.
Saida: forcantes/relatorio_f02c_proveniencia_p1.json."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forcantes_lib as fl  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
arqs = [fl.H5_V2, fl.H5_IMERG_V2, fl.GPKG_PRETO,
        fl.CSV_P1 / "era5_t2m_md" / "t2m_md_otto_202101.csv", fl.CSV_P1 / "era5_t2m_md" / "t2m_md_otto_202401.csv",
        fl.CSV_P1 / "encruz_precip_imerg_md_area" / "imerg_md_area_otto_202101.csv",
        fl.CSV_P1 / "encruz_precip_imerg_md_area" / "imerg_md_area_otto_202407.csv",
        fl.CSV_P1 / "encruz_precip_imerg_md" / "imerg_md_otto_202101.csv",
        fl.CSV_P1 / "encruz_precip_imerg_md" / "imerg_md_otto_202407.csv"]
rel = {"gravado": fl.agora(), "arquivos": {str(a): fl.el.sha256(a) for a in arqs}}
fl.grava_json(fl.FORC / "relatorio_f02c_proveniencia_p1.json", rel)
for k, v in rel["arquivos"].items():
    print(v[:16], k)
