"""Etapa 2, f01: criterio E1a. Reproduz o `pet` do h5 V2 do P1 a partir dos CSVs t2m do P1 (lidos sem editar), com
as funcoes do calcular_pet_otto.py copiado. Nada de GEE. Saida: forcantes/relatorio_f01_pet_preto.json."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forcantes_lib as fl  # noqa: E402

import h5py
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
CSV_T2M = fl.CSV_P1 / "era5_t2m_md"
ANOS = range(2021, 2026)  # anos do h5 V2; os dias de 2021 a 2025 so dependem das horas do proprio dia


def main():
    rel = {"inicio": fl.agora(), "criterio": "E1a: |dif| max <= 1e-6 mm/h nas 43.801 h x 245 ottobacias"}
    arqs = [CSV_T2M / f"t2m_md_otto_{a}01.csv" for a in ANOS]
    rel["csvs"] = {a.name: fl.el.sha256(a) for a in arqs}
    df = pd.concat([pd.read_csv(a) for a in arqs], ignore_index=True)
    rel["linhas_t2m"] = len(df)
    rel["nulos_t2m"] = int(df["mean"].isna().sum())
    lat_by_cob, cob_gpkg = fl.lat_centroide(fl.GPKG_PRETO)
    petd = fl.pet_diaria_p1(df, lat_by_cob)
    rel["pet_diaria"] = {"dias": int(petd.shape[0]), "ottobacias": int(petd.shape[1]),
                         "media_mm_dia": float(petd.mean().mean())}
    with h5py.File(fl.H5_V2, "r") as f:
        ts = np.concatenate([f[f"{s}/timestamps"][:].astype("int64") for s in fl.SPLITS])
        pet_h5 = np.concatenate([f[f"{s}/pet"][:] for s in fl.SPLITS])
    peth = fl.pet_horaria_p1(petd, cob_gpkg, ts)
    dif = np.abs(peth.astype(np.float64) - pet_h5.astype(np.float64))
    rel["comparacao"] = {"forma": list(pet_h5.shape), "dif_max_mm_h": float(dif.max()),
                         "dif_media_mm_h": float(dif.mean()), "iguais_exatos": float((dif == 0).mean()),
                         "media_h5_mm_dia": float(24 * pet_h5.mean()), "media_rep_mm_dia": float(24 * peth.mean())}
    # dias do h5 sem PET diaria no CSV (receberiam a media geral)
    dias = pd.to_datetime(ts, unit="s", utc=True).floor("D")
    rel["dias_sem_pet"] = int((~dias.isin(petd.index)).sum())
    rel["passa_E1a"] = bool(dif.max() <= 1e-6)
    rel["fim"] = fl.agora()
    fl.grava_json(fl.FORC / "relatorio_f01_pet_preto.json", rel)
    print(rel)


if __name__ == "__main__":
    main()
