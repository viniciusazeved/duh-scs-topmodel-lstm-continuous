"""Estrutura dos insumos de aceitação (somente leitura)."""
from pathlib import Path
import pandas as pd

NV = Path(r"D:\Artigo_JOH\artigo_simulacao\nova_versao")
PORT = Path(r"D:\Artigo_JOH\artigo_simulacao\revisao_joh\rodada1_2026-11-17\portao_JG\dados")
for p in [PORT / "derivados/horario.parquet",
          NV / "jg_dados/chuva/grades/mswep_horario_bacia_62776800.parquet",
          NV / "preto_dados/chuva/grades/mswep_horario_bacia_58585000.parquet",
          Path(r"D:\Tese\experimentos\chuva_qc\dados_origem\postos_md\postos_meta.parquet")]:
    print("=" * 80)
    print(p)
    df = pd.read_parquet(p)
    print(df.shape)
    print(df.dtypes)
    print(df.head(3))
    print(df.tail(3))
for p in [NV / "jg_dados/chuva/grades/chirps_diario_62776800.csv",
          NV / "jg_dados/chuva/grades/era5land_diario_utc_62776800.csv",
          NV / "preto_dados/chuva/grades/chirps_diario_58585000.csv",
          NV / "preto_dados/chuva/grades/era5land_diario_utc_58585000.csv",
          NV / "jg_dados/chuva/vazao_anual_62776800.csv",
          NV / "preto_dados/chuva_v2c/vazao_anual_v2c_58585000.csv"]:
    print("=" * 80)
    print(p)
    df = pd.read_csv(p)
    print(df.shape)
    print(df.head(3))
    print(df.tail(3))
