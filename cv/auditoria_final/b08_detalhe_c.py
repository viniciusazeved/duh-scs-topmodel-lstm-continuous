"""b08: detalhe dos achados do item (c) com chuva nos vizinhos, e classe do teste do dia das duplicatas."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import comum as C

pd.set_option("display.width", 250)
# classes das duas cópias duplicadas no teste do dia
T = pd.read_csv(C.SAIDA / "d_teste_dia_posto_ano_JG.csv", dtype={"codigo": str})
print(T[T.codigo.isin(["02147059", "SIBH_C4-092"]) & T.ano.isin([2018, 2019, 2020])][
    ["codigo", "ano", "dias_conv", "r_-1_v1", "r_+0_v1", "r_+1_v1", "classe_v1", "classe_im"]].round(3).to_string())

for b, casos in ((C.bacia_jg(), [("02148043", "2020-09-01", "2020-12-20")]),
                 (C.bacia_preto(), [("02143016", "2021-09-15", "2022-01-10"), ("02143016", "2022-09-01", "2023-01-10"),
                                    ("02244164", "2021-11-10", "2021-11-28"), ("02243006", "2022-04-10", "2022-04-25"),
                                    ("02243006", "2021-01-15", "2021-02-05")])):
    rede = C.le_rede(b.rede_final)
    cols = list(rede.columns)
    pxy = C.xy(b, cols)
    dist = np.hypot(pxy[:, None, 0] - pxy[None, :, 0], pxy[:, None, 1] - pxy[None, :, 1])
    for c, d0, d1 in casos:
        j = cols.index(c)
        viz = [cols[q] for q in np.argsort(dist[j]) if q != j][:5]
        sel = rede.loc[d0:d1, [c] + viz]
        print("=" * 100)
        print(b.nome, c, "vizinhos:", [(v, round(dist[j, cols.index(v)] / 1000, 1)) for v in viz])
        # mostra só dias em que algum tem chuva >= 5 mm, mais contagens
        mostra = sel[(sel.fillna(0) >= 5).any(axis=1)]
        print(mostra.to_string())
        print("somas no intervalo:", sel.sum(min_count=1).round(1).to_dict())
        print("dias com valor no intervalo:", sel.notna().sum().to_dict())
        # primeiro e último dia de zero da sequência que contém o achado
        s = rede[c]
        print("valores do posto no mês anterior e posterior (soma):",
              float(s.loc[pd.Timestamp(d0) - pd.Timedelta(days=30):pd.Timestamp(d0)].sum()),
              float(s.loc[pd.Timestamp(d1):pd.Timestamp(d1) + pd.Timedelta(days=30)].sum()))
# JG: cópia da ANA do 02148043 (fora da rede pela regra de fonte) no mesmo intervalo
ana = pd.read_parquet(C.NV / "jg_dados/chuva/postos/postos_series_62776800.parquet")
ana["codigo"] = ana["codigo"].astype(str)
x = ana[(ana.codigo == "02148043")].copy()
x["data"] = pd.to_datetime(x["data"])
x = x.set_index("data").sort_index()
print("ANA 02148043, out a nov de 2020 (cópia que saiu pela regra de fonte):")
xx = x.loc["2020-09-01":"2020-12-20", "chuva_mm"]
print("dias com valor:", int(xx.notna().sum()), "soma:", float(xx.sum()), "dias com chuva >0:", int((xx > 0).sum()))
print(xx[xx > 0].to_string())
sib = pd.read_parquet(C.NV / "jg_dados/chuva/degrau1/sibh_series_diarias_62776800.parquet")
print("sibh_series colunas:", sib.columns.tolist(), sib.shape)
