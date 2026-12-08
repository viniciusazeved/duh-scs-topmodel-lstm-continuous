"""b17: quais valores acima de 100 mm que restam (item a) vêm logo depois de lacuna no próprio posto."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import comum as C

pd.set_option("display.width", 220)
for b in (C.bacia_jg(), C.bacia_preto()):
    rede = C.le_rede(b.rede_final)
    a = pd.read_csv(C.SAIDA / f"a_valores_acima_100_{b.nome}.csv", dtype={"codigo": str})
    lac = []
    for _, r in a.iterrows():
        s = rede[r.codigo]
        i = rede.index.get_loc(pd.Timestamp(r.dia))
        k = i - 1
        while k >= 0 and np.isnan(s.iat[k]):
            k -= 1
        lac.append(i - 1 - k)
    a["lacuna_antes"] = lac
    x = a[a.lacuna_antes > 0][["codigo", "dia", "V", "lacuna_antes", "maior_viz_V", "v1_max_V", "im_max_V", "falha_em"]]
    print("=" * 80)
    print(b.nome, "valores > 100 mm logo depois de lacuna:", len(x), "de", len(a))
    print(x.round(3).to_string(index=False))
    C.salva(f"a_valores_acima_100_{b.nome}_com_lacuna.csv", a)
