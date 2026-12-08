"""b06: a chuva dos folds é bit a bit a do h5 final (dois folds por bacia, mais o h5 base)."""
import hashlib
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import h5py
import numpy as np
import comum as C

ALVOS = {
    "JG": (C.NV / "jg_dados/chuva/v2c3/chuva_v2c3_62776800.h5", C.NV / "jg_dados/dataset_v2c3",
           ["folds/fold_2020.h5", "folds/fold_2023.h5", "dataset_62776800_v2.h5"]),
    "Preto": (C.NV / "preto_dados/chuva_v2c/chuva_v2c_58585000.h5", C.NV / "preto_dados/dataset_v2c",
              ["folds/fold_2021.h5", "folds/fold_2024.h5", "dataset_58585000_v2.h5"]),
}
res = {}
for nome, (h5c, pasta, arqs) in ALVOS.items():
    print("=" * 80)
    print(nome, h5c.name, C.sha256(h5c))
    with h5py.File(h5c, "r") as f:
        ts = f["timestamps"][:]
        P = f["precipitation"][:]
        cob = [c.decode() if isinstance(c, bytes) else str(c) for c in f["cobacia"][:]]
    pos = {int(t): i for i, t in enumerate(ts)}
    r = {}
    for a in arqs:
        p = pasta / a
        with h5py.File(p, "r") as f:
            fonte = str(f.attrs.get("fontes", ""))
            cob_f = [c.decode() if isinstance(c, bytes) else str(c) for c in f["ottobacia/cobacia"][:]]
            assert cob_f == cob, f"ordem das unidades difere em {a}"
            for sp in ("train", "val", "test"):
                t2 = f[f"{sp}/timestamps"][:]
                P2 = f[f"{sp}/precipitation"][:]
                ii = np.array([pos[int(t)] for t in t2])
                ref = P[ii]
                igual = P2.dtype == ref.dtype and P2.shape == ref.shape and np.array_equal(P2.view(np.uint32), ref.view(np.uint32))
                h_a = hashlib.sha256(np.ascontiguousarray(P2).tobytes()).hexdigest()[:16]
                h_b = hashlib.sha256(np.ascontiguousarray(ref).tobytes()).hexdigest()[:16]
                print(f"  {a} {sp}: {P2.shape} {P2.dtype} de {t2[0]} a {t2[-1]}; bit a bit igual: {igual} ({h_a} | {h_b})")
                r[f"{a}:{sp}"] = bool(igual)
            print("   sha256 da chuva citado no fold confere:", C.sha256(h5c) in fonte)
            r[f"{a}:sha_citado"] = C.sha256(h5c) in fonte
    res[nome] = r
C.salva("b06_folds.json", res)
