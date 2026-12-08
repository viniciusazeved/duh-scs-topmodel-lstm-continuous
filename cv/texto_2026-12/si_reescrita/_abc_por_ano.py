import pandas as pd, sys
sys.stdout.reconfigure(encoding="utf-8")
df = pd.read_csv(__import__("pathlib").Path(__file__).resolve().parents[2] / "grade_cv_p1" / "resultados" / "painel_por_ano.csv")
print(df.columns.tolist()[:20])
cfgcol = [c for c in df.columns if c.lower() in ("config","nome","configuracao")][0]
df = df[df["semente"].astype(str) == "media"]; abc = df[df[cfgcol].astype(str).str.startswith("ABC_")]
for b, g in abc.groupby("bacia"):
    t = g.pivot_table(index="ano", columns=cfgcol, values="nse")
    print(b); print(t.round(3).to_string())
    print("ano minimo por rede:", t.idxmin().to_dict())
    print("melhor rede por ano:", t.idxmax(axis=1).to_dict())
    print("amplitude entre redes por ano:", (t.max(axis=1)-t.min(axis=1)).round(3).to_dict())