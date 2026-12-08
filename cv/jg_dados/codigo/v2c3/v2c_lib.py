"""V2c da JG (regra de fonte e C2): biblioteca. Critérios em `../../chuva/v2c/CRITERIOS_V2C.md`; regra em
`../../../REGRA_FONTE_E_C2_CHUVA.md` (texto original e emenda das 02:45).

Não edita nada das etapas anteriores: `chuva_lib`, `v04_v1_v2_jg`, `v06_aceitacao`, `deg1_lib`, `deg1_pipeline` e
`dd01_diag_dia` são importados sem edição (rodar sempre com `python -I -B`). O `chuva_lib.py` não é copiado nem
estendido. Escreve só em `chuva/v2c/` e `codigo/v2c/`.

Cópia para a V2c3 (`codigo/v2c3/`, item 1 do `../../chuva/v2c3/CRITERIOS_V2C3.md`). Mudam só três coisas:
(i) a pasta de saída (SAIDA, padrão `chuva/v2c3/`) e a pasta da rede do item 1 (REDE) viram parâmetros, por
`configura()`; V2C continua sendo a pasta da V2c, só lida; (ii) `confere_regra()` confere a cadeia de SHA-256 da regra
(texto original e as quatro emendas), porque o arquivo da regra cresceu depois da V2c; (iii) as constantes da cadeia.
Os logs vão para `codigo/v2c3/`.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
V2C_COD = Path(__file__).resolve().parent             # .../jg_dados/codigo/v2c
COD = V2C_COD.parent                                   # .../jg_dados/codigo (só leitura)
JG = COD.parent                                        # .../jg_dados
NV = JG.parent                                         # .../nova_versao
for p in (COD / "degrau1" / "diag_dia", COD / "degrau1", COD):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import geopandas as gpd  # noqa: E402
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import chuva_lib as cl  # noqa: E402
import dd01_diag_dia as dd  # noqa: E402
import deg1_lib as dl  # noqa: E402
import deg1_pipeline as dp  # noqa: E402
from v04_v1_v2_jg import carrega_jg  # noqa: E402

CHUVA = JG / "chuva"
D1 = CHUVA / "degrau1"
DIAG = D1 / "diag_dia"
V2C = CHUVA / "v2c"
ESTATICOS = JG / "estaticos"
FORCANTES = JG / "forcantes"
REGRA = NV / "REGRA_FONTE_E_C2_CHUVA.md"
REGRA_SHA_ORIGINAL = "bcf31682b242649ef423339c583ee7fb33e959a8382035e580b4cb67870e8ea3"
REGRA_SHA_COMPLETO = "37d0f489b6d892c51891daaa00eb1e603d334deb86bff9c6af430054106d97cf"
# V2c3: cadeia de SHA-256 da regra (bytes do prefixo: SHA-256), do REGRA_FONTE_E_C2_CHUVA.sha256
REGRA_CADEIA = {4485: REGRA_SHA_ORIGINAL, 6680: REGRA_SHA_COMPLETO,
                8256: "4b7204a623829da5eddd7bd05c8205061db489da3c22eb427e6988ea81d2822d",
                10384: "51db4611f21c9adade895736650115701ca6cdf9a9db237abdc4c7c07b9d7884",
                14159: "93df25862e86dc7995cb5e3499f5cfbc0b4bb59a69cd295b3223396b81621c67"}
REGRA_SHA_0411 = REGRA_CADEIA[14159]
V2C3 = CHUVA / "v2c3"                                  # V2c3: pasta de saída padrão
SAIDA = V2C3                                           # V2c3: ver configura()
REDE = V2C3                                            # V2c3: pasta da rede do item 1 (saída do w01)
CRIT = V2C / "CRITERIOS_V2C.md"
EPSG = 31982
JAN0, JAN1 = pd.Timestamp("2015-12-01"), pd.Timestamp("2026-01-07")
SUL = ["02247196", "02247182", "02247198", "02247197"]
ANOS_C2 = range(2015, 2027)                            # critério 3.1: todos os anos de rótulo da janela
TZ = cl.TZ


class Tee:
    def __init__(self, caminho: Path) -> None:
        caminho.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(caminho, "a", encoding="utf-8")
        self.out = sys.stdout

    def write(self, s: str) -> int:
        self.out.write(s)
        self.f.write(s)
        self.f.flush()
        return len(s)

    def flush(self) -> None:
        self.out.flush()
        self.f.flush()


def inicia_log(nome: str) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stdout = Tee(V2C_COD / f"logs_{nome}.txt")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 400)
    pd.set_option("display.max_columns", 60)
    print(f"\n===== {nome} iniciado em {agora_local()} =====")


def agora_local() -> str:
    return datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha_criterios() -> str:
    return (V2C / "CRITERIOS_V2C.sha256").read_text(encoding="utf-8").split()[0]


def _default(o: Any):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp, datetime)):
        return o.isoformat()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def grava_json(caminho: Path, obj: Any) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    caminho.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=_default), encoding="utf-8")


def configura(saida: Path | None = None, rede: Path | None = None) -> None:
    """V2c3: pasta de saída e pasta da rede do item 1 (a do w01); sem argumento, as duas ficam em `chuva/v2c3/`."""
    global SAIDA, REDE
    SAIDA = Path(saida) if saida else V2C3
    REDE = Path(rede) if rede else SAIDA


def confere_regra() -> dict:
    """V2c3: confere a cadeia inteira (texto original, emendas das 02:45, 03:28, 03:58 e 04:11)."""
    txt = REGRA.read_bytes()
    r = {"bytes": len(txt), "sha_completo": hashlib.sha256(txt).hexdigest(),
         "sha_4485_bytes": hashlib.sha256(txt[:4485]).hexdigest(),
         "prefixos": {str(n): hashlib.sha256(txt[:n]).hexdigest() for n in REGRA_CADEIA}}
    r["confere"] = bool(len(txt) == max(REGRA_CADEIA)
                        and all(r["prefixos"][str(n)] == h for n, h in REGRA_CADEIA.items()))
    return r


def grupo(op: str) -> str:
    return dd.grupo_operadora(op)


# ------------------------------------------------------------------ entradas da etapa 3 (só leitura)

def dados() -> dict:
    """Entradas da etapa 3 (carrega_jg do v04) com a C1 aplicada às séries da ANA, como no v04."""
    d = carrega_jg()
    d["conv_ana_todos"] = d["conv"]
    d["conv_ana"], d["teste_c1"] = cl.c1_convencionais(d["piv"], d["conv"])
    with h5py.File(ESTATICOS / "estaticos_62776800.h5", "r") as f:
        d["area"] = f["ottobacia/area_km2"][:].astype(np.float64)
    ot = gpd.read_file(ESTATICOS / "ottobacias_62776800.gpkg").to_crs(EPSG)
    colc = next(x for x in ot.columns if x.lower().startswith("cobacia"))
    ot["cob"] = ot[colc].astype(str)
    d["ot_idx"] = ot.set_index("cob")
    return d


def le_rede(caminho_conv: Path, caminho_meta: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    conv = pd.read_parquet(caminho_conv)
    conv.index = pd.DatetimeIndex(conv.index)
    meta = pd.read_parquet(caminho_meta)
    meta["codigo"] = meta.codigo.astype(str)
    return conv, meta.set_index("codigo")


# ------------------------------------------------------------------ construção (QC e V1 numa rede; volume e V2 noutra)

def qc_v1(d: dict, conv_qc: pd.DataFrame, meta: pd.DataFrame, parar_se_37: bool = True) -> dict:
    """QC R0 a R4 e V1 como no v04 (critérios 2.1 e 2.2)."""
    piv, c, ordem, grade = d["piv"], d["c"], d["ordem"], d["grade"]
    mask, tab, res = cl.qc(piv, meta, conv_qc, EPSG)
    ext = res.pop("_extras")
    if parar_se_37 and res["convencao_data"]["desloc_dias"] != 0:
        raise SystemExit("PARADA (critério 2.1): o teste 3.7 dentro do QC deu deslocamento diferente de 0")
    px, py = cl.xy(meta, list(piv.columns), EPSG)
    v1, info_v1 = cl.idw(piv, px.to_numpy(), py.to_numpy(), c, ordem, mascara=mask, sem_posto_nan=True)
    idx = cl.indice_completo(piv.index, grade)
    v1c = v1.reindex(idx)
    v1g = v1c.reindex(grade).to_numpy(np.float32)
    info_v1 = {**info_v1, "horas_sem_posto_no_indice_completo": int(v1c.isna().all(axis=1).sum()),
               "horas_sem_posto_na_grade": int(v1c.reindex(grade).isna().all(axis=1).sum())}
    return {"mask": mask, "tab": tab, "res": res, "ext": ext, "v1c": v1c, "v1g": v1g, "info_v1": info_v1}


def volume_v2(d: dict, v1c: pd.DataFrame, conv_vol: pd.DataFrame, meta: pd.DataFrame) -> dict:
    """Volume diário (IDW dos convencionais) e V2 como no v04 (critério 4.1)."""
    c, grade = d["c"], d["grade"]
    conv_o, n_conv = cl.convencional_ottobacias(c, conv_vol, meta, EPSG)
    v2, info_v2, padrao = cl.constroi_v2(v1c, conv_o, d["imerg"])
    v2g = v2.reindex(grade).to_numpy(np.float32)
    nan_v2 = np.isnan(v2g).all(axis=1)
    info_grade = {"horas": int(len(grade)), "horas_nan": int(nan_v2.sum()),
                  "horas_nan_lista": [str(t) for t in grade[nan_v2][:200]], "horas_otto_nan": int(np.isnan(v2g).sum()),
                  "media_mm_h": float(np.nanmean(v2g)), "max_mm_h": float(np.nanmax(v2g))}
    nc = n_conv.reindex(pd.date_range("2016-01-01", "2025-12-31", freq="D"))
    por_dia = {str(a): {"min": int(g.min()), "mediana": float(g.median()), "max": int(g.max()),
                        "dias_menos_de_3": int((g < 3).sum())} for a, g in nc.groupby(nc.index.year)}
    return {"conv_o": conv_o, "n_conv": n_conv, "v2g": v2g, "padrao": padrao, "info_v2": info_v2,
            "info_grade": info_grade, "convencionais_por_dia": por_dia}


def grava_h5(destino: Path, d: dict, q: dict, v: dict, conv_vol: pd.DataFrame, versao: str, descricao: str,
             extras: dict) -> None:
    """Mesmos conjuntos e tipos do h5 da etapa 3 (v04), critério 4.2."""
    grade, ordem = d["grade"], d["ordem"]
    dias = v["padrao"].index
    destino.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(destino, "w") as f:
        f.create_dataset("timestamps", data=(grade.as_unit("s").asi8).astype(np.int64))
        f["timestamps"].attrs["descricao"] = "segundos UTC desde 1970, rotulo no inicio da hora (grade da etapa 2)"
        f.create_dataset("precipitation", data=v["v2g"], compression="gzip")
        f["precipitation"].attrs["descricao"] = descricao
        f.create_dataset("precipitation_v1", data=q["v1g"], compression="gzip")
        f["precipitation_v1"].attrs["descricao"] = ("V1, mm/h: telemetria ANA com QC por regra (R0-R4), IDW(p=2) "
                                                    "dinamica por hora, d>=50 m; NaN = hora sem posto; QC na rede do "
                                                    "item 1 da regra de fonte (antes da C2)")
        f.create_dataset("cobacia", data=np.array(ordem, dtype="S"))
        f.create_dataset("dias_convencionais", data=(pd.DatetimeIndex(dias).as_unit("s").asi8).astype(np.int64))
        f.create_dataset("padrao_v2", data=v["padrao"].to_numpy(np.int8), compression="gzip")
        f["padrao_v2"].attrs["codigos"] = ("0 sem volume convencional; 1 telemetrico (V1); 2 IMERG; 3 uniforme; "
                                           "4 IMERG por hora sem posto; 5 uniforme por hora sem posto")
        f.create_dataset("convencional_ottobacia_mm_dia", data=v["conv_o"].reindex(dias).to_numpy(np.float32),
                         compression="gzip")
        f.create_dataset("convencionais_no_dia", data=v["n_conv"].reindex(dias).fillna(0).to_numpy(np.int16))
        f.attrs.update({"bacia": "62776800", "epsg_metrico": EPSG, "versao": versao,
                        "criterios": str(CRIT), "criterios_sha256": sha_criterios(),
                        "regra": str(REGRA), "regra_sha256_texto_original": REGRA_SHA_ORIGINAL,
                        "regra_sha256_com_emenda": REGRA_SHA_COMPLETO,
                        "qc_params": json.dumps(q["res"]["params"]), "postos_fora_r4": ",".join(q["res"]["postos_fora_r4"]),
                        "telemetricos": ",".join(d["piv"].columns), "convencionais": ",".join(conv_vol.columns),
                        "cap_mm_h": 305.0, "created": datetime.now().isoformat(timespec="seconds")})
        for k, val in extras.items():
            f.attrs[k] = val


def compara_h5(v1g: np.ndarray, v2g: np.ndarray, caminho: Path) -> dict:
    with h5py.File(caminho, "r") as f:
        b2, b1 = f["precipitation"][:], f["precipitation_v1"][:]
    out = {}
    for nome, a, b in (("precipitation", v2g, b2), ("precipitation_v1", v1g, b1)):
        na, nb = np.isnan(a), np.isnan(b)
        ok = ~na & ~nb
        out[nome] = {"mesmas_posicoes_nan": bool((na == nb).all()),
                     "dif_max_mm_h": float(np.max(np.abs(a[ok].astype(np.float64) - b[ok].astype(np.float64))))
                     if ok.any() else 0.0}
    out["passa"] = bool(all(v["mesmas_posicoes_nan"] and v["dif_max_mm_h"] <= 1e-6 for v in out.values()))
    return out


def compara_marcas(tab: pd.DataFrame, csv: Path) -> dict:
    e = pd.read_csv(csv, dtype={"codigo": str})
    e["codigo"] = [x.zfill(8) if x.isdigit() else x for x in e.codigo.astype(str)]
    a = tab[["codigo", "periodo", "regra"]].astype(str).sort_values(["codigo", "periodo", "regra"]).reset_index(drop=True)
    b = e[["codigo", "periodo", "regra"]].astype(str).sort_values(["codigo", "periodo", "regra"]).reset_index(drop=True)
    return {"linhas": int(len(a)), "linhas_referencia": int(len(b)), "iguais": bool(a.equals(b)),
            "por_regra": tab.regra.value_counts().to_dict()}


# ------------------------------------------------------------------ C2 (critério 3)

def grade_df(arr: np.ndarray, d: dict) -> pd.DataFrame:
    return pd.DataFrame(arr.astype(np.float64), index=d["grade"], columns=d["ordem"])


def testes_dia(d: dict, conv: pd.DataFrame, meta: pd.DataFrame, v1_df: pd.DataFrame,
               anos=ANOS_C2) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Os dois testes do item 2 da regra (critérios 3.2 a 3.4): contra a V1 e contra o IMERG da ottobacia do posto."""
    otto = dd.ottobacia_do_posto(meta, list(conv.columns), d["ot_idx"], d["ordem"], EPSG)
    cols = sorted(set(otto.ottobacia))
    t_v1 = dd.testa(conv, dd.referencias(v1_df, cols), otto, anos)
    t_im = dd.testa(conv, dd.referencias(d["imerg"], cols), otto, anos)
    return t_v1, t_im, otto


def junta_testes(t_v1: pd.DataFrame, t_im: pd.DataFrame) -> pd.DataFrame:
    cols = ["codigo", "ano", "ottobacia", "dias_conv", "n_k-1", "r_k-1", "n_k+0", "r_k+0", "n_k+1", "r_k+1", "classe",
            "k_melhor"]
    a = t_v1.reindex(columns=cols)
    b = t_im.reindex(columns=cols).drop(columns=["ottobacia", "dias_conv"])
    m = a.merge(b, on=["codigo", "ano"], suffixes=("_v1", "_im"))
    corr = (m.classe_v1 == "deslocado") & (m.classe_im == "deslocado") & (m.k_melhor_v1 == m.k_melhor_im)
    m["k_c2"] = np.where(corr, m.k_melhor_v1.fillna(0), 0).astype(int)
    return m


def aplica_c2(conv: pd.DataFrame, kmap: dict[tuple[str, int], int]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Critério 3.6: rótulo D do posto-ano corrigido passa a D − k; borda do ano pela regra da emenda (2c)."""
    cols_corr = sorted({c for c, _ in kmap})
    novos = {}
    lin, info = [], {}
    for c in cols_corr:
        s = conv[c].dropna()
        novo: dict[pd.Timestamp, float] = {}
        n_desc = 0
        for dia, val in s.items():
            a = dia.year
            k = int(kmap.get((c, a), 0))
            if k == 0:
                destino = dia
            else:
                destino = dia - pd.Timedelta(days=k)
                a2 = destino.year
                if not (a2 == a or int(kmap.get((c, a2), 0)) == k):
                    lin.append({"codigo": c, "tipo": "valor descartado (sairia do ano)", "rotulo_original": dia.date(),
                                "rotulo_novo": destino.date(), "ano": a, "k": k, "valor_mm": float(val)})
                    n_desc += 1
                    continue
            if destino in novo:
                raise SystemExit(f"PARADA (critério 3.6): dois valores no mesmo dia {destino.date()} em {c}")
            novo[destino] = float(val)
        ns = pd.Series(novo, dtype=float).sort_index()
        anos_corr = sorted({a for (cc, a), k in kmap.items() if cc == c and k != 0})
        antes = set(s.index[s.index.year.isin(anos_corr)])
        depois = set(ns.index[ns.index.year.isin(anos_corr)])
        for dia in sorted(antes - depois):
            lin.append({"codigo": c, "tipo": "dia com valor antes e ausente depois", "rotulo_original": dia.date(),
                        "rotulo_novo": None, "ano": dia.year, "k": int(kmap.get((c, dia.year), 0)),
                        "valor_mm": float(s[dia])})
        assert len(ns) == len(s) - n_desc, f"conservação de dias falhou em {c}"
        novos[c] = ns
        info[c] = {"dias_antes": int(len(s)), "dias_depois": int(len(ns)), "descartados": n_desc,
                   "anos_corrigidos": anos_corr}
    idx = conv.index
    for ns in novos.values():
        idx = idx.union(ns.index)
    out = conv.reindex(idx)
    for c, ns in novos.items():
        out[c] = ns.reindex(idx)
    return out, pd.DataFrame(lin), info


def casa_convencao_rede(d: dict, conv: pd.DataFrame, meta: pd.DataFrame) -> dict:
    """Teste 3.7 numa rede dada (critério 5.2): telemetria em hora local depois do R0, como dentro do QC."""
    m0 = d["piv"].copy()
    m0.index = m0.index.tz_convert(None) - TZ
    m0 = m0.mask(m0 > cl.PARAMS.cap)
    t = cl.casa_convencao(m0, conv, meta, cl.PARAMS, EPSG)
    return {"desloc_dias": int(t["desloc_dias"]), "corr_mediana": {str(k): v for k, v in t["corr_mediana"].items()},
            "n_pares": int(t["n_pares"]), "pares": [list(x) for x in t["pares"]], "passa": bool(t["desloc_dias"] == 0)}


# ------------------------------------------------------------------ relatos

def frac_padrao_ano(h5: Path, area: np.ndarray, anos=range(2016, 2026)) -> tuple[pd.DataFrame, dict]:
    """Critério 5.4: fração do volume da V2 por padrão horário, por ano de rótulo, ponderada pela área (a conta do
    critério 3.3 do diagnóstico), e a conferência sem ponderar contra o frac_volume da construção."""
    with h5py.File(h5, "r") as f:
        grade = pd.to_datetime(f["timestamps"][:].astype("int64"), unit="s", utc=True)
        padrao = f["padrao_v2"][:]
        conv_o = f["convencional_ottobacia_mm_dia"][:].astype(np.float64)
        dias = pd.to_datetime(f["dias_convencionais"][:].astype("int64"), unit="s")
    a = area / area.sum()
    loc = grade.tz_convert(None) - TZ
    n_h = pd.Series(1, index=cl.dia_convencional(loc, 0)).groupby(level=0).size().reindex(dias).fillna(0).to_numpy()
    cv = np.nan_to_num(conv_o) * np.minimum(n_h, 24)[:, None] / 24.0
    lin = []
    for ano in anos:
        sel = dias.year == ano
        vol = cv[sel] * a[None, :]
        tot = vol.sum()
        p = padrao[sel]
        lin.append({"ano": ano, "telemetrico": float(vol[p == 1].sum() / tot), "imerg": float(vol[p == 2].sum() / tot),
                    "uniforme": float(vol[p == 3].sum() / tot),
                    "sem_posto": float(vol[(p == 4) | (p == 5)].sum() / tot)})
    tot_all = cv.sum()
    conf = {"telemetrico": float(cv[padrao == 1].sum() / tot_all), "imerg": float(cv[padrao == 2].sum() / tot_all),
            "uniforme": float(cv[padrao == 3].sum() / tot_all)}
    return pd.DataFrame(lin), conf


def peso_classes(d: dict, conv: pd.DataFrame, meta: pd.DataFrame, tab: pd.DataFrame, anos) -> pd.DataFrame:
    """Critério 5.3: peso de cada classe no volume diário da bacia (critério 3.2 do diagnóstico)."""
    w, wv = dd.pesos(conv, meta, d["c"], d["area"], EPSG)
    return dd.peso_por_classe(w, wv, tab, anos)


def contagem_classes(tab: pd.DataFrame, anos) -> pd.DataFrame:
    t = tab[tab.ano.isin(list(anos))]
    r = t.groupby(["ano", "classe"]).size().unstack(fill_value=0)
    for k in ("alinhado", "deslocado", "indefinido", "sem teste"):
        if k not in r.columns:
            r[k] = 0
    return r[["alinhado", "deslocado", "indefinido", "sem teste"]]
