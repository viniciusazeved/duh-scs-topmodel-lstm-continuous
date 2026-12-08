"""Chuva V1 e V2 generalizadas (etapa 3): bacia, EPSG e período como parâmetros.

Replica linha a linha, sem mudar a conta, três scripts da tese (cópias sem edição em `origem/`):
- `27_idw_telem.py`: IDW dinâmico por hora (peso 1/d^p do centroide ao posto, d mínimo de 50 m, só postos com dado,
  pesos renormalizados, sem raio, teto de 305 mm/h);
- `28_qc_postos.py`: QC por regra, R0 a R4, referência pela IDW dos 8 convencionais mais próximos;
- `26_constroi_forcante.py`: V2, volume diário convencional (7 h a 7 h local) com o padrão horário da V1, do IMERG ou
  uniforme, R0 reaplicado.

O que muda, e só isto (CRITERIOS_V2_JG.md):
1. EPSG métrico, pastas, período dos convencionais e grade de saída viram parâmetros (o original fixava 31983, as cópias
   do Preto e 2021 a 2025).
2. R4: limiar de anos max(3, ceil(0,6 n)) para n >= 3 anos válidos (critério 3.6). Para n de 3 a 5 é a regra do Preto.
3. V2, hora sem posto (critério 4.4): o dia convencional com alguma hora sem telemétrico válido recebe o volume das
   horas dele no índice pelo padrão do IMERG (ou uniforme). No Preto a contagem é zero e a reprodução não muda.
4. A V2 é montada num índice horário completo (do menor ao maior instante entre a série telemétrica e a grade), para que
   a hora sem nenhum registro também conte como hora sem posto. Sem lacuna na série telemétrica, é o índice do original.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import ceil

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point

TZ = pd.Timedelta(hours=3)


@dataclass(frozen=True)
class Params:
    cap: float = 305.0            # R0, mm/h
    r1_cob: float = 0.5
    r1_razao: float = 3.0
    r1_excesso: float = 50.0      # mm
    r2_cob: float = 0.8
    r2_ref_min: float = 40.0      # mm
    r2_razao: float = 0.2
    r3_hora: float = 50.0         # mm/h
    r3_viz_frac: float = 0.2
    r3_n_viz: int = 3
    r3_dia_razao: float = 3.0
    r3_par_km: float = 2.0
    r3_par_frac: float = 1 / 3
    r4_alto: float = 2.0
    r4_min_anos: int = 3
    r4_frac_anos: float = 0.6     # única adaptação da JG (critério 3.6); no Preto, n <= 5 e o limiar fica 3
    r4_cob_ano: float = 0.8
    r4_min_meses_ref: int = 9
    n_conv: int = 8
    min_conv: int = 3
    dmin_ref: float = 500.0
    par_km: float = 5.0


PARAMS = Params()


# ---------------------------------------------------------------- geometria (idw_telem.py e qc_postos.py)

def xy(meta: pd.DataFrame, cods: list[str], epsg: int) -> tuple[pd.Series, pd.Series]:
    m = meta.reindex(cods)
    g = gpd.GeoSeries([Point(lo, la) for lo, la in zip(m.lon.astype(float), m.lat.astype(float))], crs=4326).to_crs(epsg)
    return pd.Series([p.x for p in g], index=cods), pd.Series([p.y for p in g], index=cods)


def idw(piv: pd.DataFrame, px: np.ndarray, py: np.ndarray, c: np.ndarray, ordem: list[str], *, power: float = 2.0,
        dmin: float = 50.0, cap: float = 305.0, mascara: pd.DataFrame | None = None,
        sem_posto_nan: bool = False) -> tuple[pd.DataFrame, dict]:
    """Igual ao idw_telem.idw: chuva hora x ottobacia; `mascara` True = posto-hora retirado pelo QC."""
    m = piv.to_numpy(np.float64).copy()
    n_teto = int(np.nansum(m > cap))
    m[m > cap] = np.nan
    if mascara is not None:
        m[mascara.reindex(index=piv.index, columns=piv.columns).fillna(False).to_numpy(bool)] = np.nan
    presente = (~np.isnan(m)).astype(np.float64)
    m0 = np.nan_to_num(m, nan=0.0)
    d = np.maximum(np.hypot(c[:, 0:1] - px[None, :], c[:, 1:2] - py[None, :]), dmin)
    w = 1.0 / d**power
    num, den = m0 @ w.T, presente @ w.T
    chuva = np.where(den > 0, num / np.where(den == 0, 1, den), np.nan if sem_posto_nan else 0.0)
    info = {"n_teto": n_teto, "horas_sem_posto": int((den <= 0).all(axis=1).sum()),
            "postos_hora_validos": int(presente.sum())}
    return pd.DataFrame(chuva, index=piv.index, columns=ordem), info


# ---------------------------------------------------------------- QC (qc_postos.py)

def dia_convencional(idx_local: pd.DatetimeIndex, desloc_dias: int) -> pd.DatetimeIndex:
    return (idx_local + pd.Timedelta(hours=17)).normalize() + pd.Timedelta(days=desloc_dias)


def casa_convencao(m0: pd.DataFrame, conv: pd.DataFrame, meta: pd.DataFrame, p: Params, epsg: int) -> dict:
    tel, cs = list(m0.columns), [c for c in conv.columns if c in meta.index]
    tx, ty = xy(meta, tel, epsg)
    cx, cy = xy(meta, cs, epsg)
    corr = {0: [], -1: []}
    pares = []
    for t in tel:
        d = np.hypot(cx - tx[t], cy - ty[t])
        for c in d.index[(d <= p.par_km * 1000) & (d.index != t)]:
            for k in corr:
                dd = m0[t].groupby(dia_convencional(m0.index, k)).sum(min_count=20)
                j = pd.concat([dd, conv[c]], axis=1, join="inner").dropna()
                if len(j) > 200:
                    corr[k].append(j.corr().iloc[0, 1])
                    if k == 0:
                        pares.append((t, c))
    med = {k: float(np.median(v)) if v else np.nan for k, v in corr.items()}
    return {"desloc_dias": max(med, key=lambda k: -np.inf if np.isnan(med[k]) else med[k]),
            "corr_mediana": med, "n_pares": len(corr[0]), "pares": pares}


def referencia(conv: pd.DataFrame, meta: pd.DataFrame, alvo: list[str], p: Params, epsg: int) -> pd.DataFrame:
    cs = [c for c in conv.columns if c in meta.index]
    cx, cy = xy(meta, cs, epsg)
    ax, ay = xy(meta, alvo, epsg)
    out = pd.DataFrame(index=conv.index, columns=alvo, dtype=float)
    for a in alvo:
        cand = [c for c in cs if c != a]
        d = np.hypot(cx[cand] - ax[a], cy[cand] - ay[a]).clip(lower=p.dmin_ref)
        viz = d.sort_values().index[: p.n_conv]
        w = 1.0 / d[viz] ** 2
        v = conv[viz]
        ok = v.notna()
        ref = (v.fillna(0) * w).sum(axis=1) / (ok * w).sum(axis=1).replace(0, np.nan)
        out[a] = ref.where(ok.sum(axis=1) >= p.min_conv)
    return out


def limiar_r4(n: int, p: Params) -> int:
    """Anos acima de 2,0 para o posto sair, com n anos válidos (n >= r4_min_anos)."""
    return max(p.r4_min_anos, ceil(p.r4_frac_anos * n - 1e-9))


def qc(piv: pd.DataFrame, meta: pd.DataFrame, conv: pd.DataFrame, epsg: int,
       p: Params = PARAMS) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Aplica R0 a R4 (igual ao qc_postos.qc). `piv`: hora (UTC) x posto; `conv`: dia convencional x posto."""
    cods = list(piv.columns)
    m0 = piv.copy()
    m0.index = m0.index.tz_convert(None) - TZ
    marc = []
    mask = np.zeros(piv.shape, dtype=bool)
    col = {c: i for i, c in enumerate(cods)}

    r0 = (m0 > p.cap).to_numpy()
    mask |= r0
    for i, j in zip(*np.nonzero(r0)):
        marc.append((cods[j], str(m0.index[i]), "R0", float(m0.iat[i, j]), np.nan))
    m0 = m0.mask(r0)

    conv_info = casa_convencao(m0, conv, meta, p, epsg)
    k = conv_info["desloc_dias"]
    conv_m = conv.copy()
    conv_m.index = conv_m.index - pd.Timedelta(days=k) - pd.Timedelta(days=1)
    cm = conv_m.resample("MS").sum(min_count=1).where(conv_m.resample("MS").count() >= 28)
    ref_m = referencia(cm, meta, cods, p, epsg)
    ref_d = referencia(conv, meta, cods, p, epsg)

    mes = m0.index.to_period("M")
    tot_m = m0.groupby(mes).sum(min_count=1)
    horas_m = m0.groupby(mes).count()
    n_h = pd.Series([pp.days_in_month * 24 for pp in tot_m.index], index=tot_m.index)
    cob_m = horas_m.div(n_h, axis=0)
    ref_m.index = ref_m.index.to_period("M")
    ref_m = ref_m.reindex(tot_m.index)

    r1 = ((cob_m >= p.r1_cob) & (tot_m > p.r1_razao * ref_m) & (tot_m - ref_m > p.r1_excesso)).fillna(False)
    r2 = ((cob_m >= p.r2_cob) & (ref_m > p.r2_ref_min) & (tot_m < p.r2_razao * ref_m)).fillna(False)
    for regra, flag in (("R1", r1), ("R2", r2)):
        for c in cods:
            for per in flag.index[flag[c].to_numpy(bool)]:
                marc.append((c, str(per), regra, float(tot_m.at[per, c]), float(ref_m.at[per, c])))
                mask[np.asarray(mes == per), col[c]] = True

    tx, ty = xy(meta, cods, epsg)
    cs = [c for c in conv.columns if c in meta.index]
    cx, cy = xy(meta, cs, epsg)
    dia = dia_convencional(m0.index, k)
    tot_d = m0.groupby(dia).sum(min_count=1)
    ref_d = ref_d.reindex(tot_d.index)
    conv_d = conv.reindex(tot_d.index)
    for c in cods:
        outros = [o for o in cods if o != c]
        viz = list(np.hypot(tx[outros] - tx[c], ty[outros] - ty[c]).sort_values().index[: p.r3_n_viz])
        dpar = np.hypot(cx - tx[c], cy - ty[c])
        pares = [q for q in cs if q == c or dpar[q] <= p.r3_par_km * 1000]
        rol = m0[viz].rolling(3, center=True, min_periods=1)
        vmax = rol.max().max(axis=1, skipna=True).to_numpy()
        nviz = rol.count().max(axis=1).to_numpy()
        vals = m0[c].to_numpy()
        for i in np.nonzero(np.nan_to_num(vals) > p.r3_hora)[0]:
            if nviz[i] == 0 or not vmax[i] < p.r3_viz_frac * vals[i]:
                continue
            dd = dia[i]
            rd = ref_d.at[dd, c] if dd in ref_d.index else np.nan
            if not (pd.notna(rd) and tot_d.at[dd, c] > p.r3_dia_razao * rd):
                continue
            par = conv_d.loc[dd, pares].max() if pares and dd in conv_d.index else np.nan
            if pd.notna(par) and par >= p.r3_par_frac * tot_d.at[dd, c]:
                marc.append((c, str(m0.index[i]), "R3 mantida pelo par", float(vals[i]), float(par)))
                continue
            mask[i, col[c]] = True
            marc.append((c, str(m0.index[i]), "R3", float(vals[i]), float(rd)))

    ano = tot_m.index.year
    validos = tot_m.notna() & ref_m.notna()
    t_a = tot_m.where(validos).groupby(ano).sum(min_count=1)
    r_a = ref_m.where(validos).groupby(ano).sum(min_count=1)
    n_ref = validos.groupby(ano).sum()
    cob_a = horas_m.groupby(ano).sum().div(n_h.groupby(ano).sum(), axis=0)
    razao_a = (t_a / r_a).where((cob_a >= p.r4_cob_ano) & (n_ref >= p.r4_min_meses_ref))
    fora_r4, r4_det = [], {}
    for c in cods:
        validas = razao_a[c].dropna()
        n, n_alto = len(validas), int((validas > p.r4_alto).sum())
        sai = (n >= p.r4_min_anos and n_alto >= limiar_r4(n, p)) or (0 < n < p.r4_min_anos and n_alto == n)
        literal = (n >= p.r4_min_anos and n_alto >= ceil(p.r4_frac_anos * n - 1e-9)) or (0 < n < p.r4_min_anos and
                                                                                         n_alto == n)
        r4_det[c] = {"anos_validos": n, "anos_acima": n_alto, "limiar": (limiar_r4(n, p) if n >= p.r4_min_anos else n),
                     "sai": bool(sai), "sairia_pela_leitura_literal": bool(literal)}
        if sai:
            fora_r4.append(c)
            mask[:, col[c]] = True
            marc.append((c, "série inteira", "R4", np.nan, np.nan))

    tab = pd.DataFrame(marc, columns=["codigo", "periodo", "regra", "valor_mm", "referencia_mm"])
    tab["nome"] = tab.codigo.map(meta.nome)
    resumo = {"params": asdict(p), "convencao_data": {kk: v for kk, v in conv_info.items() if kk != "pares"},
              "pares_convencao": conv_info["pares"], "postos_fora_r4": fora_r4, "r4_detalhe": r4_det,
              "marcacoes": tab.groupby("regra").size().to_dict(),
              "razao_anual": {c: {int(a): (None if pd.isna(v) else round(float(v), 2)) for a, v in razao_a[c].items()}
                              for c in cods},
              "cobertura_anual": {c: {int(a): round(float(v), 3) for a, v in cob_a[c].items()} for c in cods}}
    extras = {"tot_m": tot_m, "ref_m": ref_m, "cob_m": cob_m, "razao_a": razao_a, "cob_a": cob_a, "desloc": k}
    resumo["_extras"] = extras
    return pd.DataFrame(mask, index=piv.index, columns=cods), tab, resumo


# ---------------------------------------------------------------- V2 (constroi_forcante.py)

def convencional_ottobacias(c: np.ndarray, conv: pd.DataFrame, meta: pd.DataFrame,
                            epsg: int) -> tuple[pd.DataFrame, pd.Series]:
    """IDW diário dinâmico dos convencionais nos centroides; NaN com menos de 3 postos no dia."""
    cs = [q for q in conv.columns if q in meta.index]
    conv = conv[cs]
    cx, cy = xy(meta, cs, epsg)
    w = 1.0 / np.maximum(np.hypot(c[:, 0:1] - cx.to_numpy()[None, :], c[:, 1:2] - cy.to_numpy()[None, :]), 50.0) ** 2
    m = conv.to_numpy(np.float64)
    pres = (~np.isnan(m)).astype(np.float64)
    den = pres @ w.T
    n = pres.sum(axis=1)
    val = np.where((den > 0) & (n[:, None] >= 3), (np.nan_to_num(m) @ w.T) / np.where(den == 0, 1, den), np.nan)
    return pd.DataFrame(val, index=conv.index), pd.Series(n, index=conv.index)


def constroi_v2(v1: pd.DataFrame, conv_o: pd.DataFrame, imerg: pd.DataFrame, cap: float = 305.0
                ) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """V2 como no constroi_forcante.constroi_v2, mais a regra da hora sem posto (critério 4.4).

    `v1`: índice horário UTC completo (sem lacuna); NaN em todas as ottobacias = hora sem posto.
    Devolve a V2, o resumo e o padrão por dia e ottobacia (1 telemétrico, 2 IMERG, 3 uniforme, 4 IMERG por falta de
    posto, 5 uniforme por falta de posto, 0 sem volume convencional).
    """
    local = v1.index.tz_convert(None) - TZ
    dia = dia_convencional(local, 0)
    chave = pd.Index(dia)
    v1a = v1.to_numpy(np.float64)
    ima = np.nan_to_num(imerg.reindex(v1.index).to_numpy(np.float64))
    dias, inv = np.unique(chave.to_numpy(), return_inverse=True)
    nd, no = len(dias), v1a.shape[1]
    soma_v1, soma_im, n_h = np.zeros((nd, no)), np.zeros((nd, no)), np.zeros((nd, no))
    np.add.at(soma_v1, inv, np.nan_to_num(v1a))
    np.add.at(soma_im, inv, ima)
    np.add.at(n_h, inv, (~np.isnan(v1a)).astype(float))
    n_idx = np.bincount(inv, minlength=nd).astype(float)[:, None] * np.ones((1, no))
    sem_posto = n_h < n_idx                                    # dia com alguma hora sem telemétrico (critério 4.4)
    n_vol = np.where(sem_posto, n_idx, n_h)
    cv = conv_o.reindex(pd.DatetimeIndex(dias)).to_numpy(np.float64) * np.minimum(n_vol, 24) / 24.0
    f = np.divide(cv, soma_v1, out=np.full_like(cv, np.nan), where=soma_v1 > 0)
    caso_tel = ~sem_posto & (soma_v1 >= 1.0) & (f >= 0.2) & (f <= 5.0)
    caso_im = ~caso_tel & (soma_im > 0)
    caso_un = ~caso_tel & ~caso_im
    v2 = np.full_like(v1a, np.nan)
    t, i, u = caso_tel[inv], caso_im[inv], caso_un[inv]
    fh, cvh = f[inv], cv[inv]
    v2[t] = (v1a * fh)[t]
    v2[i] = (cvh * np.divide(ima, soma_im[inv], out=np.zeros_like(ima), where=soma_im[inv] > 0))[i]
    v2[u] = (cvh / np.maximum(n_vol[inv], 1))[u]
    v2[np.isnan(cvh)] = np.nan
    sp_h = sem_posto[inv]
    v2[np.isnan(v1a) & ~sp_h] = np.nan                         # no original: v2[isnan(v1)] = nan (sem dia sem posto)
    n_cap = int(np.nansum(v2 > cap))
    v2[v2 > cap] = np.nan
    vol = np.nan_to_num(cv)
    tot = vol.sum()
    padrao = np.zeros((nd, no), dtype=np.int8)
    padrao[caso_tel] = 1
    padrao[caso_im & ~sem_posto] = 2
    padrao[caso_un & ~sem_posto] = 3
    padrao[caso_im & sem_posto] = 4
    padrao[caso_un & sem_posto] = 5
    padrao[np.isnan(cv)] = 0
    info = {"dias": int(nd), "dias_otto_conv_nan": int(np.isnan(cv).sum()),
            "dias_sem_posto": int(sem_posto[:, 0].sum()), "horas_sem_posto": int((~np.isnan(v1a)).sum(axis=1).__eq__(0).sum()),
            "frac_volume": {"telemetrico": float(vol[caso_tel].sum() / tot),
                            "imerg": float(vol[caso_im & ~sem_posto].sum() / tot),
                            "uniforme": float(vol[caso_un & ~sem_posto].sum() / tot),
                            "imerg_sem_posto": float(vol[caso_im & sem_posto].sum() / tot),
                            "uniforme_sem_posto": float(vol[caso_un & sem_posto].sum() / tot)},
            "fator_percentis_vol": {}, "horas_otto_acima_100": int(np.nansum(v2 > 100)),
            "max_mm_h": float(np.nanmax(v2)), "horas_otto_acima_cap_viraram_nan": n_cap}
    ff, ww = f[caso_tel], vol[caso_tel]
    o = np.argsort(ff)
    cum = np.cumsum(ww[o]) / ww.sum()
    info["fator_percentis_vol"] = {str(q): round(float(ff[o][np.searchsorted(cum, q)]), 3) for q in (0.05, 0.25, 0.5,
                                                                                                    0.75, 0.95)}
    pad = pd.DataFrame(padrao, index=pd.DatetimeIndex(dias), columns=v1.columns)
    return pd.DataFrame(v2, index=v1.index, columns=v1.columns), info, pad


def c1_convencionais(piv: pd.DataFrame, conv: pd.DataFrame, cap: float = 305.0,
                     min_dias: int = 100) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mudança C1 (CRITERIOS_V2_JG.md, 23:23): série convencional de mesmo código de um telemétrico que correlaciona
    mais com a telemetria do próprio posto no dia civil local (0 h a 24 h) do que na janela de 7 h a 7 h não é leitura
    às 7 h e sai da rede convencional. Dia com 20 h ou mais de dado, depois do teto de 305 mm/h. Com menos de
    `min_dias` dias em comum, a série não é testada e fica. Devolve a rede convencional e a tabela do teste."""
    linhas, sai = [], []
    for c in [k for k in piv.columns if k in conv.columns]:
        s = piv[c].mask(piv[c] > cap)
        s.index = s.index.tz_convert(None) - TZ
        r = {"codigo": c}
        for nome, chave in (("corr_7h_a_7h", dia_convencional(s.index, 0)), ("corr_dia_civil", s.index.normalize())):
            dd = s.groupby(chave).sum(min_count=20)
            j = pd.concat([dd.rename("t"), conv[c].rename("c")], axis=1, join="inner").dropna()
            r[nome] = float(j.corr().iloc[0, 1]) if len(j) >= min_dias else np.nan
            r["dias_" + nome[5:]] = int(len(j))
        r["sai"] = bool(pd.notna(r["corr_7h_a_7h"]) and pd.notna(r["corr_dia_civil"])
                        and r["corr_dia_civil"] > r["corr_7h_a_7h"])
        # só relato (não decide): as mesmas correlações sem valores diários acima de 1.825 mm (recorde mundial de 24 h)
        cc = conv[c].where(conv[c] <= 1825.0)
        for nome, chave in (("corr_7h_a_7h_sem_impossivel", dia_convencional(s.index, 0)),
                            ("corr_dia_civil_sem_impossivel", s.index.normalize())):
            dd = s.groupby(chave).sum(min_count=20)
            j = pd.concat([dd.rename("t"), cc.rename("c")], axis=1, join="inner").dropna()
            r[nome] = float(j.corr().iloc[0, 1]) if len(j) >= min_dias else np.nan
        r["valores_acima_1825"] = int((conv[c] > 1825.0).sum())
        if r["sai"]:
            sai.append(c)
        linhas.append(r)
    return conv.drop(columns=sai), pd.DataFrame(linhas)


def contagem_aprovados(piv: pd.DataFrame, mask: pd.DataFrame, dentro: pd.Series, anos) -> pd.DataFrame:
    """Posto-ano com fração das horas do ano local com dado, bruta e depois da máscara R0 a R4 (critério 6.1).
    Mesma conta do v03 (Preto)."""
    m = piv.mask(mask.reindex(index=piv.index, columns=piv.columns).fillna(False).to_numpy(bool))
    m = m.mask(m > 305.0)
    m.index = m.index.tz_convert(None) - TZ
    bruto = piv.copy()
    bruto.index = bruto.index.tz_convert(None) - TZ
    linhas = []
    for a in anos:
        n_h = (pd.Timestamp(f"{a + 1}-01-01") - pd.Timestamp(f"{a}-01-01")) / pd.Timedelta(hours=1)
        sel_b = (bruto.index >= pd.Timestamp(f"{a}-01-01")) & (bruto.index < pd.Timestamp(f"{a + 1}-01-01"))
        sel_m = (m.index >= pd.Timestamp(f"{a}-01-01")) & (m.index < pd.Timestamp(f"{a + 1}-01-01"))
        vb = bruto.loc[sel_b].notna().sum() / n_h
        va = m.loc[sel_m].notna().sum() / n_h
        for cod in piv.columns:
            linhas.append({"ano": a, "codigo": cod, "dentro": bool(dentro.get(cod, False)),
                           "frac_bruta": round(float(vb[cod]), 4), "frac_aprovada": round(float(va[cod]), 4)})
    return pd.DataFrame(linhas)


def indice_completo(*indices: pd.DatetimeIndex) -> pd.DatetimeIndex:
    ini = min(i.min() for i in indices)
    fim = max(i.max() for i in indices)
    return pd.date_range(ini, fim, freq="h")
