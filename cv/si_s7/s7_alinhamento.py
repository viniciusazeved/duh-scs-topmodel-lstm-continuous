"""S7 do material suplementar do Paper 1 (nova versao): referencia temporal e alinhamento, nas duas bacias.

So CPU, so leitura dos h5 (nada e escrito fora de si_s7/). Calcula, por bacia:
  1. chuva media areal horaria, ponderada pela area das unidades (mesma conta do fig2_serie_vazao.py: P @ (area/soma));
  2. ciclo diurno medio da chuva por hora UTC e hora local (UTC-3), hora do pico e razao pico/media, em tres janelas:
     os anos do estudo (com vazao), a forcante inteira (com o lead-in) e o verao (dez a fev) dentro do estudo;
  3. correlacao cruzada chuva -> vazao (Pearson, na serie horaria inteira, so com pares validos, sem preencher falhas;
     na JG, fora as horas da mascara de pulsos): defasagens de 0 a 96 h (pedido) e de 0 a 240 h (so para confirmar
     onde fica o maximo), mais as negativas de -48 a -1 h (so para mostrar o sentido); r(k) = corr(chuva em t-k,
     vazao em t), ou seja, a chuva antecede a vazao em k horas e, se k < 0, a vazao antecede a chuva em |k| horas;
  4. tempo de concentracao medio ponderado pela area, dos atributos estaticos do h5 (ottobacia/tc_base_h e tc_manning_h).

Fonte: o h5 base de cada dataset (particao cronologica: cada hora aparece uma vez). Ele e conferido bit a bit contra o
fold que o fig2 le (precipitacao, uniao da vazao dos tres splits e mascara de pulsos), e o SHA-256 dos arquivos lidos
e comparado com o MANIFESTO.tsv do dataset.

Saidas (todas em si_s7/): resultados_s7.json, ciclo_diurno.csv, correlacao_cruzada.csv.

Rodar: uv run --no-project --with numpy --with pandas --with h5py python s7_alinhamento.py
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # analise leve: nao disputa CPU com os treinos da maquina

import hashlib
import json
import platform
import sys
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

NV = Path(r"D:\Artigo_JOH\artigo_simulacao\nova_versao")
SAIDA = NV / "si_s7"
SPLITS = ("train", "val", "test")  # ordem cronologica dentro do h5 base
LAG_PEDIDO = 96  # defasagem maxima pedida (h)
LAG_MAX = 240  # varredura estendida (h), so para confirmar onde fica o maximo
LAG_MIN = -48  # defasagens negativas (vazao antes da chuva), so para mostrar o sentido da correlacao
DESLOC_LOCAL_H = -3  # hora local = UTC-3 (horario padrao de Brasilia, fixo)
LAGS_REF = (0, 3, 6, 9, 12, 18, 24, 36, 48, 72, 96)
LAGS_NEG_REF = (-1, -3, -6, -12, -24, -48)
JANELAS_SAZONAIS_DIAS = (31, 61)  # suavizacao da climatologia por dia do ano (verificacao de sazonalidade)
LIM_TC_CAUDA_H = 50.0  # separa a cauda de Tc da JG (o Preto nao tem unidade acima de 22 h)

BACIAS = {
    "preto": dict(
        rotulo="Preto, Manuel Duarte (58585000)",
        pasta=NV / "preto_dados" / "dataset_v2c",
        base="dataset_58585000_v2.h5",
        fold="folds/fold_2021.h5",
        estudo=(2021, 2025),  # anos com vazao (os da validacao cruzada)
        forcante=(2020, 2025),  # grade inteira da forcante; 2020 e lead-in
        esperado=dict(n_horas=52608, n_unidades=182, vazao_media=66.6, horas_pulso=0, horas_chuva_nan=14,
                      horas_vazao_por_ano={2021: 8068, 2022: 8432, 2023: 6694, 2024: 8752, 2025: 8388}),
    ),
    "jg": dict(
        rotulo="Jacare-Guacu, Gaviao Peixoto (62776800)",
        pasta=NV / "jg_dados" / "dataset_v2c3",
        base="dataset_62776800_v2.h5",
        fold="folds/fold_2017.h5",
        estudo=(2017, 2023),
        forcante=(2016, 2025),  # 2016 e lead-in; 2024 e 2025 so tem forcante
        esperado=dict(n_horas=87672, n_unidades=137, vazao_media=27.7, horas_pulso=385, horas_chuva_nan=14,
                      horas_vazao_por_ano=None),
    ),
}


# ----------------------------------------------------------------------------------------------------------------
# utilidades
# ----------------------------------------------------------------------------------------------------------------
def sha256_arquivo(caminho: Path) -> str:
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def ler_manifesto(pasta: Path) -> dict[str, tuple[int, str]]:
    saida: dict[str, tuple[int, str]] = {}
    for linha in (pasta / "MANIFESTO.tsv").read_text(encoding="utf-8").splitlines():
        if not linha or linha.startswith("#") or linha.startswith("caminho"):
            continue
        caminho, tamanho, sha = linha.split("\t")
        saida[caminho] = (int(tamanho), sha)
    return saida


def para_json(x):
    """Converte numpy para tipos nativos; NaN vira None (JSON estrito)."""
    if isinstance(x, dict):
        return {str(k): para_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [para_json(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


# ----------------------------------------------------------------------------------------------------------------
# leitura
# ----------------------------------------------------------------------------------------------------------------
def ler_base(caminho: Path) -> dict:
    """Concatena train, val e test do h5 base (cada hora uma vez) e le os estaticos por unidade."""
    with h5py.File(caminho, "r") as f:
        d = dict(
            ts=np.concatenate([f[f"{s}/timestamps"][:] for s in SPLITS]),
            P=np.concatenate([f[f"{s}/precipitation"][:] for s in SPLITS]),
            Q=np.concatenate([f[f"{s}/streamflow"][:] for s in SPLITS]).astype("float64"),
            pm=np.concatenate([f[f"{s}/pulse_mask"][:] for s in SPLITS]).astype(bool),
            area=f["ottobacia/area_km2"][:].astype("float64"),
            tc_base=f["ottobacia/tc_base_h"][:].astype("float64"),
            tc_manning=f["ottobacia/tc_manning_h"][:].astype("float64"),
            cobacia=[c.decode("ascii") for c in f["ottobacia/cobacia"][:]],
            area_total_attr=float(f.attrs["area_total_km2"]),
            convencao_vazao=str(f.attrs["convencao_vazao"]),
            versao=str(f.attrs["versao"]),
            grade_attr=str(f.attrs["grade"]),
        )
    return d


def conferir_com_fold(caminho_fold: Path, d: dict) -> dict:
    """Mesma leitura do fig2 (precipitacao do split test e uniao da vazao dos tres splits), comparada bit a bit com a base."""
    with h5py.File(caminho_fold, "r") as f:
        ts_f = f["test/timestamps"][:]
        P_f = f["test/precipitation"][:]
        Q_f = np.full(ts_f.size, np.nan)
        for s in ("test", "val", "train"):
            q = f[f"{s}/streamflow"][:].astype("float64")
            Q_f = np.where(np.isfinite(Q_f), Q_f, q)
        masks = [f[f"{s}/pulse_mask"][:].astype(bool) for s in ("test", "val", "train")]
    mesma_grade = ts_f.size == d["ts"].size and bool(np.array_equal(ts_f, d["ts"]))
    return dict(
        mesma_grade=mesma_grade,
        precipitacao_igual=bool(mesma_grade and np.array_equal(P_f, d["P"], equal_nan=True)),
        vazao_uniao_dos_3_splits_igual=bool(mesma_grade and np.array_equal(Q_f, d["Q"], equal_nan=True)),
        mascara_igual_nos_3_splits=bool(all(np.array_equal(masks[0], m) for m in masks)),
        mascara_igual_a_base=bool(mesma_grade and np.array_equal(masks[0], d["pm"])),
    )


# ----------------------------------------------------------------------------------------------------------------
# calculos
# ----------------------------------------------------------------------------------------------------------------
def ciclo_diurno(serie: pd.Series) -> tuple[pd.DataFrame, dict]:
    """Media da chuva areal por hora do dia UTC (rotulo no inicio da hora), so com horas validas."""
    s = serie.dropna()
    g = s.groupby(s.index.hour)
    media = g.mean()
    n = g.count()
    media24 = float(media.mean())
    pico = int(media.idxmax())
    minimo = int(media.idxmin())
    df = pd.DataFrame({
        "hora_utc": media.index.values,
        "hora_local_utc_menos_3": (media.index.values + DESLOC_LOCAL_H) % 24,
        "chuva_media_mm_h": media.values,
        "razao_a_media_24h": media.values / media24,
        "n_horas_validas": n.values,
    })
    h90 = [int(h) for h in media.index[media.values >= 0.9 * media.max()]]
    resumo = dict(
        n_horas_validas=int(len(s)),
        media_mm_h=float(s.mean()),
        media_dos_24_valores_mm_h=media24,
        pico_hora_utc=pico,
        pico_hora_local=(pico + DESLOC_LOCAL_H) % 24,
        pico_mm_h=float(media.max()),
        razao_pico_media=float(media.max() / media24),
        minimo_hora_utc=minimo,
        minimo_hora_local=(minimo + DESLOC_LOCAL_H) % 24,
        minimo_mm_h=float(media.min()),
        razao_minimo_media=float(media.min() / media24),
        horas_utc_com_pelo_menos_90pct_do_pico=h90,
        horas_locais_com_pelo_menos_90pct_do_pico=[(h + DESLOC_LOCAL_H) % 24 for h in h90],
    )
    return df, resumo


def correlacao_cruzada(p: np.ndarray, q: np.ndarray, lags: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """r(k) = Pearson entre p(t-k) e q(t), so nos pares em que os dois sao finitos (sem preencher falhas).

    k > 0: a chuva antecede a vazao em k horas; k < 0: a vazao antecede a chuva em |k| horas.
    """
    r = np.empty(lags.size)
    n = np.empty(lags.size, dtype=int)
    for i, k in enumerate(lags):
        if k >= 0:
            x = p[: p.size - k] if k else p
            y = q[k:]
        else:
            x = p[-k:]
            y = q[: q.size + k]
        ok = np.isfinite(x) & np.isfinite(y)
        n[i] = int(ok.sum())
        r[i] = np.corrcoef(x[ok], y[ok])[0, 1]
    return r, n


def faixa_continua(lags: np.ndarray, r: np.ndarray, i: int, fracao: float) -> list[int]:
    """Faixa de defasagens, contigua ao maximo, em que r >= fracao * r_max."""
    lim = fracao * r[i]
    lo = hi = i
    while lo > 0 and r[lo - 1] >= lim:
        lo -= 1
    while hi < r.size - 1 and r[hi + 1] >= lim:
        hi += 1
    return [int(lags[lo]), int(lags[hi])]


def resumo_pico(lags: np.ndarray, r: np.ndarray) -> dict:
    ped = (lags >= 0) & (lags <= LAG_PEDIDO)
    pos = lags >= 0
    i_ped = int(np.argmax(np.where(ped, r, -np.inf)))
    i_ext = int(np.argmax(np.where(pos, r, -np.inf)))
    i_glob = int(np.argmax(r))
    return dict(
        pedido_0_a_96h=dict(defasagem_pico_h=int(lags[i_ped]), r_no_pico=float(r[i_ped]),
                            pico_na_borda_96h=bool(lags[i_ped] == LAG_PEDIDO)),
        estendido_0_a_240h=dict(defasagem_pico_h=int(lags[i_ext]), r_no_pico=float(r[i_ext]),
                                faixa_h_com_r_ate_1pct_do_pico=faixa_continua(lags, r, i_ext, 0.99),
                                faixa_h_com_r_ate_5pct_do_pico=faixa_continua(lags, r, i_ext, 0.95)),
        maximo_em_todo_o_intervalo_menos48_a_240h=dict(defasagem_h=int(lags[i_glob]), r=float(r[i_glob])),
    )


def estatisticas_vazao(q: pd.Series) -> dict:
    """Resumo da vazao horaria (m3/s) sobre as horas validas da serie dada."""
    return dict(n_horas=int(q.size), media_m3s=float(q.mean()), mediana_m3s=float(q.median()),
                q95_m3s=float(q.quantile(0.05)), maxima_m3s=float(q.max()), hora_da_maxima=str(q.idxmax()))


def anomalia_sazonal(serie: pd.Series, janela_dias: int) -> np.ndarray:
    """Tira da serie a climatologia por dia do ano (media de todos os anos, suavizada por media movel circular)."""
    doy = np.minimum(serie.index.day_of_year.values, 365)  # 29/fev e 31/dez entram no dia 365
    clim = serie.groupby(doy).mean().reindex(range(1, 366)).values
    meia = janela_dias // 2
    ext = np.concatenate([clim[-meia:], clim, clim[:meia]])
    suav = pd.Series(ext).rolling(janela_dias, center=True, min_periods=1).mean().values[meia:-meia]
    return serie.values - suav[doy - 1]


def mediana_ponderada(valores: np.ndarray, pesos: np.ndarray) -> float:
    o = np.argsort(valores)
    c = np.cumsum(pesos[o]) / pesos.sum()
    return float(valores[o][np.searchsorted(c, 0.5)])


def resumo_tc(area: np.ndarray, tc: np.ndarray, cobacia: list[str]) -> dict:
    w = area / area.sum()
    cauda = tc > LIM_TC_CAUDA_H
    ordem = np.argsort(tc)[::-1][:10]
    return dict(
        n_unidades=int(tc.size),
        media_ponderada_pela_area_h=float(np.sum(w * tc)),
        media_simples_h=float(tc.mean()),
        mediana_ponderada_pela_area_h=mediana_ponderada(tc, area),
        mediana_simples_h=float(np.median(tc)),
        minimo_h=float(tc.min()),
        maximo_h=float(tc.max()),
        quantis_simples_h={f"p{q}": float(np.percentile(tc, q)) for q in (5, 25, 50, 75, 95)},
        limite_da_cauda_h=LIM_TC_CAUDA_H,
        unidades_acima_do_limite=int(cauda.sum()),
        area_acima_do_limite_km2=float(area[cauda].sum()),
        area_acima_do_limite_pct=float(100 * area[cauda].sum() / area.sum()),
        media_ponderada_sem_as_acima_do_limite_h=float(np.sum(area[~cauda] * tc[~cauda]) / area[~cauda].sum()),
        dez_maiores=[dict(cobacia=cobacia[i], tc_h=float(tc[i]), area_km2=float(area[i])) for i in ordem],
    )


# ----------------------------------------------------------------------------------------------------------------
# uma bacia
# ----------------------------------------------------------------------------------------------------------------
def processar(chave: str, cfg: dict) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    pasta = cfg["pasta"]
    esp = cfg["esperado"]
    conferencias: list[dict] = []

    def conferir(item, esperado, observado, ok=None):
        ok = (esperado == observado) if ok is None else ok
        conferencias.append(dict(item=item, esperado=esperado, observado=observado, confere=bool(ok)))

    # arquivos lidos e SHA-256
    manifesto = ler_manifesto(pasta)
    h5_lidos = []
    for papel, rel in (("base", cfg["base"]), ("fold_de_conferencia", cfg["fold"])):
        caminho = pasta / rel
        sha = sha256_arquivo(caminho)
        man = manifesto.get(rel)
        h5_lidos.append(dict(papel=papel, caminho=str(caminho), bytes=caminho.stat().st_size, sha256=sha,
                             sha256_no_manifesto=man[1] if man else None,
                             confere_com_manifesto=bool(man and man[1] == sha)))
    d = ler_base(pasta / cfg["base"])
    fold = conferir_com_fold(pasta / cfg["fold"], d)

    # grade
    ts, P, Q, pm, area = d["ts"], d.pop("P"), d["Q"], d["pm"], d["area"]
    t = pd.to_datetime(ts, unit="s")  # naive; por convencao do dataset e UTC, rotulo no inicio da hora
    passos = np.unique(np.diff(ts))
    a0, a1 = cfg["forcante"]
    grade_ok = bool(passos.size == 1 and passos[0] == 3600 and t[0] == pd.Timestamp(f"{a0}-01-01")
                    and t[-1] == pd.Timestamp(f"{a1}-12-31 23:00"))
    conferir("grade horaria regular em UTC (passo 3600 s) de 01/01/" + str(a0) + " 00:00 a 31/12/" + str(a1) + " 23:00",
             True, grade_ok)
    conferir("numero de horas da grade", esp["n_horas"], int(ts.size))
    conferir("numero de unidades", esp["n_unidades"], int(area.size))
    conferir("area total (km2) igual ao atributo area_total_km2 do h5", round(d["area_total_attr"], 3),
             round(float(area.sum()), 3))

    # chuva areal (mesma conta do fig2: P @ (area / soma); NaN se alguma unidade for NaN)
    w = area / area.sum()
    pa = P.astype("float64") @ w
    lin_nan = np.isnan(P).any(axis=1)
    lin_todas = np.isnan(P).all(axis=1)
    nan_parcial = int((lin_nan & ~lin_todas).sum())
    conferir("linhas de chuva com NaN parcial (so linhas todas NaN)", 0, nan_parcial)
    conferir("horas sem chuva (NaN)", esp["horas_chuva_nan"], int(lin_nan.sum()))
    conferir("NaN da chuva igual ao NaN da chuva areal", True, bool(np.array_equal(np.isnan(pa), lin_nan)))
    nan_ini = str(t[lin_nan][0]) if lin_nan.any() else None
    nan_fim = str(t[lin_nan][-1]) if lin_nan.any() else None
    del P

    chuva = pd.Series(pa, index=t)
    vazao = pd.Series(Q, index=t)
    q_valida = vazao.notna()
    e0, e1 = cfg["estudo"]
    janela_estudo = (f"{e0}-01-01", f"{e1}-12-31 23:00")
    por_ano = q_valida.groupby(t.year).sum()
    horas_q_por_ano = {int(a): int(v) for a, v in por_ano.items()}

    conferir("vazao media (m3/s) arredondada a 0,1", esp["vazao_media"], round(float(np.nanmean(Q)), 1))
    conferir("horas de pulso (mascara)", esp["horas_pulso"], int(pm.sum()))
    conferir("horas de pulso dentro de horas com vazao valida", int(pm.sum()), int((pm & q_valida.values).sum()))
    conferir("nenhuma vazao valida fora dos anos do estudo", 0,
             int(q_valida[(t.year < e0) | (t.year > e1)].sum()))
    if esp["horas_vazao_por_ano"]:
        for ano, n_esp in esp["horas_vazao_por_ano"].items():
            conferir(f"horas com vazao em {ano} (LEIA-ME)", n_esp, horas_q_por_ano.get(ano))
    for chave_f, ok in fold.items():
        conferir(f"base x fold lido pelo fig2: {chave_f}", True, ok)
    for h in h5_lidos:
        conferir(f"SHA-256 de {h['papel']} igual ao MANIFESTO.tsv", True, h["confere_com_manifesto"])

    # 1. chuva areal
    ch_est = chuva[janela_estudo[0]:janela_estudo[1]].dropna()
    totais_anuais = ch_est.groupby(ch_est.index.year).sum()  # ano civil UTC; so as horas validas
    chuva_areal = dict(
        media_mm_h_no_estudo=float(ch_est.mean()),
        total_medio_anual_mm_no_estudo=float(totais_anuais.mean()),  # media dos totais anuais do estudo
        maximo_mm_h_no_estudo=float(ch_est.max()),
        media_mm_h_na_forcante_inteira=float(chuva.dropna().mean()),
        # totais por ano e fracao de out a mar, para conferir o texto do artigo
        totais_anuais_mm_no_estudo={int(a): float(v) for a, v in totais_anuais.items()},
        fracao_do_total_de_out_a_mar_no_estudo=float(
            ch_est[np.isin(ch_est.index.month, (10, 11, 12, 1, 2, 3))].sum() / ch_est.sum()),
    )

    # 2. ciclo diurno, em tres janelas: estudo (anos com vazao), forcante inteira (grade toda, com lead-in) e verao
    #    (dez a fev, dentro do estudo), que e a estacao do ciclo da regiao Sudeste descrito por Afonso et al. (2020)
    ch_estudo = chuva[janela_estudo[0]:janela_estudo[1]]
    janelas = {
        "estudo": (f"{e0}-{e1}", ch_estudo),
        "forcante_completa": (f"{a0}-{a1}", chuva),
        "verao_DJF": (f"{e0}-{e1}, dez a fev", ch_estudo[np.isin(ch_estudo.index.month, (12, 1, 2))]),
    }
    dfs_ciclo, ciclo_json = [], {}
    for nome, (periodo, serie) in janelas.items():
        df, resumo = ciclo_diurno(serie)
        df.insert(0, "periodo", periodo)
        df.insert(0, "janela", nome)
        df.insert(0, "bacia", chave)
        dfs_ciclo.append(df)
        resumo["periodo"] = periodo
        ciclo_json[nome] = resumo
    df_ciclo = pd.concat(dfs_ciclo, ignore_index=True)

    # 3. correlacao cruzada
    lags = np.arange(LAG_MIN, LAG_MAX + 1)
    pos_lag = {int(k): i for i, k in enumerate(lags)}  # defasagem em horas -> posicao no vetor
    p = chuva.values
    q_princ = Q.copy()
    q_princ[pm] = np.nan  # horas da mascara de pulsos ficam fora (Preto: mascara vazia)
    r_princ, n_princ = correlacao_cruzada(p, q_princ, lags)
    r_incl, _ = correlacao_cruzada(p, Q, lags)
    variantes = {"principal": r_princ, "sem_excluir_horas_de_pulso": r_incl}
    colunas_extra = {}
    for jan in JANELAS_SAZONAIS_DIAS:
        pa_an = anomalia_sazonal(chuva, jan)
        qa_an = anomalia_sazonal(pd.Series(q_princ, index=t), jan)
        r_an, _ = correlacao_cruzada(pa_an, qa_an, lags)
        variantes[f"anomalia_sem_ciclo_anual_{jan}d"] = r_an
        colunas_extra[f"r_anomalia_sem_ciclo_anual_{jan}d"] = r_an
    xc_json = {nome: resumo_pico(lags, r) for nome, r in variantes.items()}
    xc_json["principal"]["r_em_defasagens_de_referencia"] = {str(k): float(r_princ[pos_lag[k]]) for k in LAGS_REF}
    xc_json["principal"]["r_em_defasagens_negativas"] = {str(k): float(r_princ[pos_lag[k]]) for k in LAGS_NEG_REF}
    xc_json["principal"]["r_negativas_todas_abaixo_de_r_em_0h"] = bool(
        all(r_princ[pos_lag[k]] < r_princ[pos_lag[0]] for k in range(LAG_MIN, 0)))
    xc_json["principal"]["n_pares_em_0h"] = int(n_princ[pos_lag[0]])
    xc_json["principal"]["n_pares_em_96h"] = int(n_princ[pos_lag[LAG_PEDIDO]])
    xc_json["principal"]["n_pares_minimo_em_menos48_a_240h"] = int(n_princ.min())
    df_xc = pd.DataFrame({
        "bacia": chave,
        "defasagem_h": lags,
        "r_pearson": r_princ,
        "n_pares": n_princ,
        "intervalo_pedido_0_a_96h": (lags >= 0) & (lags <= LAG_PEDIDO),
        "r_sem_excluir_horas_de_pulso": r_incl,
        **colunas_extra,
    })

    # 4. tempo de concentracao
    tc_json = dict(
        tc_base_h=resumo_tc(area, d["tc_base"], d["cobacia"]),
        tc_manning_h=resumo_tc(area, d["tc_manning"], d["cobacia"]),
    )

    res = dict(
        rotulo=cfg["rotulo"],
        versao_do_dataset=d["versao"],
        h5_lidos=h5_lidos,
        conferencia_base_x_fold=fold,
        grade=dict(inicio_utc=str(t[0]), fim_utc=str(t[-1]), n_horas=int(ts.size), passo_s=[int(x) for x in passos],
                   atributo_grade_do_h5=d["grade_attr"]),
        convencao_da_vazao_no_h5=d["convencao_vazao"],
        unidades=dict(n=int(area.size), area_total_km2=float(area.sum())),
        chuva_nan=dict(horas=int(lin_nan.sum()), de=nan_ini, ate=nan_fim),
        vazao=dict(horas_validas=int(q_valida.sum()), media_m3s=float(np.nanmean(Q)), maxima_m3s=float(np.nanmax(Q)),
                   minima_m3s=float(np.nanmin(Q)), primeira_hora=str(t[q_valida.values][0]),
                   ultima_hora=str(t[q_valida.values][-1]), horas_validas_por_ano=horas_q_por_ano,
                   # estatisticas para conferir o texto do artigo; Q95 = vazao excedida em 95% das horas (percentil 5)
                   estatisticas_todas_as_horas_validas=estatisticas_vazao(vazao[q_valida]),
                   estatisticas_fora_da_mascara=estatisticas_vazao(vazao[q_valida & ~pd.Series(pm, index=t)])),
        pulsos=dict(horas_na_mascara=int(pm.sum()), horas_na_mascara_com_vazao=int((pm & q_valida.values).sum()),
                    horas_por_ano={int(a): int(v) for a, v in pd.Series(pm.astype(int), index=t).groupby(t.year).sum().items()}),
        chuva_areal=chuva_areal,
        ciclo_diurno=ciclo_json,
        correlacao_cruzada=xc_json,
        tempo_de_concentracao=tc_json,
        conferencias=conferencias,
    )
    return res, df_ciclo, df_xc


# ----------------------------------------------------------------------------------------------------------------
def main() -> None:
    SAIDA.mkdir(parents=True, exist_ok=True)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    resultados: dict = dict(
        gerado_em=datetime.now().astimezone().isoformat(timespec="seconds"),
        script=str(Path(__file__).resolve()),
        script_sha256=sha256_arquivo(Path(__file__).resolve()),
        ambiente=dict(python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__, h5py=h5py.__version__,
                      plataforma=platform.platform()),
        convencoes=dict(
            hora_utc="rotulo no inicio da hora, UTC (convencao dos h5)",
            hora_local="hora UTC menos 3 (horario padrao de Brasilia, fixo, sem horario de verao)",
            chuva_areal="media da chuva das unidades ponderada pela area (area_km2), em mm/h",
            ciclo_diurno="media da chuva areal por hora do dia (24 valores); razao pico/media = maior valor dividido pela media dos 24",
            janelas_do_ciclo_diurno="estudo = anos com vazao (os da validacao cruzada); forcante_completa = grade inteira, com o lead-in (Preto 2020; JG 2016) e, na JG, 2024 e 2025; verao_DJF = dez a fev dentro do estudo",
            correlacao_cruzada="r(k) = Pearson entre a chuva areal em t-k e a vazao em t, so pares com os dois finitos; k > 0: a chuva antecede a vazao em k h; k < 0: a vazao antecede a chuva em |k| h",
            horas_de_pulso="na JG, a vazao das horas da mascara pulse_mask fica fora (variante principal); no Preto a mascara e vazia",
            anomalia_sem_ciclo_anual="serie menos a climatologia por dia do ano (media dos anos, suavizada por media movel circular de 31 ou 61 dias)",
            tempo_de_concentracao="ottobacia/tc_base_h e tc_manning_h dos h5; media ponderada pela area das unidades",
        ),
        bacias={},
    )
    dfs_ciclo, dfs_xc = [], []
    for chave, cfg in BACIAS.items():
        res, df_ciclo, df_xc = processar(chave, cfg)
        resultados["bacias"][chave] = res
        dfs_ciclo.append(df_ciclo)
        dfs_xc.append(df_xc)

        c = res["ciclo_diurno"]["estudo"]
        c2 = res["ciclo_diurno"]["forcante_completa"]
        c3 = res["ciclo_diurno"]["verao_DJF"]
        x = res["correlacao_cruzada"]["principal"]
        tc = res["tempo_de_concentracao"]["tc_base_h"]
        print("=" * 100)
        print(f"{chave.upper()}  {cfg['rotulo']}")
        print(f"  chuva areal no estudo: {res['chuva_areal']['media_mm_h_no_estudo']:.4f} mm/h "
              f"({res['chuva_areal']['total_medio_anual_mm_no_estudo']:.0f} mm/ano)")
        print(f"  ciclo diurno (estudo {c['periodo']}): pico {c['pico_hora_utc']:02d} UTC = {c['pico_hora_local']:02d} local, "
              f"razao pico/media {c['razao_pico_media']:.3f}; minimo {c['minimo_hora_utc']:02d} UTC")
        print(f"  ciclo diurno (forcante {c2['periodo']}): pico {c2['pico_hora_utc']:02d} UTC = {c2['pico_hora_local']:02d} local, "
              f"razao {c2['razao_pico_media']:.3f}")
        print(f"  ciclo diurno (verao DJF, {c3['periodo']}): pico {c3['pico_hora_utc']:02d} UTC = {c3['pico_hora_local']:02d} local, "
              f"razao {c3['razao_pico_media']:.3f}; minimo {c3['minimo_hora_utc']:02d} UTC")
        print(f"  xcorr 0-96 h: pico em {x['pedido_0_a_96h']['defasagem_pico_h']} h, r={x['pedido_0_a_96h']['r_no_pico']:.4f} "
              f"(na borda: {x['pedido_0_a_96h']['pico_na_borda_96h']}); 0-240 h: pico em "
              f"{x['estendido_0_a_240h']['defasagem_pico_h']} h, r={x['estendido_0_a_240h']['r_no_pico']:.4f}, "
              f"faixa 99%: {x['estendido_0_a_240h']['faixa_h_com_r_ate_1pct_do_pico']}")
        g = x["maximo_em_todo_o_intervalo_menos48_a_240h"]
        print(f"    maximo em -48 a 240 h: {g['defasagem_h']} h (r={g['r']:.4f}); r(-48..-1) todos abaixo de r(0): "
              f"{x['r_negativas_todas_abaixo_de_r_em_0h']}; r(-24)={x['r_em_defasagens_negativas']['-24']:.4f}, "
              f"r(-48)={x['r_em_defasagens_negativas']['-48']:.4f}")
        for nome in ("sem_excluir_horas_de_pulso", "anomalia_sem_ciclo_anual_31d", "anomalia_sem_ciclo_anual_61d"):
            y = res["correlacao_cruzada"][nome]["estendido_0_a_240h"]
            print(f"    variante {nome}: pico em {y['defasagem_pico_h']} h, r={y['r_no_pico']:.4f}")
        print(f"  Tc base (media ponderada pela area): {tc['media_ponderada_pela_area_h']:.3f} h; "
              f"mediana ponderada {tc['mediana_ponderada_pela_area_h']:.3f} h; Tc Manning "
              f"{res['tempo_de_concentracao']['tc_manning_h']['media_ponderada_pela_area_h']:.3f} h")
        falhas = [k for k in res["conferencias"] if not k["confere"]]
        print(f"  conferencias: {len(res['conferencias']) - len(falhas)} ok, {len(falhas)} divergencia(s)")
        for k in falhas:
            print(f"    DIVERGENCIA: {k['item']}: esperado {k['esperado']}, observado {k['observado']}")

    pd.concat(dfs_ciclo, ignore_index=True).to_csv(SAIDA / "ciclo_diurno.csv", index=False, float_format="%.6f",
                                                    encoding="utf-8", lineterminator="\n")
    pd.concat(dfs_xc, ignore_index=True).to_csv(SAIDA / "correlacao_cruzada.csv", index=False, float_format="%.6f",
                                                 encoding="utf-8", lineterminator="\n")
    with open(SAIDA / "resultados_s7.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(para_json(resultados), f, ensure_ascii=False, indent=2)
        f.write("\n")
    print("Salvo em", SAIDA)


if __name__ == "__main__":
    main()
