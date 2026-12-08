"""Núcleo do I0 da nova versão do P1: forward com déficit inicial escolhido, passada contínua do TOPMODEL,
estado no início de cada hora, déficit de nível e fração saturada.

Adaptado em 02/12/2026 pelo Claude Code (Opus 5.5) do núcleo do piloto I0 de 18/11/2026
(revisao_joh/rodada1_2026-11-17/piloto_I0/codigo/i0_nucleo.py, SHA-256 5b7be406...). O diff contra o do piloto
está em i0/diff_i0_nucleo_vs_piloto.diff. Só inferência: nada aqui altera o código do modelo nem escreve arquivo.

Por que não há cópia do models.py: o TopmodelDiff do vendor (grade_cv_p1/vendor/ttd_scs_lstm/models/
topmodel_diff.py, linhas 185 e 206 a 211) já aceita o argumento S_bar_init no forward. O que falta é só repassá-lo, e o
forward de LSTMWithTTDTopmodel (models.py, ramo de forecasting, linhas 1021 a 1031) não o repassa. Em vez de copiar o
módulo, `forward_d0` abaixo repete esse ramo chamando os MESMOS submódulos do modelo carregado, com uma única mudança:
S_bar_init=s_bar_init na chamada do TOPMODEL. Com s_bar_init=None o caminho é o original (o portão do rodar_i0.py exige
igualdade bit a bit com o evaluate() do treinador). O diff textual contra o original sai de `diff_forward_vs_original()`.

`passada_continua` reescreve, passo a passo, as equações do TopmodelDiff._process_chunk (topmodel_diff.py, linhas
153 a 173), na mesma ordem de operações e com os mesmos tensores do modelo carregado, para um único "lote" (a grade da
forçante do fold em ordem cronológica). As provas A, B e C do rodar_i0.py conferem que ela reproduz o S_bar e a Pe da
camada original.

O que mudou em relação ao piloto: o rótulo do diff do forward; `estado_no_inicio` e `nivel_por_unidade` (braço
reposto no nível); `a_sat_area` no lugar de `a_sat_uniforme` (aceita um déficit por unidade); saem `nse`, `lognse` e
`pbias`, porque as métricas agora são do consolida da grade. `forward_d0`, `passada_continua` e o trecho original não
mudaram.
"""

from __future__ import annotations

import difflib
import inspect

import numpy as np
import torch
import torch.nn.functional as F

# Trecho original (models.py do vendor, LSTMWithTTDTopmodel.forward, ramo de forecasting), copiado literalmente
# para o diff; a verificação de que ele bate com o arquivo é feita em tempo de execução.
_ORIGINAL_RAMO_FORECASTING = '''        # forecasting (paridade B1: Q_routed = duh(Pe), Q_bf so drena o deficit interno)
        out = self.topmodel(precip, pet)
        Pe = out["Pe"]
        Q_routed = self.duh(Pe)
        x = self._montar_x(precip, Pe, Q_routed, hour, month,
                           Q_bf=self.topmodel.aggregate_to_basin(out["Q_bf"]) if self.baseflow else None,
                           S_bar=out["S_bar"])
        lstm_out, _ = self.lstm(x)
        last_hidden = lstm_out[:, -1, :]
        pred_log = self.decoder(last_hidden)
        pred = torch.expm1(F.relu(pred_log))
'''


def forward_d0(model, precip, hour, month, pet=None, s_bar_init=None):
    """Ramo de forecasting de LSTMWithTTDTopmodel.forward com déficit inicial escolhido.

    s_bar_init: None (padrão do modelo, 70 mm fixo no buffer) ou tensor (B, n_otto) / (1, n_otto) em mm.
    """
    if model.continuous:
        raise RuntimeError("forward_d0 cobre só o modo forecasting (continuous=False)")
    self = model
    if pet is None:
        pet = self._pet_from_month(month)
    # forecasting (paridade B1: Q_routed = duh(Pe), Q_bf so drena o deficit interno)
    out = self.topmodel(precip, pet, S_bar_init=s_bar_init)
    Pe = out["Pe"]
    Q_routed = self.duh(Pe)
    x = self._montar_x(precip, Pe, Q_routed, hour, month,
                       Q_bf=self.topmodel.aggregate_to_basin(out["Q_bf"]) if self.baseflow else None,
                       S_bar=out["S_bar"])
    lstm_out, _ = self.lstm(x)
    last_hidden = lstm_out[:, -1, :]
    pred_log = self.decoder(last_hidden)
    pred = torch.expm1(F.relu(pred_log))
    return {"pred": pred_log, "pred_exp": pred, "Pe": Pe, "S_bar": out["S_bar"], "A_sat": out["A_sat"]}


def confere_trecho_original(models_py_text: str) -> bool:
    """True se o trecho literal acima está no models.py lido (garante que o diff compara com o arquivo real)."""
    return _ORIGINAL_RAMO_FORECASTING in models_py_text


def diff_forward_vs_original() -> str:
    """Diff unificado entre o ramo original (models.py) e o corpo de forward_d0."""
    src = inspect.getsource(forward_d0).splitlines(keepends=True)
    # corpo a partir do comentário do ramo (mesmo ponto de partida do trecho original)
    ini = next(i for i, l in enumerate(src) if "forecasting (paridade B1" in l)
    fim = next(i for i, l in enumerate(src) if "pred = torch.expm1" in l) + 1
    # o original está num método e a cópia numa função: compara sem o recuo inicial de cada linha
    o_norm = [l.strip() + "\n" for l in _ORIGINAL_RAMO_FORECASTING.splitlines()]
    c_norm = [l.strip() + "\n" for l in src[ini:fim]]
    return "".join(difflib.unified_diff(
        o_norm, c_norm,
        fromfile="grade_cv_p1/vendor/ttd_scs_lstm/models/models.py: LSTMWithTTDTopmodel.forward (linhas 1021-1031)",
        tofile="grade_cv_p1/i0/i0_nucleo.py: forward_d0", lineterm="\n"))


@torch.no_grad()
def passada_continua(topmodel, P: torch.Tensor, PET: torch.Tensor, s0: torch.Tensor | float,
                     dt_hours: float = 1.0, guardar_pe: bool = True):
    """Passada contínua do TOPMODEL sobre a forçante do fold inteiro (ordem cronológica).

    Mesmas equações e mesma ordem de operações de TopmodelDiff._process_chunk, com lote 1.
    P, PET: (T, n_otto) mm/h no device do modelo. s0: déficit inicial (mm), escalar ou (n_otto,).
    Retorna S_pos (T, n_otto), o déficit DEPOIS de processar a hora t (igual à saída 'S_bar' da camada),
    e Pe (T, n_otto) se guardar_pe.
    """
    T_steps, n_otto = P.shape
    m = topmodel.m
    T_0 = topmodel.T_0
    temp = topmodel.sigmoid_temp
    twi_centers = topmodel.twi_centers.view(1, 1, -1)
    twi_mean = topmodel.twi_mean.view(1, -1, 1)
    twi_dist = topmodel.twi_dist.unsqueeze(0)
    et_scale = topmodel.et_scale
    s_min, s_max = topmodel.S_bar_min, topmodel.S_bar_max

    if torch.is_tensor(s0):
        S_bar = s0.reshape(1, -1).expand(1, n_otto).clone().to(device=P.device, dtype=P.dtype)
    else:
        S_bar = torch.full((1, n_otto), float(s0), device=P.device, dtype=P.dtype)

    S_out = torch.empty((T_steps, n_otto), device=P.device, dtype=P.dtype)
    Pe_out = torch.empty((T_steps, n_otto), device=P.device, dtype=P.dtype) if guardar_pe else None
    for t in range(T_steps):
        P_t = P[t:t + 1, :]                    # (1, n_otto)
        PET_t = PET[t:t + 1, :]                # (1, n_otto): PET por ottobacia, como no h5

        S_i = S_bar.unsqueeze(-1) + m * (twi_mean - twi_centers)
        sat_prob = torch.sigmoid(-S_i / temp)
        A_sat = (sat_prob * twi_dist).sum(dim=-1).clamp(0.0, 1.0)

        Pe_t = P_t * A_sat
        P_inf = P_t * (1.0 - A_sat)
        Q_bf_t = T_0 * torch.exp(-S_bar / m)
        ET_t = PET_t * torch.exp(-torch.relu(S_bar) / et_scale)

        S_bar = S_bar + (ET_t + Q_bf_t - P_inf) * dt_hours
        S_bar = S_bar.clamp(s_min, s_max)

        S_out[t] = S_bar[0]
        if guardar_pe:
            Pe_out[t] = Pe_t[0]
    return S_out, Pe_out


@torch.no_grad()
def estado_no_inicio(S_pos: torch.Tensor, s0: torch.Tensor | float) -> torch.Tensor:
    """S_prev[g]: déficit no INÍCIO da hora g (fim da hora g - 1); S_prev[0] = s0. Forma (T, n_otto).

    É o estado que a camada recebe como S_bar_init numa janela que começa na hora g.
    """
    n_otto = S_pos.shape[1]
    if torch.is_tensor(s0):
        primeira = s0.reshape(1, -1).expand(1, n_otto).to(device=S_pos.device, dtype=S_pos.dtype)
    else:
        primeira = torch.full((1, n_otto), float(s0), device=S_pos.device, dtype=S_pos.dtype)
    return torch.cat([primeira, S_pos[:-1]], dim=0)


@torch.no_grad()
def nivel_por_unidade(S_prev: torch.Tensor, horas: np.ndarray) -> np.ndarray:
    """Déficit de nível por unidade: média (em float64) de S_prev nas horas indicadas (índices globais)."""
    idx = torch.as_tensor(np.asarray(horas, dtype=np.int64), device=S_prev.device)
    return S_prev.index_select(0, idx).double().mean(dim=0).cpu().numpy()


@torch.no_grad()
def a_sat_area(topmodel, S: torch.Tensor, lote: int = 1024) -> np.ndarray:
    """Fração saturada média ponderada por área para cada linha de S (K, n_otto), em mm. Devolve (K,).

    Mesmas operações do passo da camada (S_i, sigmoide, soma nos bins do TWI, clamp), depois a média por área.
    """
    area = topmodel.area_km2
    w = (area / area.sum()).to(S.dtype)
    m, temp = topmodel.m, topmodel.sigmoid_temp
    twi_centers = topmodel.twi_centers.view(1, 1, -1)
    twi_mean = topmodel.twi_mean.view(1, -1, 1)
    twi_dist = topmodel.twi_dist.unsqueeze(0)
    out = []
    for b0 in range(0, S.shape[0], lote):
        S_b = S[b0:b0 + lote]
        S_i = S_b.unsqueeze(-1) + m * (twi_mean - twi_centers)
        A = (torch.sigmoid(-S_i / temp) * twi_dist).sum(dim=-1).clamp(0.0, 1.0)
        out.append((A * w).sum(dim=1).double().cpu())
    return torch.cat(out).numpy()


def mes_local(ts_utc: np.ndarray) -> np.ndarray:
    """Mês no fuso de Brasília (UTC-3), a convenção da análise da CV."""
    t = np.asarray(ts_utc, dtype=np.int64) - 3 * 3600
    return (t.astype("datetime64[s]").astype("datetime64[M]").astype(int) % 12) + 1
