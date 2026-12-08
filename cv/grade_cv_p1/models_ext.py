"""Fábrica estendida da CV anual do P1: LSTM_PETdist e, para o resto, o create_model congelado.

LSTM_PETdist (controle de informação, plano final.md, seção 3.4): a LSTM distribuída do P1
recebendo também a ETP de cada unidade, a mesma forçante evaporativa que o TOPMODEL recebe.
Entrada por passo: [log1p(P por unidade), hora, mês, log1p(ETP por unidade)], com
input_size = 2n + 2; oculto, camadas, dropout e decodificador iguais aos da LSTM do P1
(LSTMDistributed, modo de previsão, sem o ramo contínuo). A capacidade não é igualada:
o texto declara isso. A LSTM_PET do P1 (média simples da ETP, 1 canal) fica como está.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from ttd_scs_lstm.models.models import create_model


class LSTMPETDist(nn.Module):
    """LSTM distribuída com a ETP por unidade como entrada (controle de informação)."""

    def __init__(self, n_otto: int, hidden_size: int = 64, num_layers: int = 2,
                 dropout: float = 0.1, horizon: int = 1):
        super().__init__()
        self.n_otto = n_otto
        self.hidden_size = hidden_size
        self.horizon = horizon
        self.use_pet = True            # o treinador só passa a ETP com use_pet ou topmodel
        self.name = "LSTM_PETdist"

        input_size = 2 * n_otto + 2
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        self.decoder = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, horizon),
        )

    def forward(self, precip: torch.Tensor, hour: torch.Tensor, month: torch.Tensor,
                pet: torch.Tensor | None = None) -> Dict[str, torch.Tensor]:
        assert pet is not None, "LSTM_PETdist exige a ETP por unidade no forward"
        assert pet.shape == precip.shape, (tuple(pet.shape), tuple(precip.shape))
        x = torch.cat([torch.log1p(precip), hour.unsqueeze(-1), month.unsqueeze(-1),
                       torch.log1p(pet)], dim=-1)
        lstm_out, _ = self.lstm(x)
        pred_log = self.decoder(lstm_out[:, -1, :])
        pred = torch.expm1(F.relu(pred_log))
        return {'pred': pred_log, 'pred_exp': pred}

    def get_learned_params(self) -> Dict[str, float]:
        return {}


def create_model_ext(model_type: str, **kw) -> nn.Module:
    """'lstm_petdist' aqui; todo o resto no create_model congelado do pacote."""
    if model_type.lower() == 'lstm_petdist':
        n_otto = len(kw['cn_values'])
        model = LSTMPETDist(n_otto=n_otto, hidden_size=kw.get('hidden_size', 64),
                            num_layers=kw.get('num_layers', 2), dropout=kw.get('dropout', 0.1),
                            horizon=kw.get('horizon', 1))
        return model.to(kw.get('device', 'cuda'))
    return create_model(model_type=model_type, **kw)
