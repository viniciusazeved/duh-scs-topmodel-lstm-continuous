"""Utilidades comuns do portão de dados da segunda bacia (JG e Buri).

Caminhos, cliente da ANA (cópia do CaBRA_H em vendor/, sem edição) com a credencial lida em tempo de execução do
.env original, sem copiar, imprimir ou gravar o valor, e gravação dos brutos de cada chamada em JSON Lines
comprimido (um registro por chamada: endpoint, parâmetros, hora, situação e resposta).
"""

from __future__ import annotations

import gzip
import json
import logging
import os
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

RAIZ = Path(__file__).resolve().parents[1]  # .../portao_JG
CODIGO = RAIZ / "codigo"
DADOS = RAIZ / "dados"
SAIDA = RAIZ / "saida"
VENDOR = CODIGO / "vendor"
ENV_CRED = Path(r"<CABRA_H_ROOT>\.env")
SCRATCH_BACIA2 = Path(
    r"<TEMP>"
    r"\scratchpad\bacia2"
)
GPKG_BACIAS = SCRATCH_BACIA2 / "cabrah_copia" / "subbacias_anadem_streamlit.gpkg"

EP_INVENTARIO = "/HidroInventarioEstacoes/v1"
EP_TELEM_V2 = "/HidroinfoanaSerieTelemetricaAdotada/v2"
EP_CHUVA = "/HidroSerieChuva/v1"
EP_COTAS = "/HidroSerieCotas/v1"
EP_VAZAO = "/HidroSerieVazao/v1"
EP_CURVA = "/HidroSerieCurvaDescarga/v1"
EP_RESUMO = "/HidroSerieResumoDescarga/v1"
EP_PERFIL = "/HidroSeriePerfilTransversal/v1"

# o logger do CaBRA_H imprime em INFO o começo do token; WARNING evita isso
os.environ.setdefault("CABRA_H_LOG_LEVEL", "WARNING")
sys.path.insert(0, str(VENDOR))

from cabra_h.ana.client_rest import ANAAPIError, HidroWebClient  # noqa: E402
from cabra_h.ana.settings import ANASettings  # noqa: E402

log = logging.getLogger("portao")


def configura_log(nome: str) -> None:
    """Log em arquivo (dados/logs) e no terminal, sem credencial."""
    (DADOS / "logs").mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    log.setLevel(logging.INFO)
    for h in list(log.handlers):
        log.removeHandler(h)
    fh = logging.FileHandler(DADOS / "logs" / f"{nome}.log", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    log.addHandler(fh)
    log.addHandler(sh)


def cliente() -> HidroWebClient:
    """Cliente REST da ANA com a credencial lida do .env original em tempo de execução."""
    if not ENV_CRED.exists():
        raise SystemExit("arquivo de credencial da ANA não encontrado no caminho combinado")
    settings = ANASettings(_env_file=str(ENV_CRED))
    return HidroWebClient(settings=settings)


def agora_utc() -> str:
    return datetime.now(tz=timezone.utc).isoformat(timespec="seconds")


def chama(cli: HidroWebClient, endpoint: str, params: dict[str, Any], tentativas: int = 4) -> tuple[str, Any]:
    """GET autenticado. Devolve (situação, payload). Situação: 'ok' ou 'erro:<mensagem curta>'.

    O cliente do CaBRA_H já re-tenta erro de rede e 5xx e re-autentica em 401. Aqui só se acrescenta uma
    segunda camada de espera para 4xx transitório (401 persistente da API oscilando) e se registra o resto.
    """
    ultimo = ""
    for k in range(tentativas):
        try:
            return "ok", cli._get(endpoint, params=params)
        except ANAAPIError as e:
            ultimo = str(e)[:400]
            if " 401" in ultimo or "-> 401" in ultimo:
                time.sleep(5 * (k + 1))
                continue
            return f"erro:{ultimo}", None
        except Exception as e:  # rede ou 5xx que esgotou as tentativas do cliente
            ultimo = f"{type(e).__name__}: {str(e)[:300]}"
            time.sleep(5 * (k + 1))
    return f"erro:{ultimo}", None


class GravadorBruto:
    """Acrescenta um registro por chamada num .jsonl.gz (seguro entre threads)."""

    def __init__(self, caminho: Path) -> None:
        caminho.parent.mkdir(parents=True, exist_ok=True)
        self.caminho = caminho
        self._trava = threading.Lock()

    def grava(self, endpoint: str, params: dict[str, Any], situacao: str, payload: Any) -> None:
        reg = {"endpoint": endpoint, "params": params, "hora_utc": agora_utc(), "situacao": situacao,
               "payload": payload}
        linha = json.dumps(reg, ensure_ascii=False) + "\n"
        with self._trava, gzip.open(self.caminho, "at", encoding="utf-8") as f:
            f.write(linha)


def le_bruto(caminho: Path) -> list[dict[str, Any]]:
    regs: list[dict[str, Any]] = []
    with gzip.open(caminho, "rt", encoding="utf-8") as f:
        for linha in f:
            linha = linha.strip()
            if linha:
                regs.append(json.loads(linha))
    return regs


def itens(payload: Any) -> list[dict[str, Any]]:
    if not isinstance(payload, dict):
        return []
    it = payload.get("items")
    if it is None:
        return []
    if isinstance(it, dict):
        return [it]
    return list(it)
