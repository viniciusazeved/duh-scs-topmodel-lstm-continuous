"""Utilidades da etapa 3 do Preto (chuva V2 do 58585000): caminhos, cliente da ANA, gravação de brutos, log e hash.

Cópia da jg_dados/codigo/chuva_comum.py (etapa 3 da JG) em que só mudam esta docstring e o bloco de constantes de
caminho (a bacia, sem o portão da JG, mais o endpoint dos convencionais); o resto do módulo é igual ao da JG, conferido
por AST no c03_copiar_origem_etapa3.py.

O cliente da ANA é a cópia do CaBRA_H em `vendor/` (ver `origem/ORIGEM_ETAPA3.md`), o mesmo código que baixou a
telemetria do P1. A credencial é lida em tempo de execução do `.env` original do CaBRA_H, sem cópia, impressão ou
gravação do valor.

Cópia para a V2c_P (preto_dados/codigo/v2c/, critério 1.3 de ../../chuva_v2c/CRITERIOS_V2C_P.md): só mudam esta
docstring e as constantes de caminho. COD passa a ser esta pasta (logs e cópias em origem/); PRETO sobe um nível a
mais; CHUVA continua a pasta da etapa 3, só lida (postos, grades, critérios e a V2_P); entra CHUVA_V2C, a pasta das
saídas. A V2c_P não usa o cliente da ANA (nem o vendor/).
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

COD = Path(__file__).resolve().parent             # V2c_P: .../preto_dados/codigo/v2c (logs; cópias em origem/)
PRETO = COD.parents[1]                            # .../nova_versao/preto_dados
NV = PRETO.parent                                 # .../nova_versao
CHUVA = PRETO / "chuva"                           # V2c_P: etapa 3, só leitura
CHUVA_V2C = PRETO / "chuva_v2c"                   # V2c_P: saídas
BRUTOS = CHUVA / "brutos"
INTER = CHUVA / "_intermediarios"
ESTATICOS = PRETO / "estaticos"
FORCANTES = PRETO / "forcantes"
JG_DADOS = NV / "jg_dados"                        # só leitura (registros e h5 da JG)
ENV_CRED = Path(r"<CABRA_H_ROOT>\.env")
TESE_QC = Path(r"D:\Tese\experimentos\chuva_qc")
EP_TELEM_V2 = "/HidroinfoanaSerieTelemetricaAdotada/v2"
EP_CHUVA = "/HidroSerieChuva/v1"

# o logger do CaBRA_H imprime em INFO o andamento da autenticação; WARNING basta aqui
os.environ.setdefault("CABRA_H_LOG_LEVEL", "WARNING")
if str(COD / "vendor") not in sys.path:
    sys.path.insert(0, str(COD / "vendor"))


class Tee:
    """Repete a saída do terminal num arquivo de log (logs_v0X.txt)."""

    def __init__(self, caminho: Path) -> None:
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
    sys.stdout = Tee(COD / f"logs_{nome}.txt")
    print(f"\n===== {nome} iniciado em {agora_local()} =====")


def agora_local() -> str:
    return datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")


def agora_utc() -> str:
    return datetime.now(tz=timezone.utc).isoformat(timespec="seconds")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def settings():
    from cabra_h.ana.settings import ANASettings
    if not ENV_CRED.exists():
        raise SystemExit("arquivo de credencial da ANA não encontrado no caminho combinado")
    return ANASettings(_env_file=str(ENV_CRED))


def cliente_sync():
    from cabra_h.ana.client_rest import HidroWebClient
    return HidroWebClient(settings=settings())


def chama(cli, endpoint: str, params: dict[str, Any], tentativas: int = 4) -> tuple[str, Any]:
    """GET autenticado (mesma camada extra de espera do portão para 401 transitório)."""
    from cabra_h.ana.client_rest import ANAAPIError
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
    """Um registro por chamada num .jsonl.gz (endpoint, parâmetros, hora, situação, resposta)."""

    def __init__(self, caminho: Path) -> None:
        caminho.parent.mkdir(parents=True, exist_ok=True)
        self.caminho = caminho
        self._trava = threading.Lock()

    def grava(self, endpoint: str, params: dict[str, Any], situacao: str, payload: Any) -> None:
        reg = {"endpoint": endpoint, "params": params, "hora_utc": agora_utc(), "situacao": situacao,
               "payload": payload}
        with self._trava, gzip.open(self.caminho, "at", encoding="utf-8") as f:
            f.write(json.dumps(reg, ensure_ascii=False) + "\n")


def le_bruto(caminho: Path) -> list[dict[str, Any]]:
    regs = []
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
    return [it] if isinstance(it, dict) else list(it)


def grava_json(caminho: Path, obj: Any) -> None:
    caminho.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
