"""Cópias sem edição de `origem/`: leitura do ORIGEM.md e conferência do SHA-256.

O `ORIGEM.md` é gravado pelo `scripts/c00_copiar_origem.py`. Cada linha da tabela traz a cópia (caminho
relativo a `origem/`), o uso (`importado` ou `referencia`), o papel, a origem, o tamanho e os SHA-256 da
origem e da cópia. Ao importar o `p1nv`, `preparar_importados` confere as cópias de `origem/importados`
e só então põe essa pasta no início do `sys.path`, para que `ttd_scs_lstm` e `gpuq_progress` venham das
cópias conferidas (DESENHO_CODIGO.md, seção 1.1). As cópias de referência são conferidas pelos testes.
"""

from __future__ import annotations

import hashlib
import logging
import re
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from p1nv.caminhos import ARQ_ORIGEM_MD, DIR_ORIGEM

log = logging.getLogger(__name__)

USOS: tuple[str, ...] = ("importado", "referencia")
SUBPASTA_IMPORTADOS = "importados"
MODULOS_IMPORTADOS: tuple[str, ...] = ("ttd_scs_lstm", "gpuq_progress")
IGNORADOS: frozenset[str] = frozenset({"__pycache__"})

_LINHA = re.compile(
    r"^\| `(?P<copia>[^`]+)` \| (?P<uso>importado|referencia) \| (?P<papel>[^|]*) \| `(?P<origem>[^`]+)` \| "
    r"(?P<tamanho>\d+) \| `(?P<sha_origem>[0-9a-f]{64})` \| `(?P<sha_copia>[0-9a-f]{64})` \| (?P<igual>sim|NÃO) \|$"
)


class ErroOrigem(RuntimeError):
    """Cópia de `origem/` ausente, alterada, fora do ORIGEM.md, ou módulo importado de outro lugar."""


@dataclass(frozen=True)
class EntradaOrigem:
    """Uma linha da tabela de cópias do ORIGEM.md."""

    copia: str
    uso: str
    papel: str
    origem: str
    tamanho: int
    sha256_origem: str
    sha256_copia: str
    igual: bool


def sha256_arquivo(caminho: Path) -> str:
    """Devolve o SHA-256 hexadecimal de um arquivo, lido em blocos de 1 MiB."""
    h = hashlib.sha256()
    with caminho.open("rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def ler_origem_md(caminho: Path = ARQ_ORIGEM_MD) -> list[EntradaOrigem]:
    """Lê a tabela de cópias do ORIGEM.md; recusa arquivo ausente, tabela vazia ou cópia repetida."""
    if not caminho.is_file():
        raise ErroOrigem(f"{caminho} não existe; rode scripts/c00_copiar_origem.py")
    entradas = []
    for linha in caminho.read_text(encoding="utf-8").splitlines():
        m = _LINHA.match(linha)
        if m:
            entradas.append(
                EntradaOrigem(
                    copia=m["copia"],
                    uso=m["uso"],
                    papel=m["papel"].strip(),
                    origem=m["origem"],
                    tamanho=int(m["tamanho"]),
                    sha256_origem=m["sha_origem"],
                    sha256_copia=m["sha_copia"],
                    igual=m["igual"] == "sim",
                )
            )
    if not entradas:
        raise ErroOrigem(f"{caminho}: nenhuma cópia na tabela")
    nomes = [e.copia for e in entradas]
    repetidas = sorted({n for n in nomes if nomes.count(n) > 1})
    if repetidas:
        raise ErroOrigem(f"{caminho}: cópias repetidas {repetidas}")
    return entradas


def conferir_copias(entradas: Iterable[EntradaOrigem], dir_origem: Path = DIR_ORIGEM) -> list[str]:
    """Confere existência, tamanho e SHA-256 de cada cópia contra o ORIGEM.md; devolve os problemas."""
    problemas = []
    for e in entradas:
        if not e.igual or e.sha256_origem != e.sha256_copia:
            problemas.append(f"{e.copia}: o ORIGEM.md registra cópia diferente da origem")
        caminho = dir_origem / e.copia
        if not caminho.is_file():
            problemas.append(f"{e.copia}: ausente em {dir_origem}")
            continue
        if caminho.stat().st_size != e.tamanho:
            problemas.append(f"{e.copia}: tamanho {caminho.stat().st_size}, o ORIGEM.md diz {e.tamanho}")
        elif sha256_arquivo(caminho) != e.sha256_copia:
            problemas.append(f"{e.copia}: SHA-256 diferente do ORIGEM.md")
    return problemas


def arquivos_fora_da_lista(entradas: Iterable[EntradaOrigem], pasta: Path, dir_origem: Path = DIR_ORIGEM) -> list[str]:
    """Lista os arquivos de `pasta` (dentro de `dir_origem`) que o ORIGEM.md não tem, fora `__pycache__`."""
    listados = {e.copia for e in entradas}
    sobra = []
    for p in sorted(pasta.rglob("*")):
        rel = p.relative_to(dir_origem)
        if p.is_file() and not IGNORADOS.intersection(rel.parts) and rel.as_posix() not in listados:
            sobra.append(rel.as_posix())
    return sobra


def preparar_importados(arq_origem_md: Path = ARQ_ORIGEM_MD, dir_origem: Path = DIR_ORIGEM) -> Path:
    """Confere as cópias de `origem/importados` e põe a pasta no início do `sys.path`; devolve a pasta.

    Falha (ErroOrigem) se uma cópia faltar ou mudar, se houver arquivo não listado na pasta ou se
    `ttd_scs_lstm` ou `gpuq_progress` já tiverem sido importados de outro lugar.
    """
    pasta = (dir_origem / SUBPASTA_IMPORTADOS).resolve()
    importados = [e for e in ler_origem_md(arq_origem_md) if e.uso == "importado"]
    fora = [e.copia for e in importados if not e.copia.startswith(f"{SUBPASTA_IMPORTADOS}/")]
    problemas = [f"{c}: uso importado fora de {SUBPASTA_IMPORTADOS}/" for c in fora]
    problemas += conferir_copias(importados, dir_origem)
    if pasta.is_dir():
        problemas += [f"{c}: fora do ORIGEM.md" for c in arquivos_fora_da_lista(importados, pasta, dir_origem)]
    for nome in MODULOS_IMPORTADOS:
        modulo = sys.modules.get(nome)
        arquivo = getattr(modulo, "__file__", None)
        if arquivo is not None and not Path(arquivo).resolve().is_relative_to(pasta):
            problemas.append(f"{nome} já importado de {arquivo}, fora de {pasta}")
    if problemas:
        raise ErroOrigem("origem/importados com problema: " + "; ".join(problemas))
    if str(pasta) not in sys.path:
        sys.path.insert(0, str(pasta))
    log.debug("origem/importados conferido (%d cópias) e posto no sys.path", len(importados))
    return pasta
