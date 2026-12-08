"""Caminhos fixos da pasta do modelo, calculados a partir da posição deste arquivo.

O pacote mora em `modelo/src/p1nv` e só se instala em modo editável, então `RAIZ_MODELO` é sempre a pasta
`nova_versao/modelo` de onde o código foi instalado (no notebook ou no CENAPAD). Os caminhos de dado não
ficam aqui: vêm de `configs/bacias.yaml` (DESENHO_CODIGO.md, seção 1.1).
"""

from pathlib import Path

RAIZ_MODELO: Path = Path(__file__).resolve().parents[2]

DIR_SRC: Path = RAIZ_MODELO / "src"
DIR_CONFIGS: Path = RAIZ_MODELO / "configs"
DIR_ORIGEM: Path = RAIZ_MODELO / "origem"
DIR_ORIGEM_IMPORTADOS: Path = DIR_ORIGEM / "importados"
DIR_ORIGEM_REFERENCIA: Path = DIR_ORIGEM / "referencia"
DIR_SCRIPTS: Path = RAIZ_MODELO / "scripts"
DIR_TESTES: Path = RAIZ_MODELO / "tests"
DIR_PBS: Path = RAIZ_MODELO / "pbs"
DIR_CONGELAMENTO: Path = RAIZ_MODELO / "congelamento"

# Saídas, criadas pelo código quando for gravar (fora do manifesto do código; cada uma tem os seus hashes).
DIR_ESTAGIO1: Path = RAIZ_MODELO / "estagio1"
DIR_RUNS: Path = RAIZ_MODELO / "runs"
DIR_ANALISE: Path = RAIZ_MODELO / "analise"

ARQ_ORIGEM_MD: Path = RAIZ_MODELO / "ORIGEM.md"
ARQ_MANIFESTO: Path = RAIZ_MODELO / "MANIFESTO.tsv"
ARQ_DEPOSITO: Path = DIR_CONGELAMENTO / "DEPOSITO.json"
