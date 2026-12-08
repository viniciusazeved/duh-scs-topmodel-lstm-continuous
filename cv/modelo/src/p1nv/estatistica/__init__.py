"""Estatística da análise (DESENHO_CODIGO.md, seção 10.5; registro 6, 7, 8 e 9.3; tarefa B10).

Do valor de cada run ao veredito, na ordem do registro:

- `efeitos`: o pareamento por bacia, fold, semente e subconjunto; o efeito do ano (média das réplicas pareadas), o da
  bacia (média dos anos) e a síntese (média das bacias e média dos bacia-anos); a diferença de diferenças (Q3.1,
  regras 12 e 13) e as interações;
- `permutacao`: a permutação exata de sinal (2^k arranjos; síntese com o ano civil como unidade, 512 arranjos);
- `intervalos`: IC por t, IC da síntese por inversão do teste de permutação (exato), bootstrap da síntese (S18) e
  bootstrap condicional em dois estágios (S4);
- `tost`: equivalência por dois testes t unilaterais, margens ±0,047 (NSE), ±0,035 (logNSE) e ±8 (|PBIAS|);
- `multiplicidade`: Holm, interseção-união, a sequência fixa da família 2 e Benjamini-Hochberg (só triagem);
- `categorias`: as quatro categorias da 7.4 e a condição extra do Q1.2;
- `contraste`: as análises prontas por bacia, na síntese, na família 1, na família 2 (com o recuo lido do relatório
  do PD1 e as quatro leituras da sequência lado a lado, a registrada marcada), nas quatro células por fold e semente
  (regras 12 e 13), na diferença de diferenças de estruturas de réplica diferentes (Q3.1, `q21_*`) e nas três
  interações de forçante do Preto, com o gatilho da extensão (D-36);
- `pareamento_q11`: o pareamento do Q1.1 como objeto único e imutável (`PareamentoQ11`), de que saem o painel da
  regra 11 e o Q1.1 da família 1, com o SHA-256 canônico que os dois gravam e a conferência de que são o mesmo
  (sétima rodada da correção da B10);
- `leituras`: as regras de leitura da seção 8 que se leem de uma categoria (1 a 6, 11, 12 e 13), com o caso duplo
  lido como a votação de 26/11/2026 decidiu (D-02) e a regra 2 com os três comparadores exigidos (D-03), e o veredito
  da família 1 derivado da saída dela (`veredito_da_familia_1`), o único que a regra 11 qualifica (nona rodada);
- `sensibilidades`: S2 (a variância dentro do estudo do registro, D-20), S3, S5, S6 (o dezembro UTC, D-37) e S8;
  `influencia`: S7 e S12 com as marcas de `configs/marcas_ano.yaml`.
- `biblioteca`: os arquivos da biblioteca de análise (métricas e estatística) com o SHA-256 do conjunto, para o adendo
  datado da D21.

As contas são em numpy e scipy e as funções recebem números: nenhuma abre fold nem calcula métrica de dado real. A
configuração (`contrastes.yaml`, `bacias.yaml`, `marcas_ano.yaml`) só entra onde dito, e só `sensibilidades` e
`influencia` importam o calendário das métricas (que carrega o torch).
"""
