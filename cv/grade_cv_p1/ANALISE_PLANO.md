# Plano de análise da nova versão do P1 (P0)

Gravado em 02/12/2026, antes de qualquer treino nos dados novos (o primeiro é o teste T1). Fonte: seção 2.8 do plano de 8 dias (`../plano_rapido_2026-12-02/final.md`), já com a crítica adversarial aplicada. O registro prévio saiu por decisão do Vinicius (02/12, 17:08): nada neste estudo é cego. Este arquivo fixa, antes do primeiro número, tudo o que dá para fixar (contrastes, testes, margens, leitura, falhas e cortes), e o texto do artigo diz isso. O SHA-256 deste arquivo fica em `ANALISE_PLANO.sha256`. Mudança depois do primeiro número só com adendo datado, motivo e indicação de que veio depois.

## 1. Desenho

- Bacias: Preto (58585000, 182 unidades) e Jacaré-Guaçu (62776800, 137 unidades).
- Validação cruzada por ano civil. Preto: teste em 2021 a 2025, validação no ano seguinte (2025 valida com 2021), treino nos outros três; 2020 só como aquecimento de forçante. JG: teste em 2017 a 2023, validação no ano seguinte (2023 valida com 2017), treino nos outros cinco.
- Protocolo do texto submetido, sem mudança: LSTM com oculto 64, 2 camadas, dropout 0,1; AdamW, lr 1e-3 (parâmetros físicos com 1e-2), weight decay 1e-5; lote 512, até 150 épocas, paciência 25, clip 1,0; ReduceLROnPlateau (fator 0,5, paciência 7, mínimo 1e-6); janela de 240 h, horizonte de 1 h; perda MSE em log1p mais 0,01 vez o MSE linear. Hiperparâmetros fixados a priori, iguais aos do submetido.
- Sementes 42, 43 e 44 em todo ano de teste.
- Horas pontuadas: as horas do ano de teste com vazão. Na JG, ficam fora as horas da máscara de pulsos de manobra das usinas (`pulse_mask`), em todos os modelos; essas horas também saem das janelas de treino e de validação. No Preto a máscara é vazia em 2021 a 2025.
- Plataforma: cada bacia roda numa placa só (Preto na RTX 3000 Ada; JG na RTX 2000 Ada, salvo o plano B do CENAPAD, que leva a bacia inteira para lá). Os dois braços de cada contraste, no mesmo ano e na mesma semente, rodam na mesma placa; o consolida confere o `gpu_name` e recusa par misto.

## 2. Unidade e efeito

- A unidade é o ano de teste.
- O efeito do ano é a média, nas três sementes, da diferença pareada (mesma semente, mesmo ano) da métrica entre os dois braços.
- O par ano × semente nunca é unidade (seria pseudorreplicação, crítica R3.7).

## 3. Métricas

- Calculadas nas horas pontuadas, a partir dos `predictions.npz` (fonte única): NSE (primária), KGE, logNSE, PBIAS e FLV, com as definições do texto submetido (Métodos 3.6 e SI S11, eq. S1 e S2).
- Para a equivalência do PBIAS vale o |PBIAS| de julho a outubro, em médias diárias.
- O conjunto de sementes (média das previsões das três sementes) entra só como descritivo.

## 4. Família principal (Holm só na síntese)

1. LSTM_DUH_Topmodel_PeOnly menos LSTM.
2. LSTM_DUH_Topmodel menos LSTM.
3. LSTM_DUH_SCS menos LSTM.
4. LSTM_DUH_SCS_PeOnly menos LSTM_DUH_SCS.
5. LSTM_DUH_Topmodel_PeOnly menos LSTM_PETdist.

Fixado agora como descritivo (sem Holm, p sem ajuste): LSTM_DUH_Topmodel_PeOnly menos LSTM_DUH_SCS_PeOnly, e os demais contrastes do parágrafo de 4.4 do texto.

## 5. Contrastes do PeDist (estimação, sem Holm)

- LSTM_DUH_Topmodel_PeOnly menos LSTM_DUH_Topmodel_PeDist: efeito de tirar a chuva bruta.
- LSTM_DUH_Topmodel_PeDist menos LSTM_DUH_Topmodel: efeito de espalhar a chuva efetiva pelas unidades.
- Leitura escrita antes (`D:\TTD_SCS_LSTM\EXPERIMENTO_M3_pedist.md`, l. 25 a 29): PeDist perto do PeOnly indica que o ganho vem da espacialização da Pe; PeDist perto do Topmodel normal indica que o ganho vem de fechar o atalho da chuva bruta. "Perto" quer dizer diferença com IC90 dentro de ±0,047 no NSE; fora disso, a leitura é a do sinal e do intervalo.
- Preto com as 3 sementes. JG só se a camada 1c rodar, com 1 semente, e o texto diz isso.

## 6. Teste

Permutação exata de sinal, bilateral (`p1nv.estatistica.permutacao`):

| Onde | Unidades de sinal | Menor p possível |
|---|---|---|
| Preto | 5 anos | 2/32 = 0,0625 |
| JG | 7 anos | 2/128 = 0,0156 |
| Síntese | 9 anos civis, 2017 a 2025 | 2/512 = 0,0039 |

- Síntese na forma "principal" (`p_permutacao_sintese`, `forma="principal"`): estatística ½ × (média dos anos da JG + média dos anos do Preto); cada ano da JG pesa 1/14 e cada ano do Preto 1/10; os anos comuns às duas bacias (2021 a 2023) trocam de sinal juntos. A forma "doze" (média dos 12 bacia-anos) sai como secundária.
- Holm só na síntese, sobre os 5 contrastes da família principal, descrito como controle de multiplicidade de um estudo de estimação.
- Por bacia: efeito, IC90 e p bruto, sem "firme" nem "confirmatório". O Preto é a bacia onde as perguntas nasceram (a CV da tese, com a vazão deslocada, já tinha dado ali o contraste 1 em -0,009, IC90 de -0,038 a +0,020); a JG é a bacia nova. O texto diz isso.

## 7. Intervalos e equivalência

- IC90 por inversão da permutação (`intervalos.ic_por_inversao`), por bacia e na síntese. No Preto o IC95 por inversão é ilimitado (piso de 0,0625), por isso o texto usa IC90 em toda parte.
- Equivalência com α = 0,05 (IC90). Margens fixadas como constantes no consolida (não lidas de registro): ±0,047 no NSE; ±0,035 no logNSE; ±8 pontos no |PBIAS| de julho a outubro, em médias diárias.
- Justificativa no texto: 0,047 é cerca de 5% da variância da vazão horária observada, pela definição do NSE, e é da ordem da dispersão entre sementes. Âncoras numéricas antigas (0,815 ± 0,047 entre sementes; LSTM 0,76 contra Lumped 0,67) só com a ressalva de que vêm de rodadas com a vazão deslocada (ADENDO D2).
- Leitura da equivalência: sensibilidade de 0,03 a 0,06 no SI (`tost.tost_por_margem`); por bacia, o TOST por t (`tost.tost`); na síntese, a leitura no conjunto inteiro da inversão (`intervalos.equivalencia_pela_inversao`).

## 8. Leitura dos resultados

- Diferença: p de Holm < 0,05 na síntese e média do efeito com o mesmo sinal nas duas bacias, escrita como estimativa com intervalo.
- Equivalência: IC90 da síntese dentro da margem e as médias das duas bacias também dentro da margem.
- Inconclusivo: qualquer outro caso, dito assim. É o desfecho provável (com 3 sementes e 12 bacia-anos, a meia largura do IC90 fica perto da margem), e o texto é escrito para ele.

## 9. Descritivos, sem teste formal

- Degraus 1 a 4 da cadeia (informação); LSTM_DUH e LSTM_DUH_Fixed (roteamento); LSTM_PET; LSTM_DUH_Topmodel_Baseflow e física pura (só no Preto); FLV e logNSE por contraste; janela de 720 h; ABC; GR4H por fold.
- I0, em três braços sobre os mesmos pontos salvos dos PeOnly do TOPMODEL: padrão (reposição em 70 mm a cada janela, como no treino); reposto no nível (déficit médio da corrida contínua, calculado nas horas de treino, por unidade e por fold); transportado (o estado segue de uma janela para a outra). "Transportado menos reposto no nível" é a memória; "reposto no nível menos padrão" é o volume. Leitura assimétrica: memória positiva sustenta a dinâmica do estado, memória nula não a refuta (o estado contínuo fica fora da distribuição de treino). O PBIAS total sai junto.
- s_tc aprendido lido contra a tabela do T2b (`resultados/t2b/RESUMO_T2B.md`); na JG, com s_tc acima de 2,8, a fração da massa fora de 240 h entra como limitação, com o número.

## 10. Falhas

- O treinador conta os lotes pulados por época e grava a contagem no `results.json`.
- Falha: mais de 1% de lotes pulados em alguma época, previsão não finita, NSE não finito ou saída sem resultado.
- Uma falha repete uma vez, com a mesma semente. Se falhar de novo, a semente é trocada pela 45 (depois pela 46) naquele ano; a troca vale nos dois braços de cada contraste que usa a configuração que falhou, e é declarada. Na física pura, que é descritiva, a falha só é relatada.

## 11. Seleção e cortes

- Nada do teste decide configuração, época ou hiperparâmetro. A única seleção é a parada antecipada, pela validação do próprio fold. Nenhuma escolha pela média das validações entre folds (a validação de um fold é o teste de outro). Sem ranking de "melhor híbrido".
- Cortes só por tempo de máquina, decididos pela projeção, sempre nesta ordem e com a hora registrada: (1) treino com 1 ano (já fora); (2) ABC nas duas bacias e janela de 720 h da JG; (3) Phys_DUH_Topmodel; (4) Baseflow com uma semente por ano; (5) PeDist na JG; (6) degraus descritivos da JG só com a semente 42; (7) semente 44 na JG; (8) LSTM_DUH_Topmodel na JG (o contraste 2 e a leitura do PeDist ficam só no Preto). A LSTM_DUH_SCS nunca sai.
- Sementes extras depois de ver resultado: não.

## 12. Números antigos

Nenhum número de rodada com a vazão deslocada entra no texto sem a ressalva do ADENDO D2 (CV da tese, pilotos I0 e I0b, tabela de poder e grade do P1 submetido).
