# Esclarecimentos do P0 (ANALISE_PLANO.md), sem mudar o plano

Escrito em 02/12/2026, às 20:35. A grade do Preto já tinha rodadas concluídas, mas nenhum número dela foi lido; só existiam os números do T1, de 2 épocas, que não significam nada. Nenhum item abaixo muda contraste, teste, margem, leitura, falha ou corte. Cada um fixa como o consolida lê um ponto que o P0 deixou implícito, com a escolha conservadora ou a que segue o texto submetido. O `ANALISE_PLANO.md` não foi alterado e o SHA-256 dele continua valendo.

1. **Tab. 3 (IC90 e anos favoráveis).** A diferença é o ΔNSE contra a LSTM, que é a linha de referência da Tab. 3 do texto submetido (linha 4, em negrito). Para cada configuração e bacia:
   - IC90 por inversão;
   - número de anos favoráveis sobre o total de anos (k_fav/k).

   A linha da LSTM fica com "—".
2. **Corte 8 (LSTM_DUH_Topmodel fora da JG).** O contraste 2 fica só no Preto e continua no Holm da síntese com m = 5, com o p do Preto (piso de 0,0625). É a escolha conservadora: não alivia os outros quatro. Como a leitura exige as duas bacias, o contraste 2 sai "inconclusivo" por construção, e o texto diz o motivo (tempo de máquina).
3. **Diferença e equivalência ao mesmo tempo.** Quando valem os dois critérios da seção 8, a leitura gravada é "diferença e equivalência". No texto, fica: diferença detectada, de tamanho dentro da margem de equivalência.
4. **"Os demais contrastes do parágrafo de 4.4".** É a seção 4.4 do texto submetido (Generation versus routing). Contrastes descritivos, sem Holm e com p sem ajuste, que existem na grade nova:
   - D1: LSTM_DUH_Topmodel_PeOnly menos LSTM_DUH_SCS_PeOnly (já nomeado no P0);
   - D2: LSTM_DUH_Topmodel_PeOnly menos LSTM_DUH_Topmodel;
   - D3: LSTM_DUH_Topmodel_Baseflow menos LSTM_DUH_Topmodel, só no Preto (as duas verificações auxiliares);
   - D4: LSTM_PET menos LSTM (as duas verificações auxiliares).

   Os contrastes sem roteamento (LSTM_Topmodel e LSTM_SCS) não estão na grade nova e saem do texto.
5. **Troca de semente.** Se uma configuração falhar de vez num ano, a semente 45 (depois a 46) entra nos dois braços de cada contraste que a usa, como manda a seção 10. Na Tab. 3, o Δ das outras configurações fica com menos sementes naquele ano, o que é registrado na linha e não bloqueia a tabela.
6. **Ambiente da estatística.** O ambiente do p1nv tem Python 3.14.1, numpy 2.5.5 e scipy 1.18.1, conferido pelo agente do consolida. As versões citadas no plano (3.13.10, 2.5.0 e 1.18.0) vinham de documento, sem reconferência. As versões reais vão gravadas no `numeros_artigo.json`.

## Adendo de 03/12/2026, às 06:32: regra de corte da JG a partir do portão P2

Gravado antes do P2 (10:00). Não muda o §11 do P0 (motivo, ordem e registro dos cortes); fixa quando e como cada corte é decidido. Ele foi escrito depois de haver rodadas prontas. O log do executor imprime o NSE de cada rodada pronta, e uma dessas linhas passou pela tela da sessão às 04:52 (LSTM da JG, 2017, semente 42). Nenhuma métrica entrou nesta decisão.

**Motivo.**
- A projeção das 06:00 pôs a camada 1 da JG em sáb 05/12, 20:05, depois do limite do P2 (sáb 08:00), e o CENAPAD não tem vaga.
- O final.md manda aplicar os cortes 6 e 7 na hora. O núcleo termina na mesma hora com ou sem esses cortes. O corte imediato da semente 44 deixaria a RTX 2000 parada cerca de 24 h, e reabrir a 44 depois seria semente após resultado (§11).
- Por isso, os cortes passam a ser decididos pela projeção nos momentos fixos abaixo.

**Aprovação.** Opus e Fable aprovaram (regra do consenso), com auditoria independente da projeção e das regras (workflow `wf_2a968b5a-ff4`).

7. **Regra de corte da JG.**
   a. **Itens da JG, na ordem da fila.** Cada item entra inteiro ou sai inteiro.
      - Núcleo: semente 42 inteira, família principal da 43 e I0 das sementes 42 e 43.
      - Item do corte 7: família principal da semente 44 (49 rodadas) e I0 da 44 (7).
      - Item do corte 6: descritivos das sementes 43 e 44 juntos (70 rodadas).
      - PeDist (corte 5).
      - 720 h e ABC (corte 2).
   b. **Reordenação.** O I0 das sementes 42 e 43 passa para logo antes da família principal da semente 44. O I0 nunca é cortado e estava atrás do corte 7. Nada mais muda na ordem.
   c. **Projeção.** Sempre `_aux/projecao.py` com SHA-256 `f59ae6537708ef862959b4e253972dba5e61f607f65b3529eac943f9627929b1` (versão corrigida depois da auditoria), no cenário central, sem ler métrica. O script não muda mais até o P4.
   d. **Momentos de decisão.** P2 (qui 03/12, 10:00), P3 (sex 04/12, 20:00) e P4 (sáb 05/12, 20:00). Fora deles, a lista só muda pela repetição e pela troca de semente do §10. A troca entra logo depois do núcleo.
   e. **No P2 e no P3.** Sai da lista todo item cujo fim projetado no centro passe de sáb 20:00, na ordem 2, 5, 6, 7: não se corta um item sem os anteriores. O corte 2 tira também o ABC do Preto, antes de ele começar. Item com fim projetado até sáb 20:00 continua, sem outro julgamento.
   f. **No P4 decide o fato.**
      - Entra o item com todas as rodadas com .done às 20:00:00 de sábado.
      - Rodada em curso não conta: o item dela sai inteiro, e o job da JG é parado.
      - Falha definitiva sem troca pronta conta como não terminada.
      - O P4 não se prorroga.
   g. **Rodadas de item cortado.** Ficam no disco, mas são movidas para `runs_cortadas/` no P4. Não entram em par, média, tabela nem figura.
   h. **Núcleo atrasado.** Se o núcleo for projetado para depois do P4, seguem na hora os cortes 6, 7 e 8. A LSTM_DUH_SCS nunca sai.
   i. **Ordem por bacia.** A ordem do §11 se lê por bacia nos itens 3 a 8, porque cada bacia roda numa placa só e cortar item do Preto não dá tempo à JG. O item 2 vale para as duas bacias, como está escrito. No Preto, os itens 3 e 4 seguem a projeção dele.
   j. **P3.** Os 60% da camada 1 da JG se contam em rodadas com .done sobre as rodadas da camada 1 que restam depois dos cortes já declarados. Se o corte 5 sair no P2, o critério do PeDist (sáb 16:00) perde o objeto.
   k. **Resultados não mexem na grade.** Nenhum resultado, inclusive o da consolidação provisória de sexta, altera ordem, paralelo (4), corte ou prazo. A consolidação provisória usa só itens completos e sai marcada como provisória.
   l. **D2 do Vinicius.** Se ele disser que a máquina ou a RTX 2000 não ficam até sábado à noite, o item 7 sai na hora, por tempo de máquina. Sem resposta, vale esta regra. A diferença entre cortar e manter a semente 44 só aparece quando o executor chega a ela, na sexta à noite.
   m. **Texto.** O texto declara o número de sementes por bacia e por família, e que os cortes foram por tempo de máquina, numa ordem fixada antes do primeiro treino.

## Adendo de 05/12/2026, às 14:05: prazo do P4 (decisão do Vinicius)

Gravado antes do P4 (sáb 20:00), com o item 7 em curso. Nenhuma métrica da semente 44 foi lida: o log do executor só é lido com o NSE mascarado, e os scripts de estado e de projeção leem só existência de arquivos, datas e épocas. Ordem dos itens, paralelo (4) e §11 do P0 não mudam.

**Motivo.**
- Pouco antes das 14:00, o Vinicius disse que o horário não precisa ser seguido à risca e que a semente 44 tem de estar no artigo, mesmo que passe um pouco das 20:00.
- Às 13:59 faltavam 19 rodadas do item 7: 4 em curso, 8 treinos e 7 do I0. Fim projetado às 18:34 (faixa 18:07 a 19:16), por `_aux/projecao.py` (f59ae653…) no cenário pós-quarentena.
- Com o prazo fixo, uma falha tardia ou a volta da pane da RTX 2000 tiraria a semente 44 inteira por minutos. A mudança vem da agenda, não de resultado (item k).

**Aprovação.** Decisão do Vinicius, nesta data.

8. **Prazo do P4.** Substitui só o item f do adendo 7.
   a. O P4 acontece quando todas as rodadas do item 7 tiverem .done, ou às 08:00:00 de domingo, 06/12, o que vier primeiro.
   b. Até lá valem a repetição e a troca de semente do §10, também depois das 20:00 de sábado.
   c. Às 08:00:00 de domingo decide o fato, como no item f: rodada em curso não conta e o item dela sai inteiro; falha definitiva sem troca pronta conta como não terminada; o job da JG é parado.
   d. O limite de domingo não se prorroga.
   e. Os itens já cortados (2, 5 e 6) não voltam.
   f. Se o item 7 terminar depois das 20:00 de sábado, o `REGISTRO_EXECUCAO.md` registra a hora.

## Adendo de 05/12/2026, às 14:15: a grade volta inteira (decisão do Vinicius)

Gravado com o item 7 em curso e sem leitura de resultado: o log do executor só é lido com o NSE mascarado, e a consolidação provisória de 04/12 não foi lida (`REGISTRO_EXECUCAO.md`, 04/12, 20:08). P0, contrastes, testes, margens, §10 e §11 não mudam.

**Motivo.**
- Às 14:07 o Vinicius pediu a lista de tudo o que falta rodar e disse que as rodadas devem terminar. Diante da lista e da recomendação de rodar tudo, respondeu: "Combinado. Bola está com vc."
- O prazo de sáb 20:00 vinha do plano de 8 dias e da D2. Os cortes do P2 (itens 2, 5 e 6, com 299 rodadas) foram por tempo de máquina, na ordem fixada antes do primeiro treino. Com a máquina no artigo até segunda, eles voltam.
- Projeção das 14:08 (`projecao.py` f59ae653…, cenários `jg_completar_2026-12-05.json` e `preto_completar_2026-12-05.json`): JG inteira seg 07/12 02:03 (dom 22:29 a seg 07:25); ABC do Preto em cerca de 2,5 h na RTX 3000.
- Voltam todos os itens cortados, na ordem da fila, sem escolha de item: a decisão não depende de resultado (item k).

**Aprovação.** Decisão do Vinicius, nesta data.

9. **Grade inteira.** Substitui os itens 8.a, 8.c e 8.e; os demais itens do adendo 8 continuam.
   a. As 299 rodadas de `listas/cortadas.json` voltam às listas com a definição original (`_aux/cenarios/jg_B.json` e `listas/abc_preto.json`). Na JG, depois do item 7, entram os itens 6 (70), 5 (7) e 2 (147), nessa ordem. No Preto, entra o ABC (75), num job novo na RTX 3000. A JG continua só na RTX 2000 (P0, §1).
   b. O P4 acontece quando os itens 7, 6, 5 e 2 tiverem todas as rodadas com .done, ou às 12:00:00 de seg 07/12, o que vier primeiro.
   c. No limite, decide o fato, item a item, como no item f do adendo 7. Rodada em curso, ou falha definitiva sem troca pronta, tira o item inteiro (o item 2 inclui o ABC das duas bacias). O job da JG é parado. Este limite não se prorroga.
   d. O texto volta a tratar a grade inteira. A declaração de cortes (item m) só vale para o que sair no limite.
