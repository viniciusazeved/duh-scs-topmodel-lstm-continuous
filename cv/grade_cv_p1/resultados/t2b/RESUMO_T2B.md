# T2b: massa do IUH dentro da janela de 240 h

Gerado por `grade_cv_p1/t2b_iuh.py` (CPU, DUHLayer congelada do vendor, `compute_iuh`, sigma = 3 h, dt = 1 h, `tc_base_h` do h5 em horas). Por unidade: `t2b_iuh.csv`. Resumo numérico completo (inclui Tc de Manning): `t2b_resumo.csv`.

Fração = massa do IUH normalizado nos n_bins que cai nos lags 0 a 239 h. A massa fica toda dentro dos n_bins antes da normalização (mínimo 1,000000 em todas as combinações), então a normalização não corta nada.

## Tc base (o do modelo do artigo), tabela por bacia e s_tc

| Bacia | Unid. | n_bins | s_tc | Mín. | Mediana | Máx. | Unid. < 0,99 | Unid. < 0,95 |
|---|---|---|---|---|---|---|---|---|
| Preto | 182 | 168 | 1 | 1,000 | 1,000 | 1,000 | 0 | 0 |
| Preto | 182 | 168 | 2 | 1,000 | 1,000 | 1,000 | 0 | 0 |
| Preto | 182 | 168 | 2,8 | 1,000 | 1,000 | 1,000 | 0 | 0 |
| Preto | 182 | 168 | 5 | 1,000 | 1,000 | 1,000 | 0 | 0 |
| Jacaré-Guaçu | 137 | 486 | 1 | 1,000 | 1,000 | 1,000 | 0 | 0 |
| Jacaré-Guaçu | 137 | 486 | 2 | 1,000 | 1,000 | 1,000 | 0 | 0 |
| Jacaré-Guaçu | 137 | 486 | 2,8 | 0,742 | 1,000 | 1,000 | 4 | 2 |
| Jacaré-Guaçu | 137 | 486 | 5 | 0,000 | 1,000 | 1,000 | 9 | 9 |

Valor inicial do parâmetro no código: s_tc = 1,0 (l. 183 e 187 de models.py); faixa aprendível 0,1 a 5,0. Tc base máximo: Preto 21,4 h; JG 84,8 h (unidade 8664966).

## Frase para os Métodos (EN)

The unit hydrograph of each sub-catchment is a Gaussian (sigma = 3 h) centred on its concentration time scaled by s_tc and truncated at the length of the kernel, n_bins = max(120, ceil(5 Tc_max + 60) + 1), which is 168 h for the Preto (Tc_max = 21.4 h) and 486 h for the Jacaré-Guaçu (Tc_max = 84.8 h); the normalisation inside the kernel discards no mass, and the fraction of each unit hydrograph within the 240 h input window was 1.00 for all 182 Preto units at every s_tc tested (1 to 5) and for all 137 Jacaré-Guaçu units at s_tc up to 2 (at s_tc = 2.8, 4 units fell below 0.99 and 2 below 0.95, minimum 0.74; at s_tc = 5, 9 units had less than 0.95 of their mass inside the window).

## Observações

- Preto: n_bins = 168, menor que 240; a janela nunca corta o IUH, mesmo com s_tc = 5 (Tc efetivo máximo 106,9 h).
- JG: n_bins = 486, como esperado. Só as unidades de cauda longa do Tc (8664963 a 8664969 e 86649681 a 86649683, Tc de 62 a 85 h, a montante da área plana que o LEIA-ME da JG associa ao reservatório) saem da janela, e só com s_tc a partir de ~2,8. Com s_tc = 2,8 o Tc efetivo máximo é 237,6 h (unidade 8664966, fração 0,742; depois 8664969 com 0,939 e 86649683 com 0,976). Com s_tc = 5 são 9 unidades, algumas com a massa toda além de 240 h (fração 0).
- O corte em L_in (`Q_otto[:, :, :L_in]`, l. 270) só descarta saída posterior ao fim da sequência; o que a janela de 240 h impede é o kernel ver a chuva anterior ao início da janela. Em modo contínuo com `pe_tail` (overlap-save, l. 248 a 251) o kernel inteiro é coberto, então a conta acima é o pior caso do modo de janela.
- Com Tc de Manning (não é o do artigo, só por referência): JG 241 h de Tc máximo já com s_tc = 1 (1 unidade < 0,95) e 9 a 25 unidades abaixo com s_tc 2 a 5; Preto 18 unidades abaixo de 0,95 só com s_tc = 5.
