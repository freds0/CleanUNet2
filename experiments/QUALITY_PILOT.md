# Melhoria do CleanUNet2 a partir do TF2

O TF2 é a referência generalista. No dev, o discriminador elevou o PESQ-WB de 2,801 para 2,914 e o SI-SDR passou
de 16,21 para 16,02 dB. O blend com M2c acrescentou apenas 0,002 de PESQ-WB e recuperou 0,16 dB de SI-SDR, ao custo
de um segundo modelo. O experimento posterior de ressíntese com referência mostra onde há margem para melhorar.
No teste VoiceBank, o TF2 partiu de 3,478 de PESQ-WB e 18,65 dB de SI-SDR. A magnitude limpa elevou o PESQ-WB a
4,244 e a fase limpa, a 3,806. A fase limpa foi mais importante para o SI-SDR, que subiu a 24,39 dB.
[Relatório original](../ARCHITECTURES_AND_RESULTS.md#58-full-time-frequency-runs-tf1-and-tf2) ·
[Resultados de novembro](../../EXPERIMENTS.md#58-d3-oracle-resynthesis-vb-test-stft-512--128)

## Reanálise pareada

Diferenças TF2 − TF1 da linhagem original, reamostradas por arquivo com 10.000 réplicas e IC de 95%. As condições
seca e reverberante do DNS compartilham a reamostragem de IDs no cálculo macro.

| Domínio | Pares | Δ PESQ-WB [IC 95%] | Δ SI-SDR em dB [IC 95%] | PESQ subiu e SI-SDR caiu |
| --- | ---: | ---: | ---: | ---: |
| VoiceBank | 824 | +0,141 [0,131, 0,152] | −0,366 [−0,400, −0,334] | 78,0% |
| DNS seco | 150 | +0,087 [0,077, 0,097] | −0,075 [−0,175, 0,009] | 50,7% |
| DNS reverberante | 150 | +0,112 [0,100, 0,125] | +0,234 [0,172, 0,301] | 20,0% |
| EARS-WHAM | 886 | +0,105 [0,101, 0,108] | −0,182 [−0,195, −0,168] | 83,1% |
| Libri2Mix | 3.000 | +0,132 [0,129, 0,136] | −0,088 [−0,095, −0,080] | 66,9% |

O ganho macro foi **+0,115 PESQ-WB** e **−0,095 dB SI-SDR** nessa linhagem. Nas três sementes disponíveis,
EARS-WHAM e Libri2Mix perderam SI-SDR e DNS reverberante ganhou. A diferença de SI-SDR no VoiceBank variou de
−0,366 a +0,065 dB entre sementes. No EARS-WHAM, o SI-SDR caiu nas duas faixas de SNR abaixo de 5 dB em todas as
sementes. No VoiceBank original, +0,128 dos +0,141 de PESQ-WB permaneceram com o filtro passa-altas de 100 Hz.
A reamostragem por arquivo mede a dispersão dos exemplos dessas baterias. A variação entre sementes é uma medida
separada.

```bash
archive=../export_2026-11-25/raw/eval
python scripts/paired_eval.py --ref "$archive/R_TF1" --runs "$archive/R_TF2" \
  --domains test dns2020_no_reverb dns2020_with_reverb ears_wham_test libri2mix_test \
  --extra-metrics stoi pesq_wb_hp pesq_nb --seed 20261210
```

## Experimentos

| Variante | Única mudança em relação ao controle | Hipótese |
| --- | --- | --- |
| `continuation` | Mais treino com as perdas e a mistura do TF2 | Mede o ganho de apenas continuar o treino. |
| `gain` | Cabeça residual de magnitude de 33 parâmetros, inicializada em zero | A máscara sigmoide original atenua o espectro. O ganho residual funciona por bin e permite aumentar a magnitude em até cerca de 6 dB sobre a saída da máscara, recuperando energia em regiões com cancelamento entre voz e ruído. |
| `si_sdr` | Perda de SI-SDR negativo com peso 0,02 na ressíntese | Preserva a fidelidade temporal com a mesma pressão adversarial por PESQ. Trechos com referência silenciosa são excluídos apenas desse termo. |
| `alcateia` | 20% da fala das misturas online vem do Alcateia, cerca de 10% dos exemplos de treino | Alvos de estúdio e fala em português devem ajudar no domínio de dublagem e audiolivros, mantendo os demais domínios no treino. |

Todos os braços partem do mesmo checkpoint TF2, incluindo os pesos do discriminador. Reiniciam os otimizadores
com LR de 1e-5 e 5.000 atualizações de cada rede, em dois blocos de 2.500 batches de 8 × 2,048 s. Isso expõe cada
braço a 22,76 horas de áudio de treino. A variante de ganho começa com as mesmas saídas do TF2. O checkpoint
avaliado de cada braço é o do mesmo orçamento fixo. O runner grava as configurações resolvidas, os hashes dos
checkpoints e das listas de avaliação, e os logs.

Para Alcateia, agrupe todas as gravações, livros e variantes do mesmo locutor antes de separá-los em treino, dev
e teste. Monte a avaliação com ruídos de gravações fora do treino e guarde também os pares identidade, que
medem alteração em fala já limpa. A variante mede o valor dos alvos de estúdio para redução de ruído. A rotina
histórica mantém a reverberação no alvo nas misturas com RIR. Para medir a remoção de reverberação em direção à voz
seca, avalie em um experimento próprio, com referência seca e RIRs de teste separadas.
[Preparação do Alcateia](../scripts/datasets/README.md#alcateia-studio-speech)

Compare primeiro os três domínios fixos de dev com o TF2 congelado e o controle de continuação. Critérios
propostos para avançar são +0,03 de PESQ-WB macro, ou +0,20 dB de SI-SDR macro com PESQ-WB macro ≥ −0,01.
Em cada domínio, use limites de −0,03 PESQ-WB, −0,30 dB SI-SDR e −0,003 STOI. Confira cobertura pareada,
ICs e o PESQ-WB acima de 100 Hz. Avalie Alcateia separadamente, incluindo a condição identidade, para que
um ganho específico de estúdio fique visível sem alterar a média generalista. Nos candidatos promissores,
repita com mais duas sementes e só então compare nos testes congelados. Uma escuta cega lado a lado com
voz limpa, ruído forte e fala reverberante verifica artefatos e preservação de timbre.

O próximo teste de contexto é aumentar o crop para 4,096 s e reduzir o batch para 4, mantendo as amostras
por atualização. Deve ser uma ablação própria, pois altera o número de exemplos e rótulos PESQ por batch.
Se a máscara residual ajudar, vale testar capacidade adicional no bloco tempo-frequência com mais dois
blocos residuais, comparando qualidade e custo de inferência por hora de GPU.

## Verificações locais

- A inferência em CPU do TF2 exportado reproduziu dois pares VoiceBank do arquivo histórico, com diferenças
  absolutas de até 0,00019 em PESQ-WB e 0,00055 dB em SI-SDR. Ao carregar esses pesos, o braço de ganho
  começou com magnitude, fase e forma de onda idênticas às do controle no teste de inicialização.
- Controle, ganho e SI-SDR concluíram em CPU um batch de treino e um de validação com o checkpoint TF2,
  seus pesos de discriminador e áudio VoiceBank. Os três gravaram `last.ckpt` com uma atualização de cada
  rede e PESQ válido no treino. A cabeça de ganho recebeu atualização e o termo de SI-SDR permaneceu finito.
  O teste exercitou integração de código com dois arquivos já conhecidos.
- Uma amostra de uma edição local relacionada, `v3-dubladores_completo`, validou o preparo de referências
  de 48 kHz, a geração de pares de 16 kHz e o carregamento no `MixtureDataset`. Em três clipes com ruído
  sintético e SNR ativo de −5, 0 e +10 dB, o TF2 original elevou PESQ-WB de 1,206 a 2,132, SI-SDR de −0,22 a
  11,64 dB e STOI de 0,705 a 0,838. Os IDs de diretório foram usados para separar o protótipo. Na edição
  `dataset_alcateia_dubladores_audiobooks-11-07-2023`, use os IDs de locutor dos metadados para a divisão final.
- Em 11/12/2026, a RTX 4090 concluiu um smoke test de um update a partir do checkpoint TF2: validação
  PESQ-WB 2,914, STOI 0,925 e SI-SDR 16,03 dB. Esse resultado confirma somente a execução do pipeline.
  Em seguida, `continuation`, `gain`, `si_sdr` e `additive` concluíram 5.000 updates de gerador cada. O
  conjunto `test` foi avaliado para os quatro braços e TF2 nos seis domínios abaixo. Resultados e logs
  estão em `~/experiments/mamba_quality_pilot` no servidor CEIA. O Alcateia exato segue pendente: o
  caminho informado contém o mapa, mas não os áudios referenciados.

## Resultados do piloto no test

Cada domínio teve cobertura completa: VoiceBank 824, VCTK não visto 800, DNS seco 150, DNS reverberante
150, EARS-WHAM 886 e Libri2Mix 3.000 pares. A avaliação usou inferência espectral e PESQ-WB com banda
limitada conforme `quality_pilot.py`. As diferenças são pareadas contra TF2, com 10.000 reamostragens
bootstrap por arquivos; o macro dá o mesmo peso a cada um dos seis domínios.

| Braço | Δ PESQ-WB [IC 95%] | Δ PESQ-WB >100 Hz [IC 95%] | Δ SI-SDR dB [IC 95%] | Δ STOI |
| --- | ---: | ---: | ---: | ---: |
| `continuation` | +0,0025 [+0,0015; +0,0037] | +0,0026 [+0,0020; +0,0032] | +0,0158 [+0,0085; +0,0240] | ≈0,0000 |
| `gain` | +0,0029 [+0,0016; +0,0042] | +0,0035 [+0,0029; +0,0041] | +0,0153 [+0,0062; +0,0247] | ≈0,0000 |
| `si_sdr` | −0,0050 [−0,0068; −0,0032] | +0,0009 [−0,0003; +0,0020] | **+0,2610 [+0,2463; +0,2771]** | ≈0,0000 |
| `additive` | +0,0042 [+0,0030; +0,0054] | +0,0051 [+0,0045; +0,0057] | +0,0063 [−0,0029; +0,0159] | ≈0,0000 |

O `si_sdr` ganhou fidelidade temporal, com a maior mudança no VoiceBank. Seus deltas por domínio foram:

| Domínio | Δ PESQ-WB | Δ SI-SDR dB | Δ STOI |
| --- | ---: | ---: | ---: |
| VoiceBank | −0,0029 | +1,0092 | +0,0002 |
| VCTK não visto | −0,0159 | +0,0623 | +0,0002 |
| DNS seco | +0,0041 | +0,1554 | −0,0002 |
| DNS reverberante | −0,0161 | −0,0352 | −0,0002 |
| EARS-WHAM | +0,0036 | +0,2028 | +0,0000 |
| Libri2Mix | −0,0028 | +0,1712 | −0,0001 |

No `dev`, `si_sdr` também obteve Δ SI-SDR macro +0,3586 dB com Δ PESQ-WB −0,0020. Assim, ele atende
ao critério proposto de +0,20 dB SI-SDR com queda de PESQ menor que 0,01; as variações por domínio
ficaram dentro dos limites definidos no plano. `continuation`, `gain` e `additive` tiveram alterações
macro pequenas e não atingiram os limiares de promoção. Recomenda-se repetir `si_sdr` com mais duas
sementes e fazer escuta cega antes de promover o checkpoint.

Como todos os braços foram comparados no `test` a pedido do usuário, esses números deixam de ser uma
avaliação final intocada para escolhas futuras. Para uma alegação final de generalização após novas
decisões de treino, use um conjunto de teste novo ou externo.

## Execução no CEIA

Na raiz do projeto no servidor, com o ambiente de treino do TF2 e as listas históricas disponíveis.
Use `--lists-dir` e `--filelists-dir` caso as listas estejam em outros diretórios. Os TSVs e CSVs devem
apontar para os dados do servidor. Os scripts de download em `scripts/datasets/` aceitam `~/DATASETS`
como destino para corpora públicos faltantes.

```bash
tf2=logs/all/TF2_tfmamba_l_mgan/last.ckpt
python experiments/quality_pilot.py plan --checkpoint "$tf2"
python experiments/quality_pilot.py train --checkpoint "$tf2"
# Após preparar o Alcateia, treine o quarto braço com o mesmo orçamento e semente.
python experiments/quality_pilot.py train --checkpoint "$tf2" --arm alcateia
python experiments/quality_pilot.py dev --checkpoint "$tf2" \
  --arm tf2 --arm continuation --arm gain --arm si_sdr --arm alcateia \
  --alcateia-eval-dir ~/DATASETS/alcateia_eval_seed0

out=logs/quality_pilot
python scripts/paired_eval.py --ref "$out/continuation_s1234/dev" \
  --runs "$out/tf2/dev" "$out/gain_s1234/dev" "$out/si_sdr_s1234/dev" "$out/alcateia_s1234/dev" \
  --domains vb ears_wham libri2mix --extra-metrics stoi pesq_wb_hp
python scripts/paired_eval.py --ref "$out/continuation_s1234/dev" --runs "$out/alcateia_s1234/dev" \
  --domains alcateia alcateia_identity --extra-metrics stoi pesq_wb_hp
```

Rode `quality_pilot.py test` com `--arm tf2 --arm continuation` e os `--arm` candidatos selecionados.
Use os mesmos `--seed`, `--out-dir` e diretórios de dados e listas do dev. Se a execução for interrompida
depois de um checkpoint de época, o runner retoma dele. Uma retomada preserva estado dos otimizadores e
orçamento, e pode alterar as amostras futuras sorteadas pelos workers.
