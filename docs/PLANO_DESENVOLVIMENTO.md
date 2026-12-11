# Plano de desenvolvimento do CleanUNet2

O objetivo é melhorar redução de ruído a 16 kHz sem perder inteligibilidade, timbre e alinhamento da voz. O TF2
permanece a referência. O piloto existente já implementa continuação do treino, ganho multiplicativo limitado,
SI-SDR auxiliar e inclusão de Alcateia. Essas variantes passaram por verificações de integração em CPU e ainda
aguardam comparação na RTX 4090. [Piloto existente](../experiments/QUALITY_PILOT.md) ·
[Revisão dos artigos](REVISAO_LITERATURA.md)

## 1. Reproduzir o controle e medir a margem de cada mudança

- Executar primeiro TF2 congelado, `continuation`, `gain` e `si_sdr`. Incluir `alcateia` assim que a edição exata
  estiver disponível, com locutores identificados. Manter o checkpoint inicial, as listas, o LR de 1e-5 e os
  5.000 updates do gerador do piloto. Registrar o hash dos dados e checkpoints, número de updates de G e D,
  backend Mamba, tempo de treino, VRAM de pico e versão do ambiente. [Runner](../experiments/quality_pilot.py)
- Medir por domínio e faixa de SNR a energia de referência nos bins em que a magnitude limpa excede a da
  mistura. Para `gain`, registrar a fração dessa energia acima do teto teórico da cabeça e onde o ganho saturou.
  Usar a mesma STFT e normalização do modelo. Medir também resíduos de ruído em intervalos sem fala. Esse diagnóstico
  decide se a margem está na saída espectral, no treino ou nos dois. [TF-Mamba](../cleanunet/tf_mamba.py)
- Medir RTF e VRAM nas mesmas condições do TF2 em inferência espectral, incluindo entradas de 2, 10 e 30 s.
  Se o custo limitar os pilotos, reutilizar a ressíntese entre perdas, validação e MetricGAN e omitir
  `hidden_proj` quando a saída não tiver consumidor. Testar paridade de waveform, magnitude, fase, gradientes e
  carregamento de checkpoints antes de usar a otimização como base das comparações. [Treino](../lightning_modules/cleanunet_module.py) ·
  [Benchmark existente](../experiments/pending/scripts/bench_infer.py)
- Se o pool de rótulos PESQ voltar a bloquear a fila, acrescentar timeout e encerramento controlado para
  retomar do último checkpoint íntegro. Registrar timeouts e falhas do PESQ por passo. Um teste com worker encerrado
  deve verificar a recuperação e a ausência de checkpoint marcado como completo sem os updates esperados.
  [Discriminador e pool](../cleanunet/metric_disc.py)

## 2. Testar reconstrução de magnitude além do ganho multiplicativo

No `TFMambaSpecNet`, manter decodificação e fase. Comparar a máscara atual, o braço `gain` e uma projeção
residual aditiva sobre a magnitude comprimida. A projeção pode ser uma convolução 1 × 1 inicializada em zero,
com saída final limitada a magnitudes válidas. Normalizar ou limitar a correção pelo nível de uma vizinhança
tempo-frequência com energia. Assim, um bin quase vazio ainda pode receber energia, e o silêncio global
permanece protegido. Se a reconstrução ajudar nos estratos previstos, avaliar uma cabeça independente com
Softplus ou um gate condicionado ao conteúdo em ablações próprias. [USEMamba](https://www.isca-archive.org/interspeech_2025/chao25b_interspeech.pdf) ·
[EDNet](https://arxiv.org/html/2506.16231v2) · [Implementação](../cleanunet/tf_mamba.py)

**Primeira entrega.** Opção desativada por padrão, carregamento estrito dos pesos TF2 e saída idêntica no
warm start. Testes para bins sem energia local e com vizinhança energética, gradiente da projeção,
compatibilidade com comprimentos variados e ressíntese finita em precisão mista. Na comparação de qualidade,
inspecionar energia acima do teto, SNR baixo, consoantes e sopros, além das métricas agregadas. Uma cabeça Softplus
treinada do zero deve ter seu próprio controle de inicialização e orçamento.

## 3. Preservar fidelidade de forma de onda e voz de estúdio

- **Perda temporal.** Usar o braço `si_sdr` de peso 0,02 antes de calibrar novos pesos. Manter as perdas de
  magnitude, fase e consistência no controle. Se persistirem perdas de SI-SDR em ruído forte, comparar menor
  peso adversarial ou um discriminador treinado em PESQ acima de 100 Hz. Neste último caso, treinar os dois
  discriminadores comparados com a mesma inicialização e o mesmo aquecimento, pois o rótulo e a entrada mudam.
  Julgar pelo PESQ de referência e pelas medidas de fidelidade, incluindo escuta. [Treino do TF2](../lightning_modules/cleanunet_module.py) ·
  [The PESQetarian](https://www.isca-archive.org/interspeech_2024/deoliveira24_interspeech.pdf)
- **Fase.** Medir atraso global em amostras e erro de fase ponderado por banda. Testar um PSIT adaptado
  apenas se houver deslocamentos residuais pequenos após validar o alinhamento de dados e STFT/iSTFT. Aplicar
  primeiro ao termo de fase, mantendo as perdas temporais e complexas originais para controlar alinhamento.
  Testar sinais com deslocamento conhecido, silêncio, gradiente finito e saída sem realinhamento na avaliação.
  [EDNet](https://arxiv.org/html/2506.16231v2) · [Perdas](../losses.py)
- **Alcateia.** Auditar silêncios, clipping, banda efetiva e ruído residual antes da reamostragem. Fazer revisão
  amostral por locutor e estilo. Usar o mesmo ID para dublagem, audiolivros e distintas versões de um locutor.
  Congelar ruídos de validação e teste por gravação. Comparar o controle com o braço de 10% e, se a auditoria
  apontar referências problemáticas, comparar seleção por qualidade com uma seleção aleatória de mesmas horas e
  distribuição de locutores. Preservar sussurros e vozes expressivas ao revisar exclusões. [Script de preparo](../scripts/datasets/prepare_alcateia.py) ·
  [EARS](https://www.isca-archive.org/interspeech_2024/richter24_interspeech.pdf) ·
  [URGENT](https://www.isca-archive.org/interspeech_2025/zhang25j_interspeech.pdf)
- **Identidade.** Medir a saída para entrada de estúdio sem ruído, incluindo alteração de nível, atenuação de fala
  e resíduos sobre trechos silenciosos. Usar pares degradados correspondentes para medir redução de ruído.
  Se o braço Alcateia passar na redução de ruído e degradar identidade, testar um pequeno lote fixo de exemplos
  identidade com perdas de reconstrução. Registrar sua proporção e comparar no mesmo orçamento.
- **Remoção de reverberação como tarefa própria.** Hoje a mistura pode reverberar a voz e usa essa mesma voz
  reverberante como alvo. Se a entrega precisar de voz seca, manter fixa a entrada contaminada e comparar alvos de
  RIR integral, reflexões iniciais e voz seca alinhada à chegada direta. Usar atraso conhecido ou anotado e RIRs
  independentes por divisão. Registrar a referência de cada avaliação. Medir tanto preservação com alvo reverberante
  quanto recuperação com alvo seco comum aos candidatos. [Misturas](../mixture_dataset.py) ·
  [Fu et al.](https://arxiv.org/pdf/2603.02641v4) · [Wang et al.](https://doi.org/10.1016/j.csl.2024.101677)

## 4. Aumentar capacidade no gargalo com custo medido

Se magnitude e supervisão avançarem e ainda houver lacuna nas bandas de fala, testar um refinamento frequencial
residual inspirado no **Frequency GLP** de SEMamba++, inicializado como identidade. Em seguida, testar um único
ramo paralelo em resolução mais grossa com upsampling só em frequência e fusão 1 × 1. Manter os blocos de tempo,
o hop e a cabeça de fase no primeiro confronto. Instrumentar erro por banda, VRAM e RTF. Testar dimensões ímpares
de espectro e alinhamento dos skips. [SEMamba++](https://arxiv.org/html/2603.11669) ·
[Gargalo espectral](../cleanunet/tf_mamba.py)

Se a principal lacuna restante for fora de domínio, usar **MambAttention** como alternativa ao refinamento GLP.
Adicionar MHA residual somente em frequência em um bloco da menor resolução. Fazer o teste de atenção nos dois eixos
e o compartilhamento entre escalas apenas após medir o primeiro. Avaliar EARS-WHAM, DNS e custo para áudio longo.
Comparar com uma continuação de treino de custo semelhante. [MambAttention](https://arxiv.org/pdf/2507.00966) ·
[RWSA-MambaUNet](https://arxiv.org/pdf/2510.01958)

## 5. Experimentos posteriores

- **Perceptual sem discriminador.** Se o MetricGAN limitar estabilidade ou custo, testar MetricGAN, reconstrução
  sem D, e reconstrução sem D com Soft-PESQ, no mesmo backbone e com o mesmo número de atualizações de G.
  Adaptar a checagem de passos em `quality_pilot.py` para aceitar otimização automática. Aferir estabilidade,
  qualidade e custo. Só então considerar LLR diferenciável ou uma perda de features iniciais de fala. Comparar
  cada termo separadamente e checar gradientes na estimativa, extrator congelado e custo só no treino.
  [HAMMER](https://arxiv.org/html/2609.21171v2) · [Perceive and Predict](https://arxiv.org/pdf/2301.04388v3)
- **Refinador residual ou restauração universal.** Reavaliar se a tarefa passar a incluir trechos ausentes,
  extensão de banda ou remoção forte de reverberação. A evidência de flow em USEMamba e de refinamento em dois
  estágios em Fu et al. vem desse cenário mais amplo. Medir preservação de voz e custo em um protocolo dedicado.
  [USEMamba](https://www.isca-archive.org/interspeech_2025/chao25b_interspeech.pdf) ·
  [Fu et al.](https://arxiv.org/pdf/2603.02641v4)

## Critérios de promoção

1. Selecionar no dev fixo em VoiceBank, EARS-WHAM e Libri2Mix, com domínios de peso igual. Comparar cada candidato
   com TF2 congelado e com seu controle de continuação. Manter orçamento de 5.000 updates de G para triagem de
   módulos que carregam TF2. Ao alterar tamanho, profundidade ou contexto, informar horas de GPU e exemplos vistos
   e fazer uma comparação adicional de custo equivalente.
2. Usar o critério já proposto no piloto. Avançar com **+0,03 PESQ-WB macro** ou **+0,20 dB SI-SDR macro**
   com Δ PESQ-WB macro ≥ −0,01. Os limites por domínio são −0,03 PESQ-WB, −0,30 dB SI-SDR e −0,003 STOI.
   Reportar PESQ-WB acima de 100 Hz, cobertura pareada, falhas e intervalos de confiança. No Alcateia, relatar
   por locutor ou livro quando houver repetição e por tipo de ruído. [Comparação pareada](../scripts/paired_eval.py)
3. Repetir candidatos promissores em mais duas sementes. Fixar configurações antes de abrir os testes
   VoiceBank, DNS seco e reverberante, EARS-WHAM, Libri2Mix, VCTK e Alcateia. Fazer escuta cega de redução de
   ruído, timbre e artefatos com exemplos limpos, fala expressiva e SNR baixo. Registrar também o custo com FP32
   e a precisão prevista para uso. Entre candidatos de qualidade equivalente, promover o de menor custo.

**Ordem de implementação.** Fechar o piloto, testar a cabeça aditiva e auditar o Alcateia em paralelo. Usar os
resultados de erro por banda e por domínio para escolher entre refinamento frequencial, atenção e ajustes de
supervisão. Essa ordem aproveita o checkpoint atual e mantém a atribuição de ganhos a cada mudança.
