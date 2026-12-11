# Literatura recente sobre redução de ruído para o CleanUNet2

Revisão direcionada de trabalhos de 2023 a dezembro de 2026. O recorte privilegia redução de ruído monaural com
processamento tempo-frequência, estimativa de magnitude e fase, e evidência de transferência entre domínios.
Os estudos sobre restauração universal entram quando permitem testar um módulo isolado no TF2. A versão publicada
é indicada quando confirmada, com o manuscrito aberto quando necessário. As pontuações publicadas pertencem aos
protocolos de cada artigo. A transferência será avaliada nas listas fixas e com o checkpoint deste projeto.

O TF2 já combina STFT com compressão por potência, Mamba nos eixos de tempo e frequência, máscara de magnitude,
cabeça de fase explícita e MetricGAN. No teste VoiceBank arquivado, fornecer a magnitude limpa ao TF2 aumentou o
PESQ-WB de 3,478 para 4,244. Fornecer a fase limpa gerou o maior aumento de SI-SDR, de 18,65 para 24,39 dB.
A primeira hipótese é corrigir a restrição da magnitude. A segunda é preservar fidelidade com supervisão temporal e
avaliação independente do discriminador. [Relatório local](../experiments/QUALITY_PILOT.md) ·
[Arquitetura e resultados](../ARCHITECTURES_AND_RESULTS.md#34-spectral-branch-v2-dual-path-time-frequency-mamba)

## Arquiteturas próximas

| Artigo | Módulo verificado | Encaixe no CleanUNet2 |
| --- | --- | --- |
| Kong et al., **CleanUNet 2**, Interspeech 2023 | O espectrograma estimado condiciona o denoiser de forma de onda. O treino usa reconstrução temporal e STFT em múltiplas resoluções. | O híbrido e a supervisão multirresolução já existem no projeto. O ganho pequeno do blend local dá prioridade ao TF2 isolado. [Artigo](https://www.isca-archive.org/interspeech_2023/kong23c_interspeech.html) · [PDF do manuscrito](https://arxiv.org/pdf/2309.05975) |
| Lu, Ai e Ling, **MP-SENet**, Interspeech 2023 e versão ampliada em *Neural Networks* 2025 | O encoder e os blocos Conformer alimentam decodificadores paralelos de máscara e fase. As perdas de fase e suas diferenças tratam a periodicidade angular. | O TF2 já faz predição paralela e aplica perdas anti-wrapping, complexa e de consistência. Use a publicação para validar a implementação e orientar diagnóstico por frequência. [PDF de 2023](https://www.isca-archive.org/interspeech_2023/lu23e_interspeech.pdf) · [Versão publicada em 2025](https://doi.org/10.1016/j.neunet.2025.107562) |
| Chao et al., **SEMamba**, IEEE SLT 2024 | O modelo avançado incorpora Mamba tempo-frequência, com ablações de bidirecionalidade e consistência STFT/iSTFT. Os autores também reportam PCS aplicado depois da inferência. | A variante não causal do TF2 já aproveita essas escolhas de arquitetura. Qualquer teste de PCS deve manter métricas antes e depois do pós-processamento e verificar timbre escutando exemplos limpos. [Artigo](https://doi.org/10.1109/SLT61566.2024.10832332) · [PDF do manuscrito](https://arxiv.org/pdf/2405.06573v2) |
| Chao et al., **USEMamba**, Interspeech 2025 | A seção 3 troca a máscara limitada por mapeamento positivo com Softplus e amplia a pilha TF-Mamba. O treino de regressão usa L1 temporal, MR-STFT e fase. O método integral inclui STFT adaptada à taxa e uma variante com flow. | **Prioridade alta.** Testar a cabeça de magnitude mantendo a STFT de 16 kHz e as perdas do controle. O artigo combina vários fatores no cenário URGENT, incluindo perdas de conteúdo. A vantagem do mapeamento em ruído aditivo precisa de uma ablação local. [Artigo](https://www.isca-archive.org/interspeech_2025/chao25b_interspeech.html) · [PDF](https://www.isca-archive.org/interspeech_2025/chao25b_interspeech.pdf) |
| Kwak et al., **EDNet**, IEEE TASLP 2026, manuscrito inicial de 2025 | O Gating Mamba alterna entre suprimir e reconstruir em representações intermediárias. O PSIT estima um deslocamento de fase antes de computar perdas, com seleção do deslocamento fora do gradiente. | Experimentar primeiro uma correção residual na cabeça de magnitude. Reservar uma porta dependente do conteúdo para a sequência. Testar tolerância de fase em outro braço, só após quantificar atrasos residuais com referências alinhadas. [Artigo](https://doi.org/10.1109/TASLPRO.2026.3662487) · [PDF do manuscrito](https://arxiv.org/pdf/2506.16231v2) |
| Lee e Choi, **SEMamba++**, Interspeech 2026 | Frequency GLP combina contexto global, local e periódico. Ramos paralelos processam resoluções diferentes em frequência. O artigo também propõe Softplus com parâmetro por frequência e discriminadores em STFT/CQT. | **Segunda aposta arquitetural.** Isolar primeiro um refinamento frequencial no gargalo do TF2. Depois avaliar ramo paralelo em escala mais grossa, com a fase original. As ablações do artigo mostram que o efeito depende da degradação e do corpus. [Artigo](https://www.isca-archive.org/interspeech_2026/lee26f_interspeech.html) · [PDF ampliado](https://arxiv.org/pdf/2603.11669) |
| Kühne et al., **MambAttention**, IEEE TASLP 2026, manuscrito inicial de 2025 | Emprega atenção multi-head antes do Mamba de cada eixo e compartilha pesos entre os eixos. Avalia transferência de VB-DemandEx para DNS e EARS-WHAM v2. | Testar atenção residual em apenas um bloco do TF2, na resolução reduzida, caso a generalização ainda seja o gargalo. Repetir com o mesmo custo de treino e medir trechos longos. [Publicação e manuscrito](https://vbn.aau.dk/en/publications/mambattention-mamba-with-multi-head-attention-for-generalizable-s-2/) · [PDF do manuscrito](https://arxiv.org/pdf/2507.00966) |
| Kühne et al., **RWSA-MambaUNet**, ICASSP 2026 | Compartilha atenção entre etapas de descida e subida da mesma resolução de uma U-Net. As ablações usam cinco sementes. O menor modelo reporta vantagem em SI-SDR no EARS, com resultados diferentes em outros conjuntos. | A ideia se encaixa numa futura variante com múltiplos níveis. O TF2 atual tem uma pilha no gargalo. Primeiro teste atenção em um bloco e só depois amplie o esquema de compartilhamento. [Publicação](https://doi.org/10.1109/ICASSP55912.2026.11462738) · [PDF do manuscrito](https://arxiv.org/pdf/2510.01958) |

## Treinamento, dados e avaliação

| Artigo | Evidência e aplicação no projeto |
| --- | --- |
| de Oliveira et al., **The PESQetarian**, Interspeech 2024 | A otimização direta da aproximação de PESQ produziu pontuação alta com artefatos audíveis. O estudo usa uma receita diferente do MetricGAN local. A aplicação é avaliar ganhos com PESQ-WB acima de 100 Hz, SI-SDR, STOI e escuta cega antes de promover um checkpoint. [Artigo](https://www.isca-archive.org/interspeech_2024/deoliveira24_interspeech.html) · [PDF](https://www.isca-archive.org/interspeech_2024/deoliveira24_interspeech.pdf) |
| Richter et al., **EARS**, Interspeech 2024 | O conjunto usa fala anecoica com estilos variados, incluindo sussurros, e benchmarks com ruído ou reverberação. É o precedente para manter a voz limpa do Alcateia como referência, preservar estilos e separar locutores. A avaliação inicial do TF2 continua em 16 kHz. [Artigo](https://www.isca-archive.org/interspeech_2024/richter24_interspeech.html) · [PDF](https://www.isca-archive.org/interspeech_2024/richter24_interspeech.pdf) |
| Zhang et al., **Lessons Learned from the URGENT 2024 Speech Enhancement Challenge**, Interspeech 2025 | A auditoria mostrou discrepâncias entre taxa nominal e banda útil e encontrou áudio rotulado como limpo com ruído residual. SNR sozinho descreve mal a dificuldade. Auditar Alcateia antes de reamostrar e estratificar por tipo de ruído, sobreposição e reverberação. Usar a audição para decidir casos ambíguos. [Artigo](https://www.isca-archive.org/interspeech_2025/zhang25j_interspeech.html) · [PDF do manuscrito](https://arxiv.org/pdf/2506.01611) |
| Fu et al., **Rethinking Training Targets, Architectures and Data Quality for Universal Speech Enhancement**, aceito no NeurIPS 2026, manuscrito v4 | Comparam alvo seco alinhado à chegada direta com alvo de reflexões iniciais. Também investigam curadoria de referências e um refinador residual após um modelo regressivo congelado. Transferência imediata é auditar os alvos do Alcateia. A escolha de alvo entra numa tarefa própria de remoção de reverberação. [Texto integral](https://arxiv.org/html/2603.02641v4) · [PDF do manuscrito](https://arxiv.org/pdf/2603.02641v4) |
| Wang, Pandey e Wang, **A systematic study of DNN based speech enhancement in reverberant and reverberant-noisy environments**, *Computer Speech & Language* 2025 | Nas condições do estudo, o alvo com reflexões iniciais foi ligeiramente superior à variante com caminho direto. O alvo seco desalinhado teve desempenho pior. Junto com o trabalho de Fu et al., justifica comparar alvos com as mesmas misturas e referências explícitas. [Artigo](https://doi.org/10.1016/j.csl.2024.101677) · [PDF dos autores](https://bpb-us-w2.wpmucdn.com/u.osu.edu/dist/7/125945/files/2024/09/HPW.csl25.pdf) |
| Close et al., **Perceive and Predict**, ICASSP 2023 | O estudo avalia distâncias em representações de fala auto-supervisionadas e favorece features convolucionais iniciais em seu modelo. Uma perda auxiliar de features pode ser testada só no treino, com o extrator congelado e teste explícito em português. O baseline dos autores tem outra arquitetura. [Artigo](https://doi.org/10.1109/ICASSP49357.2023.10095666) · [PDF do manuscrito](https://arxiv.org/pdf/2301.04388v3) |
| Chen et al., **HAMMER**, manuscrito de 2026, aceito no ISCSLP segundo os autores | Um bloco residual harmônico usa autocorrelação e o treino combina Soft-PESQ e LLR diferenciável. Na ablação VoiceBank, Soft-PESQ elevou PESQ de 3,55 a 3,58 com backbone fixo. A tabela reporta PESQ e medidas compostas. A aplicação posterior é investigar o custo do MetricGAN ou perdas sensíveis ao envelope espectral e medir SI-SDR fora do VoiceBank. [Artigo](https://arxiv.org/abs/2609.21171v2) · [PDF do manuscrito](https://arxiv.org/pdf/2609.21171) |

## Arquivos de referência

O [manifesto](PDFS.tsv) contém os 15 nomes de arquivo e endereços diretos dos PDFs. Consulte os links para ler os
artigos. A cópia binária para esta pasta ficou pendente por restrição de rede do terminal. Em um terminal com acesso
à internet, este comando baixa as cópias públicas na raiz do projeto, em `docs/papers/`.

```bash
mkdir -p docs/papers
while IFS=$'\t' read -r filename url; do
  if curl --fail --location --retry 2 --output "docs/papers/${filename}.part" "$url" &&
     [ "$(head -c 5 "docs/papers/${filename}.part")" = '%PDF-' ]; then
    mv "docs/papers/${filename}.part" "docs/papers/${filename}"
  fi
done < docs/PDFS.tsv
```

[Plano de desenvolvimento](PLANO_DESENVOLVIMENTO.md)
