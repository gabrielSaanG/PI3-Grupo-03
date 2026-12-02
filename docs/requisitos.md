# Requisitos do sistema

Projeto: **Explicabilidade em nódulos pulmonares (LIDC-IDRI)**, PI3, Grupo 3.

O "sistema" aqui é o **pipeline de pesquisa**: ele vai dos dados brutos do LIDC-IDRI até os mapas de explicabilidade e as métricas que respondem à pergunta do projeto. Por isso, os requisitos falam de dados, modelo e avaliação, e não de telas e usuários.

**Legenda de prioridade**

- **Alta:** sem isso o projeto não responde à pergunta de pesquisa ou não é confiável.
- **Média:** fortalece a conclusão, mas o projeto se sustenta sem.
- **Baixa:** apoio visual ou de conveniência.

Cada requisito aponta para o script ou a decisão (ADR) que o implementa.

---

## Requisitos funcionais (RF)

O que o sistema faz.

| ID | Requisito | Prioridade | Onde |
|---|---|---|---|
| RF-01 | O sistema baixa as tomografias e os XMLs de anotação do LIDC-IDRI em lotes, pela API pública do TCIA, sem exigir o download da coleção inteira de uma vez. | Média | `scripts/expand_lidc_dataset.py`, `src/lidc/tcia.py` |
| RF-02 | O sistema indexa os DICOM de tomografia e liga cada anotação dos radiologistas (XML) à fatia correspondente pelo identificador da imagem (SOP UID). | Alta | `archive/notebooks/03-resnet50-sprint3.ipynb` |
| RF-03 | O sistema divide os **pacientes** (e não as imagens) em treino, validação e teste (70% / 15% / 15%) com semente fixa. | Alta | `scripts/audit_split_leakage.py`, [ADR 0003](adr/0003-lidc-idri-e-divisao-por-paciente.md) |
| RF-04 | O sistema audita a divisão e relata quantos pacientes, exames, séries, fatias e nódulos aparecem em mais de uma divisão. | Alta | `scripts/audit_split_leakage.py`, `auditoria_dataset/` |
| RF-05 | O sistema agrupa as marcações de diferentes radiologistas que se referem ao mesmo nódulo (o "nódulo físico") e calcula o rótulo por consenso. | Alta | `scripts/sprint5_retrain_resnet50.py`, [ADR 0004](adr/0004-rotulo-por-consenso-dos-radiologistas.md) |
| RF-06 | O sistema gera, para cada anotação, um recorte de tamanho físico fixo centrado no nódulo, pronto para a rede. | Alta | `scripts/sprint5_retrain_resnet50.py` |
| RF-07 | O sistema treina a ResNet50 para classificar o nódulo em benigno ou maligno, guardando o checkpoint da época com a melhor AUC na validação. | Alta | `scripts/sprint5_retrain_resnet50.py`, [ADR 0005](adr/0005-resnet50-v2-como-modelo-oficial.md) |
| RF-08 | O sistema grava as previsões caso a caso, com os IDs de paciente, exame, fatia, sessão de leitura e nódulo, para que qualquer número possa ser recalculado. | Alta | `scripts/sprint5_predictions.py`, `scripts/sprint5_retrain_resnet50.py` |
| RF-09 | O sistema calcula AUC-ROC, sensibilidade, especificidade e acurácia balanceada por nódulo, com intervalo de confiança, e compara com o baseline "sempre maligno" nos mesmos nódulos. | Alta | `scripts/sprint5_evaluate.py` |
| RF-10 | O sistema gera mapas de explicabilidade com **Grad-CAM** e **Integrated Gradients** para a classe prevista de cada nódulo do teste. | Alta | `scripts/sprint5_xai_v2.py`, `src/xai/gradcam.py`, [ADR 0006](adr/0006-gradcam-e-integrated-gradients-com-linhas-de-base.md) |
| RF-11 | O sistema gera duas linhas de base sem aprendizado: um **mapa aleatório** e um **mapa centrado** (gaussiana no centro do recorte). | Alta | `scripts/sprint5_xai_v2.py` |
| RF-12 | O sistema compara cada mapa com a máscara do radiologista e calcula IoU, Dice, Pointing Game e a distância do pico do mapa até o centro do nódulo. | Alta | `scripts/sprint5_xai_v2.py` |
| RF-13 | O sistema executa o teste de sanidade de Adebayo em duas formas: aleatorização em cascata dos pesos e retreino com rótulos embaralhados. | Média | `scripts/sprint6_v2_adebayo.py` |
| RF-14 | O sistema executa o teste de deslocamento (nódulo fora do centro do recorte) e mede quanto do mapa cai no nódulo, no pulmão e fora do pulmão (pleura e parede). | Média | `scripts/sprint6_v2_shift_pleura.py` |
| RF-15 | O sistema oferece um notebook de entrega que carrega o modelo treinado, gera os mapas ao vivo em uma amostra do teste e mostra tabelas, gráficos e sobreposições com a máscara. | Alta | `notebooks/pipeline_entrega.ipynb` |
| RF-16 | O sistema produz a auditoria do dataset: funil de pacientes, tamanho dos nódulos e teste de vazamento da ficha do radiologista. | Média | `auditoria_dataset/Auditoria_Dataset_Oficial.ipynb` |
| RF-17 | O sistema gera figuras de comparação entre os recortes antigos (v1) e os novos (v2). | Baixa | `scripts/sprint5_crop_preview.py` |

---

## Requisitos não funcionais (RNF)

Qualidades do sistema, cada uma com um número que pode ser conferido.

| ID | Requisito | Prioridade | Como conferir |
|---|---|---|---|
| RNF-01 | **Reprodutibilidade:** toda etapa aleatória (divisão, treino, mapas aleatórios, bootstrap) usa a semente fixa **42**. | Alta | `SEED = 42` nos scripts; `seed` em `models/resnet50_v2/config.json` |
| RNF-02 | **Divisão reproduzível:** com a mesma cópia do LIDC (642 pacientes com tomografia), a divisão gerada é sempre **559 pacientes (391 / 84 / 84)**, com 18.508 / 3.694 / 4.163 recortes. | Alta | `outputs/sprint3/split_summary.csv`; os scripts conferem a divisão contra esse arquivo e param com erro se ela não bater |
| RNF-03 | **Sem vazamento:** **0** pacientes, exames, séries, fatias ou nódulos em mais de uma divisão. | Alta | `outputs/sprint3/split_intersection.csv`, `auditoria_dataset/` |
| RNF-04 | **Confiabilidade estatística:** toda métrica principal é reportada com **IC 95%** por bootstrap de **pacientes**, com **1.000** reamostragens (o mínimo exigido na disciplina é 500). | Alta | `scripts/sprint5_evaluate.py` (`--n-boot 1000`) |
| RNF-05 | **Entrega sem retreino:** o notebook de entrega roda com **0** épocas de treino; só carrega o checkpoint e faz inferência. | Alta | `notebooks/pipeline_entrega.ipynb` |
| RNF-06 | **Hardware acessível:** o treino do modelo oficial cabe em uma GPU de notebook (RTX 3050 Laptop), com lote de **16** imagens e precisão mista (AMP). | Média | `models/resnet50_v2/config.json` |
| RNF-07 | **Uso de disco controlado:** cada rodada de download para quando o tamanho estimado passa do limite definido (padrão **8 GB**, opção `--max-gb`). | Média | `scripts/expand_lidc_dataset.py` |
| RNF-08 | **Rastreabilidade dos números:** **100%** dos resultados publicados informam a unidade (nódulo ou recorte), a divisão e o modelo (v2 oficial ou ensemble histórico). | Alta | README, `docs/entrega/`, registro de experimentos |
| RNF-09 | **Resolução da comparação:** mapas e máscaras são comparados na mesma grade de **224 × 224** pixels, em um recorte de **64 mm** (≈ 0,29 mm por pixel). | Alta | `scripts/sprint5_xai_v2.py` |
| RNF-10 | **Privacidade:** **0** arquivos de imagem de paciente no repositório; só dados públicos e anonimizados do TCIA, mantidos localmente. | Alta | `.gitignore` (`data/`, `*.dcm`), [ADR 0007](adr/0007-dados-e-pesos-fora-do-git.md) |
| RNF-11 | **Ambiente:** o projeto instala e roda em Python **3.11 ou mais novo**, com PyTorch **2.11.0** e torchvision **0.26.0** fixados (as versões do treino oficial). | Média | `requirements.txt`, `models/resnet50_v2/config.json` |

---

## Requisitos de domínio (RD)

Regras que vêm da área (radiologia e pesquisa com imagem médica) e que o sistema precisa respeitar.

| ID | Regra | Prioridade | Onde |
|---|---|---|---|
| RD-01 | Um **paciente** só pode estar em **uma** divisão (treino, validação ou teste). Imagens do mesmo paciente são muito parecidas, e misturá-las infla os resultados. | Alta | [ADR 0003](adr/0003-lidc-idri-e-divisao-por-paciente.md) |
| RD-02 | Só entram nódulos de **3 mm ou mais**, porque é apenas para eles que o LIDC-IDRI tem marcação de contorno e nota de malignidade. | Alta | `auditoria_dataset/evidencias/3_funil_pacientes.csv` |
| RD-03 | Marcações de radiologistas diferentes cujas caixas se sobrepõem na mesma fatia são o **mesmo nódulo físico**. | Alta | [ADR 0004](adr/0004-rotulo-por-consenso-dos-radiologistas.md) |
| RD-04 | Um nódulo é **maligno** quando a **média** das notas de malignidade (escala de 1 a 5) dos radiologistas que o marcaram é **≥ 3,5**. | Alta | [ADR 0004](adr/0004-rotulo-por-consenso-dos-radiologistas.md) |
| RD-05 | Nódulos **ambíguos** (média entre 2,5 e 3,5) ficam **fora do treino e da validação**; no teste, as métricas podem ser calculadas com e sem eles (opção `--exclude-ambiguous`). | Alta | [ADR 0004](adr/0004-rotulo-por-consenso-dos-radiologistas.md) |
| RD-06 | A **unidade de análise** é o **nódulo** (média das probabilidades dos seus recortes), e não o recorte isolado. | Alta | `scripts/sprint5_evaluate.py` |
| RD-07 | As características da ficha do radiologista (espiculação, lobulação etc.) **não** podem ser entrada do modelo oficial, porque sozinhas já preveem a malignidade (AUC 0,908) e entregariam a resposta. | Alta | `auditoria_dataset/evidencias/7_vazamento_ficha_radiologista.csv` |
| RD-08 | Um mapa de explicabilidade só "localiza o nódulo" se vencer o **mapa centrado**; superar um alvo fixo de IoU não basta, porque o recorte já tem o nódulo no meio. | Alta | [ADR 0006](adr/0006-gradcam-e-integrated-gradients-com-linhas-de-base.md) |
| RD-09 | O limiar de decisão e os limiares de binarização dos mapas são escolhidos **só na validação** e aplicados uma única vez no teste. | Alta | `scripts/sprint5_evaluate.py`, `scripts/sprint5_xai_v2.py` |
| RD-10 | Os resultados são de pesquisa e **não** podem ser usados em decisão clínica. | Alta | README |
