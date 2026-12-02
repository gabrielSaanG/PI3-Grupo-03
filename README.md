# Explicabilidade em nódulos pulmonares (LIDC-IDRI)

**Projeto Integrador de Extensão III, Grupo 3.** Tema: Explicabilidade e Visualização em imagens de câncer de pulmão.

> **Aviso:** este é um projeto acadêmico de pesquisa. Os modelos **não** devem ser usados em decisões clínicas.

---

## 1. Nome e descrição

### O problema

Um modelo de IA pode classificar um nódulo pulmonar corretamente (benigno × maligno) **sem estar olhando para o nódulo**. Ele pode ter aprendido a usar o fundo, a parede do tórax, o tamanho do recorte ou outros atalhos. Medir só a acurácia não mostra isso.

Por isso, este projeto treina um classificador de nódulos em tomografias de tórax, gera **mapas de explicabilidade (XAI)** que mostram onde o modelo "olhou" e compara esses mapas com as regiões que os **radiologistas** marcaram como nódulo.

**Pergunta de pesquisa:**

> As regiões que o modelo destaca para classificar um nódulo pulmonar correspondem ao nódulo anotado pelos radiologistas?

### Para quem

- **Pesquisadores e estudantes de IA aplicada à imagem médica** que querem avaliar se um método de XAI (Grad-CAM, Integrated Gradients) é confiável antes de usá-lo como "prova" de que um modelo funciona.
- **Professores e avaliadores do Projeto Integrador**, que precisam reproduzir o experimento sem depender da equipe.

### Resultado em uma frase

Os mapas do Grad-CAM e do Integrated Gradients ficam **acima de um mapa aleatório**, mas **perdem para um mapa "centrado"** (que só marca o meio do recorte, sem aprender nada), porque todo recorte já tem o nódulo no centro. Eles só ganham do mapa centrado quando o nódulo é deslocado para fora do meio. Ou seja, um IoU alto **sozinho** não prova que a rede olha para o nódulo. Detalhes em [`docs/entrega/`](docs/entrega/) e no notebook de entrega.

---

## 2. Funcionalidades principais

| # | Funcionalidade | Onde está |
|---|---|---|
| 1 | **Download do LIDC-IDRI em lotes** pela API pública do TCIA, sem baixar os 133 GB de uma vez | `scripts/expand_lidc_dataset.py`, `src/lidc/` |
| 2 | **Divisão por paciente** (391 treino / 84 validação / 84 teste, seed 42) com **auditoria de vazamento** em 5 níveis (paciente, exame, série, fatia, nódulo) | `scripts/audit_split_leakage.py`, `auditoria_dataset/` |
| 3 | **Rótulo por consenso** dos radiologistas e agrupamento das marcações em "nódulo físico" | `scripts/sprint5_retrain_resnet50.py` |
| 4 | **Classificação** benigno × maligno com **ResNet50** (modelo oficial v2) | `scripts/sprint5_retrain_resnet50.py`, `models/resnet50_v2/` |
| 5 | **Métricas por nódulo com IC 95%** (bootstrap por paciente, 1.000 reamostragens) e comparação com o baseline "sempre maligno" | `scripts/sprint5_evaluate.py` |
| 6 | **Mapas de explicabilidade:** Grad-CAM e Integrated Gradients, mais duas linhas de base (mapa aleatório e mapa centrado) | `scripts/sprint5_xai_v2.py`, `src/xai/` |
| 7 | **Avaliação dos mapas** contra a máscara do radiologista: IoU, Dice, Pointing Game e distância do pico | `scripts/sprint5_xai_v2.py` |
| 8 | **Testes de sanidade:** Adebayo (pesos aleatorizados e rótulos embaralhados), deslocamento do nódulo e análise de pleura | `scripts/sprint6_v2_adebayo.py`, `scripts/sprint6_v2_shift_pleura.py` |
| 9 | **Notebook de entrega** que carrega o modelo (sem retreinar), gera os mapas ao vivo e mostra tabelas, gráficos e imagens | `notebooks/pipeline_entrega.ipynb` |

---

## 3. Tecnologias usadas

| Área | Tecnologia |
|---|---|
| Linguagem | Python 3.11 ou mais novo (o treino oficial usou 3.13.2) |
| Deep learning | PyTorch 2.11.0 + torchvision 0.26.0, fixados no `requirements.txt` (ResNet50 pré-treinada no ImageNet) |
| Explicabilidade | Grad-CAM (implementação própria em `src/xai/gradcam.py`) e Captum (Integrated Gradients) |
| Imagem médica | pydicom (leitura dos DICOM), OpenCV (recortes e máscaras), XML do LIDC (anotações) |
| Dados e métricas | NumPy, pandas, SciPy, scikit-learn |
| Visualização | matplotlib, seaborn |
| Notebooks | Jupyter, nbformat |
| Dataset | [LIDC-IDRI](https://www.cancerimagingarchive.net/collection/lidc-idri/) (The Cancer Imaging Archive, público) |
| Hardware usado no treino | GPU NVIDIA GeForce RTX 3050 Laptop (CUDA 12.8) |

As decisões por trás dessas escolhas estão nos [ADRs](#6-requisitos-e-decisões-técnicas).

---

## 4. Como instalar e executar

Existem dois caminhos:

- **Caminho A (rápido, sem retreinar):** você já tem o checkpoint do modelo e os arquivos de `outputs/sprint5/`. Abre o notebook de entrega e roda.
- **Caminho B (completo, do zero):** baixa os dados, refaz a divisão, treina o modelo e gera todos os resultados. Leva **várias horas** e precisa de GPU.

> **Por que existem dois caminhos?** Os pesos do modelo (`*.pth`), os dados do LIDC e os arquivos gerados (`outputs/`) **não ficam no Git**, porque são grandes e regeneráveis (ver [ADR 0007](docs/adr/0007-dados-e-pesos-fora-do-git.md)). Quem não recebeu esses arquivos da equipe precisa seguir o Caminho B.

### 4.1 Pré-requisitos

- Python **3.11 ou mais novo** e Git. O código e as dependências foram conferidos no 3.11; o treino oficial rodou no 3.13.2.
- GPU NVIDIA com CUDA (recomendado para o Caminho B; o Caminho A roda em CPU, só que mais devagar).
- Espaço em disco: o LIDC-IDRI completo tem cerca de **133 GB**.

### 4.2 Instalação (os dois caminhos)

```bash
git clone https://github.com/gabrielSaanG/PI3-Grupo-03.git
cd PI3-Grupo-03

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

python -m pip install -r requirements.txt
```

O `requirements.txt` fixa `torch==2.11.0` e `torchvision==0.26.0`, que são as versões do treino oficial. Pelo PyPI, essa instalação vem **sem CUDA** no Windows. Para usar a GPU, instale a build com CUDA **antes** do `requirements.txt`:

```bash
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

**Versões das outras bibliotecas.** Só `torch` e `torchvision` têm versão fixa. As outras bibliotecas (pandas, NumPy etc.) instalam a versão mais nova compatível, que pode ser diferente da usada pela equipe. Para deixar o ambiente igual ao da equipe (registrado em [`auditoria_dataset/evidencias/ambiente.txt`](auditoria_dataset/evidencias/ambiente.txt)), rode também:

```bash
python -m pip install pandas==3.0.5
# só no Python 3.12 ou mais novo (o NumPy 2.5.2 não instala no 3.11):
python -m pip install numpy==2.5.2
```

> **Por que `python -m pip` e `python -m jupyter`?** Assim os comandos usam sempre o Python do `.venv`, e também funcionam quando o Windows bloqueia os executáveis `pip.exe` e `jupyter.exe` (por exemplo, com o Controle Inteligente de Aplicativos ligado).

### 4.3 Onde ficam os dados (`LIDC_DIR`)

Por padrão, o projeto guarda e procura o LIDC-IDRI em `data/LIDC-IDRI/`. Para usar outra pasta (por exemplo, um HD externo), defina a variável de ambiente `LIDC_DIR` **antes** de rodar qualquer comando. Ela vale para tudo: o download (`expand_lidc_dataset.py`), a divisão dos pacientes (passos 1 a 4 do Caminho B) e os exemplos ao vivo do notebook de entrega.

```bash
# Windows (PowerShell):
$env:LIDC_DIR = "D:\caminho\para\LIDC-IDRI"
# Windows (cmd):
set LIDC_DIR=D:\caminho\para\LIDC-IDRI
# Linux / macOS:
export LIDC_DIR=/caminho/para/LIDC-IDRI
```

A variável só vale no terminal em que foi definida. Se você abrir o Jupyter, abra a partir desse mesmo terminal.

### 4.4 Caminho A: rodar só o notebook de entrega

> **Só quer ver os resultados?** O notebook de entrega está salvo no repositório com as saídas da última execução da equipe, e as figuras finais estão em [`docs/entrega/figures/`](docs/entrega/figures/). Os caminhos `C:\Users\...` que aparecem nessas saídas são da máquina onde ele rodou.

1. Coloque os arquivos recebidos da equipe nestes lugares:

   | Arquivo | Obrigatório? | Para quê |
   |---|---|---|
   | `models/resnet50_v2/best_model.pth` | Sim | Checkpoint da ResNet50 v2 |
   | `outputs/sprint5/split_manifest_v2.csv`, `preds_val_resnet50_v2.csv`, `preds_test_resnet50_v2.csv` | Sim | Divisão, rótulos e previsões caso a caso |
   | `outputs/sprint5/xai_v2_per_case.csv`, `xai_v2_summary.csv`, `xai_v2_threshold_sweep.csv`, `metrics_provisorio_v2_todos.csv` | Sim | Métricas de classificação e dos mapas |
   | `outputs/sprint5/matched_annotations_cache.pkl` | Sim (na prática) | Contornos dos radiologistas. **Sem ele**, o notebook tenta reconstruir as anotações refazendo a divisão do zero, o que exige o LIDC-IDRI inteiro e **igual à cópia da equipe** (na prática, é o passo 1 do Caminho B). |
   | DICOM dos pacientes de teste, em `data/LIDC-IDRI/` ou em `LIDC_DIR` | Não | Só para desenhar as sobreposições ao vivo (seção 5 do notebook). O notebook acha a fatia certa pelo identificador do DICOM, mesmo que a estrutura de pastas seja diferente da da equipe. Sem os DICOM, ele avisa "DICOM ausente", pula essas imagens e mostra o resto normalmente. |

2. Abra o notebook e execute tudo (**Run All**):

```bash
python -m jupyter notebook notebooks/pipeline_entrega.ipynb
```

O notebook **não retreina nada**. Ele carrega a ResNet50 v2, gera Grad-CAM e Integrated Gradients em uma amostra do teste e mostra as tabelas, os gráficos e as sobreposições com a máscara do radiologista.

### 4.5 Caminho B: reproduzir tudo do zero

**Passo 1: baixar o LIDC-IDRI.** O script baixa as tomografias em lotes pela API pública do TCIA (não precisa de login) e o pacote oficial de XMLs com as anotações. A opção `--no-cleanup` é **obrigatória** aqui, porque o pipeline v2 lê os DICOM originais.

```bash
python scripts/expand_lidc_dataset.py plan --batch-size 25
python scripts/expand_lidc_dataset.py run --batch-size 25 --max-gb 8 --no-cleanup
```

Repita o `run` até baixar todos os pacientes que você quer usar. Cada rodada para quando o tamanho estimado passa de `--max-gb`. Os arquivos ficam em `data/LIDC-IDRI/` (ou na pasta de `LIDC_DIR`), e os XMLs ficam na subpasta `_xml_official/`. Também é possível baixar a coleção inteira pelo NBIA Data Retriever do TCIA e colocar as pastas `LIDC-IDRI-XXXX` em `data/LIDC-IDRI/`.

> **Teste rápido:** para só conferir se o pipeline funciona, rode o `run` **uma vez** (25 pacientes, cerca de 1,7 GB) e siga para o passo 2. A divisão e os números vão sair diferentes dos oficiais, porque dependem de quais pacientes foram baixados.

> **Se o download do XML falhar:** o `run` começa baixando o pacote de anotações dos radiologistas (`LIDC-XML-only.zip`, 8,6 MB) do site do TCIA, e para sem baixar nada se esse download falhar. Nesse caso, baixe o arquivo pelo navegador em <https://www.cancerimagingarchive.net/wp-content/uploads/LIDC-XML-only.zip> e salve como `data/LIDC-IDRI/_xml_official/LIDC-XML-only.zip` (ou na subpasta `_xml_official/` dentro de `LIDC_DIR`). O script usa o arquivo que já estiver lá. Se uma tentativa anterior parou no meio, apague o `LIDC-XML-only.zip` incompleto antes de rodar de novo.

> **Atenção (números exatos):** a divisão oficial de **559 pacientes (391/84/84)** foi feita na cópia do LIDC da equipe, que tinha **642 pacientes com tomografia** (até perto do paciente `LIDC-IDRI-0754`). Com um conjunto de pacientes diferente, o pipeline roda normalmente, mas a divisão e os números finais mudam. Ver [RNF-02](docs/requisitos.md#requisitos-não-funcionais-rnf).

**Passo 2: rodar o pipeline, nesta ordem.** Todos os comandos são executados na raiz do repositório, com o `.venv` ativado.

| # | Comando | O que faz | O que gera |
|---|---|---|---|
| 1 | `python scripts/audit_split_leakage.py` | Refaz a divisão por paciente (seed 42) e confere se há sobreposição entre treino, validação e teste | `outputs/sprint3/split_summary.csv`, `split_intersection.csv`, `dicom_index.csv` |
| 2 | `python -m jupyter nbconvert --to notebook --execute --output-dir outputs/notebooks --ExecutePreprocessor.timeout=-1 archive/notebooks/03-resnet50-sprint3.ipynb` | Treina a ResNet50 v1, que é usada como referência pelo passo 4 (a cópia executada do notebook vai para `outputs/notebooks/`, sem alterar o original) | `models/resnet50/resnet50_sprint3_best.pth` |
| 3 | `python scripts/sprint5_predictions.py --skip-cnn` | Grava o manifesto da divisão e as previsões da v1 com os IDs de cada caso | `outputs/sprint5/split_manifest.csv`, `preds_val_resnet50.csv`, `preds_test_resnet50.csv` |
| 4 | `python scripts/sprint5_retrain_resnet50.py` | Aplica o rótulo por consenso e treina o **modelo oficial (ResNet50 v2)** | `models/resnet50_v2/best_model.pth`, `outputs/sprint5/split_manifest_v2.csv`, `preds_val_resnet50_v2.csv`, `preds_test_resnet50_v2.csv` |
| 5 | `python scripts/sprint5_evaluate.py --pred resnet50_v2=outputs/sprint5/preds_test_resnet50_v2.csv --val resnet50_v2=outputs/sprint5/preds_val_resnet50_v2.csv --manifest outputs/sprint5/split_manifest_v2.csv --status provisorio --tag v2_todos` | Calcula as métricas por nódulo com IC 95% por bootstrap de pacientes | `outputs/sprint5/metrics_provisorio_v2_todos.csv` |
| 6 | `python scripts/sprint5_xai_v2.py` | Gera os mapas (Grad-CAM, IG, aleatório, centrado) e mede IoU, Dice e Pointing Game | `outputs/sprint5/xai_v2_per_case.csv`, `xai_v2_summary.csv`, `xai_v2_threshold_sweep.csv`, figuras em `docs/entrega/figures/` |
| 7 | `python scripts/sprint6_v2_adebayo.py` (opcional) | Teste de sanidade de Adebayo | `outputs/sprint6/adebayo_v2_*.csv` |
| 8 | `python scripts/sprint6_v2_shift_pleura.py` (opcional) | Teste de deslocamento e análise de pleura/oclusão | `outputs/sprint6/deslocamento_v2_per_case.csv`, `pleura_v2_per_case.csv` |
| 9 | `python -m jupyter notebook notebooks/pipeline_entrega.ipynb` | Notebook de entrega (igual ao Caminho A); na primeira execução, ele cria o cache `outputs/sprint5/matched_annotations_cache.pkl` | Tabelas, gráficos e sobreposições |

Os passos 2 e 4 são os mais demorados, porque treinam redes. Os outros usam só inferência.

### 4.6 Estrutura do repositório

```text
notebooks/pipeline_entrega.ipynb   ← notebook de entrega
models/resnet50_v2/                ← config.json + histórico de treino (+ checkpoint local)
src/xai/                           ← Grad-CAM reutilizável
src/lidc/                          ← download e pré-processamento do LIDC-IDRI
scripts/                           ← pipeline de reprodução (dados, treino, métricas, XAI)
docs/requisitos.md                 ← requisitos do sistema
docs/adr/                          ← decisões técnicas (ADRs)
docs/entrega/                      ← figuras da entrega final
auditoria_dataset/                 ← auditoria da divisão e do rótulo
archive/                           ← material das sprints anteriores (CNN própria, fusão, notas)
data/                              ← LIDC-IDRI local (fora do Git)
outputs/                           ← manifestos, previsões e métricas (fora do Git)
```

---

## 5. Equipe e papéis

| Papel | Integrante | Responsabilidade |
|---|---|---|
| P1 | **Gabriel Aragão** | Scrum Master; dono do modelo oficial (ResNet50 v2), treino e previsões |
| P2 | **Débora Bus Cristaldo** | Avaliação da explicabilidade (IoU, Pointing Game, exemplos visuais) |
| P3 | **Matheus Gava** | Dataset e auditoria: funil de pacientes, divisão sem vazamento, vazamento da ficha do radiologista |
| P4 | **João Emilio Nicolau** | Calibração (ECE, temperature scaling) e reprodutibilidade do ambiente |
| P5 | **André Thiago Malher** | Modelo comparativo (ensemble multiescala, histórico) |
| P6 | **Wesley Oechsler** | Registro de experimentos, documentação e apresentações |

---

## 6. Requisitos e decisões técnicas

**Requisitos:** [`docs/requisitos.md`](docs/requisitos.md) (funcionais, não funcionais e de domínio, com prioridade).

**ADRs (Architecture Decision Records):**

| ADR | Decisão |
|---|---|
| [0001](docs/adr/0001-arquitetura-pipeline-scripts-e-notebook.md) | Arquitetura: pipeline em etapas (KDD) com scripts, módulos em `src/` e um notebook de entrega |
| [0002](docs/adr/0002-python-pytorch-captum.md) | Linguagem e framework: Python + PyTorch + Captum |
| [0003](docs/adr/0003-lidc-idri-e-divisao-por-paciente.md) | Dados: LIDC-IDRI com divisão por paciente (559 pacientes, 391/84/84) |
| [0004](docs/adr/0004-rotulo-por-consenso-dos-radiologistas.md) | Rótulo por consenso: maligno se a média dos leitores for ≥ 3,5 |
| [0005](docs/adr/0005-resnet50-v2-como-modelo-oficial.md) | Modelo oficial: ResNet50 v2 (o ensemble fica como histórico) |
| [0006](docs/adr/0006-gradcam-e-integrated-gradients-com-linhas-de-base.md) | Explicabilidade: Grad-CAM + Integrated Gradients, com mapa aleatório e mapa centrado como linhas de base |
| [0007](docs/adr/0007-dados-e-pesos-fora-do-git.md) | Armazenamento: dados, pesos e saídas fora do Git |

---

## Licença e referências

Código sob a licença [MIT](LICENSE). Dados do LIDC-IDRI sob os termos do TCIA.

- Armato III et al. (2011). *The Lung Image Database Consortium (LIDC) and Image Database Resource Initiative (IDRI)*. Medical Physics.
- Selvaraju et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*. ICCV.
- Sundararajan, Taly & Yan (2017). *Axiomatic Attribution for Deep Networks*. ICML.
- Adebayo et al. (2018). *Sanity Checks for Saliency Maps*. NeurIPS.
