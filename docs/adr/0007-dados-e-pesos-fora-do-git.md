# 0007 - Manter dados, pesos e saídas geradas fora do Git

Status: Aceito

Data: 2026-10-12

## Contexto

O projeto não tem banco de dados nem servidor de hospedagem: tudo roda localmente, a partir de arquivos. A decisão de armazenamento é sobre **o que entra no repositório**.

Os arquivos do projeto são de três tipos:

- **Dados brutos:** o LIDC-IDRI completo tem cerca de 133 GB em DICOM. Mesmo sendo público e anonimizado, são imagens médicas de pacientes, e o repositório do grupo é público.
- **Pesos dos modelos:** o checkpoint de uma ResNet50 tem cerca de 95 MB, no limite de 100 MB por arquivo do GitHub, e cada novo treino geraria outro arquivo desse tamanho no histórico.
- **Saídas geradas:** recortes, índices de DICOM, manifestos de divisão, previsões e métricas, que podem ser recalculados pelos scripts.

## Decisão

Manter no Git só o que é **código, configuração ou evidência pequena**, e deixar o resto local, definido no `.gitignore`:

| Fica fora do Git | Fica no Git |
|---|---|
| `data/` (DICOM e XML do LIDC), `*.dcm`, `*.nii` | Código (`scripts/`, `src/`, notebooks) |
| Pesos (`*.pth`, `*.pt`, `*.ckpt`, `*.onnx`) | `models/resnet50_v2/config.json` e o histórico de treino |
| `outputs/` (manifestos, previsões, métricas, caches) | Evidências da auditoria (`auditoria_dataset/evidencias/`) |
| Mapas de calor regeneráveis (`gradcam/**/*.png`) e `*.zip` | Figuras finais da entrega (`docs/entrega/figures/`) |

Os dados são baixados direto do TCIA pelo próprio pipeline (`scripts/expand_lidc_dataset.py`), e o README explica como gerar cada arquivo de `outputs/`.

## Consequências

**Melhora:**

- Nenhuma imagem de paciente fica publicada no repositório.
- O repositório continua leve e rápido de clonar.
- A configuração do treino (`config.json`) e o histórico ficam versionados, então dá para saber exatamente como o checkpoint foi gerado.

**Piora:**

- **Quem clona o repositório não recebe o modelo treinado nem as previsões.** Para rodar o notebook de entrega, a pessoa precisa receber esses arquivos da equipe ou refazer o pipeline completo (horas de processamento e GPU).
- As previsões oficiais, base de todos os números, não ficam versionadas junto com o código.
- Uma melhoria futura seria publicar o checkpoint e os manifestos em um GitHub Release ou outro armazenamento, com o link no README.
