# 0005 - Usar a ResNet50 v2 como modelo oficial

Status: Aceito (substitui a decisão de 04/11/2026, que tinha escolhido o ensemble)

Data: 2026-11-17

## Contexto

Ao fim da Sprint 6, o grupo tinha dois modelos de classificação:

- **ResNet50 v2**: uma ResNet50 única, treinada na divisão auditada de **559 pacientes (391/84/84)**, com recorte fixo de 64 mm, rótulo por consenso e seleção pela melhor AUC na validação. AUC-ROC ≈ **0,906** por nódulo no teste.
- **Ensemble multiescala**: 35 modelos (recortes de 48, 64 e 96 mm, TTA de 8 vistas), em validação cruzada de 5 folds com **757 pacientes**. AUC-ROC **0,878** (IC 95% 0,856–0,898).

A banca cobrou "**um sistema, um número**": a apresentação misturava resultados dos dois modelos, e os mapas de explicabilidade tinham sido avaliados em um modelo enquanto as métricas vinham do outro. Os dois também foram testados em **pacientes diferentes**, então 0,906 e 0,878 não podem ser comparados diretamente.

## Decisão

Adotar a **ResNet50 v2** como **modelo oficial** do projeto, porque:

- é o modelo cuja divisão foi auditada nesta base e cujas previsões caso a caso (com IDs) existem e estão ligadas aos scripts de XAI;
- os testes de sanidade (Adebayo), de deslocamento e de pleura foram feitos nele;
- é um modelo só, então um mapa de Grad-CAM explica **uma** rede, e não a média de 35.

O **ensemble** fica como **histórico/comparativo**: seus números aparecem sempre identificados como "ensemble, 757 pacientes" e nunca lado a lado com os do v2 como se fossem comparáveis.

## Consequências

**Melhora:**

- Todo número principal (classificação e explicabilidade) se refere ao mesmo modelo.
- O notebook de entrega carrega um único checkpoint (`models/resnet50_v2/best_model.pth`).
- A explicação gerada corresponde exatamente à rede que fez a previsão.

**Piora:**

- O v2 foi treinado com **uma semente só**, e a melhor época foi a **primeira**, sinal de que ele decora o treino rápido (sobreajuste).
- Parte da avaliação completa dos mapas (IoU por tamanho, 160 casos) foi feita no ensemble; esses resultados entram como **complementares**, identificados pelo modelo.
- Perde-se o ganho de robustez do ensemble (TTA e várias escalas).
