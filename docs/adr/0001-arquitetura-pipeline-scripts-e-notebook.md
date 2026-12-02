# 0001 - Organizar o sistema como um pipeline de scripts com um notebook de entrega

Status: Aceito

Data: 2026-11-23

## Contexto

O projeto começou com notebooks grandes, um por sprint, que misturavam carregamento de dados, treino, explicabilidade e gráficos na mesma sequência de células. Isso causou três problemas:

- era difícil saber **qual célula gerou qual número**, e a banca cobrou rastreabilidade;
- retreinar o modelo só para ver um gráfico levava horas;
- partes que precisavam ser idênticas em várias análises (recorte, máscara, mapa centrado) eram copiadas de um notebook para outro, com risco de divergir.

Além disso, o professor pediu uma entrega que alguém de fora conseguisse reproduzir sem falar com o grupo.

## Decisão

Organizar o sistema como um **pipeline em etapas, seguindo o KDD** (seleção → pré-processamento → transformação → mineração → interpretação), com três camadas:

1. **`scripts/`**: um script de linha de comando por etapa (divisão, previsões, treino da v2, métricas, XAI, testes de sanidade). Cada script lê arquivos de `outputs/` e grava novos arquivos lá, então dá para rodar uma etapa sem refazer as anteriores.
2. **`src/`**: código reutilizado por mais de um script, como o Grad-CAM genérico (`src/xai/gradcam.py`) e o download e pré-processamento do LIDC (`src/lidc/`).
3. **`notebooks/pipeline_entrega.ipynb`**: um único notebook de entrega, que **só faz inferência**. Ele carrega o modelo treinado e os arquivos já gerados e mostra os resultados.

O material das sprints antigas foi movido para `archive/`, para não confundir com o que é oficial.

## Consequências

**Melhora:**

- Cada número tem um arquivo de origem (`outputs/sprint5/*.csv`) e um script que o gerou.
- O notebook de entrega roda em minutos, sem GPU obrigatória.
- Recorte, máscara e limiares são importados do mesmo lugar, então as análises da Sprint 6 usam exatamente os mesmos casos da Sprint 5.

**Piora:**

- Para reproduzir do zero é preciso rodar vários scripts **em ordem**, e essa ordem precisa estar documentada (está no README).
- A divisão dos pacientes ainda é feita executando por dentro o notebook antigo (`archive/notebooks/03-resnet50-sprint3.ipynb`), o que deixa os scripts dependentes de um arquivo que está em `archive/`.
- Os scripts herdaram o prefixo da sprint em que nasceram (`sprint5_`, `sprint6_`), o que não descreve o que eles fazem.
