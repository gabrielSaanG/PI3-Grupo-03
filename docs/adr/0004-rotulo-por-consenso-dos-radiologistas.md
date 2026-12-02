# 0004 - Definir o rótulo pelo consenso dos radiologistas (média ≥ 3,5)

Status: Aceito

Data: 2026-10-26

## Contexto

No LIDC-IDRI, cada radiologista dá ao nódulo uma nota de malignidade de 1 (muito improvável) a 5 (muito provável). Não existe diagnóstico confirmado por biópsia para a maioria dos casos, então o rótulo precisa sair dessas notas.

A regra antiga (v1) olhava **cada leitor separado** e chamava de maligno tudo com nota ≥ 3. Isso trazia dois problemas:

- o **mesmo nódulo** podia ter recortes com rótulos diferentes, dependendo de qual radiologista o marcou;
- a nota 3 significa "indeterminado", e tratá-la como maligna deixava o teste com 75,4% de recortes malignos, longe da proporção real.

## Decisão

1. Agrupar as marcações de radiologistas diferentes em um **nódulo físico**: marcações cujas caixas se sobrepõem na mesma fatia são o mesmo nódulo (union-find dentro de cada paciente).
2. Rotular pelo **consenso**: maligno se a **média** das notas dos radiologistas que marcaram aquele nódulo for **≥ 3,5**.
3. Tratar como **ambíguos** os nódulos com média **entre 2,5 e 3,5**: eles ficam **fora do treino e da validação**, para a rede não aprender com rótulos incertos.

Esta é a regra do modelo oficial (ResNet50 v2), registrada em `models/resnet50_v2/config.json`.

## Consequências

**Melhora:**

- Todos os recortes de um nódulo têm o mesmo rótulo.
- O modelo aprende só com casos em que os radiologistas concordam, o que deixa o sinal de treino mais limpo.
- A regra é a mesma usada pelo modelo comparativo (ensemble), então as duas linhas de trabalho falam do mesmo "maligno".

**Piora:**

- Os ambíguos saem do treino, então o modelo nunca viu os casos mais difíceis, e as métricas no teste precisam ser mostradas com e sem eles.
- O limiar de 3,5 é uma escolha da equipe: outro limiar mudaria a proporção de malignos e os números.
- O rótulo continua sendo **opinião** de radiologistas, e não confirmação por biópsia.
