# 0006 - Usar Grad-CAM e Integrated Gradients, comparados com mapa aleatório e mapa centrado

Status: Aceito

Data: 2026-10-26

## Contexto

O objetivo do projeto é verificar se as explicações do modelo apontam para o nódulo. Para isso, a gente precisava escolher:

1. **quais métodos de explicabilidade** usar; e
2. **contra o que comparar** os mapas, para saber se um resultado é bom de verdade.

O plano inicial previa uma meta fixa de **IoU ≥ 0,40** entre o mapa e a máscara do radiologista. Porém, todo recorte é **centrado no nódulo**. Um mapa que só marca o meio da imagem, sem olhar para nada, já passa dessa meta. Então bater 0,40 sozinho não prova nada.

## Decisão

**Métodos:**

- **Grad-CAM** na última camada convolucional (`layer4`): é o método mais usado em imagem médica e é barato de calcular.
- **Integrated Gradients** (Captum, linha de base "ar", 32 passos): é um método de outra família (gradientes acumulados no pixel), com resolução maior que o Grad-CAM.

Usar dois métodos de famílias diferentes evita que a conclusão dependa de um método só.

**Linhas de base (sem aprendizado):**

- **Mapa aleatório**: ruído suavizado. É o piso: um método útil tem que ficar acima dele.
- **Mapa centrado**: uma gaussiana no centro do recorte. É o teto "trivial": se um método não vence o centrado, ele não mostra que a rede localiza o nódulo.

**Métricas e protocolo:** IoU, Dice, Pointing Game (pico do mapa dentro da máscara dilatada em 15 px ≈ 4,3 mm) e distância do pico até o centro do nódulo. O limiar de binarização de cada mapa é escolhido **só na validação** e aplicado uma vez no teste. Além disso, rodamos o **teste de sanidade de Adebayo** e o **teste de deslocamento**, em que o nódulo sai do centro do recorte.

## Consequências

**Melhora:**

- A conclusão fica honesta: no modelo oficial, Grad-CAM (Pointing Game 42,2%) e IG (66,5%) ficam acima do aleatório, mas perdem para o centrado; só ganham dele quando o nódulo é deslocado para fora do centro.
- O teste de Adebayo mostrou que o Grad-CAM depende dos pesos aprendidos (passa), enquanto o IG segue em parte o brilho da imagem.
- Um resultado negativo bem fundamentado vira contribuição, em vez de parecer falha.

**Piora:**

- Cada célula do Grad-CAM na `layer4` cobre cerca de 9 mm, mais que a maioria dos nódulos (mediana de 6,9 mm), então ele é grosseiro para nódulos pequenos.
- O resultado depende dos limiares escolhidos na validação; outros limiares mudam o IoU.
- A meta original de IoU ≥ 0,40 **não foi atingida** pelos métodos de XAI e passou a ser lida sempre em relação ao mapa centrado.
