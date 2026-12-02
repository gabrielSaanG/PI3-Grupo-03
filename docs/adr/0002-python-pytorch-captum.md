# 0002 - Usar Python com PyTorch e Captum

Status: Aceito

Data: 2026-08-31

## Contexto

O projeto precisava de uma linguagem e de um framework que permitissem, ao mesmo tempo:

- ler imagens médicas no formato DICOM e as anotações em XML do LIDC-IDRI;
- usar uma rede convolucional pré-treinada (transfer learning), porque o dataset é pequeno para treinar do zero;
- acessar os **gradientes e as ativações internas** da rede, que são a matéria-prima dos métodos de explicabilidade;
- rodar em uma GPU de notebook, já que o grupo não tinha servidor.

## Decisão

Usar **Python** com:

- **PyTorch + torchvision** para o modelo, com a ResNet50 pré-treinada no ImageNet;
- **Captum** (biblioteca de explicabilidade do PyTorch) para o Integrated Gradients;
- uma **implementação própria do Grad-CAM** com *hooks* do PyTorch (`src/xai/gradcam.py`), genérica para qualquer camada convolucional;
- **pydicom** e **OpenCV** para ler os DICOM e montar recortes e máscaras;
- **pandas, NumPy, SciPy e scikit-learn** para dados, métricas e bootstrap.

O motivo principal é o PyTorch: com os *hooks*, a gente captura a ativação e o gradiente de qualquer camada sem reescrever o modelo, e o Captum funciona direto sobre o mesmo modelo. Python também é a linguagem da disciplina, e todas as bibliotecas de imagem médica que precisávamos existem nele.

## Consequências

**Melhora:**

- O mesmo modelo serve para treino, Grad-CAM e Integrated Gradients, sem conversão.
- O Grad-CAM próprio recebe a camada-alvo como parâmetro, então foi usado em várias arquiteturas ao longo das sprints (CNN própria, ResNet18, EfficientNet-B0 e ResNet50, em `archive/notebooks/`).
- Precisão mista (AMP) permitiu treinar a ResNet50 com lote de 16 em uma RTX 3050 Laptop.

**Piora:**

- Os resultados dependem da versão do PyTorch e do CUDA (o treino oficial usou `torch 2.11.0+cu128`); outra versão pode mudar levemente os números.
- Só `torch` e `torchvision` têm versão fixa no `requirements.txt`. As outras bibliotecas instalam a versão mais nova compatível, que pode ser diferente da usada pela equipe.
- A implementação própria do Grad-CAM é mais um código para manter e testar, em vez de usar uma biblioteca pronta.
