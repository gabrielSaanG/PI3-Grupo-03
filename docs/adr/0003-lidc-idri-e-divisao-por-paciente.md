# 0003 - Usar o LIDC-IDRI com divisão por paciente

Status: Aceito

Data: 2026-10-12

## Contexto

Para responder à pergunta do projeto, a gente precisa de tomografias com o **contorno do nódulo marcado por radiologistas**. Sem essa marcação, não há com o que comparar os mapas de explicabilidade.

Na Sprint 2, o pipeline foi validado no dataset IQ-OTH/NCCD (97% de acurácia), mas ele não tem contorno de nódulo, então não serve para a avaliação final.

Na Sprint 3, a divisão era feita por recorte. Como um paciente gera dezenas de recortes muito parecidos, o mesmo paciente aparecia em treino e em teste. Isso é **vazamento de dados**: o modelo "reconhece" o paciente em vez de aprender a classificar o nódulo, e as métricas ficam infladas.

## Decisão

1. Usar o **LIDC-IDRI** (TCIA), base pública de tomografias de tórax com anotações de até 4 radiologistas por nódulo, contorno e nota de malignidade de 1 a 5.
2. Dividir **por paciente**: primeiro os pacientes são sorteados entre treino, validação e teste (70% / 15% / 15%, semente 42), e só depois os recortes de cada um vão para a sua divisão.
3. **Auditar** a divisão em 5 níveis (paciente, exame, série, fatia e nódulo) e só aceitá-la com zero repetidos.

Na cópia do LIDC usada pela equipe, o funil ficou assim: 1.010 pastas de paciente → 627 com anotação ligada a uma tomografia → **559 pacientes** com nódulo ≥ 3 mm e nota de malignidade. A divisão final ficou com **391 / 84 / 84 pacientes** (18.508 / 3.694 / 4.163 recortes).

## Consequências

**Melhora:**

- As métricas de teste medem a generalização para **pacientes novos**, que é o que importa na prática.
- A auditoria virou evidência (`auditoria_dataset/`): zero repetidos em todos os níveis.
- O LIDC é público, então qualquer pessoa pode baixar os mesmos dados.

**Piora:**

- O teste tem só **84 pacientes**, então os intervalos de confiança ficam largos.
- A divisão depende de **qual cópia** do LIDC foi baixada. A cópia da equipe tinha 642 pacientes com tomografia, e não os 1.010; com outra cópia, a divisão muda (ver RNF-02 em [`docs/requisitos.md`](../requisitos.md)).
- O LIDC completo tem cerca de 133 GB, o que exigiu o download em lotes (`scripts/expand_lidc_dataset.py`).
