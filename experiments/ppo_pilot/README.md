# Piloto PPO para Riichi Mahjong sem cincos vermelhos

Este piloto roda separado do avaliador existente. O piloto usa MahJax 0.4.1; o
`pyproject.toml` e o avaliador original continuam no MahJax 0.1.6. Use **outro
ambiente virtual** para não misturar as dependências.

## Reproduzir em CPU

Na raiz do repositório, com Python 3.12:

```sh
python3.12 -m venv .venv-ppo
.venv-ppo/bin/python -m pip install -r experiments/ppo_pilot/requirements.txt
.venv-ppo/bin/python -m pip check
JAX_PLATFORMS=cpu .venv-ppo/bin/python experiments/ppo_pilot/test_credit.py
.venv-ppo/bin/python experiments/ppo_pilot/run.py --output experiments/ppo_pilot/outputs/cpu-01
```

Use um caminho novo em `--output` a cada execução. A pasta guarda os logs de
treino, dois checkpoints, `training_summary.json` (terminais observados por
modelo) e `evaluation.json`. Os checkpoints são gerados localmente, não vêm no
Git. Para repetir só a avaliação com os pesos congelados:

```sh
JAX_PLATFORMS=cpu .venv-ppo/bin/python experiments/ppo_pilot/evaluate.py experiments/ppo_pilot/outputs/cpu-01
```

## O que muda entre os modelos

- **Controle:** variação de pontos do simulador, sem bônus ou penalidade extra
  por colocação.
- **Penalidade:** mesma configuração e recompensa, exceto por uma dedução
  ilustrativa de 10.000 pontos para quem fica em 4º, aplicada uma única vez no
  fim do hanchan. O piloto não tem penalidade por deal-in nem CVaR.

O treino usa autojogo, a mesma semente (0), seis atualizações e uma rede
pequena para CPU. A avaliação usa a semente 1729, sem penalidade, com três
oponentes congelados do controle: primeiro a mesa toda de controle, depois
somente o assento 0 substituído. O mesmo início e os fluxos de sorteio de
ações por assento são reaproveitados; as trajetórias podem divergir. Um replay
da mesa controle verifica que a penalidade não muda recompensas intermediárias
e incide só sobre o 4º no terminal. Os pontos do relatório incluem o acerto
regular dos depósitos de riichi, mas nenhuma penalidade artificial.

Isso testa o fluxo **treinar → salvar → carregar → jogar**. Duas partidas não
medem a força dos agentes. Para avaliar a hipótese do TCC, repita treinos e
testes com sementes independentes e alterne o agente pelos quatro assentos.
Nenhum benchmark de GPU foi feito.

## Origem e versões

`feature.py`, `network.py` e `train.py` vêm dos
[exemplos PPO do MahJax v0.4.1](https://github.com/nissymori/mahjax/tree/v0.4.1/examples/ppo),
sob a [licença Apache 2.0](LICENSE). A rede foi reduzida para CPU e o treinador
registra os terminais. Os pesos públicos do MahJax não são utilizados.
JAX/JAXlib 0.6.2 e Orbax 0.11.20 evitam a incompatibilidade observada entre
JAX 0.12.1 e a versão de Flax do exemplo.
