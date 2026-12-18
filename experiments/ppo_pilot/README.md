# Piloto PPO para Riichi Mahjong sem cincos vermelhos

O piloto usa MahJax 0.4.1 em um **ambiente virtual separado**. O
`pyproject.toml` e o avaliador original continuam no MahJax 0.1.6.

## Reproduzir em CPU

Na raiz do repositório, com Python 3.12:

```sh
python3.12 -m venv .venv-ppo
.venv-ppo/bin/python -m pip install -r experiments/ppo_pilot/requirements.txt
.venv-ppo/bin/python -m pip check
(cd experiments/ppo_pilot && JAX_PLATFORMS=cpu ../../.venv-ppo/bin/python -m unittest -v)
.venv-ppo/bin/python experiments/ppo_pilot/run.py --output experiments/ppo_pilot/outputs/cpu-01
```

Use uma pasta nova em `--output`. Ela guarda dois checkpoints, logs,
`training_summary.json` e `evaluation.json`. Os pesos não são versionados.
Para reavaliar os mesmos pesos com mais aberturas e todos os assentos:

```sh
JAX_PLATFORMS=cpu .venv-ppo/bin/python experiments/ppo_pilot/evaluate.py \
  experiments/ppo_pilot/outputs/cpu-01 --seeds 1729 314159 --focal-seats 0 1 2 3
```

## O que muda entre os modelos

Os dois treinam em hanchan, no-red, com as mesmas regras e sem *uma*.
O **Baseline** recebe só a recompensa original. O **PPO com penalidades de
risco** desconta um valor fixo de cada assento que sofreu uma perda severa ao
fim do kyoku, e desconta outro valor fixo somente do 4º colocado no terminal
real do hanchan. Uma mesma transição pode conter as duas penalidades. O
desempate usa o vento inicial. O treino não aplica penalidade por deal-in e
não otimiza CVaR.

Os parâmetros de demonstração, em **centenas de pontos**, são limiar inclusivo
de −80, penalidade local de 20 e penalidade terminal de 100. Podem ser
alterados por `--severe-loss-threshold`, `--severe-penalty` e
`--fourth-penalty`. São valores de piloto; fixe e justifique os valores antes
dos experimentos do TCC. Um limiar menos negativo, por exemplo `-10`, é útil
para exercitar a penalidade num teste curto. A flag muda o limiar de contagem
para ambos os braços; apenas o braço de risco desconta as penalidades.

## Avaliação

Os pesos ficam congelados; não há penalidades na avaliação. As mesas
compartilham a abertura e os fluxos de sorteio de ações por assento. Ao
comparar os modelos, substituímos apenas o assento focal, mantendo os três
outros com pesos congelados do Baseline. A comparação padrão usa uma única
abertura e um assento e não mede força de jogo.

O relatório inclui as variações brutas de pontuação por mão concluída, em
centenas de pontos, e o **CVaR empírico da cauda inferior de 5%** de cada
modelo. Se 5% de N não for inteiro, só a fração necessária da próxima mão
entra na média. Sem mãos completas o CVaR é nulo. Acertos restantes dos
depósitos de riichi entram no placar do hanchan, mas não na variação da última
mão. Uma partida não concluída não tem colocação; suas mãos concluídas podem
contribuir para o CVaR.

Este é um piloto de autojogo com rede reduzida e seis atualizações em CPU.
Não implementa todos os cenários do Volume v13: o relatório ainda não mede
deal-in e não há mesa RandomAgent nesse script. Não foi feito benchmark de
GPU. Para testar a hipótese, repita treino e avaliação com sementes
independentes e posições alternadas, e reporte a incerteza por partida.

## Origem e versões

`feature.py`, `network.py` e `train.py` vêm dos
[exemplos PPO do MahJax v0.4.1](https://github.com/nissymori/mahjax/tree/v0.4.1/examples/ppo),
sob a [licença Apache 2.0](LICENSE). A rede foi reduzida para CPU. Os pesos
públicos do MahJax não são utilizados. JAX/JAXlib 0.6.2 e Orbax 0.11.20 evitam
a incompatibilidade observada entre JAX 0.12.1 e o Flax do exemplo.
