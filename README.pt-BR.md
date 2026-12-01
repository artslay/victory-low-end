# Fork para PC fraco: quatro núcleos antigos e placa de 8 GB

[English](README.md) | **Português**

Este fork é para **PCs fracos**: processador antigo de quatro núcleos, placa de 8 GB e Windows 10. Parte do
VI-BR-PORT e dos projetos creditados abaixo. Lá o limite muitas vezes era a placa; num 4C/8T é o
**processador**, então quase todo o trabalho aqui tira tempo das threads da CPU.

**Este repositório não contém arquivos nem recursos do jogo.** É preciso ter a sua própria cópia.
[docs/asset-policy.md](docs/asset-policy.md) diz o que é permitido (assinaturas curtas) e a única exceção (as tabelas do formato BCPack).
Nada aqui tem ligação com o desenvolvedor ou a editora do jogo, nem é aprovado por eles.

## Medido

Um PC: i7-4790 (4C/8T, 2014), RX 7600 8 GB, 32 GB de RAM, Windows 10 22H2. Mundo aberto, 1280x720
ampliado para 1920x1080. Milissegundos de um quadro **renderizado**, pelo número de draws do quadro
(ajuste robusto sobre as linhas de 5 segundos do log). Cada coluna é uma rodada só, num trajeto que
muda: trate diferenças de poucos ms como ruído. As rodadas "depois" não tinham todas os mesmos ajustes no jogo
(sombras, reflexos e população voltaram ao padrão em parte delas): é um retrato aproximado, não uma prova.

| Draws no quadro | Antes | Depois, duas rodadas |
|---|---|---|
| 3.000 | 97 ms | 91 a 95 ms |
| 5.000 | 115 ms | 104 a 109 ms |
| 7.000 | 132 ms | 118 a 122 ms |
| 9.000 | 150 ms | 131 a 136 ms |

São cerca de 9 quadros renderizados por segundo no meio. A geração de quadros mostra cada um duas vezes
(uns 17 a 19 na tela), mas os controles respondem no ritmo renderizado. **Dá para jogar, mas não é fluido**:
20 na tela em toda cena é a meta, e ainda não foi atingida.

## O que muda

- Menos espera e disputa de travas nas threads que traduzem as listas do título, e buffers reaproveitados em vez de criados a cada quadro.
- O trabalho do upscaler escrito na própria sequência da lista, sem o título esperar por ele.
- Upscaler e geração de quadros do FidelityFX de PC (você fornece as DLLs da AMD).
- Áudio: o decodificador XMA passa na frente das outras threads (ficava sem a vez em 4C/8T ocupados), e decodifica e
  calcula o reverb com menos CPU. Julgado de ouvido em uma sessão: parou de picotar.
- Uma tabela que crescia cerca de 800 MB em 17 minutos no mundo (visões que só diferiam em bytes sem uso) não deve mais
  crescer assim. Ainda não medido numa sessão longa.
- Áudio: os comandos do Opus vão para uma thread própria, fora da do mixer.
- As texturas que o assado de decorações (pele, tatuagens) escolhe são atualizadas antes dele, e as sombras por raio
  sem estrutura contam como ocluídas. Não comparado lado a lado.
- Cerca de 1,5 GB a menos de memória da placa em uso. Na RX 7600, um buffer committed de exatamente 64 KiB ocupa 256 KiB
  da placa, e havia milhares; agora são um pouco menores, e os das listas são reaproveitados (`VICTORY_CLAMP_POOL=0` e
  `VICTORY_CARD_COPY_TRIM=0` desfazem). Antes, a placa passava do orçamento com 1 a 3 minutos de mundo e, depois de 8 a 14, a
  espera por ela subia para 50 ms por quadro ou mais e o jogo caía para uns 3 a 8 quadros reais por segundo. Na única
  sessão desde então, de 22 minutos: 6,8 GB no máximo de um orçamento de 7,25 GB (8,2 a 8,5 antes), sem essa espera, e
  12,2 quadros reais por segundo em média (7,3 a 8,0 nas três sessões de antes). O trajeto não foi o mesmo e a segunda
  metade foi mais leve: nos primeiros 8 minutos são 10,7 contra 8,3 a 9,9. Sessões mais longas não foram medidas.
- As threads do título acima da prioridade normal, menos as time-critical, podem ficar na normal
  (`VICTORY_TITLE_PRIORITY_MAX=0`, no script), para que sete ou oito delas girando não deixem sem vez o resto de um
  processador de 8 threads.
- F4 pausa e retoma a geração de quadros.
- Contador de fps que conta os quadros gerados (`VICTORY_FPS=1`, F3 esconde).
- `scripts\play-low-end.cmd`: quase todos os ajustes das rodadas medidas num arquivo só (as mais novas tinham também
  `VICTORY_TITLE_WINS=1`, experimental, e `VICTORY_STEPS_MORE=0`).

Quase tudo pode ser desligado por uma variável `VICTORY_*` para comparar.

## Como rodar

Precisa de um processador x86-64 com **AVX2** (a build mira o Haswell).

```
cargo build --release --locked -p victory
scripts\play-low-end.cmd "C:\caminho\do\seu\jogo.exe"
```

Antes da primeira vez, coloque em `target\release`; nada disso está neste repositório:

- `D3D12\D3D12Core.dll`, do pacote NuGet Microsoft.Direct3D.D3D12 **1.619.x**. Sem ele, toda chamada do Direct3D 12 falha.
- `amd_fidelityfx_upscaler_dx12.dll` e `amd_fidelityfx_framegeneration_dx12.dll`, do FidelityFX SDK da AMD. Sem
  a primeira, use `VICTORY_FSR_PC=0` no script.

O log fica em `target\release\run.err.log`. Faça cópia dos seus saves antes.

### Mouse, teclado e controle

- **Mouse e teclado:** copie `scripts\bindings.example.txt` para `scripts\bindings.ini` (dá para trocar as teclas e a
  sensibilidade nele). O `play-low-end.cmd` passa a usar sozinho; sem o arquivo, só o teclado funciona. O mouse fica
  preso na janela do jogo: Alt+Tab solta.
- **Controle:** por XInput (os de Xbox). Um de PlayStation precisa de um programa que o mostre como um de Xbox, como o
  DS4Windows (não testado aqui).

## Problemas conhecidos

- **A placa pode parar de responder.** Visto duas vezes em cerca de duas horas de jogo na RX 7600 (o Windows reinicia o driver e
  o jogo fecha). Na segunda, o log registrou uma falha de página, num endereço que ele não associou a nenhuma memória que rastreia.
  A causa não é conhecida. O `scripts\play-low-end.cmd` passou a usar `VICTORY_BURY_LAG=64` (o padrão do código; as
  rodadas da tabela usaram 4) por precaução, não como correção comprovada. Salve com frequência e guarde o `run.err.log` se acontecer.
- **Congelamentos de 5 a 15 segundos**: na sessão registrada, vieram junto com as threads de prioridade mais alta do título
  girando. Com `VICTORY_TITLE_PRIORITY_MAX=0` não houve nenhum em três sessões (17, 17 e 22 minutos).
- Árvores e objetos pequenos aparecem de repente: os 8 GB enchem e as texturas esperam segundos na fila.
- O uso de memória cresce: cerca de 22 GB de RAM nas sessões medidas. PCs de 16 GB não foram testados.
- Ray tracing desligado; a luz indireta é uma estimativa.

## Créditos

GPL-3.0, como os projetos de origem; os autores mantêm seus direitos. Código ou ideias vieram de
[VI-BR-PORT](https://github.com/edsuuu/VI-BR-PORT) (a base), VIctory e seus colaboradores (veja o histórico do git),
[VIctory-NVIDIA](https://github.com/trustno1-coder/VIctory-NVIDIA),
[RAZDA4A-XEN](https://github.com/crossducking/RAZDA4A-XEN) e
[victory-rdna4-0326](https://github.com/HexNomad23/victory-rdna4-0326), ScarlettPort (ZigZagBoi1 e colaboradores),
[foxhound](https://github.com/readmet3xt-lab/foxhound), [XCL](https://github.com/ivall/xcl), DoubleGhosty (export do Agility SDK), DexNom/VIctory e beloooo (FSR de PC),
VIctory AMD (eikkapine) e avatarmanz. As definições do FidelityFX SDK são da AMD, sob licença MIT.

---

O resto desta página é o README do próprio VI-BR-PORT; os números e conselhos são do hardware dele, não deste fork.

# VI-BR-PORT: a versão para placas de 8 GB

[English](README.md) | **Português**

Camada de compatibilidade que roda no Windows, de forma nativa, a versão de
**Xbox Series X|S** (plataforma *Scarlett*, jogos feitos com o **GDK**) de um
título, a partir dos arquivos do próprio usuário. O código x86-64 do console
roda sem alteração dentro do nosso processo; por baixo dele ficam as bibliotecas
do sistema do console reescritas (HLE) e um back-end Direct3D 12 que recompila
os shaders da GPU do console (GFX10/RDNA2) para DXIL.

Este fork tem um alvo só: **placa NVIDIA de 8 GB com ondas de 32 lanes**
(testado numa RTX 4060 Ti) ligada a um **monitor 1080p**.

**Este repositório não contém arquivos, código ou recursos do jogo.** É preciso
ter a sua própria cópia. Nada aqui tem ligação com o desenvolvedor ou a
editora do jogo, nem é aprovado por eles.

## Onde está (2026-11-27)

**Jogável das primeiras cenas até o mundo aberto**, com o jogador no controle, no perfil
Series S.

### Benchmark

Build release da `main`, aberto com o `scripts\play.ps1` (a configuração dele está em
[Como testar com o desempenho que estamos tendo](#como-testar-com-o-desempenho-que-estamos-tendo)),
perfil Series S, janela 1920x1080, upscaler do próprio jogo. PC: RTX 4060 Ti 8 GB (driver
621.40), i7-13700K, 64 GB de RAM, Windows 11. Uma máquina só. Cada número é a média das
linhas de quadro do log da rodada (uma a cada 5 segundos). A coluna de 26/11 é o commit
`8bb5142d` com a configuração daquele dia.

| Cena | Como foi medido | 26/11 | 27/11 |
|---|---|---|---|
| Prisão, andando | caminhada de 3 min por script (teclas pelo `VICTORY_KEYS_FILE`), a partir do save da cela | 24,0 fps (pior linha 16,3) | **26,6 a 27,9 fps** (pior linha 18,1 a 24,4; até 31% das linhas no teto de 30 do jogo) |
| Primeira missão em mundo aberto, o barco | 70 segundos pilotando o barco, a partir do save do escritório da conselheira | 20 a 22 fps | **28,7 a 29,1 fps** (pior linha 28,2) |
| Cutscene da abertura, parte 3D | os dois primeiros minutos de um jogo novo | 21,2 fps | **25,6 fps** (pior linha 18,5; a primeira cena roda a 30) |
| Prisão, personagem parada na cela | linhas de quadro do log, 35 s seguidos | 30,0 fps | **30,0 fps** (33,3 ms, o teto do jogo) |
| Vídeo da abertura | | 30 fps | 30 fps |

O alvo é 33 ms (30 fps) estáveis da abertura ao barco. Ainda não chegou. O barco fica um
quadro por segundo abaixo e segura o ritmo. A caminhada na prisão e a abertura batem no
teto nos trechos leves e caem a 18 a 24 fps nos pesados. No barco o limite é a placa (98%
ocupada). Na prisão e na abertura duas coisas estão no limite juntas: a placa (83 a 92%
ocupada) e a thread da camada que prepara as submissões (31 a 34 ms de trabalho por
quadro).

O que cada mudança deste fork mediu, antes e depois, com o commit de cada uma:
[docs/BENCHMARKS.md](docs/BENCHMARKS.md).

O fps ao longo de uma rodada inteira, das linhas de quadro do próprio log (a faixa azul é a
caminhada por script; são rodadas de 26/11):

![fps na prisão, main](docs/img/fps-prisao-main.svg)

![fps na prisão com VICTORY_ASYNC_SUBMIT=1](docs/img/fps-prisao-async.svg)

Os gráficos são gerados dos logs; este repositório não guarda capturas do jogo
([docs/asset-policy.md](docs/asset-policy.md)).

**Estabilidade:** nenhuma perda da placa com esta configuração nas rodadas de 26 e 27/11
(mais de cem rodadas de 4 a 12 minutos), e uma queda do próprio jogo, aos quatro minutos
de uma rodada de 27/11, de causa ainda não encontrada. Sessões longas não foram medidas.

**Problemas conhecidos de imagem:**

- **Decorações assadas nos personagens saem erradas em algumas execuções**: quadrados
  coloridos na roupa (o short do homem no primeiro plano da abertura) ou na pele tatuada
  (os braços do guarda na prisão). O jogo assa essas texturas uma vez, a partir de
  texturas escolhidas por índice, e em algumas execuções uma das fontes ainda não está na
  placa. Cerca de uma execução em três com as listas finas, menos sem elas
  (`-More @{VICTORY_THIN='0'}`, com uns 2 fps a menos na prisão e no barco).
- **As texturas ficam moles no primeiro meio minuto de uma cena**: o jogo traz primeiro os
  níveis pequenos de cada textura e os grandes conforme o streaming anda, e o streaming
  dele roda mais devagar sob a camada do que no console (na abertura, mais de dez mil
  views de textura ainda esperam a memória aos 25 segundos).
- As cenas noturnas da abertura são iluminadas por um substituto da luz indireta por
  raios (uma constante com um piso), mais chapadas que no console.
- Num quadro ocasional as paredes somem ou a luz interna apaga.
- 35 programas de luz, sombra e neblina ainda são traduzidos de forma aproximada em placas
  de 32 lanes.

Corrigido desde 26/11: a sala comum da prisão (ficava escura debaixo da neblina; agora dá
para ver), texturas recusadas por falta de uma memória da placa que estava livre, o vidro
das janelas, o barco sem luz e os retângulos pretos no mar.

## O que este fork acrescenta

- **Listas finas na NVIDIA** (`VICTORY_THIN=1`): a chamada de lista só anota os
  argumentos e oito threads da camada traduzem ao lado do jogo. O passe que assa as
  decorações nas roupas é traduzido na própria chamada do jogo, na ordem do jogo
  (`VICTORY_THIN_BAKE`); fora de ordem ele deixava blocos de ruído nas roupas na maioria
  das execuções (em algumas ainda deixa: veja os problemas conhecidos).
- **Comparações na placa que leem menos** (`VICTORY_CARD_COMPARE_EVERY=30`): uma faixa de
  buffer do jogo que um shader pode ter escrito é lida inteira uma vez a cada 30
  submissões, e entre elas só os pedaços que mudaram há pouco (a abertura lia 2,4 GB de
  buffers por quadro para achar uns 30 pedaços mudados; agora lê 0,5 GB).
- **A reserva para render targets segue o que eles ocupam** (1,4 GB no Series S com o
  upscaler do jogo) em vez de 3 GB fixos de uma placa de 8 GB: texturas eram recusadas por
  falta de uma memória que estava livre.
- **As cópias que mudaram vêm de uma lista** (`VICTORY_CARD_TOUCHED=1`) em vez de uma
  olhada em cada uma das 3.700 cópias a cada submissão.
- **O substituto da luz indireta separa interior de exterior** (a palavra `room` do
  `VICTORY_AMBIENT_KEY` e o `VICTORY_AMBIENT_OUTSIDE`): uma constante fraca dentro dos
  cômodos, mais alta onde o cômodo está escuro; fora, a luz do próprio jogo com um piso.
- **`VICTORY_RT_MISS=1`**: o teste de raio não acerta nada; sem a estrutura de ray
  tracing montada, as sombras de luzes locais saíam de lixo (rosto preto ou com "purpurina").
- **Skinning do ray tracing pulado** com `RT_MISS=1`: os 30 programas `CSComputeSkinning*`
  (`bvh_skinning`) refaziam a pose de todo personagem só para a estrutura de ray tracing,
  que ninguém usa assim, e eram a maior parte do tempo da placa (~6,8 → ~10,9 fps no
  Series S). `VICTORY_RT_SKIN=1` volta a rodá-los.
- **Assado de decoração do rosto reconhecido pelo nome** (`PS_DecorationBlend_*`,
  `PS_BakeDecorations_*`, 51 programas): a lista de 4 hashes deixava de fora o que
  faz os rostos da cutscene, e o rosto saía preto.
- **Listas de memória alterada compactadas em vez de apagadas** quando enchem: apagar
  deixava texturas com bytes velhos depois de a memória mudar.
- **Composição de planos do present** (Series S: o mundo e a interface em planos separados),
  enviada à frente como o present de um plano só, sem esperar a placa.
- **Boca e expressões dos rostos**: a rede que anima os rostos guarda os valores em buffers
  de 16 bits e a tradução os lia como zero nas tabelas de descritores; agora são movidos
  como inteiros de 16 bits e a boca abre e fecha nas falas.
- **Sombras em cascata exatas em placas de 32 lanes** (NVIDIA) e **views de textura
  escritas pela placa** copiadas da própria textura.
- **Janela "Brazil | VIctory"** com a logo do fork (`VICTORY_ICON`) e
  **`VICTORY_KEYS_FILE`**: uma tecla escrita num arquivo é apertada no jogo sem precisar
  de foco (para scripts que passam pelos termos e pelo seletor de conta).
- **Vídeo da abertura sem voltar quadros**: cada lista tem o seu próprio buffer de upload
  para os planos de vídeo escritos pela CPU; com vários quadros em voo, um quadro
  sobrescrevia o anterior e os letreiros da abertura voltavam no meio do fade.
- **Textura nova só aparece depois do upload** (`VICTORY_SHOW_AFTER`, agora ligado; `0`
  desliga): um pedaço reaproveitado do pool mostrava bytes velhos, e o banco do carro
  da abertura virava um quadriculado verde e azul.
- **Patches do título também no release** (`VICTORY_UPSCALER=6`: o upscaler do próprio
  jogo no Series S, já que os passes do FidelityFX não têm DXIL aqui).
- **Pipelines**: pilha de 64 MB para o compilador do driver da NVIDIA, compute começando
  na criação, espera de 500 ms só nos 60 primeiros quadros (8 ms depois) e uma pipeline
  atrasada segurando só o primeiro quadro que a pede.
- **wave64 em placas de 32 lanes**: programas que pediriam ondas de 64 lanes usam a forma larga.
- **DirectStorage** grava em páginas somente leitura como o motor do console.
- `VICTORY_NO_WATCHDOG`, `VICTORY_NULL_MAGENTA` (diagnóstico) e o teto de 262.144
  faixas remapeadas.

## Como testar com o desempenho que estamos tendo

Numa janela normal do PowerShell (não como administrador: aí o driver guarda o cache de
shaders em outro lugar), na pasta do repositório:

```powershell
copy victory.example.toml victory.toml      # e aponte game_dir para a sua cópia
cargo build --locked --release -p victory
$env:VICTORY_RT_MISS = '1'                  # configuração de tradução: o cache de shaders depende dela
target\release\victory.exe shaders <os arquivos de shaders do jogo>
scripts\play.ps1 -Exe <o executável do jogo> -Build release
```

O passo `shaders` é preciso uma vez a cada build do tradutor (alguns minutos). Depois da
primeira rodada, `target\release\victory.exe warm --used` deixa prontas as pipelines com
que essa rodada desenhou (umas 4.000 aqui), para as rodadas seguintes não pararem para
criá-las; até lá os primeiros minutos num lugar novo são mais lentos. O título da janela
mostra fps, ms por quadro e draws por quadro; o log tem uma linha de quadro a cada 5
segundos (`... fps, ... ms/frame (... preparing ...)`).

O `scripts\play.ps1` liga o que foi usado no benchmark acima. As configurações que fazem
o fps, com o que cada uma mediu na RTX 4060 Ti (antes → depois):

| Configuração | O que faz | Medido aqui |
|---|---|---|
| `VICTORY_PORT_CONSTANTS=0` | o buffer de constantes de 182 MB do jogo é uma cópia na memória da placa, em vez de lido direto da memória do PC | barco 23,8 → 27,7 fps; caminhada na prisão 23,0 → 25,4 |
| `VICTORY_THIN=1` | a chamada de lista só anota os argumentos; oito threads da camada traduzem as chamadas ao lado do jogo | caminhada na prisão 25,3 → 27,5 fps (pior linha 24,2); barco 27,7 → 29,1 |
| `VICTORY_PORT_GUARD=1`, `VICTORY_PORT_JOURNAL=1` | a trava dos guardas é compartilhada, e o que os heaps guardam fica num diário | caminhada na prisão: 29,4 → 26,6 ms de preparo por quadro |
| `VICTORY_CARD_TOUCHED=1` | as cópias que mudaram vêm de uma lista, não de uma olhada nas 3.700 a cada submissão | uns 3 ms a menos de preparo por quadro |
| `VICTORY_CARD_COMPARE_EVERY=30` | uma faixa que um shader pode ter escrito é lida inteira na placa uma vez a cada 30 submissões, e entre elas só os pedaços que mudaram há pouco | abertura: 2,4 → 0,5 GB lidos por quadro, 9,9 → 1,8 ms de placa; com as listas finas, 21,7 → 25,6 fps |
| (sem configuração; `VICTORY_CARD_ROOM_FOR_TARGETS_MB` fixa à mão) | a reserva para render targets segue o que eles ocupam (1,4 GB) em vez de 3 GB fixos | "sem espaço" para textura 122 → 12 vezes por rodada; texturas deixadas com bytes errados 2.790 → 0 |
| `VICTORY_AMBIENT=constant:0.1:0.5`, `VICTORY_AMBIENT_OUTSIDE=1:0.16`, `VICTORY_AMBIENT_KEY=0.2:8:room:air:geo`, `VICTORY_AMBIENT_AIR=0.8` | o substituto da luz indireta por raios: uma constante fraca dentro dos cômodos, mais alta onde o cômodo está escuro; fora, a luz do próprio jogo com um piso | só imagem: a sala comum dá para ver e a rua à noite mantém o brilho dos postes |
| `VICTORY_RT_MISS=1`, `VICTORY_UPSCALER=6`, `VICTORY_MEMORY_CARD_MB=1024`, `VICTORY_DISPLAY_MODE=1920x1080`, `VICTORY_PIPELINE_BOOK=1`, `--console series-s` | todo teste de raio responde "não acertou nada"; o upscaler do próprio jogo; o perfil Series S em 1080p; as pipelines com que a rodada desenha ficam anotadas para o `warm` | a base de todas as medições |

Qualquer uma pode ser trocada numa rodada:
`scripts\play.ps1 -Exe ... -Build release -More @{VICTORY_THIN='0'}`. O `-Safe` roda sem
os caminhos mais novos (a primeira coisa a tentar quando algo sai errado). Em outra placa
tente também `-More @{VICTORY_PORT_CONSTANTS='1'}`: qual dos dois é mais rápido depende da
placa e do driver.

Testado e deixado desligado, porque mediu mais lento ou igual aqui:
`VICTORY_CARD_COMPARE_HOT` (a forma exata da comparação acima: 8 a 50 ms a mais de preparo
por quadro), `VICTORY_ASYNC_SUBMIT=1` (25,7 fps contra 25,6), `VICTORY_HEAP_RECHECK=0`,
`VICTORY_PORT_CONSTANTS_ORDER=1` (19,2 fps contra 23,0).

## Licença

GPL-3.0-or-later, como o VIctory. Ver [LICENSE](LICENSE).
