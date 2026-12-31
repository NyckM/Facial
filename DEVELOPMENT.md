# Facial

by @bruxosdovfx (antes "MESH Studio"; a pasta do programa pode continuar se chamando `MESH`).

Avatar em 3D Gaussian Splatting preso à malha GNM do Google: **vídeo ou foto → GNM Prediction → malha GNM → deformação do splat**.

```
foto / clipe / outro vídeo ─▶ GNM Prediction (GLR 729 pontos, GMR, Fitter) ─▶ identidade, expressão, pose e olhar no GNM
                                                                        │
gaussianos do retrato ─▶ binding à malha ───────────────────────────────┤
                                                                        ▼
                                  cada gaussiana segue a malha (posição e covariância), no shader
```

Todo o rastreamento é do GNM Prediction (veja a seção dele). O Studio não usa MediaPipe.

## Rodar

Abra **`run.bat`**. É o único arquivo: na primeira vez ele prepara o próprio app (cria `.venv` e instala FastAPI,
NumPy, SciPy; um ou dois minutos), sobe o servidor em `http://127.0.0.1:8765` e abre o navegador (Chrome ou Edge).
Precisa de um Python 3.10 ou mais novo na máquina.

Todo o resto é instalado **de dentro do app**, sem script:

- os modelos do app (`models/`) são baixados sozinhos na primeira abertura;
- o **GNM Prediction** (o rastreador) é instalado pelo botão **Instalar o GNM Prediction**, que aparece ao abrir e fica
  em **Configurações**: acha um Python 3.12/3.13 (ou baixa um só para o app, sem direitos de administrador), baixa
  `google/gnm`, instala os pacotes em `.venv-gnm`, baixa as redes (cerca de 2 GB) e testa a GPU. O mesmo botão
  verifica e repara uma instalação.

Um instalador `.exe` ainda não existe; `run.bat` é o que sobra até lá.

## As telas

**Projetos** é a primeira tela. Um projeto é um plano: o clipe, o tracking do GNM, a textura, as tomadas e os exports.
Cada cartão mostra um quadro do clipe, quais das cinco etapas estão feitas e o que vem a seguir. Solte um vídeo ou uma
foto no primeiro cartão, ou use **Novo projeto**. Embaixo ficam os vídeos que o GNM Prediction já rastreou e que ainda
não viraram projeto. (No disco, cada projeto é uma pasta de `avatars/`; `GET /api/projects` dá o resumo.)

**Novo projeto** faz uma pergunta: de onde vem o rosto? Um vídeo (o recomendado), um vídeo já rastreado, uma foto ou
um `.ply`. Ao lado, o nome do projeto e o que o Facial vai fazer com a escolha.

**Dentro do projeto**, cinco etapas na lateral, em ordem; o painel da direita mostra só o que é da etapa aberta:

1. **Rastrear**: o tracking do GNM Prediction; conferir o encaixe (o clipe com a malha por cima), rastrear de novo.
2. **Refinar**: prende a malha ao movimento real do clipe; pode ser desfeito e comparado.
3. **Textura**: o mapa do rosto, feito de outro vídeo, deste clipe ou de uma imagem.
4. **Animar**: dirigir com outro vídeo, poses, alças, olhar, cabeça.
5. **Exportar**: clipe com a textura, malha para o Blender (com ou sem textura), tracking azul em cinza 50%, mapa do
   rosto, vídeo do que está na tela.

No centro, **Ver** escolhe entre o clipe e o avatar lado a lado, só o clipe ou só o avatar; **Mostrar** escolhe Avatar,
Avatar + malha, Malha, Textura, Manequim ou Proxy; **Câmera** escolhe Livre ou Do clipe.

**Configurações** (pelo botão no topo): a instalação do GNM Prediction, GPU ou CPU, e a pasta dos projetos.

## Textura (o mapa do rosto)

A textura é um PNG 4096 × 4096 no layout UV do GNM (só a pele; olhos, dentes e língua têm mapas próprios), guardada na
pasta do avatar (`pele.png`, com `pele.json` dizendo de onde veio).

- **Deste clipe**: cada ponto da pele vem do quadro do próprio clipe que o vê melhor, pelo tracking do avatar (refinado,
  quando há refino). Só o que a câmera viu tem detalhe; o resto fica numa cor lisa de pele.
- **Com outro vídeo**: outro vídeo da mesma pessoa (o rosto limpo, a cabeça girando). Um vídeo já rastreado leva um ou
  dois minutos; um arquivo novo é rastreado antes pelo GNM Prediction.
- **Uma imagem**: um PNG/JPG quadrado no UV do GNM, por exemplo o mapa exportado daqui e retocado.

Rotas: `GET/POST /api/avatars/{id}/texture`, `…/texture/info`, `…/texture/export`, `…/texture/glb`,
`…/texture/composite`. Ferramentas: `tools/bake_texture.py`, `tools/relight_composite.py`.

## GPU ou CPU

O GNM Prediction roda na **GPU** por padrão (LiteRT com WebGPU/D3D12): nesta RTX 5090, GLR 52 ms e GMR 25 ms por imagem,
contra 13,5 s e 3,4 s em CPU. A escolha fica em **Configurações** (`settings.json`, `gnm_device`):

- **GPU** é estrita: se a GPU não puder ser usada, ou se as redes carregarem mas rodarem na velocidade de CPU (o LiteRT
  cai para CPU sem avisar), o rastreamento para e diz por quê, em vez de seguir por horas.
- **CPU** funciona sem placa de vídeo, mais de cem vezes mais lento nas redes.
- A otimização final (**Fitter**, em JAX) usa o processador nos dois modos: o JAX não tem versão para GPU no Windows.

**Testar agora** carrega as redes no dispositivo escolhido e mede os milissegundos por imagem.

## Fluxo

1. **De uma foto** — o caminho mais rápido para um avatar fotorrealista: um retrato de frente vira um splat
   2,5D em segundos (um gaussiano por pixel, sobre a malha GNM ajustada à foto; cabelo e ombros num relevo atrás).
   De frente ele reproduz a foto; aguenta uns ±20° de giro e não tem a parte de trás da cabeça. Qualquer fundo
   serve: a pessoa é recortada por uma rede (IS-Net, `models/isnet-general-use.onnx`, via onnxruntime) e o resultado é
   recortado como cabeça solta (cabelo e orelhas ficam, o pescoço esfuma logo abaixo do queixo), então ombros, mãos
   e objetos não entram; `framing=bust` no endpoint mantém gola e ombros. Um PNG já recortado usa o próprio alfa.
   **De um .ply** — um 3DGS padrão (`x y z`, `f_dc_*`, `opacity`, `scale_*`, `rot_*`) abre para ser visto como veio.
   Ele ainda não é preso à malha: o registro automático de um .ply pelo GNM Prediction não existe no Studio.
   **Criar cabeça de demonstração** gera uma cabeça sintética para testar os controles.
2. **De um clipe** — o avatar com rugas que mudam com a expressão (seção própria abaixo).
3. **Posar** — predefinições de expressão, sliders (Rosto / Olhar / Cabeça), ou arraste as **alças** sobre o rosto.
   `K` marca a pose na linha do tempo; as marcas são interpoladas na reprodução.
4. **Dirigir com outro vídeo** — *Abrir vídeo* e **Rastrear com o GNM Prediction**: o servidor acha e segue o rosto
   no vídeo (minutos na GPU; um vídeo já rastreado é lido na hora) e devolve uma tomada, medida a partir do quadro
   mais neutro do vídeo, que dirige o avatar: expressão, giro da cabeça e olhar. A malha da pessoa do vídeo é
   desenhada sobre ele ("Mostrar malha ajustada"). Não há modo ao vivo por webcam.
5. **Exportar vídeo** — grava a vista em WebM enquanto a linha do tempo toca.

## Como funciona

| Etapa | Onde | O que faz |
| --- | --- | --- |
| Modelo de cabeça | `models/gnm_head_web.bin` | GNM Head 3.0 (17.821 vértices; identidade 253, expressão 383 PCA; pescoço, cabeça, olhos). O mesmo arquivo é lido pelo Python e pelo navegador. |
| Controles | `models/gnm_semantics.json` (vem com o Studio, em `server/data/`) | O GNM só tem PCA; 30 controles nomeados (mandíbula, sorriso E/D, piscar E/D, sobrancelhas…), cada um uma combinação fixa de componentes do PCA, e as predefinições de expressão. |
| Retrato de foto | `server/photo.py` | A cabeça ajustada pelo GNM Prediction é rasterizada na foto; pixels fora da malha viram relevo; a pele vista de raspão ou escondida logo atrás do rosto (laterais e base do nariz, narinas, rolo dos lábios) recebe amostras espalhadas pela área real da malha; uma subcamada atrás das bordas de profundidade fora do rosto (queixo sobre pescoço, orelha sobre cabelo) evita rachaduras ao girar. |
| Binding | `server/bind.py` | Perto da pele: 3 vértices do triângulo mais próximo (baricêntrico). Longe (cabelo, barba, roupa): 4 nós de um grafo de deformação geodésico. Dentes, gengiva, língua, o fundo da boca e os globos oculares são desenhados como **malha GNM sombreada por baixo dos gaussianos** (iluminada pela cor de pele observada na foto; os gaussianos passam por teste de profundidade contra ela). |
| Deformação | `web/src/deform.js`, `splatRenderer.js` | Por quadro: afim por vértice (média dos gradientes de deformação dos triângulos) → paleta de ~19 mil matrizes → o vertex shader mistura 4 por gaussiana e aplica `Σ' = F Σ Fᵀ`. Ordenação por profundidade num worker. |
| Vídeo que dirige | `server/driver.py` | "Rastrear com o GNM Prediction": o ajuste do GNM Prediction no vídeo vira uma tomada (expressão, giro da cabeça e olhar a partir do quadro mais neutro) e o ajuste da pessoa do vídeo, para desenhar a malha dela por cima. |
| Tomadas | `web/src/take.js` | Põe um quadro de uma tomada no rig, misturando dois vizinhos; as caixas Expressão / Cabeça / Olhar escolhem o que chega ao avatar. |

`python tests/test_pipeline.py` confere o binding e a deformação numa cabeça sintética com gabarito conhecido.

## O que esta versão ainda não faz

- **Aparência nova não é inventada.** O splat é uma foto estática esticada pela malha: rugas de expressão não surgem,
  a pálpebra fechada é a pele da pálpebra aberta esticada, e o interior da boca é procedural (cor chapada com
  sombreamento simples). É a fase 2 — treinar o avatar com expressões geradas — que resolve isso.
- **Só o termo DC da cor.** Harmônicos esféricos de grau > 0 do .ply são ignorados.
- **Sem o GNM Prediction instalado (aba Configurações) não há rastreamento**: foto, clipe e vídeo que dirige dependem dele.
- **Não há modo ao vivo (webcam).** O GLR do Google roda a 8 ms (edge_xxs) e 52 ms (vit_large) e o GMR a 25 ms por
  quadro nesta GPU, então um modo ao vivo com o GNM é possível; ainda não foi feito.
- **Um .ply importado não é preso à malha** (falta o registro pelo GNM Prediction).
- O rastreador denso Sapiens2 (308 pontos, como no ComfyUI-SYSTMS-Pose) ainda não está ligado.
- **Cabelo/testa cobertos** podem puxar o ajuste da malha; confira sempre na vista de malha.
- **Olho fechado fica borrado**: é a faixa de pele acima dos cílios esticada sobre o olho.
- Validado numa cabeça sintética, num retrato criado de foto e em quadros reais de rosto para o tracking;
  **ainda não num .ply real** do H3.

## Fase 2 (treino por avatar)

O runtime acima não muda. O que entra é um treino que substitui o splat estático por um avatar com aparência
dependente da expressão: gerar vistas da mesma pessoa em várias expressões (H3 + SYSTMS-Pose), rastrear com
Sapiens2, e otimizar gaussianas presas aos triângulos do GNM (no estilo GaussianAvatars / Gaussian Head Avatar)
com gsplat na RTX 5090.

## Créditos e licenças

- **GNM Head** — Google, Apache-2.0. Contêiner web e amostradores de `xrblocks/assets-gnm`.
- **`web/vendor/gnm/GNMModel.js`** — de `google/xrblocks` (`samples/avatar_lab/gnm`), Apache-2.0, sem alterações.
- A textura da cabeça de demonstração é `gnm_skin_mona_lisa.png` do `assets-gnm`.

## GNM Prediction (o rastreador do Studio)

O **GNM Prediction v4.0** do Google (Apache-2.0) é quem ajusta a cabeça à foto e ao clipe: GLR (729 pontos densos em
vértices do GNM, orelhas, crânio, pescoço, dentes e língua incluídos, com incerteza por ponto; ele mesmo acha o rosto,
sem detector de face), GMR (identidade, expressão e pose numa passada) e o Fitter em JAX (uma identidade para o clipe
inteiro, câmera em perspectiva com a focal calibrada, suavidade temporal). O GNM Head v4 dele é o mesmo modelo que o
Studio usa (17.821 vértices, 253 + 383 componentes, 4 juntas: conferido, diferença máxima 0,04 mm, que é a quantização
do contêiner web), então identidade e expressão entram como estão e a câmera em perspectiva vai junto (`server/lens.py`).

Ele é instalado pela aba **Configurações** (veja "Rodar"); nada para rodar por fora. Para quem quiser só o ajuste, fora
do Studio, a ferramenta continua lá: `.venv-gnm\Scripts\python tools\gnm_fit.py clip.mp4`.

**Abrir no Studio um ajuste já feito.** **Novo avatar › De um vídeo já rastreado** lista o que já foi rastreado em
`gnm_prediction\\out` e monta o avatar com o ajuste escolhido, sem rodar a predição de novo: o servidor lê os quadros
do próprio vídeo (o caminho está no `summary.json`, então o vídeo precisa continuar no mesmo lugar).

**Refino do tracking pela imagem** (última etapa de todo avatar de clipe rastreado pelo GNM Prediction; para os já
criados, o botão **Refinar o tracking pela imagem** em "Clipe deste avatar"). O GNM acerta a cabeça na média, mas de um
quadro para o outro a malha treme um ou dois pixels contra a pele (mais no queixo e em volta da boca), e tudo o que for
pintado ou preso nela treme junto. O refino tira esse tremor com o próprio clipe, em três movimentos:
1. *Prender* (`tools\\platelock.py`): o fluxo óptico entre dois quadros seguidos diz como a pele andou de verdade. Para
   cada vértice visto pela câmera, o passo da malha menos o passo da imagem é o erro do tracker naquele par de quadros.
   A parte lenta do movimento continua sendo a do GNM (ele não deriva; um fluxo somado por muitos quadros deriva) e a
   parte rápida, mais curta que uns 0,35 s, passa a ser a da imagem. Onde algo passa na frente do rosto (mão, faca) o
   fluxo de ida e o de volta discordam e a amostra é descartada; vértices não vistos seguem os vizinhos.
2. *Pose*: a rotação e a posição da cabeça de cada quadro são reajustadas a esses pixels, então a curva de movimento
   da cabeça fica limpa em 3D, não só na imagem.
3. *Ajuste fino*: o que sobra, vértice a vértice, vira um pequeno deslocamento 3D no espaço da cabeça, na profundidade
   do próprio vértice (a imagem não diz nada sobre profundidade, que continua sendo a do GNM).
Nada do que o GNM ajustou é alterado: o resultado é um arquivo ao lado, `avatars\\<id>\\refine.npz`, que o vídeo de
tracking, o export para o Blender, a pele limpa e a malha sobre o clipe somam por cima. A caixa **Usar o tracking
refinado pela imagem** compara com o tracking original, e **Desfazer o refino** apaga o arquivo. O relatório mostra o
tremor antes e depois (medido com um fluxo diferente do usado para prender) e avisa se o clipe guardado estiver um
quadro fora de passo com o tracking. Leva menos de um minuto para um clipe de 54 quadros, em CPU.
Limites: precisa do clipe guardado no avatar; não corrige um encaixe errado que dura segundos (formato da cabeça,
boca fora do lugar), só o que treme; e os gaussianos do avatar recebem a pose refinada, não o ajuste fino por vértice.
Pela linha de comando: `.venv-gnm\\Scripts\\python tools\\refine_track.py avatars\\<id>`.

**Exportar o tracking** (avatar de clipe rastreado pelo GNM Prediction, botões no topo da página; os arquivos vão para
`exports\\`): **Exportar tracking** grava `<avatar>_tracking.mp4`, a malha ajustada em azul sobre cinza 50%, quadro a
quadro, pela câmera do ajuste (mesmo enquadramento e fps do clipe). **Exportar p/ Blender** grava `<avatar>_gnm.glb`
(glTF 2.0): a malha, shape keys e o movimento da cabeça com keyframe em cada quadro, e a câmera do ajuste. As shape keys
são as direções principais da deformação daquele clipe (dezenas, erro abaixo de 0,05 mm), não as 383 componentes do GNM.

**Pele limpa de outro vídeo** (menu Exportar, com um avatar de clipe GNM aberto). Escolha um vídeo da mesma pessoa
com o rosto limpo, de preferência girando a cabeça (frente, 3/4, perfil), já ajustado pelo GNM ou não (se não estiver,
o Studio roda o GNM Prediction nele primeiro: minutos na GPU). Sai em `exports\\`: `<avatar>_pele.png`, a textura da pele
em 4096 no UV do GNM; `<avatar>_gnm_textura.glb`, a malha animada do clipe com essa textura e a câmera, para o Blender;
e `<avatar>_rosto_limpo.mp4`, o clipe com a pele limpa só onde havia sangue, iluminada pela luz medida no próprio
clipe (o resto do quadro fica como foi filmado; contorno, cabelo, olhos e lábios não são tocados).
Para a pele trocada não tremer nem piscar, a composição prende a malha ao movimento real da imagem (fluxo óptico do
próprio clipe: a malha rastreada treme um ou dois pixels por quadro) e marca o sangue sobre a pele, no UV, suavizado no
tempo, em vez de decidir de novo a cada quadro.
A definição da pele trocada é limitada pela do vídeo de origem: o rosto precisa ocupar nele pelo menos tantos pixels
quanto ocupa no clipe. O ajuste pode ser feito numa cópia reduzida do vídeo; a textura sai do arquivo em resolução
cheia quando o `summary.json` do ajuste o indica em `"pixels"`.
Pela linha de comando (com `.venv-gnm\\Scripts\\python`): `tools\\bake_texture.py fit.npz video.mp4 pele.png` e
`tools\\relight_composite.py malha_textura.glb clipe.mp4 saida.mp4` (`--whole-face` troca a pele do rosto inteiro).

**GPU.** As redes rodam pelo LiteRT em WebGPU/Direct3D 12, que precisa do `dxcompiler.dll` da Microsoft; o pacote pip
não traz. `tools/gnm_gpu.py` copia o que já existe no Windows (Edge/WebView2, Chrome ou Windows SDK) para `models\dxc`
na primeira vez. Medido na RTX 5090: GLR vit_large 52 ms por imagem (13,5 s em CPU), GLR edge_xxs 8 ms, GMR 25 ms.
Sem esse arquivo o ajuste cai para CPU e só a busca inicial do rosto (cerca de 90 janelas) leva uns 20 minutos.

**Tempo.** O otimizador (JAX) roda em CPU no Windows. O preset do Google são 2000 passos por estágio; o Studio usa
35% disso por padrão (campo `steps` da rota). `tools/gnm_fit.py` usa o preset inteiro; `--steps 0.35` encurta.

**Rosto pequeno em plano aberto.** A busca do Google testa janelas de 75% a 125% do lado menor do quadro. Para um
rosto pequeno: `--face-sizes 0.25,0.4,0.6,0.85`.

Cada avatar de clipe guarda `tracking.jpg`: oito quadros com a cabeça ajustada desenhada por cima, para conferir o
encaixe de olho. Fora do Studio, o resultado de `tools/gnm_fit.py` fica em `gnm_prediction\out\<nome>\`: `fit.npz`
(`keys.txt` lista as chaves; as `studio.*` são o que o Studio lê), `summary.json` e `overlay.mp4`/`overlay.jpg`.
Os pesos (GLR 1,6 GB, GMR 1,9 GB, GNM Head v4 54 MB) descem do Hugging Face na primeira vez, para `models\gnm_cache`.

**O que o Studio ainda não aproveita do GNM Prediction:** a rotação do pescoço que o Fitter entrega (o Studio usa a
pose da cabeça e deixa o pescoço rígido com ela); um modo ao vivo; o registro de um .ply importado.

## Passe proxy (controle para um modelo de vídeo)

O modo **Proxy** desenha só a malha GNM sobre preto, na receita de condicionamento do *Video Diffusion Avatars*
(Giebenhain et al.): metade cinza Lambert com a luz 25° acima da câmera, metade a direção do raio de visão escrita no
referencial da cabeça. O cinza dá a superfície e a expressão; a cor do raio diz onde a câmera está em relação à cabeça.
**Exportar vídeo** com o modo Proxy ativo grava esse passe (`<avatar>_proxy.webm`) seguindo a linha do tempo e a câmera.
É a entrada de geometria para um modelo de vídeo que faça a aparência; aqui é só a cabeça (sem corpo nem esqueleto), e
nenhum modelo foi treinado ainda para ler este proxy.

## Roteiro de expressões (vídeo de movimento para gerar os dados)

No rodapé, **Roteiro de expressões** carrega na linha do tempo um clipe único de 10 s a 24 qps com as 20 expressões.
Como as regiões do GNM são independentes, uma expressão dos olhos e uma da boca dividem o mesmo bloco: são 11 blocos
de 0,875 s (sobe 0,25 s, segura 0,375 s, desce 0,25 s), com 0,2 s de neutro nas pontas; entre blocos o rosto volta
quase ao neutro. As poses saem das médias de classe do amostrador semântico do GNM, recortadas pelas regiões do
próprio modelo; expressões, ganhos e pares estão em `server/script.py`.

Com o roteiro carregado o rosto parte do neutro, não da expressão da foto. Para gerar o vídeo de movimento: carregue o
roteiro, mude para **Manequim** e clique **Exportar vídeo** (sai `<avatar>_roteiro_manequim.mp4`). Esse vídeo entra no
gerador de vídeo como referência de movimento, junto com o retrato da pessoa.

**Manequim** é a cabeça GNM padrão do Google: identidade média do modelo (não a do avatar), o azul dos renders deles
(50, 156, 237), a textura de linhas de fluxo `gnm_edgeflow_bw_4k.png` do repositório google/GNM e o sombreamento
half-Lambert do integrador deles, com a luz acima e à direita da câmera. Os olhos usam esclera branca e íris castanha,
como nos renders de demonstração. **Malha** continua mostrando a malha com a identidade do avatar.

## Avatar de um clipe (rugas que mudam com a expressão)

**De um clipe** recebe um vídeo curto da pessoa, de frente, passando por várias expressões (por exemplo o roteiro de
10 s gerado num modelo de vídeo). A página lê os quadros e acha o rosto em cada um; o servidor:

1. ajusta o GNM a todos os quadros com uma identidade só. No quadro mais calmo a identidade também é ajustada ao
   contorno da cabeça (o recorte da pessoa), para o crânio e as orelhas ficarem no lugar: os pontos do rosto sozinhos
   não dizem onde eles terminam;
2. cria o avatar desse quadro, como em **De uma foto**;
3. monta o **banco de aparência**: cada gaussiano de pele guarda a cor que tem em 28 quadros-chave, escolhidos para
   cobrir as expressões do clipe.

Na hora de desenhar, para cada região do rosto (olho esquerdo, olho direito, face inferior, a divisão do próprio GNM)
o visualizador mistura os três quadros-chave de expressão mais próxima da atual. Por isso as rugas aparecem e somem
com sliders, alças e rastreamento, em vez de uma pele só ser esticada. A atuação do clipe volta como tomada na linha
do tempo. A caixa **Rugas por expressão** liga e desliga o banco para comparar.

Limites: é pele apenas (boca por dentro e globos oculares são a malha); a vista continua sendo a do clipe (2,5D);
entre expressões que o clipe não mostrou, a mistura é aproximada.

## Instalador para Windows, landing page e idiomas

- **Instalador**: `python packaging/build.py` gera `dist/Facial-Setup.exe` (precisa de `makensis` e do MinGW-w64; no Ubuntu,
  `sudo apt-get install nsis gcc-mingw-w64-x86-64`). Ele leva o `Facial.exe` (`packaging/launcher/facial.c`), um Python
  próprio em `runtime\` com os pacotes de `requirements.txt`, o app e o modelo de cabeça do GNM. O GNM Prediction e as
  redes dele não vão no instalador: o app instala em Configurações. Instala só para a pessoa, sem senha de
  administrador, em `%LOCALAPPDATA%\Programs\Facial`; projetos e exports ficam na mesma pasta e a desinstalação só os
  apaga se a pessoa disser que sim.
- **Release**: `.github/workflows/release.yml` monta o instalador, instala e abre o app numa máquina Windows de teste e,
  numa tag `v*`, anexa `Facial-Setup.exe` ao release do GitHub. `git tag v0.1.0 && git push origin v0.1.0`.
- **Landing page**: `docs/index.html` (GitHub Pages, pasta `/docs`), em português, inglês e chinês simplificado. O botão
  de download aponta para `releases/latest/download/Facial-Setup.exe`; o repositório é a constante `REPO` no fim da página.
- **Idiomas do app**: `web/src/i18n.js` traduz o que chega à tela a partir de `web/src/lang/` (linhas
  `[português, english, 中文]`). O app e o servidor continuam escritos em português; o que não tiver linha aparece em
  português. A escolha fica em Configurações (`settings.json`, chave `language`).
