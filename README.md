<p align="center"><img src="packaging/logo.png" width="84" alt="Facial"></p>
<h1 align="center">Facial</h1>
<p align="center">by @bruxosdovfx</p>
<p align="center"><a href="#português">Português</a> · <a href="#english">English</a> · <a href="#中文">中文</a></p>

<p align="center"><img src="docs/assets/carrossel/01.jpg" width="380" alt="A malha azul do Facial sobre o rosto de um ator"></p>

<p align="center">
  <a href="https://github.com/NyckM/Facial/releases/latest/download/Facial-Setup.exe"><b>Download for Windows</b></a> ·
  <a href="https://nyckm.github.io/Facial/">Site</a>
</p>

## Português

O Facial transforma um vídeo em uma malha 3D do rosto, quadro a quadro. Ele usa o GNM da Google: 729 pontos rastreados e uma
malha de cabeça com 17.821 vértices, com câmera e expressão.

- Rastreia a cabeça inteira em cada quadro e trava a malha na pele, para ela parar de tremer.
- Tira uma textura animada do próprio clipe.
- Muda a expressão depois de gravado, no slider ou com outro vídeo.
- Exporta a malha com a câmera para o Blender e os passes para guiar um face swap no ComfyUI.
- Roda na sua máquina, e o vídeo não sai dela.

**Instalar:** baixe o [Facial-Setup.exe](https://github.com/NyckM/Facial/releases/latest/download/Facial-Setup.exe), instale e,
dentro do app, abra Configurações para baixar o rastreador (cerca de 2 GB, uma vez). Windows 10 ou 11, 64 bits; placa NVIDIA
recomendada. O instalador ainda não tem assinatura digital, então o Windows pode pedir "Mais informações › Executar assim mesmo".

É a primeira versão: olho fechado ainda fica borrado, por exemplo. O app está em português, inglês e chinês.

**Em teste para a 1.5** (já no código, ainda fora do instalador): vários rostos no mesmo plano, cada um com a sua malha; fala
a partir de um áudio; controle facial e vídeo novo com o MiniMax-H3 pelo [Tela](https://github.com/sfumato-ai/tela); a animação em qualquer personagem
(sculpt) por skin wrap; fps exato do vídeo.

## English

Facial turns a video into a 3D mesh of the face, frame by frame. It uses Google's GNM: 729 tracked points and a head mesh of
17,821 vertices, with camera and expression.

- Tracks the whole head in every frame and locks the mesh to the skin, so it stops trembling.
- Takes an animated texture from the clip itself.
- Changes the expression after the shoot, with sliders or with another video.
- Exports the mesh with the camera to Blender, and the passes to guide a face swap in ComfyUI.
- Runs on your computer, and the video never leaves it.

**Install:** download [Facial-Setup.exe](https://github.com/NyckM/Facial/releases/latest/download/Facial-Setup.exe), install it
and, inside the app, open Settings to download the tracker (about 2 GB, once). Windows 10 or 11, 64-bit; an NVIDIA graphics card
is recommended. The installer has no digital signature yet, so Windows may ask for "More info › Run anyway".

It is the first version: closed eyes still come out blurred, for example. The app is in Portuguese, English and Chinese.

**In testing for 1.5** (already in the code, not in the installer yet): several faces in one shot, each with its own mesh;
speech from an audio file; face control and a new video with MiniMax-H3 through [Tela](https://github.com/sfumato-ai/tela); the animation on any
character (sculpt) by skin wrap; the video's exact fps.

## 中文

Facial 把一段视频逐帧变成面部的 3D 网格。它使用 Google 的 GNM：729 个跟踪点，以及包含 17,821 个顶点的头部网格，并带有摄像机和表情。

- 在每一帧中跟踪整个头部，并把网格锁定在皮肤上，使其不再抖动。
- 从片段本身提取动态贴图。
- 拍完之后还能改表情：用滑块，或用另一段视频驱动。
- 把带摄像机的网格导出到 Blender，并导出用于在 ComfyUI 中引导换脸的通道。
- 在你的电脑上运行，视频不会离开本机。

**安装：** 下载 [Facial-Setup.exe](https://github.com/NyckM/Facial/releases/latest/download/Facial-Setup.exe) 并安装，然后在应用的“设置”中下载跟踪器（约 2 GB，只需一次）。
需要 Windows 10 或 11（64 位），建议使用 NVIDIA 显卡。安装包暂时没有数字签名，Windows 可能会提示“更多信息 › 仍要运行”。

这是第一个版本：例如闭眼时仍会模糊。应用支持葡萄牙语、英语和中文。

**1.5 测试中**（代码里已有，安装包里还没有）：同一镜头中的多张人脸，各有自己的网格；用音频驱动说话；通过
[Tela](https://github.com/sfumato-ai/tela) 用 MiniMax-H3 控制面部并生成新视频；通过蒙皮包裹把动画传给任意角色（雕刻模型）；按视频的精确帧率读取。

---

GNM and GNM Prediction are Google's, under the Apache 2.0 license ([NOTICE](NOTICE)). Facial is not a Google product.
Notes for development: [DEVELOPMENT.md](DEVELOPMENT.md).
