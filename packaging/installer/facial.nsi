; The installer of Facial. Built by packaging/build.py:
;   makensis -DVERSION=0.1.0 -DVERSION4=0.1.0.0 -DSTAGE=<folder with the app> -DOUT=<Facial-Setup.exe> -DSIZE_KB=<n> facial.nsi
;
; Installs for the person alone, with no administrator prompt, in %LOCALAPPDATA%\Programs\Facial by default: the app
; keeps its projects, exports and the tracker it downloads (GNM Prediction) in the same folder, so the folder has to
; be one the person can write to. Removing Facial leaves the projects where they are unless the person says otherwise.
Unicode true
!include "MUI2.nsh"

Name "Facial"
OutFile "${OUT}"
InstallDir "$LOCALAPPDATA\Programs\Facial"
InstallDirRegKey HKCU "Software\Facial" "InstallDir"
RequestExecutionLevel user
SetCompressor /SOLID lzma
SetCompressorDictSize 64
ManifestDPIAware true
BrandingText "Facial by @bruxosdovfx"
VIProductVersion "${VERSION4}"
VIAddVersionKey "ProductName" "Facial"
VIAddVersionKey "CompanyName" "@bruxosdovfx"
VIAddVersionKey "FileDescription" "Facial Setup"
VIAddVersionKey "FileVersion" "${VERSION}"
VIAddVersionKey "ProductVersion" "${VERSION}"
VIAddVersionKey "LegalCopyright" "Facial by @bruxosdovfx"

!define UNINST "Software\Microsoft\Windows\CurrentVersion\Uninstall\Facial"
!define MUTEX "Local\FacialByBruxosDoVFX"
!define MUI_ICON "..\launcher\facial.ico"
!define MUI_UNICON "..\launcher\facial.ico"
!define MUI_ABORTWARNING
!define MUI_LANGDLL_REGISTRY_ROOT HKCU
!define MUI_LANGDLL_REGISTRY_KEY "Software\Facial"
!define MUI_LANGDLL_REGISTRY_VALUENAME "InstallerLanguage"
!define MUI_LANGDLL_ALLLANGUAGES
!define MUI_WELCOMEPAGE_TEXT "$(WelcomeText)"
!define MUI_FINISHPAGE_RUN "$INSTDIR\Facial.exe"
!define MUI_FINISHPAGE_TEXT "$(FinishText)"

!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES

!insertmacro MUI_LANGUAGE "PortugueseBR"
!insertmacro MUI_LANGUAGE "English"
!insertmacro MUI_LANGUAGE "SimpChinese"
!insertmacro MUI_RESERVEFILE_LANGDLL

LangString WelcomeText ${LANG_PORTUGUESEBR} "O Facial rastreia um rosto em vídeo com o GNM Prediction do Google e entrega a malha, a textura e a animação.$\r$\n$\r$\nEsta instalação já traz tudo para o app abrir. O rastreador (cerca de 2 GB) é baixado depois, pelo próprio Facial, em Configurações.$\r$\n$\r$\nNão pede senha de administrador."
LangString WelcomeText ${LANG_ENGLISH} "Facial tracks a face in video with Google's GNM Prediction and gives you the mesh, the texture and the animation.$\r$\n$\r$\nThis setup already brings everything the app needs to open. The tracker (about 2 GB) is downloaded later, by Facial itself, in Settings.$\r$\n$\r$\nNo administrator password is needed."
LangString WelcomeText ${LANG_SIMPCHINESE} "Facial 使用 Google 的 GNM Prediction 跟踪视频中的人脸，并输出网格、贴图和动画。$\r$\n$\r$\n本安装程序已包含打开应用所需的一切。跟踪器（约 2 GB）稍后由 Facial 自己在“设置”中下载。$\r$\n$\r$\n无需管理员密码。"
LangString FinishText ${LANG_PORTUGUESEBR} "O Facial foi instalado. Na primeira vez, abra Configurações e instale o GNM Prediction: é ele que rastreia os rostos."
LangString FinishText ${LANG_ENGLISH} "Facial has been installed. The first time, open Settings and install GNM Prediction: it is what tracks the faces."
LangString FinishText ${LANG_SIMPCHINESE} "Facial 已安装。首次使用时，请打开“设置”并安装 GNM Prediction：人脸跟踪由它完成。"
LangString CloseFirst ${LANG_PORTUGUESEBR} "O Facial está aberto. Feche o Facial e clique em Repetir."
LangString CloseFirst ${LANG_ENGLISH} "Facial is open. Close Facial and click Retry."
LangString CloseFirst ${LANG_SIMPCHINESE} "Facial 正在运行。请关闭 Facial 后点击“重试”。"
LangString AskData ${LANG_PORTUGUESEBR} "Apagar também os seus projetos, os exports, os modelos baixados e o GNM Prediction?$\r$\n$\r$\nEles estão em:$\r$\n$INSTDIR$\r$\n$\r$\nSim apaga tudo, sem volta. Não remove só o programa e deixa os projetos onde estão."
LangString AskData ${LANG_ENGLISH} "Also delete your projects, the exports, the downloaded models and GNM Prediction?$\r$\n$\r$\nThey are in:$\r$\n$INSTDIR$\r$\n$\r$\nYes deletes everything, for good. No removes only the program and leaves the projects where they are."
LangString AskData ${LANG_SIMPCHINESE} "是否同时删除你的项目、导出文件、已下载的模型和 GNM Prediction？$\r$\n$\r$\n它们位于：$\r$\n$INSTDIR$\r$\n$\r$\n选择“是”将永久删除全部内容。选择“否”只卸载程序，项目保留在原处。"

Function .onInit
  !insertmacro MUI_LANGDLL_DISPLAY
FunctionEnd

Function un.onInit
  !insertmacro MUI_UNGETLANGUAGE
FunctionEnd

; Waits until no Facial.exe is running (the launcher holds a named mutex while it is).
!macro WaitClosed
  ${Do}
    System::Call 'kernel32::OpenMutexW(i 0x100000, i 0, w "${MUTEX}") p .r0'
    ${If} $0 P= 0
      ${ExitDo}
    ${EndIf}
    System::Call 'kernel32::CloseHandle(p r0)'
    MessageBox MB_RETRYCANCEL|MB_ICONEXCLAMATION "$(CloseFirst)" /SD IDCANCEL IDRETRY +2
    Abort
  ${Loop}
!macroend

Section "Facial"
  SectionIn RO
  !insertmacro WaitClosed
  ; A clean program: what an older version left in these folders goes away. Projects and downloads are elsewhere.
  RMDir /r "$INSTDIR\server"
  RMDir /r "$INSTDIR\web"
  RMDir /r "$INSTDIR\tools"
  RMDir /r "$INSTDIR\runtime"
  SetOutPath "$INSTDIR"
  File /r "${STAGE}\*.*"

  ; The app opens in the language of this setup, until the person chooses another in Configurações.
  IfFileExists "$INSTDIR\settings.json" language_done
    StrCpy $1 "en"
    StrCmp $LANGUAGE ${LANG_PORTUGUESEBR} 0 +2
      StrCpy $1 "pt"
    StrCmp $LANGUAGE ${LANG_SIMPCHINESE} 0 +2
      StrCpy $1 "zh"
    FileOpen $0 "$INSTDIR\settings.json" w
    FileWrite $0 '{"language": "$1"}'
    FileClose $0
  language_done:

  CreateShortcut "$SMPROGRAMS\Facial.lnk" "$INSTDIR\Facial.exe"
  CreateShortcut "$DESKTOP\Facial.lnk" "$INSTDIR\Facial.exe"
  WriteUninstaller "$INSTDIR\Desinstalar.exe"
  WriteRegStr HKCU "Software\Facial" "InstallDir" "$INSTDIR"
  WriteRegStr HKCU "${UNINST}" "DisplayName" "Facial"
  WriteRegStr HKCU "${UNINST}" "DisplayVersion" "${VERSION}"
  WriteRegStr HKCU "${UNINST}" "Publisher" "@bruxosdovfx"
  WriteRegStr HKCU "${UNINST}" "DisplayIcon" "$INSTDIR\Facial.exe"
  WriteRegStr HKCU "${UNINST}" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "${UNINST}" "UninstallString" '"$INSTDIR\Desinstalar.exe"'
  WriteRegStr HKCU "${UNINST}" "QuietUninstallString" '"$INSTDIR\Desinstalar.exe" /S'
  WriteRegDWORD HKCU "${UNINST}" "NoModify" 1
  WriteRegDWORD HKCU "${UNINST}" "NoRepair" 1
  WriteRegDWORD HKCU "${UNINST}" "EstimatedSize" ${SIZE_KB}
SectionEnd

Section "Uninstall"
  !insertmacro WaitClosed
  Delete "$SMPROGRAMS\Facial.lnk"
  Delete "$DESKTOP\Facial.lnk"
  ; The program: only folders and files this setup put there, by name. Never the whole folder.
  RMDir /r "$INSTDIR\server"
  RMDir /r "$INSTDIR\web"
  RMDir /r "$INSTDIR\tools"
  RMDir /r "$INSTDIR\runtime"
  RMDir /r "$INSTDIR\logs"
  Delete "$INSTDIR\Facial.exe"
  Delete "$INSTDIR\NOTICE"
  Delete "$INSTDIR\README.md"
  Delete "$INSTDIR\requirements.txt"
  Delete "$INSTDIR\VERSION"
  Delete "$INSTDIR\Desinstalar.exe"
  RMDir /r "$LOCALAPPDATA\Facial\janela"
  RMDir "$LOCALAPPDATA\Facial"

  ; What the person made and what the app downloaded: only when they say so. A silent removal keeps it.
  MessageBox MB_YESNO|MB_ICONQUESTION|MB_DEFBUTTON2 "$(AskData)" /SD IDNO IDNO keep_data
    RMDir /r "$INSTDIR\avatars"
    RMDir /r "$INSTDIR\exports"
    RMDir /r "$INSTDIR\clipes"
    RMDir /r "$INSTDIR\gnm_prediction"
    RMDir /r "$INSTDIR\models"
    RMDir /r "$INSTDIR\third_party"
    RMDir /r "$INSTDIR\.venv-gnm"
    RMDir /r "$INSTDIR\tela"
    RMDir /r "$INSTDIR\personagens"
    Delete "$INSTDIR\settings.json"
  keep_data:
  RMDir "$INSTDIR"
  DeleteRegKey HKCU "${UNINST}"
  DeleteRegKey HKCU "Software\Facial"
SectionEnd
