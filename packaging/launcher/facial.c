/* Facial.exe: what the person double-clicks.
 *
 * It starts the app's own Python (runtime\python.exe, installed beside this file) running the local server, with no
 * console window, waits for it to answer, and shows the app in a window of its own (Microsoft Edge or Chrome in
 * "app" mode, with a profile kept apart from the person's browser). Closing that window ends the server.
 * With neither browser on the machine, the app opens in the default browser and a small window stays to end it.
 *
 *   Facial.exe             open the app
 *   Facial.exe --browser   open it in the default browser instead of an app window
 *   Facial.exe --server    only run the server until this process is ended (used by the build's own test)
 *
 * The server's output goes to logs\facial.log.  Built with MinGW-w64: see packaging/build.py.
 *
 * Wide strings are printed with %ls, never %s: MinGW's own printf follows ISO C, where %s is a narrow string even
 * in swprintf (Microsoft's reads it as wide), and a path cut at its first letter is what that mistake looks like.
 */
#ifndef UNICODE
#define UNICODE
#endif
#ifndef _UNICODE
#define _UNICODE
#endif
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <shellapi.h>
#include <shlobj.h>
#include <shlwapi.h>
#include <wchar.h>

#define PORT 8765
#define URL L"http://127.0.0.1:8765/"
#define START_SECONDS 180
#define ID_OPEN 101
#define ID_QUIT 102
#define ID_TIMER 1

enum { PT, EN, ZH };
enum { T_OPENING, T_FAILED, T_MISSING, T_RUNNING, T_OPEN, T_QUIT, T_COUNT };
static const wchar_t *TEXT[3][T_COUNT] = {
  { L"Abrindo o Facial\x2026",
    L"O Facial n\xE3o conseguiu iniciar.\n\nO registro do que aconteceu est\xE1 em:\n%ls",
    L"Faltam arquivos do Facial (runtime\\python.exe).\nInstale o Facial de novo.",
    L"O Facial est\xE1 aberto no navegador.\nFeche esta janela para encerrar o Facial.",
    L"Abrir de novo", L"Encerrar" },
  { L"Opening Facial\x2026",
    L"Facial could not start.\n\nThe log of what happened is in:\n%ls",
    L"Files of Facial are missing (runtime\\python.exe).\nInstall Facial again.",
    L"Facial is open in the browser.\nClose this window to quit Facial.",
    L"Open again", L"Quit" },
  { L"\x6B63\x5728\x6253\x5F00 Facial\x2026",
    L"Facial \x65E0\x6CD5\x542F\x52A8\x3002\n\n\x65E5\x5FD7\x6587\x4EF6\x4F4D\x4E8E\xFF1A\n%ls",
    L"\x7F3A\x5C11 Facial \x7684\x6587\x4EF6 (runtime\\python.exe)\x3002\n\x8BF7\x91CD\x65B0\x5B89\x88C5 Facial\x3002",
    L"Facial \x5DF2\x5728\x6D4F\x89C8\x5668\x4E2D\x6253\x5F00\x3002\n\x5173\x95ED\x6B64\x7A97\x53E3\x5373\x53EF\x9000\x51FA Facial\x3002",
    L"\x91CD\x65B0\x6253\x5F00", L"\x9000\x51FA" },
};

static int g_lang = EN;
static wchar_t g_dir[MAX_PATH];                 /* where Facial.exe is */
static HANDLE g_job = NULL, g_server = NULL;
static HWND g_splash = NULL;
static BOOL g_quiet = FALSE;                    /* --server: no message boxes, only exit codes */

static const wchar_t *T(int id) { return TEXT[g_lang][id]; }

/* The language chosen in the app (settings.json), else the language of Windows. */
static int pick_language(void) {
  wchar_t path[MAX_PATH];
  char buf[2048];
  DWORD got = 0;
  swprintf(path, MAX_PATH, L"%ls\\settings.json", g_dir);
  HANDLE f = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL, OPEN_EXISTING, 0, NULL);
  if (f != INVALID_HANDLE_VALUE) {
    ReadFile(f, buf, sizeof buf - 1, &got, NULL);
    CloseHandle(f);
    buf[got] = 0;
    const char *at = strstr(buf, "\"language\"");
    if (at) {
      at = strchr(at + 10, ':');
      if (at) {
        while (*at == ':' || *at == ' ' || *at == '"') at++;
        if (!strncmp(at, "pt", 2)) return PT;
        if (!strncmp(at, "en", 2)) return EN;
        if (!strncmp(at, "zh", 2)) return ZH;
      }
    }
  }
  switch (PRIMARYLANGID(GetUserDefaultUILanguage())) {
    case LANG_PORTUGUESE: return PT;
    case LANG_CHINESE: return ZH;
    default: return EN;
  }
}

/* Is something answering on the app's port? */
static BOOL port_open(void) {
  SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
  if (s == INVALID_SOCKET) return FALSE;
  u_long nb = 1;
  ioctlsocket(s, FIONBIO, &nb);
  struct sockaddr_in a;
  ZeroMemory(&a, sizeof a);
  a.sin_family = AF_INET;
  a.sin_port = htons(PORT);
  a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  connect(s, (struct sockaddr *)&a, sizeof a);
  fd_set w, e;
  FD_ZERO(&w); FD_SET(s, &w);
  FD_ZERO(&e); FD_SET(s, &e);
  struct timeval tv = {0, 300000};
  BOOL ok = select(0, NULL, &w, &e, &tv) > 0 && FD_ISSET(s, &w);
  closesocket(s);
  return ok;
}

/* Starts the server with its output in logs\facial.log. The job makes Windows end it (and what it started)
 * when this launcher goes away, however that happens. */
static BOOL start_server(void) {
  wchar_t python[MAX_PATH], logs[MAX_PATH], log[MAX_PATH], old[MAX_PATH], cmd[2 * MAX_PATH];
  swprintf(python, MAX_PATH, L"%ls\\runtime\\python.exe", g_dir);
  if (!PathFileExistsW(python)) {
    if (!g_quiet) MessageBoxW(NULL, T(T_MISSING), L"Facial", MB_ICONERROR);
    return FALSE;
  }
  swprintf(logs, MAX_PATH, L"%ls\\logs", g_dir);
  CreateDirectoryW(logs, NULL);
  swprintf(log, MAX_PATH, L"%ls\\facial.log", logs);
  swprintf(old, MAX_PATH, L"%ls\\facial.anterior.log", logs);
  MoveFileExW(log, old, MOVEFILE_REPLACE_EXISTING);
  SECURITY_ATTRIBUTES sa = {sizeof sa, NULL, TRUE};
  HANDLE out = CreateFileW(log, GENERIC_WRITE, FILE_SHARE_READ, &sa, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
  HANDLE nul = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, NULL);

  SetEnvironmentVariableW(L"PYTHONUNBUFFERED", L"1");
  SetEnvironmentVariableW(L"PYTHONUTF8", L"1");
  SetEnvironmentVariableW(L"PYTHONNOUSERSITE", L"1");
  SetEnvironmentVariableW(L"PYTHONHOME", NULL);
  SetEnvironmentVariableW(L"PYTHONPATH", NULL);
  SetEnvironmentVariableW(L"MESH_OPEN", NULL);
  SetEnvironmentVariableW(L"FACIAL_PACKAGED", L"1");

  g_job = CreateJobObjectW(NULL, NULL);
  if (g_job) {
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION info;
    ZeroMemory(&info, sizeof info);
    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    SetInformationJobObject(g_job, JobObjectExtendedLimitInformation, &info, sizeof info);
  }
  swprintf(cmd, 2 * MAX_PATH, L"\"%ls\" -m uvicorn app:app --app-dir server --host 127.0.0.1 --port %d", python, PORT);
  STARTUPINFOW si;
  PROCESS_INFORMATION pi;
  ZeroMemory(&si, sizeof si);
  si.cb = sizeof si;
  si.dwFlags = STARTF_USESTDHANDLES;
  si.hStdInput = nul; si.hStdOutput = out; si.hStdError = out;
  BOOL ok = CreateProcessW(NULL, cmd, NULL, NULL, TRUE, CREATE_NO_WINDOW | CREATE_SUSPENDED, NULL, g_dir, &si, &pi);
  if (out != INVALID_HANDLE_VALUE) CloseHandle(out);
  if (nul != INVALID_HANDLE_VALUE) CloseHandle(nul);
  if (!ok) return FALSE;
  if (g_job) AssignProcessToJobObject(g_job, pi.hProcess);
  ResumeThread(pi.hThread);
  CloseHandle(pi.hThread);
  g_server = pi.hProcess;
  return TRUE;
}

static void stop_server(void) {
  if (g_job) { TerminateJobObject(g_job, 0); CloseHandle(g_job); g_job = NULL; }
  if (g_server) { TerminateProcess(g_server, 0); CloseHandle(g_server); g_server = NULL; }
}

static void say_failed(void) {
  wchar_t log[MAX_PATH], msg[2 * MAX_PATH];
  swprintf(log, MAX_PATH, L"%ls\\logs\\facial.log", g_dir);
  swprintf(msg, 2 * MAX_PATH, T(T_FAILED), log);
  MessageBoxW(NULL, msg, L"Facial", MB_ICONERROR);
}

/* ---- the small windows: "opening…" and, without an app window, "open in the browser" ---- */
static HFONT g_font = NULL;
static LRESULT CALLBACK wndproc(HWND h, UINT m, WPARAM w, LPARAM l) {
  switch (m) {
    case WM_COMMAND:
      if (LOWORD(w) == ID_OPEN) ShellExecuteW(NULL, L"open", URL, NULL, NULL, SW_SHOWNORMAL);
      if (LOWORD(w) == ID_QUIT) DestroyWindow(h);
      return 0;
    case WM_CTLCOLORSTATIC: SetBkMode((HDC)w, TRANSPARENT); return (LRESULT)GetStockObject(WHITE_BRUSH);
    case WM_CLOSE: DestroyWindow(h); return 0;
    case WM_DESTROY: PostQuitMessage(0); return 0;
  }
  return DefWindowProcW(h, m, w, l);
}

static HWND small_window(HINSTANCE inst, const wchar_t *text, BOOL buttons) {
  static BOOL registered = FALSE;
  if (!registered) {
    WNDCLASSW wc;
    ZeroMemory(&wc, sizeof wc);
    wc.lpfnWndProc = wndproc; wc.hInstance = inst; wc.lpszClassName = L"FacialLauncher";
    wc.hbrBackground = (HBRUSH)GetStockObject(WHITE_BRUSH);
    wc.hCursor = LoadCursorW(NULL, IDC_ARROW);
    wc.hIcon = LoadIconW(inst, MAKEINTRESOURCEW(1));
    RegisterClassW(&wc);
    NONCLIENTMETRICSW ncm;
    ncm.cbSize = sizeof ncm;
    SystemParametersInfoW(SPI_GETNONCLIENTMETRICS, sizeof ncm, &ncm, 0);
    g_font = CreateFontIndirectW(&ncm.lfMessageFont);
    registered = TRUE;
  }
  UINT dpi = GetDpiForSystem();
  int W = MulDiv(380, dpi, 96), H = MulDiv(buttons ? 170 : 110, dpi, 96);
  int x = (GetSystemMetrics(SM_CXSCREEN) - W) / 2, y = (GetSystemMetrics(SM_CYSCREEN) - H) / 2;
  HWND h = CreateWindowExW(0, L"FacialLauncher", L"Facial", WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | (buttons ? WS_MINIMIZEBOX : 0), x, y, W, H, NULL, NULL, inst, NULL);
  RECT rc;
  GetClientRect(h, &rc);
  int pad = MulDiv(18, dpi, 96), bh = MulDiv(30, dpi, 96), bw = MulDiv(130, dpi, 96);
  HWND label = CreateWindowExW(0, L"STATIC", text, WS_CHILD | WS_VISIBLE | SS_LEFT, pad, pad, rc.right - 2 * pad, rc.bottom - 2 * pad - (buttons ? bh + pad / 2 : 0), h, NULL, inst, NULL);
  SendMessageW(label, WM_SETFONT, (WPARAM)g_font, TRUE);
  if (buttons) {
    HWND b1 = CreateWindowExW(0, L"BUTTON", T(T_OPEN), WS_CHILD | WS_VISIBLE | WS_TABSTOP, rc.right - 2 * bw - pad - pad / 2, rc.bottom - bh - pad, bw, bh, h, (HMENU)ID_OPEN, inst, NULL);
    HWND b2 = CreateWindowExW(0, L"BUTTON", T(T_QUIT), WS_CHILD | WS_VISIBLE | WS_TABSTOP, rc.right - bw - pad, rc.bottom - bh - pad, bw, bh, h, (HMENU)ID_QUIT, inst, NULL);
    SendMessageW(b1, WM_SETFONT, (WPARAM)g_font, TRUE);
    SendMessageW(b2, WM_SETFONT, (WPARAM)g_font, TRUE);
  }
  ShowWindow(h, SW_SHOWNORMAL);
  UpdateWindow(h);
  return h;
}

static void pump(void) {
  MSG msg;
  while (PeekMessageW(&msg, NULL, 0, 0, PM_REMOVE)) { TranslateMessage(&msg); DispatchMessageW(&msg); }
}

/* Waits for the server to answer. FALSE when it died or took too long. */
static BOOL wait_ready(void) {
  DWORD began = GetTickCount();
  for (;;) {
    if (port_open()) return TRUE;
    if (g_server && WaitForSingleObject(g_server, 0) == WAIT_OBJECT_0) return FALSE;
    if (GetTickCount() - began > START_SECONDS * 1000u) return FALSE;
    pump();
    Sleep(200);
  }
}

/* ---- the app window: Edge or Chrome in app mode ---- */
static BOOL from_app_paths(const wchar_t *exe, wchar_t *out) {
  wchar_t key[200];
  swprintf(key, 200, L"SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\App Paths\\%ls", exe);
  HKEY roots[2] = {HKEY_CURRENT_USER, HKEY_LOCAL_MACHINE};
  for (int i = 0; i < 2; i++) {
    DWORD size = MAX_PATH * sizeof(wchar_t);
    if (RegGetValueW(roots[i], key, NULL, RRF_RT_REG_SZ, NULL, out, &size) == ERROR_SUCCESS && PathFileExistsW(out)) return TRUE;
  }
  return FALSE;
}

static BOOL find_browser(wchar_t *out) {
  if (from_app_paths(L"msedge.exe", out)) return TRUE;
  const wchar_t *vars[2] = {L"ProgramFiles(x86)", L"ProgramFiles"};
  for (int i = 0; i < 2; i++) {
    wchar_t base[MAX_PATH];
    if (GetEnvironmentVariableW(vars[i], base, MAX_PATH)) {
      swprintf(out, MAX_PATH, L"%ls\\Microsoft\\Edge\\Application\\msedge.exe", base);
      if (PathFileExistsW(out)) return TRUE;
    }
  }
  return from_app_paths(L"chrome.exe", out);
}

struct seen { DWORD pid; BOOL any; };
static BOOL CALLBACK each_window(HWND h, LPARAM l) {
  struct seen *s = (struct seen *)l;
  DWORD pid = 0;
  GetWindowThreadProcessId(h, &pid);
  if (pid == s->pid && IsWindowVisible(h) && GetWindowTextLengthW(h) > 0) { s->any = TRUE; return FALSE; }
  return TRUE;
}

/* Shows the app in its own window and returns when that window is closed: 1. 0 when there is no such browser;
 * 2 when the browser handed the window to a process of its own that was already running (then the caller keeps
 * the small window, which is what ends Facial). */
static int app_window(void) {
  wchar_t browser[MAX_PATH], profile[MAX_PATH], local[MAX_PATH], cmd[4 * MAX_PATH];
  if (!find_browser(browser)) return 0;
  if (FAILED(SHGetFolderPathW(NULL, CSIDL_LOCAL_APPDATA, NULL, 0, local))) return 0;
  swprintf(profile, MAX_PATH, L"%ls\\Facial", local);
  CreateDirectoryW(profile, NULL);
  swprintf(profile, MAX_PATH, L"%ls\\Facial\\janela", local);
  swprintf(cmd, 4 * MAX_PATH, L"\"%ls\" --app=%ls --user-data-dir=\"%ls\" --no-first-run --no-default-browser-check "
           L"--disable-background-mode --force_high_performance_gpu --window-size=1600,980", browser, URL, profile);
  STARTUPINFOW si;
  PROCESS_INFORMATION pi;
  ZeroMemory(&si, sizeof si);
  si.cb = sizeof si;
  if (!CreateProcessW(NULL, cmd, NULL, NULL, FALSE, 0, NULL, NULL, &si, &pi)) return 0;
  CloseHandle(pi.hThread);
  DWORD began = GetTickCount();
  BOOL shown = FALSE;
  int gone = 0;
  for (;;) {
    DWORD r = MsgWaitForMultipleObjects(1, &pi.hProcess, FALSE, 1000, QS_ALLINPUT);
    pump();
    if (r == WAIT_OBJECT_0) {                      /* the browser process ended */
      CloseHandle(pi.hProcess);
      return shown || GetTickCount() - began > 15000 ? 1 : 2;   /* at once, with no window seen: it handed over */
    }
    struct seen s = {pi.dwProcessId, FALSE};
    EnumWindows(each_window, (LPARAM)&s);
    if (s.any) { shown = TRUE; gone = 0; }
    else if (shown && ++gone >= 3) { CloseHandle(pi.hProcess); return 1; }   /* window closed, process lingering */
    if (g_server && WaitForSingleObject(g_server, 0) == WAIT_OBJECT_0) { CloseHandle(pi.hProcess); return 1; }
  }
}

/* An app window of Facial that is already open, brought to the front. */
static BOOL CALLBACK each_app_window(HWND h, LPARAM l) {
  wchar_t cls[64], title[256];
  if (!IsWindowVisible(h) || !GetClassNameW(h, cls, 64) || wcscmp(cls, L"Chrome_WidgetWin_1")) return TRUE;
  int n = GetWindowTextW(h, title, 256);
  if (n < 6 || wcscmp(title + n - 6, L"Facial")) return TRUE;
  if (IsIconic(h)) ShowWindow(h, SW_RESTORE);
  SetForegroundWindow(h);
  *(BOOL *)l = TRUE;
  return FALSE;
}

static void browser_fallback(HINSTANCE inst, BOOL open) {
  if (open) ShellExecuteW(NULL, L"open", URL, NULL, NULL, SW_SHOWNORMAL);
  small_window(inst, T(T_RUNNING), TRUE);
  MSG msg;
  while (GetMessageW(&msg, NULL, 0, 0) > 0) { TranslateMessage(&msg); DispatchMessageW(&msg); }
}

int WINAPI wWinMain(HINSTANCE inst, HINSTANCE prev, PWSTR args, int show) {
  (void)prev; (void)show;
  BOOL only_server = wcsstr(args, L"--server") != NULL, in_browser = wcsstr(args, L"--browser") != NULL;
  GetModuleFileNameW(NULL, g_dir, MAX_PATH);
  PathRemoveFileSpecW(g_dir);
  SetCurrentDirectoryW(g_dir);
  g_quiet = only_server;
  g_lang = pick_language();
  WSADATA wsa;
  WSAStartup(MAKEWORD(2, 2), &wsa);

  HANDLE mutex = CreateMutexW(NULL, FALSE, L"Local\\FacialByBruxosDoVFX");
  BOOL second = GetLastError() == ERROR_ALREADY_EXISTS;
  BOOL ours = FALSE;
  if (!port_open()) {
    if (second) {                                  /* another Facial.exe is still starting the server */
      for (int i = 0; i < 300 && !port_open(); i++) Sleep(200);
    } else {
      if (!start_server()) return 2;
      ours = TRUE;
      if (!only_server) g_splash = small_window(inst, T(T_OPENING), FALSE);
      BOOL ready = wait_ready();
      if (g_splash) { DestroyWindow(g_splash); g_splash = NULL; pump(); }
      if (!ready) {
        stop_server();
        if (!only_server) say_failed();
        return 3;
      }
    }
  }
  if (only_server) {
    if (g_server) WaitForSingleObject(g_server, INFINITE);
    stop_server();
    return 0;
  }
  if (second || !ours) {                           /* the app is already running: just show it again */
    BOOL found = FALSE;
    EnumWindows(each_app_window, (LPARAM)&found);
    if (!found) ShellExecuteW(NULL, L"open", URL, NULL, NULL, SW_SHOWNORMAL);
    return 0;
  }
  int how = in_browser ? 0 : app_window();
  if (how != 1) browser_fallback(inst, how == 0);
  stop_server();
  if (mutex) CloseHandle(mutex);
  WSACleanup();
  return 0;
}
