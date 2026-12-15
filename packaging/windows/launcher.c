// Load only the embedded CPython from the directory beside this executable.
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <wchar.h>
#include <stdio.h>
#include <strsafe.h>

typedef int (__cdecl *PythonMain)(int, wchar_t **);

int wmain(int argc, wchar_t **argv) {
    wchar_t path[32768];
    DWORD size = GetModuleFileNameW(NULL, path, ARRAYSIZE(path));
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleTitleW(L"AeroVision Studio");
    if (!size || size >= ARRAYSIZE(path) || !wcsrchr(path, L'\\')) goto error;
    *wcsrchr(path, L'\\') = 0;
    if (FAILED(StringCchCatW(path, ARRAYSIZE(path), L"\\runtime"))) goto error;
    if (!SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS) || !AddDllDirectory(path)) goto error;
    if (FAILED(StringCchCatW(path, ARRAYSIZE(path), L"\\python314.dll"))) goto error;
    HMODULE python = LoadLibraryExW(path, NULL, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS | LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR);
    if (!python) goto error;
    PythonMain run = (PythonMain)GetProcAddress(python, "Py_Main");
    if (!run) goto error;
    wchar_t *args[] = {argv[0], L"-I", L"-B", L"-X", L"utf8", L"-m", L"aerovision.portable", NULL, NULL};
    if (argc == 2 && !wcscmp(argv[1], L"--no-browser")) args[7] = argv[1];
    return run(args[7] ? 8 : 7, args);
error:
    fprintf(stderr, "AeroVision: не удалось загрузить runtime (код %lu). Распакуйте весь ZIP заново.\nНажмите Enter.\n", GetLastError());
    getchar();
    return 1;
}
