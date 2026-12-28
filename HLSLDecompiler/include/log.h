#pragma once

#include <cstdarg>
#include <cstdio>
#include <ctime>
#include <string>

// Wrappers to make logging cleaner.

extern FILE *LogFile;
extern bool gLogDebug;
extern thread_local std::string *gThreadLogBuffer;

inline void ThreadLogAppendV(std::string *buf, const char *fmt, va_list va)
{
    va_list vaCopy;
    va_copy(vaCopy, va);
    int len = vsnprintf(nullptr, 0, fmt, vaCopy);
    va_end(vaCopy);
    if (len <= 0) return;
    size_t oldSize = buf->size();
    buf->resize(oldSize + static_cast<size_t>(len));
    vsnprintf(&(*buf)[oldSize], static_cast<size_t>(len) + 1, fmt, va);
}

inline void ThreadLogAppend(std::string *buf, const char *fmt, ...)
{
    va_list va;
    va_start(va, fmt);
    ThreadLogAppendV(buf, fmt, va);
    va_end(va);
}

// Note that for now I've left the definitions of LogFile and LogDebug as they
// were - either declared locally in a file, as an extern, or from another
// namespace altogether. At some point this needs to be cleaned up, but it's
// probably not worth doing so unless we were switching to use a central
// logging framework.

#define LogInfo(fmt, ...) \
    do { if (gThreadLogBuffer) ThreadLogAppend(gThreadLogBuffer, fmt, __VA_ARGS__); else if (LogFile) fprintf(LogFile, fmt, __VA_ARGS__); } while (0)
#define vLogInfo(fmt, va_args) \
    do { if (gThreadLogBuffer) ThreadLogAppendV(gThreadLogBuffer, fmt, va_args); else if (LogFile) vfprintf(LogFile, fmt, va_args); } while (0)
#define LogInfoW(fmt, ...) \
    do { if (LogFile) fwprintf(LogFile, fmt, __VA_ARGS__); } while (0)

#define LogDebug(fmt, ...) \
    do { if (gLogDebug) LogInfo(fmt, __VA_ARGS__); } while (0)
#define vLogDebug(fmt, va_args) \
    do { if (gLogDebug) vLogInfo(fmt, va_args); } while (0)
#define LogDebugW(fmt, ...) \
    do { if (gLogDebug) LogInfoW(fmt, __VA_ARGS__); } while (0)

static std::string LogTime()
{
    char c_time[64];
    tm current_time = {};

    time_t local_time = time(nullptr);
    localtime_s(&current_time, &local_time);
    asctime_s(c_time, sizeof(c_time), &current_time);

    std::string time_str = c_time;
    return time_str;
}

