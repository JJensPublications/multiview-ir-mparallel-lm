#pragma once

#include <string>
#include <regex>
#include <iostream>
#include <fstream>
#include <filesystem>
#include <chrono>
#include <random>
#include <immintrin.h>
#include <thread>
#include <omp.h>

#include "etc/suppress_warnings_push.h"
#define FMT_HEADER_ONLY
#include <fmt/format.h>
#include "etc/suppress_warnings_pop.h"

#include "timer.h"

#define log_msg(...)    LOG::MESSAGE(__VA_ARGS__)
#define log_err(...)    LOG::ERROR  (__VA_ARGS__)

struct LOG
{
    static void InitializeLogFile();
    static std::ofstream LogFile;

    template <typename... Args>
    static void MESSAGE(const std::string &format, Args &&...args)
    {
        const std::string formatted = fmt::format(format, std::forward<Args>(args)...);
        std::cout << formatted << std::endl;
        if (LogFile.is_open())
            LogFile << formatted << std::endl;
    }

    template <typename... Args>
    static void ERROR(const std::string &format, Args &&...args)
    {
        const std::string formatted = fmt::format(format, std::forward<Args>(args)...);
        std::cerr << formatted << std::endl;
        if (LogFile.is_open())
            LogFile << "ERROR:" <<  formatted << std::endl;
    }

private:
    LOG() {};
    ~LOG() {};
};

#define assert_msg(expr, message)   \
    if (!(expr))                    \
    {                               \
        log_err(                    \
            "Assertion failed: {}, message: {}, function: {}, , file: {}, , line: {}", \
            #expr, message, __func__, __FILE__, __LINE__); \
        exit(-1); \
    }

    #define assert_no_msg(expr)     \
    if (!(expr))                    \
    {                               \
        log_err(                    \
            "Assertion failed: {}, function: {}, , file: {}, , line: {}", \
            #expr,  __func__, __FILE__, __LINE__); \
        exit(-1); \
    }

struct RES
{
    RES(const char* filename);
    operator const char*() const { return cwd_filename.c_str(); };
    std::string cwd_filename;
    static int _cwd;
};

struct CUDA
{
    static void Initialize();
};

#define DATA_FOLDER   "data/"
#define OUTPUT_FOLDER "output/"
