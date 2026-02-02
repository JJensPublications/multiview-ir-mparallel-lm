// Detect compiler
#if defined(_MSC_VER)
    #define COMPILER_MSVC
#elif defined(__NVCC__)
    #define COMPILER_NVCC
#elif defined(__clang__) || defined(__GNUC__)
    #define COMPILER_GCC_CLANG
#endif

// Push/suppress warnings
#ifdef COMPILER_MSVC
    #pragma warning(push)
    #pragma warning(disable : 2417) // MSVC specific: constexpr constructor calls non-constexpr
#endif

#ifdef COMPILER_NVCC
    #pragma nv_diag_suppress 2417   // nvcc specific: constexpr constructor calls non-constexpr
    #pragma nv_diag_suppress 128    // nvcc specific: loop is not reachable
#endif

#ifdef COMPILER_GCC_CLANG
    #pragma GCC diagnostic push
    // Example: ignore unused variable; add more if needed
    //#pragma GCC diagnostic ignored "-Wunused-variable"
#endif
