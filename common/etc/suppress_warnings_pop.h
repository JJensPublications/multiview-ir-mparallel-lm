// Pop warnings
#ifdef COMPILER_MSVC
    #pragma warning(pop)
#endif

#ifdef COMPILER_NVCC
    #pragma nv_diag_default 2417
    #pragma nv_diag_default 128
#endif

#ifdef COMPILER_GCC_CLANG
    #pragma GCC diagnostic pop
#endif
