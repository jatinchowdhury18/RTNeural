option(RTNEURAL_USE_AVX "Enables AVX SIMD Support" OFF)
if(NOT RTNEURAL_USE_AVX)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "armv7")
        target_compile_definitions(RTNeural PUBLIC RTNEURAL_DEFAULT_ALIGNMENT=8)
    else()
        # Some compilers (e.g. GCC 15 on Ubuntu 26.04) enable AVX by default, even if we
        # didn't ask for it. In that case, Eigen and XSIMD will use 32-byte aligned types,
        # so we need to use a matching alignment.
        include(CheckCXXSourceCompiles)
        check_cxx_source_compiles("
            #ifndef __AVX__
            #error \"AVX is not enabled by default\"
            #endif
            int main() { return 0; }"
            RTNEURAL_COMPILER_DEFAULTS_TO_AVX)

        # The STL backend doesn't use SIMD types, so it doesn't need to change.
        if(RTNEURAL_COMPILER_DEFAULTS_TO_AVX AND NOT (RTNEURAL_STL AND NOT RTNEURAL_EIGEN AND NOT RTNEURAL_XSIMD))
            message(STATUS "RTNeural -- Compiler enables AVX by default, using 32-byte alignment!")
            target_compile_definitions(RTNeural PUBLIC RTNEURAL_AVX_ENABLED=1)
            target_compile_definitions(RTNeural PUBLIC RTNEURAL_DEFAULT_ALIGNMENT=32)
        else()
            target_compile_definitions(RTNeural PUBLIC RTNEURAL_DEFAULT_ALIGNMENT=16)
        endif()
    endif()
else()
    message(STATUS "RTNeural -- Attempting to enable AVX...")

    include(CheckCXXCompilerFlag)
    if(MSVC)
        CHECK_CXX_COMPILER_FLAG("/arch:AVX2" COMPILER_OPT_ARCH_AVX_SUPPORTED)
        if(COMPILER_OPT_ARCH_AVX_SUPPORTED)
            message(STATUS "RTNeural -- AVX2 flags enabled for MSVC compiler!")
            target_compile_options(RTNeural PUBLIC /arch:AVX2)
            target_compile_definitions(RTNeural PUBLIC RTNEURAL_AVX_ENABLED=1)
            target_compile_definitions(RTNeural PUBLIC RTNEURAL_DEFAULT_ALIGNMENT=32)
        else()
            message(STATUS "RTNeural -- Unable to add AVX2 flags for MSVC compiler!")
            target_compile_definitions(RTNeural PUBLIC RTNEURAL_DEFAULT_ALIGNMENT=16)
        endif()
    else()
        CHECK_CXX_COMPILER_FLAG("-mavx2 -mfma" COMPILER_OPT_ARCH_NATIVE_SUPPORTED)
        if (COMPILER_OPT_ARCH_NATIVE_SUPPORTED)
            message(STATUS "RTNeural -- AVX2 flags enabled for ${CMAKE_CXX_COMPILER_ID} compiler!")
            target_compile_options(RTNeural PUBLIC -mavx2 -mfma)
            target_compile_definitions(RTNeural PUBLIC RTNEURAL_AVX_ENABLED=1)
            target_compile_definitions(RTNeural PUBLIC RTNEURAL_DEFAULT_ALIGNMENT=32)
        else()
            message(STATUS "RTNeural -- Unable to enable AVX2 flags for ${CMAKE_CXX_COMPILER_ID} compiler!")
            target_compile_definitions(RTNeural PUBLIC RTNEURAL_DEFAULT_ALIGNMENT=16)
        endif()
    endif()
endif()
