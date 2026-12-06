include_directories(../RTNeural)

function(rtneural_bench_set_cxx_standard target)
    # C++17 is required for heap-allocating types with 32-byte alignment (i.e. AVX)
    if(RTNEURAL_USE_AVX OR RTNEURAL_COMPILER_DEFAULTS_TO_AVX)
        target_compile_features(${target} PRIVATE cxx_std_17)
    endif()
endfunction()

add_executable(rtneural_layer_bench layer_bench.cpp)
target_link_libraries(rtneural_layer_bench LINK_PUBLIC RTNeural)
rtneural_bench_set_cxx_standard(rtneural_layer_bench)

add_custom_command(TARGET rtneural_layer_bench
    POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E echo "copying $<TARGET_FILE:rtneural_layer_bench> to ${PROJECT_BINARY_DIR}/rtneural_layer_bench"
    COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:rtneural_layer_bench> ${PROJECT_BINARY_DIR}/rtneural_layer_bench)

add_executable(rtneural_model_bench model_bench.cpp)
target_link_libraries(rtneural_model_bench LINK_PUBLIC RTNeural)
rtneural_bench_set_cxx_standard(rtneural_model_bench)
    
add_custom_command(TARGET rtneural_model_bench
    POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E echo "copying $<TARGET_FILE:rtneural_model_bench> to ${PROJECT_BINARY_DIR}/rtneural_model_bench"
    COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:rtneural_model_bench> ${PROJECT_BINARY_DIR}/rtneural_model_bench)
