if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Debug)
endif()

cmake_minimum_required(VERSION 3.16)
project(cnn)

find_package(OpenCL CONFIG REQUIRED)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_compile_definitions(CL_TARGET_OPENCL_VERSION=100)

set(SOURCES
    main.cpp
)

include_directories(
    ${PROJECT_SOURCE_DIR}       
    #${PROJECT_SOURCE_DIR}/storage
)

add_executable(cnn ${SOURCES})
target_link_libraries(cnn PRIVATE OpenCL::OpenCL)

set(OPENCL_KERNEL_DIR ${PROJECT_SOURCE_DIR}/kernels)
add_custom_command(
    TARGET cnn 
    POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
            ${OPENCL_KERNEL_DIR}
            $<TARGET_FILE_DIR:cnn>
    COMMENT "Copying OpenCL kernel files..."
)
