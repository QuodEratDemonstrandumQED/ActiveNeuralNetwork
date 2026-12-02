cmake_minimum_required(VERSION 4.3)
project(ActiveNeuralNetwork)

set(CMAKE_CXX_STANDARD 26)

include(FetchContent)
FetchContent_Declare(
        raylib
        URL https://github.com/raysan5/raylib/archive/refs/heads/master.zip
)
FetchContent_MakeAvailable(raylib)

add_executable(ActiveNeuralNetwork main.cpp)
if (WIN32)
    target_link_libraries(ActiveNeuralNetwork
        raylib
        opengl32
        gdi32
        winmm
    )
else()
    target_link_libraries(ActiveNeuralNetwork
        raylib
        GL
        X11
        Xrandr
        Xinerama
        Xcursor
        Xi
        pthread
        dl
    )
endif()