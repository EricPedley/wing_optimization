cmake_minimum_required(VERSION 3.16)
project(wingsim CXX)

# paths
get_filename_component(REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(SIMITL_ROOT "${REPO_ROOT}/SimITL" CACHE PATH "SimITL fork root")
set(SIMITL_BUILD "${SIMITL_ROOT}/build/linux" CACHE PATH "SimITL build dir")
set(RAYLIB_ROOT "" CACHE PATH
    "raylib 5.5 bundle root (include/ + lib/); empty = download the official release")

if(NOT EXISTS "${SIMITL_BUILD}/src/libSimITL.so")
  message(FATAL_ERROR
    "libSimITL.so not found in ${SIMITL_BUILD}/src.\n"
    "Run sim/setup.sh from the repo root (it builds SimITL first), or build "
    "SimITL yourself and pass -DSIMITL_ROOT=<its checkout>.")
endif()

# raylib: the official prebuilt 5.5 release, downloaded once into the build dir
set(_raylib_ts "")
if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
  set(_raylib_ts DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
endif()
if(RAYLIB_ROOT STREQUAL "")
  include(FetchContent)
  FetchContent_Declare(raylib_bundle
    URL https://github.com/raysan5/raylib/releases/download/5.5/raylib-5.5_linux_amd64.tar.gz
    URL_HASH SHA256=3d95ef03d5b38dfa55c0a16ca122d382134b078f0e5b270b52fe7eae0549c000
    ${_raylib_ts})
  FetchContent_MakeAvailable(raylib_bundle)
  set(RAYLIB_ROOT "${raylib_bundle_SOURCE_DIR}")
endif()
if(NOT EXISTS "${RAYLIB_ROOT}/include/raylib.h")
  message(FATAL_ERROR "no raylib.h under RAYLIB_ROOT=${RAYLIB_ROOT}")
endif()

# nlohmann/json (header-only), behind sim/frontend/json.h.  SimITL's
# simitl-playback/json.h is a minimal hand-rolled parser with no arrays, so it
# is kept off the include path: wingcfg.h's #include "json.h" finds ours.
include(FetchContent)
FetchContent_Declare(nlohmann_json
  URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
  URL_HASH SHA256=d6c65aca6b1ed68e7a182f4757257b107ae403032760ed6ef121c9d55e81757d
  ${_raylib_ts})
FetchContent_MakeAvailable(nlohmann_json)

find_package(SDL2 QUIET)
if(NOT SDL2_FOUND)
  message(FATAL_ERROR "SDL2 development files not found. On Ubuntu/Debian: "
                      "sudo apt install libsdl2-dev")
endif()

add_executable(wingsim main.cpp)
target_compile_features(wingsim PUBLIC cxx_std_17)

target_include_directories(wingsim PRIVATE
  "${SIMITL_ROOT}/src"
  "${SIMITL_ROOT}/extern"
  "${SIMITL_ROOT}/tools/simitl-wing"       # wingcfg.h
  "${CMAKE_CURRENT_SOURCE_DIR}"            # json.h (nlohmann-backed)
  "${SIMITL_ROOT}/extern/fmt/include"  # fmt headers
  "${RAYLIB_ROOT}/include"
  ${SDL2_INCLUDE_DIRS}
)

# fmt include dir fallback (fetch vs vendored differ)
if(EXISTS "${SIMITL_ROOT}/extern/fmt/include")
  target_include_directories(wingsim PRIVATE "${SIMITL_ROOT}/extern/fmt/include")
endif()

target_link_directories(wingsim PRIVATE
  "${RAYLIB_ROOT}/lib"
)

# link the freshly built libSimITL.so directly (the installed copy can be stale)
target_link_libraries(wingsim PRIVATE nlohmann_json::nlohmann_json
  "${SIMITL_BUILD}/src/libSimITL.so"
  raylib
  ${SDL2_LIBRARIES}
  m
  pthread
  dl
  rt
)

# so libSimITL.so and libraylib.so are found without LD_LIBRARY_PATH
set_target_properties(wingsim PROPERTIES
  BUILD_RPATH "${SIMITL_BUILD}/src;${RAYLIB_ROOT}/lib"
  INSTALL_RPATH "${SIMITL_BUILD}/src;${RAYLIB_ROOT}/lib")

# render-transform checks (no window needed)
add_executable(test_wingmesh test_wingmesh.cpp)
target_compile_features(test_wingmesh PUBLIC cxx_std_17)
target_include_directories(test_wingmesh PRIVATE
  "${SIMITL_ROOT}/src"
  "${CMAKE_CURRENT_SOURCE_DIR}"            # json.h (nlohmann-backed)
  "${RAYLIB_ROOT}/include"
)
target_link_directories(test_wingmesh PRIVATE "${RAYLIB_ROOT}/lib")
target_link_libraries(test_wingmesh PRIVATE nlohmann_json::nlohmann_json raylib m pthread dl rt)
set_target_properties(test_wingmesh PROPERTIES BUILD_RPATH "${RAYLIB_ROOT}/lib")
enable_testing()
add_test(NAME wingmesh COMMAND test_wingmesh "${CMAKE_CURRENT_SOURCE_DIR}/../as_built.json")

# headless per-flight logging check: arm, fly, disarm -> sim/bbl2mcap.py
add_executable(test_flightlog test_flightlog.cpp)
target_compile_features(test_flightlog PUBLIC cxx_std_17)
target_include_directories(test_flightlog PRIVATE
  "${SIMITL_ROOT}/src"
  "${SIMITL_ROOT}/extern"
  "${SIMITL_ROOT}/tools/simitl-wing"       # wingcfg.h
  "${CMAKE_CURRENT_SOURCE_DIR}"            # json.h (nlohmann-backed)
  "${SIMITL_ROOT}/extern/fmt/include"
)
target_link_libraries(test_flightlog PRIVATE nlohmann_json::nlohmann_json "${SIMITL_BUILD}/src/libSimITL.so" m pthread dl rt)
set_target_properties(test_flightlog PROPERTIES BUILD_RPATH "${SIMITL_BUILD}/src")

# flightlog.h runs sim/bbl2mcap.py from the repo root
target_compile_definitions(wingsim PRIVATE WINGSIM_REPO_ROOT="${REPO_ROOT}"
                                           WINGSIM_SIM_DIR="${REPO_ROOT}/sim")
target_compile_definitions(test_flightlog PRIVATE WINGSIM_REPO_ROOT="${REPO_ROOT}")

# site crash obstacles (no window needed)
add_executable(test_obstacles test_obstacles.cpp)
target_compile_features(test_obstacles PUBLIC cxx_std_17)
add_test(NAME obstacles COMMAND test_obstacles
         "${CMAKE_CURRENT_SOURCE_DIR}/../assets/sites/cherry_chase/obstacles.bin")
