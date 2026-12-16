#pragma once

#ifdef _WIN32
#define BASALT_EXPORT __declspec(dllexport)
#else
#define BASALT_EXPORT __attribute__((visibility("default")))
#endif
