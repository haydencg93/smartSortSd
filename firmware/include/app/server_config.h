#pragma once

// Where the Smart Sort server is. Set SERVER_HOST / SERVER_PORT in secrets.h.
#include "secrets.h"

#define SS_STRINGIFY_(x) #x
#define SS_STRINGIFY(x) SS_STRINGIFY_(x)

// "192.168.1.100:8000"
#define SERVER_HOST_PORT SERVER_HOST ":" SS_STRINGIFY(SERVER_PORT)
// "http://192.168.1.100:8000"
#define SERVER_BASE_URL "http://" SERVER_HOST_PORT
