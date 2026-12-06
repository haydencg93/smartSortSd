#pragma once

// Copy this file to secrets.h (gitignored) and fill it in.

#define WIFI_SSID     "YOUR_WIFI_NAME"
#define WIFI_PASSWORD "YOUR_WIFI_PASSWORD"

// The computer running ./run.sh. run.sh prints these lines with its IP filled in.
// Never use 127.0.0.1 here: that is the ESP32 itself.
#define SERVER_HOST   "192.168.1.100"
#define SERVER_PORT   8000
