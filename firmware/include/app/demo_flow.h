#pragma once

void demo_flow_init(void (*on_next_scan_ready)() = nullptr);
void demo_flow_start_scan();
void demo_flow_cancel();
bool demo_flow_is_busy();
