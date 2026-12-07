#include "ui/ui.h"
#include "sensors/camera.h"

#include <Arduino.h>
#include <esp_heap_caps.h>
#include <stdio.h>
#include <qrcode.h>

namespace ui {

// Defined at the bottom of this file, but the navigation timers above need it.
void show_idle();

namespace {

// ---------------------------------------------------------------------------
// Palette (taken from the mockups)
// ---------------------------------------------------------------------------
#define C_GREEN   lv_color_hex(0x2E6B57)   // headers, idle accent
#define C_MINT    lv_color_hex(0xDFF3EC)   // idle background, success banner
#define C_BLUE    lv_color_hex(0x2E5FA8)   // recycle
#define C_DARK    lv_color_hex(0x3F3F3F)   // trash
#define C_RUST    lv_color_hex(0x8B3F2A)   // correction flow headers / outlines
#define C_PEACH   lv_color_hex(0xFBE5DE)   // "That's wrong" button
#define C_GREY    lv_color_hex(0xEFEBE4)   // Cancel / Skip
#define C_WHITE   lv_color_hex(0xFFFFFF)
#define C_TEXT    lv_color_hex(0x33443D)   // body text on white

// Timeouts: if the user walks away mid-flow, fall back to Idle.
// No scanning timeout: exit camera only after proximity leaves 12-inch zone.
constexpr uint32_t T_ANALYZE_MS   = 30000;
constexpr uint32_t T_RESULT_MS    = 20000;
constexpr uint32_t T_CORRECT_MS   = 20000;
constexpr uint32_t T_THANKS_MS    = 3000;
constexpr uint32_t T_QR_MS        = 5000;

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------
struct State {
    Callbacks cb;

    Bin  shown     = Bin::Recycle;   // what the classifier said
    Bin  corrected = Bin::Recycle;   // what the user says is right
    char item[48]  = "";
    const char* changed_material = nullptr;
    lv_obj_t* pick_return = nullptr;   // result screen the correction flow started from

    float confidence = 0.0f;
    float latency_ms = 0.0f;

    lv_timer_t* timeout = nullptr;   // the one active inactivity timer

    // screens
    lv_obj_t* scr_idle       = nullptr;
    lv_obj_t* scr_scan       = nullptr;
    lv_obj_t* scr_analyzing  = nullptr;
    lv_obj_t* scr_result     = nullptr;   // used for screens 4, 5 and 8
    lv_obj_t* scr_pick       = nullptr;
    lv_obj_t* scr_reason     = nullptr;
    lv_obj_t* scr_material   = nullptr;
    lv_obj_t* scr_special    = nullptr;
    lv_obj_t* scr_review     = nullptr;
    lv_obj_t* scr_wifi_error = nullptr;
    lv_obj_t* scr_qr = nullptr;
    QRCode qr;
    uint8_t qr_data[512] = {};

    // widgets we need to update later
    lv_obj_t* bar          = nullptr;
    lv_obj_t* res_title    = nullptr;
    lv_obj_t* res_hint     = nullptr;
    lv_obj_t* res_note     = nullptr;
    lv_obj_t* res_arrow    = nullptr;
    lv_obj_t* res_detected = nullptr;
    lv_obj_t* result_metrics = nullptr;
    lv_obj_t* special_detected = nullptr;
    lv_obj_t* special_metrics = nullptr;
    lv_obj_t* review_metrics = nullptr;
    lv_obj_t* special_buttons = nullptr;
    lv_obj_t* special_banner  = nullptr;
    lv_obj_t* res_buttons  = nullptr;
    lv_obj_t* res_ok_label = nullptr;
    lv_obj_t* res_banner   = nullptr;
    bool      arrow_right  = false;

    // Live camera preview
    lv_obj_t* preview_image = nullptr;
    lv_obj_t* preview_status = nullptr;
    lv_obj_t* countdown_badge = nullptr;
    lv_obj_t* countdown_label = nullptr;    
    lv_timer_t* preview_timer = nullptr;

    uint8_t* preview_buffer = nullptr;
    lv_image_dsc_t preview_dsc = {};

};

State S;

// ---------------------------------------------------------------------------
// Small helpers so the screen builders stay readable
// ---------------------------------------------------------------------------
lv_obj_t* new_screen(lv_color_t bg) {
    lv_obj_t* s = lv_obj_create(nullptr);          // nullptr parent = a full screen
    lv_obj_set_style_bg_color(s, bg, 0);
    lv_obj_set_style_bg_opa(s, LV_OPA_COVER, 0);
    lv_obj_set_style_border_width(s, 0, 0);
    lv_obj_set_style_radius(s, 0, 0);
    lv_obj_set_style_pad_all(s, 0, 0);
    lv_obj_remove_flag(s, LV_OBJ_FLAG_SCROLLABLE);
    return s;
}

lv_obj_t* make_label(lv_obj_t* parent, const char* text, const lv_font_t* font, lv_color_t color) {
    lv_obj_t* l = lv_label_create(parent);
    lv_label_set_text(l, text);
    lv_obj_set_style_text_font(l, font, 0);
    lv_obj_set_style_text_color(l, color, 0);
    return l;
}

// A transparent, non-interactive box (used for grouping and for the arrow canvas).
lv_obj_t* make_box(lv_obj_t* parent, int32_t x, int32_t y, int32_t w, int32_t h) {
    lv_obj_t* o = lv_obj_create(parent);
    lv_obj_set_pos(o, x, y);
    lv_obj_set_size(o, w, h);
    lv_obj_set_style_bg_opa(o, LV_OPA_TRANSP, 0);
    lv_obj_set_style_border_width(o, 0, 0);
    lv_obj_set_style_pad_all(o, 0, 0);
    lv_obj_set_style_radius(o, 0, 0);
    lv_obj_remove_flag(o, LV_OBJ_FLAG_SCROLLABLE);
    return o;
}

lv_obj_t* make_header(lv_obj_t* scr, const char* text, lv_color_t bg) {
    lv_obj_t* bar = make_box(scr, 0, 0, W, 56);
    lv_obj_set_style_bg_color(bar, bg, 0);
    lv_obj_set_style_bg_opa(bar, LV_OPA_COVER, 0);
    lv_obj_t* l = make_label(bar, text, &lv_font_montserrat_20, C_WHITE);
    lv_obj_center(l);
    return bar;
}

// Rounded button with centered label. Returns the button; label via lv_obj_get_child(btn, 0).
lv_obj_t* make_button(lv_obj_t* parent, const char* text, int32_t x, int32_t y, int32_t w, int32_t h,
                      lv_color_t bg, lv_color_t fg, const lv_font_t* font,
                      int32_t border_w, lv_color_t border_c,
                      lv_event_cb_t cb, void* user) {
    lv_obj_t* b = lv_button_create(parent);
    lv_obj_set_pos(b, x, y);
    lv_obj_set_size(b, w, h);
    lv_obj_set_style_bg_color(b, bg, 0);
    lv_obj_set_style_radius(b, 14, 0);
    lv_obj_set_style_shadow_width(b, 0, 0);
    lv_obj_set_style_border_width(b, border_w, 0);
    lv_obj_set_style_border_color(b, border_c, 0);
    lv_obj_set_style_opa(b, LV_OPA_70, LV_STATE_PRESSED);   // simple press feedback
    lv_obj_t* l = make_label(b, text, font, fg);
    lv_obj_center(l);
    lv_obj_add_event_cb(b, cb, LV_EVENT_CLICKED, user);
    return b;
}

// ---------------------------------------------------------------------------
// Navigation plumbing
// ---------------------------------------------------------------------------
void cancel_timeout() {
    if (S.timeout) { lv_timer_delete(S.timeout); S.timeout = nullptr; }
}

// One-shot inactivity timer. Only one exists at a time; entering a new screen replaces it.
void arm_timeout(uint32_t ms, lv_timer_cb_t cb) {
    cancel_timeout();
    S.timeout = lv_timer_create(cb, ms, nullptr);
    lv_timer_set_repeat_count(S.timeout, 1);   // LVGL deletes it after it fires
}

void go(lv_obj_t* scr, bool animate = true) {
    if (animate) lv_screen_load_anim(scr, LV_SCR_LOAD_ANIM_FADE_IN, 150, 0, false);
    else         lv_screen_load(scr);
}

void timeout_to_idle(lv_timer_t*) {
    S.timeout = nullptr;             // LVGL frees this timer after the callback
    show_idle();
}

void timeout_result_to_idle(lv_timer_t*) {
    S.timeout = nullptr;             // LVGL frees this timer after the callback
    show_idle();
    if (S.cb.on_next_scan_ready) S.cb.on_next_scan_ready();
}

void qr_draw_cb(lv_event_t* e) {
    lv_layer_t* layer = lv_event_get_layer(e);
    lv_obj_t* obj = lv_event_get_target_obj(e);

    lv_area_t coords;
    lv_obj_get_coords(obj, &coords);

    constexpr int32_t MODULE_SIZE = 5;
    constexpr int32_t QUIET_ZONE = 4;

    lv_draw_rect_dsc_t rect;
    lv_draw_rect_dsc_init(&rect);
    rect.bg_color = C_DARK;
    rect.bg_opa = LV_OPA_COVER;
    rect.border_width = 0;
    rect.radius = 0;

    for (uint8_t y = 0; y < S.qr.size; y++) {
        for (uint8_t x = 0; x < S.qr.size; x++) {
            if (!qrcode_getModule(&S.qr, x, y)) {
                continue;
            }

            lv_area_t pixel;
            pixel.x1 = coords.x1 + (x + QUIET_ZONE) * MODULE_SIZE;
            pixel.y1 = coords.y1 + (y + QUIET_ZONE) * MODULE_SIZE;
            pixel.x2 = pixel.x1 + MODULE_SIZE - 1;
            pixel.y2 = pixel.y1 + MODULE_SIZE - 1;

            lv_draw_rect(layer, &rect, &pixel);
        }
    }
}

void show_qr() {
    arm_timeout(T_QR_MS, timeout_result_to_idle);
    go(S.scr_qr);
}

void timeout_thanks_to_qr(lv_timer_t*) {
    S.timeout = nullptr;
    show_qr();
}

// ---------------------------------------------------------------------------
// Screen 4/5/8: result screen (one screen, restyled per result)
// ---------------------------------------------------------------------------
void arrow_draw_cb(lv_event_t* e) {
    lv_layer_t* layer = lv_event_get_layer(e);
    lv_obj_t*   obj   = lv_event_get_target_obj(e);
    lv_area_t a;
    lv_obj_get_coords(obj, &a);

    const int32_t h    = lv_area_get_height(&a);
    const int32_t head = h;                 // arrow head is as wide as the box is tall
    const int32_t midy = (a.y1 + a.y2) / 2;
    const int32_t sh   = h / 2;             // shaft thickness

    lv_draw_rect_dsc_t rd;
    lv_draw_rect_dsc_init(&rd);
    rd.bg_color = C_WHITE;
    rd.bg_opa   = LV_OPA_COVER;

    lv_draw_triangle_dsc_t td;
    lv_draw_triangle_dsc_init(&td);
    td.bg_color = C_WHITE;
    td.bg_opa   = LV_OPA_COVER;

    lv_area_t shaft;
    shaft.y1 = midy - sh / 2;
    shaft.y2 = midy + sh / 2;

    if (S.arrow_right) {
        shaft.x1 = a.x1;         shaft.x2 = a.x2 - head + 2;
        td.p[0].x = a.x2 - head; td.p[0].y = a.y1;
        td.p[1].x = a.x2;        td.p[1].y = midy;
        td.p[2].x = a.x2 - head; td.p[2].y = a.y2;
    } else {
        shaft.x1 = a.x1 + head - 2; shaft.x2 = a.x2;
        td.p[0].x = a.x1 + head;    td.p[0].y = a.y1;
        td.p[1].x = a.x1;           td.p[1].y = midy;
        td.p[2].x = a.x1 + head;    td.p[2].y = a.y2;
    }
    lv_draw_rect(layer, &rd, &shaft);
    lv_draw_triangle(layer, &td);
}

// Format metrics with integer printf conversions. Some ESP32 builds omit
// floating-point support from snprintf, which otherwise renders these as 0.
void set_metrics(lv_obj_t* label, float confidence, float latency_ms) {
    float confidence_percent = confidence <= 1.0f ? confidence * 100.0f : confidence;
    if (confidence_percent < 0.0f) confidence_percent = 0.0f;
    if (latency_ms < 0.0f) latency_ms = 0.0f;

    const unsigned int confidence_tenths =
        static_cast<unsigned int>(confidence_percent * 10.0f + 0.5f);
    const unsigned long latency_rounded =
        static_cast<unsigned long>(latency_ms + 0.5f);

    char metrics[100];
    snprintf(metrics, sizeof(metrics),
             "Confidence: %u.%u%%    Processing time: %lu ms",
             confidence_tenths / 10,
             confidence_tenths % 10,
             latency_rounded);
    lv_label_set_text(label, metrics);
}

// Restyle the result screen. corrected=true gives the "Corrected by you" version (screen 8).
void apply_result(Bin bin, bool corrected) {
    const bool rec = (bin == Bin::Recycle);
    const lv_color_t bg = rec ? C_BLUE : C_DARK;

    lv_obj_set_style_bg_color(S.scr_result, bg, 0);
    lv_label_set_text(S.res_title, rec ? "RECYCLE" : "TRASH");
    lv_label_set_text(S.res_hint,  rec ? "Place in the\nblue bin" : "Place in the\nblack bin");

    //Show recycling contamination reminder only on recycle results.
    if (rec) {
        lv_obj_remove_flag(S.res_note, LV_OBJ_FLAG_HIDDEN);
    } else {
        lv_obj_add_flag(S.res_note, LV_OBJ_FLAG_HIDDEN);
    }

    // Recycle bin is on the left, trash bin on the right (matches the mockups).
    S.arrow_right = !rec;
    lv_obj_set_pos(S.res_arrow, rec ? 30 : 330, 92);
    lv_obj_set_pos(S.res_hint,  rec ? 250 : 30, 100);
    lv_obj_invalidate(S.res_arrow);

    char buf[80];
    if (corrected) snprintf(buf, sizeof buf, "Corrected by you");
    else           snprintf(buf, sizeof buf, "Detected: %s", S.item);
    lv_label_set_text(S.res_detected, buf);

    set_metrics(S.result_metrics, S.confidence, S.latency_ms);

    lv_obj_set_style_text_color(S.res_ok_label, bg, 0);   // "Looks right" text matches bin colour

    if (corrected) {
        lv_obj_add_flag(S.res_buttons, LV_OBJ_FLAG_HIDDEN);
        lv_obj_remove_flag(S.res_banner, LV_OBJ_FLAG_HIDDEN);
    } else {
        lv_obj_remove_flag(S.res_buttons, LV_OBJ_FLAG_HIDDEN);
        lv_obj_add_flag(S.res_banner, LV_OBJ_FLAG_HIDDEN);
    }
}

// Restyle the special-disposal screen.
// corrected=true gives the "Thanks for your feedback!" version.
void apply_special(bool corrected) {
    char buf[80];
    snprintf(buf, sizeof buf, "Detected: %s", S.item);
    lv_label_set_text(S.special_detected, buf);

    set_metrics(S.special_metrics, S.confidence, S.latency_ms);

    if (corrected) {
        lv_obj_add_flag(S.special_buttons, LV_OBJ_FLAG_HIDDEN);
        lv_obj_remove_flag(S.special_banner, LV_OBJ_FLAG_HIDDEN);
    } else {
        lv_obj_remove_flag(S.special_buttons, LV_OBJ_FLAG_HIDDEN);
        lv_obj_add_flag(S.special_banner, LV_OBJ_FLAG_HIDDEN);
    }
}

// ---------------------------------------------------------------------------
// Button handlers (this is where navigation between pages happens)
// ---------------------------------------------------------------------------
void send_feedback(Bin correct, Reason reason) {
    if (S.cb.on_feedback) {
        Feedback f{S.shown, correct, reason, S.item, S.changed_material};
        S.cb.on_feedback(f);
    }
}

// Screen 4/5 "Looks right"  ->  log confirmation, back to Idle
void on_looks_right(lv_event_t*) {
    send_feedback(S.shown, Reason::None);
    show_qr();
}

// Screen 4/5/5b "That's wrong"  ->  Screen 6
void on_thats_wrong(lv_event_t*) {
    S.pick_return = lv_screen_active();
    arm_timeout(T_CORRECT_MS, timeout_to_idle);
    go(S.scr_pick);
}

// Screen 6 Recycle / Trash  ->  Screen 7
void on_pick_bin(lv_event_t* e) {
    S.corrected = (Bin)(intptr_t)lv_event_get_user_data(e);
    arm_timeout(T_CORRECT_MS, timeout_to_idle);
    go(S.scr_reason);
}

// Screen 6 Cancel  ->  back to the result screen it was opened from (no logging)
void on_cancel(lv_event_t*) {
    arm_timeout(T_RESULT_MS, timeout_result_to_idle);
    go(S.pick_return ? S.pick_return : S.scr_result);
}

// Screen 9: User selects the material they believe the item actually is.
void on_pick_material(lv_event_t* e) {
    S.changed_material = static_cast<const char*>(
        lv_event_get_user_data(e)
    );

    send_feedback(S.corrected, Reason::WrongMaterial);
    apply_result(S.corrected, true);

    arm_timeout(T_THANKS_MS, timeout_thanks_to_qr);
    go(S.scr_result);
}

// Cancel material selection and return to Screen 7.
void on_material_cancel(lv_event_t*) {
    arm_timeout(T_CORRECT_MS, timeout_to_idle);
    go(S.scr_reason);
}

// Screen 7 reason / Skip  ->  log the correction, Screen 8, then Idle after 3s
void on_reason(lv_event_t* e) {
    Reason r = (Reason)(intptr_t)lv_event_get_user_data(e);

    // Wrong Material requires the user to identify the actual material.
    if (r == Reason::WrongMaterial) {
        S.changed_material = nullptr;
        arm_timeout(T_CORRECT_MS, timeout_to_idle);
        go(S.scr_material);
        return;
    }

    // Other feedback reasons continue working as before.
    S.changed_material = nullptr;

    send_feedback(S.corrected, r);
    apply_result(S.corrected, true);

    arm_timeout(T_THANKS_MS, timeout_thanks_to_qr);
    go(S.scr_result);
}

// Idle screen tap: hands off to the app (real hardware: proximity sensor does this instead)
void on_idle_tap(lv_event_t*) {
    if (S.cb.on_idle_tapped) S.cb.on_idle_tapped();
}

void bar_anim_cb(void* bar, int32_t v) { lv_bar_set_value((lv_obj_t*)bar, v, LV_ANIM_OFF); }

// ---------------------------------------------------------------------------
// Camera Preview
// ---------------------------------------------------------------------------
constexpr uint16_t PREVIEW_W = 480;
constexpr uint16_t PREVIEW_H = 320;
constexpr size_t PREVIEW_BYTES = static_cast<size_t>(PREVIEW_W) * PREVIEW_H *2;

void preview_update(lv_timer_t*){
    if (!camera::is_running() || S.preview_buffer == nullptr){
        return;
    }

    uint16_t width = 0;
    uint16_t height = 0;

    if(!camera::capture_rgb565(S.preview_buffer, PREVIEW_BYTES, width, height)) {
        return;
    }

    // The descriptor points to our persistent PSRAM buffer.
    // The camera's own frame buffer has already been returned.
    if(width != PREVIEW_W || height != PREVIEW_H){
        Serial.println("[Camera] Unexpected preview dimensions.");
        return;
    }

    lv_image_set_src(S.preview_image, &S.preview_dsc);
    lv_obj_invalidate(S.preview_image);

    //Hide the startup message after the first successful frame.
    if(S.preview_status){
        lv_obj_add_flag(S.preview_status, LV_OBJ_FLAG_HIDDEN);
    }
}

void stop_preview(){
    // Stop the LVGL timer before shutting down the camera.
    if(S.preview_timer != nullptr){
        lv_timer_delete(S.preview_timer);
        S.preview_timer = nullptr;
    }

    camera::stop();
}

void start_preview(){
    stop_preview();

    if(S.preview_buffer == nullptr){
        Serial.println("[Camera] Allocating preview buffer in PSRAM...");

        S.preview_buffer = static_cast<uint8_t*>(
            heap_caps_malloc(
                PREVIEW_BYTES,
                MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT
            )
        );

        if (S.preview_buffer == nullptr){
            Serial.println("[Camera] ERROR: Could not allocate preview buffer.");

            lv_label_set_text(S.preview_status, "Preview memory unavailable");
            lv_obj_remove_flag(S.preview_status, LV_OBJ_FLAG_HIDDEN);
            return;
        }

        // Configure the LVGL 9 image descriptor.
        S.preview_dsc.header.magic = LV_IMAGE_HEADER_MAGIC;
        S.preview_dsc.header.cf = LV_COLOR_FORMAT_RGB565;
        S.preview_dsc.header.w = PREVIEW_W;
        S.preview_dsc.header.h = PREVIEW_H;
        S.preview_dsc.header.stride = PREVIEW_W * 2;
        S.preview_dsc.data_size = PREVIEW_BYTES;
        S.preview_dsc.data = S.preview_buffer;
    }

    lv_label_set_text(S.preview_status, "Starting camera...");
    lv_obj_remove_flag(S.preview_status, LV_OBJ_FLAG_HIDDEN);

    if(!camera::start()){
        Serial.println("[Camera] ERROR: Could not start preview");

        lv_label_set_text(S.preview_status, "Camera preview unavailable");
        return;
    }

    //Refresh the preview approximately five times per second
    S.preview_timer = lv_timer_create(preview_update, 200, nullptr);
}

// ---------------------------------------------------------------------------
// Screen builders
// ---------------------------------------------------------------------------
void build_idle() {                       // Screen 1
    S.scr_idle = new_screen(C_MINT);

    lv_obj_t* logo = make_box(S.scr_idle, (W - 80) / 2, 44, 80, 80);
    lv_obj_set_style_radius(logo, LV_RADIUS_CIRCLE, 0);
    lv_obj_set_style_bg_color(logo, C_GREEN, 0);
    lv_obj_set_style_bg_opa(logo, LV_OPA_COVER, 0);
    lv_obj_center(make_label(logo, "SS", &lv_font_montserrat_28, C_WHITE));

    lv_obj_align(make_label(S.scr_idle, "Smart Sort", &lv_font_montserrat_28, C_GREEN),
                 LV_ALIGN_TOP_MID, 0, 145);
    lv_obj_align(make_label(S.scr_idle, "Step up to scan an item", &lv_font_montserrat_20, C_GREEN),
                 LV_ALIGN_TOP_MID, 0, 190);

    lv_obj_t* pill = make_box(S.scr_idle, (W - 200) / 2, 240, 200, 40);
    lv_obj_set_style_radius(pill, LV_RADIUS_CIRCLE, 0);
    lv_obj_set_style_border_width(pill, 2, 0);
    lv_obj_set_style_border_color(pill, C_GREEN, 0);
    lv_obj_center(make_label(pill, "Waiting for a user", &lv_font_montserrat_16, C_GREEN));

    // Tap anywhere on the idle screen. (Children are non-clickable so taps reach the screen.)
    lv_obj_remove_flag(logo, LV_OBJ_FLAG_CLICKABLE);
    lv_obj_remove_flag(pill, LV_OBJ_FLAG_CLICKABLE);
    lv_obj_add_event_cb(S.scr_idle, on_idle_tap, LV_EVENT_CLICKED, nullptr);
}

void build_scan() {                       // Screen 2
    S.scr_scan = new_screen(C_DARK);

    // Use a native 480x320 camera frame as the screen background.
    S.preview_image = lv_image_create(S.scr_scan);
    lv_obj_set_pos(S.preview_image, 0, 0);

    // Keep the instruction readable over the live full-screen image.
    lv_obj_t* instruction_bar = make_box(S.scr_scan, 0, 0, W, 48);
    lv_obj_set_style_bg_color(instruction_bar, C_DARK, 0);
    lv_obj_set_style_bg_opa(instruction_bar, LV_OPA_70, 0);
    lv_obj_center(make_label(instruction_bar, "Hold your item steady", &lv_font_montserrat_20, C_WHITE));

    // Message shown until the first camera frame arrives.
    S.preview_status = make_label(S.scr_scan, "Starting camera...", &lv_font_montserrat_16, C_WHITE);
    lv_obj_set_style_bg_color(S.preview_status, C_DARK, 0);
    lv_obj_set_style_bg_opa(S.preview_status, LV_OPA_70, 0);
    lv_obj_set_style_pad_hor(S.preview_status, 12, 0);
    lv_obj_set_style_pad_ver(S.preview_status, 8, 0);
    lv_obj_set_style_radius(S.preview_status, 8, 0);
    lv_obj_align(S.preview_status, LV_ALIGN_BOTTOM_MID, 0, -16);

    lv_obj_align(S.preview_status, LV_ALIGN_CENTER, 0, 20);

    // Countdown badge displayed over the camera preview.
    S.countdown_badge = lv_obj_create(S.scr_scan);
    lv_obj_set_size(S.countdown_badge, 132, 132);
    lv_obj_center(S.countdown_badge);
    lv_obj_set_style_radius(S.countdown_badge, LV_RADIUS_CIRCLE, 0);
    lv_obj_set_style_bg_color(S.countdown_badge, C_DARK, 0);
    lv_obj_set_style_bg_opa(S.countdown_badge, LV_OPA_70, 0);
    lv_obj_set_style_border_color(S.countdown_badge, C_WHITE, 0);
    lv_obj_set_style_border_width(S.countdown_badge, 2, 0);
    lv_obj_set_style_pad_all(S.countdown_badge, 0, 0);
    lv_obj_remove_flag(S.countdown_badge, LV_OBJ_FLAG_SCROLLABLE);
    S.countdown_label = make_label(S.countdown_badge, "3", &lv_font_montserrat_48, C_WHITE);
    lv_obj_center(S.countdown_label);
    lv_obj_add_flag(S.countdown_badge, LV_OBJ_FLAG_HIDDEN);}

void build_analyzing() {                  // Screen 3
    S.scr_analyzing = new_screen(C_WHITE);
    make_header(S.scr_analyzing, "Checking your item...", C_GREEN);

    S.bar = lv_bar_create(S.scr_analyzing);
    lv_obj_set_size(S.bar, 300, 18);
    lv_obj_align(S.bar, LV_ALIGN_TOP_MID, 0, 130);
    lv_bar_set_range(S.bar, 0, 100);
    lv_obj_set_style_bg_color(S.bar, C_GREY, LV_PART_MAIN);
    lv_obj_set_style_bg_color(S.bar, C_GREEN, LV_PART_INDICATOR);

    lv_obj_align(make_label(S.scr_analyzing, "Usually under 5 seconds", &lv_font_montserrat_16, C_TEXT),
                 LV_ALIGN_TOP_MID, 0, 165);
}

void build_result() {                     // Screens 4, 5, 8 (same widgets, restyled)
    S.scr_result = new_screen(C_BLUE);

    S.res_title = make_label(S.scr_result, "RECYCLE", &lv_font_montserrat_48, C_WHITE);
    lv_obj_align(S.res_title, LV_ALIGN_TOP_MID, 0, 12);

    S.res_arrow = make_box(S.scr_result, 30, 92, 120, 80);
    lv_obj_add_event_cb(S.res_arrow, arrow_draw_cb, LV_EVENT_DRAW_MAIN, nullptr);

    S.res_hint = make_label(S.scr_result, "", &lv_font_montserrat_28, C_WHITE);
    lv_obj_set_width(S.res_hint, 200);
    lv_obj_set_style_text_align(S.res_hint, LV_TEXT_ALIGN_CENTER, 0);

    // Reminder for recyclable items with food or grease contamination.
    S.res_note = make_label(
        S.scr_result,
        "Food or grease? Put it in trash",
        &lv_font_montserrat_16,
        C_WHITE
    );

    lv_obj_set_width(S.res_note, 440);
    lv_obj_set_style_text_align(S.res_note, LV_TEXT_ALIGN_CENTER, 0);
    lv_obj_align(S.res_note, LV_ALIGN_TOP_MID, 0, 174);

    S.res_detected = make_label(S.scr_result, "", &lv_font_montserrat_16, lv_color_hex(0xD6E4F5));
    lv_obj_align(S.res_detected, LV_ALIGN_TOP_MID, 0, 196);

    S.result_metrics = make_label(S.scr_result, "", &lv_font_montserrat_16, lv_color_hex(0xD6E4F5));
    lv_obj_align(S.result_metrics, LV_ALIGN_TOP_MID, 0, 218);

    // Action buttons (hidden on the "corrected" version)
    S.res_buttons = make_box(S.scr_result, 30, 250, 420, 60);
    lv_obj_t* ok = make_button(S.res_buttons, "Looks right", 0, 0, 200, 60, C_WHITE, C_BLUE,
                               &lv_font_montserrat_20, 0, C_WHITE, on_looks_right, nullptr);
    S.res_ok_label = lv_obj_get_child(ok, 0);
    make_button(S.res_buttons, "That's wrong", 220, 0, 200, 60, C_PEACH, C_RUST,
                &lv_font_montserrat_20, 2, C_RUST, on_thats_wrong, nullptr);

    // "Thanks" banner (shown instead of the buttons on the corrected version)
    S.res_banner = make_box(S.scr_result, 30, 254, 420, 52);
    lv_obj_set_style_radius(S.res_banner, 14, 0);
    lv_obj_set_style_bg_color(S.res_banner, C_MINT, 0);
    lv_obj_set_style_bg_opa(S.res_banner, LV_OPA_COVER, 0);
    lv_obj_center(make_label(S.res_banner, "Thanks for your feedback!",
                             &lv_font_montserrat_16, C_GREEN));
    lv_obj_add_flag(S.res_banner, LV_OBJ_FLAG_HIDDEN);

    S.item[0] = '\0';
    apply_result(Bin::Recycle, false);
}

void build_pick() {                       // Screen 6
    S.scr_pick = new_screen(C_WHITE);
    make_header(S.scr_pick, "Which bin is correct?", C_RUST);

    make_button(S.scr_pick, "Recycle", 30, 86, 200, 110, C_BLUE, C_WHITE,
                &lv_font_montserrat_28, 0, C_BLUE, on_pick_bin, (void*)(intptr_t)Bin::Recycle);
    make_button(S.scr_pick, "Trash", 250, 86, 200, 110, C_DARK, C_WHITE,
                &lv_font_montserrat_28, 0, C_DARK, on_pick_bin, (void*)(intptr_t)Bin::Trash);
    make_button(S.scr_pick, "Cancel", (W - 170) / 2, 226, 170, 56, C_GREY, C_TEXT,
                &lv_font_montserrat_20, 2, lv_color_hex(0xBDB7AB), on_cancel, nullptr);
}

void build_reason() {                     // Screen 7
    S.scr_reason = new_screen(C_WHITE);
    make_header(S.scr_reason, "Why was it wrong? (optional)", C_RUST);

    struct Opt { const char* text; Reason r; int32_t x, y; };
    const Opt opts[] = {
        {"Wrong material", Reason::WrongMaterial, 30,  76},
        {"Greasy or dirty", Reason::GreasyOrDirty, 250, 76},
        {"Item not shown", Reason::ItemNotShown,  30,  146},
        {"Something else", Reason::SomethingElse, 250, 146},
    };
    for (const Opt& o : opts) {
        make_button(S.scr_reason, o.text, o.x, o.y, 200, 58, C_WHITE, C_RUST,
                    &lv_font_montserrat_20, 2, C_RUST, on_reason, (void*)(intptr_t)o.r);
    }
    make_button(S.scr_reason, "Skip", (W - 170) / 2, 230, 170, 56, C_GREY, C_TEXT,
                &lv_font_montserrat_20, 2, lv_color_hex(0xBDB7AB), on_reason, (void*)(intptr_t)Reason::None);
}

void build_material() {                   // Screen 9
    S.scr_material = new_screen(C_WHITE);

    make_header(
        S.scr_material,
        "What is the correct material?",
        C_RUST
    );

    struct MaterialOption {
        const char* label;   // text on the button
        const char* value;   // sent to the server; matches the classifier labels
        int32_t x;
        int32_t y;
    };

    // Same options and order as the demo (pc_firmware_ui_demo.py).
    const MaterialOption materials[] = {
        {"Aluminum Can",      "aluminum_can",       30,  68},
        {"Battery",           "battery",          250,  68},
        {"Cardboard",         "cardboard",         30, 116},
        {"Electronics",       "electronics",      250, 116},
        {"Glass",             "glass",             30, 164},
        {"Paper",             "paper",            250, 164},
        {"Plastic Container", "plastic_container", 30, 212},
        {"Trash",             "trash",            250, 212},
    };

    for (const MaterialOption& m : materials) {
        make_button(
            S.scr_material,
            m.label,
            m.x,
            m.y,
            200,
            42,
            C_WHITE,
            C_RUST,
            &lv_font_montserrat_16,
            2,
            C_RUST,
            on_pick_material,
            (void*)m.value
        );
    }

    make_button(
        S.scr_material,
        "Cancel",
        (W - 170) / 2,
        265,
        170,
        45,
        C_GREY,
        C_TEXT,
        &lv_font_montserrat_16,
        2,
        lv_color_hex(0xBDB7AB),
        on_material_cancel,
        nullptr
    );
}


void on_special_done(lv_event_t*) {
    show_idle();
    if (S.cb.on_next_scan_ready) S.cb.on_next_scan_ready();
}

// Screen 5b: special disposal. Matches the demo: rust background, what was
// detected, where to take it, the metrics, and the same review buttons as the
// result screen ("Looks right" / "That's wrong").
void build_special_disposal() {
    S.scr_special = new_screen(C_RUST);

    lv_obj_t* title = make_label(S.scr_special, "SPECIAL DISPOSAL",
                                 &lv_font_montserrat_28, C_WHITE);
    lv_obj_align(title, LV_ALIGN_TOP_MID, 0, 22);

    S.special_detected = make_label(S.scr_special, "Detected: Unknown item",
                                    &lv_font_montserrat_20, C_WHITE);
    lv_obj_align(S.special_detected, LV_ALIGN_TOP_MID, 0, 81);

    lv_obj_t* action = make_label(S.scr_special, "Use an approved collection point.",
                                  &lv_font_montserrat_20, C_WHITE);
    lv_obj_align(action, LV_ALIGN_TOP_MID, 0, 128);

    lv_obj_t* note = make_label(S.scr_special, "Do not place in recycling or trash.",
                                &lv_font_montserrat_16, C_WHITE);
    lv_obj_align(note, LV_ALIGN_TOP_MID, 0, 172);

    S.special_metrics = make_label(S.scr_special, "", &lv_font_montserrat_16, C_WHITE);
    lv_obj_align(S.special_metrics, LV_ALIGN_TOP_MID, 0, 214);

    S.special_buttons = make_box(S.scr_special, 30, 250, 420, 60);
    make_button(S.special_buttons, "Looks right", 0, 0, 200, 60, C_WHITE, C_RUST,
                &lv_font_montserrat_20, 0, C_WHITE, on_looks_right, nullptr);
    make_button(S.special_buttons, "That's wrong", 220, 0, 200, 60, C_PEACH, C_RUST,
                &lv_font_montserrat_20, 2, C_WHITE, on_thats_wrong, nullptr);

    // "Thanks" banner shown instead of the buttons after a correction.
    S.special_banner = make_box(S.scr_special, 30, 254, 420, 52);
    lv_obj_set_style_radius(S.special_banner, 14, 0);
    lv_obj_set_style_bg_color(S.special_banner, C_MINT, 0);
    lv_obj_set_style_bg_opa(S.special_banner, LV_OPA_COVER, 0);
    lv_obj_center(make_label(S.special_banner, "Thanks for your feedback!",
                             &lv_font_montserrat_16, C_GREEN));
    lv_obj_add_flag(S.special_banner, LV_OBJ_FLAG_HIDDEN);
}

void build_manual_review() {
    S.scr_review = new_screen(C_WHITE);

    make_header(S.scr_review, "PLEASE ASK FOR HELP", C_RUST);

    lv_obj_t* panel = make_box(S.scr_review, 40, 78, 400, 116);
    lv_obj_set_style_radius(panel, 16, 0);
    lv_obj_set_style_bg_color(panel, C_GREY, 0);
    lv_obj_set_style_bg_opa(panel, LV_OPA_COVER, 0);
    lv_obj_set_style_border_width(panel, 2, 0);
    lv_obj_set_style_border_color(panel, C_RUST, 0);

    lv_obj_t* message = make_label(panel, "We couldn't confidently\nidentify this item.", &lv_font_montserrat_28, C_RUST);
    lv_obj_center(message);

    lv_obj_t* detail = make_label(S.scr_review, "Please don't place it yet.\n", &lv_font_montserrat_16, C_TEXT);

    lv_obj_set_style_text_align(detail, LV_TEXT_ALIGN_CENTER, 0);
    lv_obj_align(detail, LV_ALIGN_TOP_MID, 0, 207);

    S.review_metrics = make_label(
        S.scr_review, "", &lv_font_montserrat_16, C_TEXT
    );

    lv_obj_align(S.review_metrics, LV_ALIGN_TOP_MID, 0, 238);

    make_button(S.scr_review, "Return to start", 140, 263, 200, 46, C_GREEN, C_WHITE,
        &lv_font_montserrat_20, 0, C_GREEN, on_special_done, nullptr);
}

void build_qr() {
    S.scr_qr = new_screen(C_WHITE);

    make_header(S.scr_qr, "SMART SORT DASHBOARD", C_GREEN);

    // Generate a Version 3 QR code containing the dashboard URL.
    const char* dashboard_url = "http://10.67.162.143:8501";

    qrcode_initText(
        &S.qr,
        S.qr_data,
        3,
        ECC_LOW,
        dashboard_url
    );

    // White QR-code background, including the quiet zone.
    constexpr int32_t QR_DISPLAY_SIZE = 185;

    lv_obj_t* qr_box = make_box(
        S.scr_qr,
        (W - QR_DISPLAY_SIZE) / 2,
        65,
        QR_DISPLAY_SIZE,
        QR_DISPLAY_SIZE
    );

    lv_obj_set_style_bg_color(qr_box, C_WHITE, 0);
    lv_obj_set_style_bg_opa(qr_box, LV_OPA_COVER, 0);

    lv_obj_add_event_cb(qr_box, qr_draw_cb, LV_EVENT_DRAW_MAIN, nullptr);

    lv_obj_align(
        make_label(
            S.scr_qr,
            "Scan to view Smart Sort data",
            &lv_font_montserrat_16,
            C_TEXT
        ),
        LV_ALIGN_TOP_MID,
        0,
        263
    );
}

void build_wifi_error() {
    S.scr_wifi_error = new_screen(C_WHITE);

    make_header(S.scr_wifi_error, "WI-FI CONNECTION LOST", C_RUST);

    // Main warning panel
    lv_obj_t* panel = make_box(S.scr_wifi_error, 40, 78, 400, 116);

    lv_obj_set_style_radius(panel, 16, 0);
    lv_obj_set_style_bg_color(panel, C_PEACH, 0);
    lv_obj_set_style_bg_opa(panel, LV_OPA_COVER, 0);
    lv_obj_set_style_border_width(panel, 2, 0);
    lv_obj_set_style_border_color(panel, C_RUST, 0);

    lv_obj_t* message = make_label(
        panel,
        "Unable to connect\nto the Wi-Fi.",
        &lv_font_montserrat_28,
        C_RUST
    );

    lv_obj_center(message);

    // Instructions
    lv_obj_t* detail = make_label(
        S.scr_wifi_error,
        "Please check that your WiFi is turned on\n"
        "and that Smart Sort is within range.",
        &lv_font_montserrat_16,
        C_TEXT
    );

    lv_obj_set_style_text_align(detail, LV_TEXT_ALIGN_CENTER, 0);
    lv_obj_align(detail, LV_ALIGN_TOP_MID, 0, 215);

    lv_obj_t* instruction = make_label(
        S.scr_wifi_error,
        "Restart the device after checking the connection.",
        &lv_font_montserrat_16,
        C_RUST
    );

    lv_obj_align(instruction, LV_ALIGN_TOP_MID, 0, 260);
}


}  // namespace

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------
void init(const Callbacks& cb) {
    S.cb = cb;
    build_idle();
    build_scan();
    build_analyzing();
    build_result();
    build_pick();
    build_reason();
    build_material();
    build_special_disposal();
    build_manual_review();
    build_qr();
    build_wifi_error();

    go(S.scr_idle, /*animate=*/false);
}

void show_idle() {
    stop_preview();
    cancel_timeout();
    go(S.scr_idle);
}

bool is_idle_visible() {
    return lv_screen_active() == S.scr_idle;
}

void show_scan_prompt() {
    cancel_timeout();
    go(S.scr_scan);
    start_preview();
}

void show_countdown(uint8_t seconds_remaining) {
    if (S.countdown_badge == nullptr) return;
    if (seconds_remaining == 0) {
        lv_obj_add_flag(S.countdown_badge, LV_OBJ_FLAG_HIDDEN);
        return;
    }

    char text[4];
    snprintf(text, sizeof(text), "%u", static_cast<unsigned int>(seconds_remaining));
    lv_label_set_text(S.countdown_label, text);
    lv_obj_remove_flag(S.countdown_badge, LV_OBJ_FLAG_HIDDEN);
}

void show_wifi_error() {
    stop_preview();
    cancel_timeout();
    go(S.scr_wifi_error, false);
}

bool capture_scan_image() {
    if (!camera::is_running() || S.preview_buffer == nullptr) {
        Serial.println("[Camera] ERROR: Camera or preview buffer unavailable.");
        return false;
    }

    uint16_t width = 0;
    uint16_t height = 0;

    if (!camera::capture_rgb565(
            S.preview_buffer,
            PREVIEW_BYTES,
            width,
            height)) {
        Serial.println("[Camera] ERROR: Image capture failed.");
        return false;
    }

    if (width != PREVIEW_W || height != PREVIEW_H) {
        Serial.println("[Camera] ERROR: Unexpected image dimensions.");
        return false;
    }

    // Keep the successfully captured frame in the preview buffer.
    lv_image_set_src(S.preview_image, &S.preview_dsc);
    lv_obj_invalidate(S.preview_image);

    Serial.println("[Camera] Final image captured successfully.");
    return true;
}

void show_analyzing() {
    stop_preview();
    arm_timeout(T_ANALYZE_MS, timeout_to_idle);

    // Fake-progress bar: eases to 90% over ~4.5 s; the real result replaces this screen.
    lv_anim_delete(S.bar, bar_anim_cb);
    lv_bar_set_value(S.bar, 0, LV_ANIM_OFF);
    lv_anim_t a;
    lv_anim_init(&a);
    lv_anim_set_var(&a, S.bar);
    lv_anim_set_exec_cb(&a, bar_anim_cb);
    lv_anim_set_values(&a, 0, 90);
    lv_anim_set_duration(&a, 4500);
    lv_anim_set_path_cb(&a, lv_anim_path_ease_out);
    lv_anim_start(&a);

    go(S.scr_analyzing);
}

void show_result(Bin bin, const char* item_name, float confidence, float latency_ms) {
    stop_preview();

    S.shown = bin;
    S.confidence = confidence;
    S.latency_ms = latency_ms;

    snprintf(S.item, sizeof S.item, "%s", item_name ? item_name : "Unknown item");

    apply_result(bin, /*corrected=*/false);
    arm_timeout(T_RESULT_MS, timeout_result_to_idle);
    go(S.scr_result);
}

void show_special_disposal(float confidence, float latency_ms) {
    stop_preview();
    cancel_timeout();

    S.shown = Bin::SpecialDisposal;
    S.confidence = confidence;
    S.latency_ms = latency_ms;

    // The API does not pass the detected label here; show the same placeholder
    // the result screen falls back to.
    snprintf(S.item, sizeof S.item, "%s", "Unknown item");

    apply_special(/*corrected=*/false);

    arm_timeout(T_RESULT_MS, timeout_result_to_idle);
    go(S.scr_special);
}

void show_manual_review(float confidence, float latency_ms) {
    stop_preview();
    cancel_timeout();

    S.confidence = confidence;
    S.latency_ms = latency_ms;

    set_metrics(S.review_metrics, confidence, latency_ms);

    arm_timeout(T_RESULT_MS, timeout_result_to_idle);
    go(S.scr_review);
}

}  // namespace ui
