
#include "app/demo_flow.h"
#include "ui/ui.h"
#include "sensors/camera.h"

#include <Arduino.h>
#include <WiFi.h>
#include <HTTPClient.h>
#include <WiFiClient.h>
#include <cJSON.h>

#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include <freertos/queue.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ---------------------------------------------------------------------------
// Classifier configuration
// ---------------------------------------------------------------------------

static const char* CLASSIFIER_URL =
    "http://10.67.162.143:8001/classify";

static const char* MULTIPART_BOUNDARY =
    "----SmartSortBoundary7MA4YWxkTrZu0gW";

static constexpr uint32_t MIN_CLASSIFY_INTERVAL_MS = 3000;

// ---------------------------------------------------------------------------
// Flow state
// ---------------------------------------------------------------------------

static lv_timer_t* pending_flow_timer = nullptr;
static lv_timer_t* result_poll_timer = nullptr;
static lv_timer_t* image_upload_poll_timer = nullptr;

static QueueHandle_t classifier_result_queue = nullptr;
static QueueHandle_t image_upload_result_queue = nullptr;

static volatile bool classifier_busy = false;
static volatile bool flow_active = false;

static uint32_t flow_generation = 0;
static uint32_t last_classifier_start_ms = 0;
static bool classifier_started_once = false;
static uint8_t countdown_remaining = 0;
static bool scan_start_pending = false;

static bool classifier_cooldown_active() {
    return classifier_started_once &&
        millis() - last_classifier_start_ms < MIN_CLASSIFY_INTERVAL_MS;
}

// ---------------------------------------------------------------------------
// Data passed between tasks
// ---------------------------------------------------------------------------

struct ClassificationResult {
    uint32_t generation;
    bool success;

    char classification[32];
    char material[48];
    char image_path[256];

    float confidence;
    float latency_ms;
};

struct ImageUploadResult {
    uint32_t generation;
    bool success;
    char image_path[256];
};

struct ClassificationRequest {
    uint32_t generation;
    uint8_t* jpeg_data;
    size_t jpeg_size;
};

struct ImageUploadRequest {
    uint32_t generation;
    uint8_t* jpeg_data;
    size_t jpeg_size;
};

struct ReviewSaveRequest {
    char original_category[16];
    char category[16];
    char feedback_reason[64];
    char material[48];
    char changed_material[48];
    char image_path[256];

    float confidence;
    float latency_ms;

    bool feedback_provided;
    bool has_reason;
};

static ClassificationResult last_reviewed_result = {};
static bool has_reviewed_result = false;

// Tracks whether the current image upload has finished.
static bool image_upload_completed = false;
static char completed_image_path[256] = {};

// Holds feedback until the image path is available.
static ReviewSaveRequest* pending_review_save_request = nullptr;

// ---------------------------------------------------------------------------
// Timer helper
// ---------------------------------------------------------------------------

static void after(uint32_t ms, lv_timer_cb_t fn) {
    if (pending_flow_timer != nullptr) {
        lv_timer_delete(pending_flow_timer);
    }

    pending_flow_timer = lv_timer_create(fn, ms, nullptr);
    lv_timer_set_repeat_count(pending_flow_timer, 1);
}

// ---------------------------------------------------------------------------
// JSON parsing
// ---------------------------------------------------------------------------

static bool parse_classifier_response(
    const String& response,
    ClassificationResult& result
) {
    cJSON* root = cJSON_Parse(response.c_str());

    if (root == nullptr) {
        Serial.println("[API] ERROR: Invalid JSON response.");
        return false;
    }

    cJSON* classification =
        cJSON_GetObjectItemCaseSensitive(root, "classification");

    cJSON* material =
        cJSON_GetObjectItemCaseSensitive(root, "material");

    cJSON* confidence =
        cJSON_GetObjectItemCaseSensitive(root, "confidence");

    cJSON* latency =
        cJSON_GetObjectItemCaseSensitive(root, "latency_ms");

    bool valid =
        cJSON_IsString(classification) &&
        cJSON_IsString(material) &&
        cJSON_IsNumber(confidence) &&
        cJSON_IsNumber(latency);

    if (valid) {
        snprintf(
            result.classification,
            sizeof(result.classification),
            "%s",
            classification->valuestring
        );

        snprintf(
            result.material,
            sizeof(result.material),
            "%s",
            material->valuestring
        );

        result.confidence =
            static_cast<float>(confidence->valuedouble);

        result.latency_ms =
            static_cast<float>(latency->valuedouble);
    }

    cJSON_Delete(root);

    return valid;
}

// ---------------------------------------------------------------------------
// Classifier HTTP request
// ---------------------------------------------------------------------------
static bool write_all(
    WiFiClient& client,
    const uint8_t* data,
    size_t length
) {
    size_t sent = 0;

    while (sent < length) {
        size_t written = client.write(data + sent, length - sent);

        if (written == 0) {
            if (!client.connected()) {
                return false;
            }

            delay(1);
            continue;
        }

        sent += written;
    }

    return true;
}

static bool classify_image(
    uint8_t* jpeg_data,
    size_t jpeg_size,
    ClassificationResult& result
) {
    if (WiFi.status() != WL_CONNECTED) {
        Serial.println("[API] ERROR: WiFi is disconnected.");
        return false;
    }

    WiFiClient client;
    client.setTimeout(15000);

    constexpr uint16_t CLASSIFIER_PORT = 8001;

    IPAddress classifier_ip(10, 67, 162, 143);

    Serial.println("[API] Connecting to classifier...");

    if (!client.connect(classifier_ip, CLASSIFIER_PORT)) {
        Serial.println("[API] ERROR: Could not connect to classifier.");
        return false;
    }

    char multipart_header[256];

    int header_length = snprintf(
        multipart_header,
        sizeof(multipart_header),
        "--%s\r\n"
        "Content-Disposition: form-data; name=\"file\"; filename=\"capture.jpg\"\r\n"
        "Content-Type: image/jpeg\r\n\r\n",
        MULTIPART_BOUNDARY
    );

    char multipart_footer[96];

    int footer_length = snprintf(
        multipart_footer,
        sizeof(multipart_footer),
        "\r\n--%s--\r\n",
        MULTIPART_BOUNDARY
    );

    if (header_length <= 0 ||
        footer_length <= 0 ||
        static_cast<size_t>(header_length) >= sizeof(multipart_header) ||
        static_cast<size_t>(footer_length) >= sizeof(multipart_footer)) {

        Serial.println("[API] ERROR: Multipart formatting failed.");
        client.stop();
        return false;
    }

    size_t total_size =
        static_cast<size_t>(header_length) +
        jpeg_size +
        static_cast<size_t>(footer_length);

    char request_headers[512];

    int request_length = snprintf(
        request_headers,
        sizeof(request_headers),
        "POST /classify HTTP/1.1\r\n"
        "Host: 10.67.162.143:8001\r\n"
        "Content-Type: multipart/form-data; boundary=%s\r\n"
        "Content-Length: %u\r\n"
        "Connection: close\r\n"
        "\r\n",
        MULTIPART_BOUNDARY,
        static_cast<unsigned int>(total_size)
    );

    if (request_length <= 0 ||
        static_cast<size_t>(request_length) >= sizeof(request_headers)) {

        Serial.println("[API] ERROR: HTTP header formatting failed.");
        client.stop();
        return false;
    }

    Serial.printf(
        "[API] Streaming JPEG to classifier: %u bytes\n",
        static_cast<unsigned int>(jpeg_size)
    );

    uint32_t request_started_ms = millis();

    // Send HTTP headers.
    bool sent_headers = write_all(
        client,
        reinterpret_cast<const uint8_t*>(request_headers),
        static_cast<size_t>(request_length)
    );

    // Send multipart header.
    bool sent_multipart_header = sent_headers && write_all(
        client,
        reinterpret_cast<const uint8_t*>(multipart_header),
        static_cast<size_t>(header_length)
    );

    // Send the original JPEG buffer directly.
    bool sent_image = sent_multipart_header && write_all(
        client,
        jpeg_data,
        jpeg_size
    );

    // Finish the multipart request.
    bool sent_footer = sent_image && write_all(
        client,
        reinterpret_cast<const uint8_t*>(multipart_footer),
        static_cast<size_t>(footer_length)
    );

    uint32_t upload_elapsed_ms = millis() - request_started_ms;

    if (!sent_footer) {
        Serial.println("[API] ERROR: Failed while sending image.");
        client.stop();
        return false;
    }

    Serial.printf(
        "[TIMING] JPEG upload completed: %lu ms\n",
        static_cast<unsigned long>(upload_elapsed_ms)
    );

    // Read the HTTP response status.
    String status_line = client.readStringUntil('\n');
    status_line.trim();

    int status_code = 0;

    if (sscanf(
            status_line.c_str(),
            "HTTP/%*s %d",
            &status_code
        ) != 1) {

        Serial.println("[API] ERROR: Invalid HTTP response status.");
        Serial.println(status_line);
        client.stop();
        return false;
    }

    // Read response headers.
    int content_length = -1;

    while (client.connected() || client.available()) {
        String line = client.readStringUntil('\n');
        line.trim();

        if (line.length() == 0) {
            break;
        }

        if (line.startsWith("Content-Length:") ||
            line.startsWith("content-length:")) {

            content_length = line.substring(
                line.indexOf(':') + 1
            ).toInt();
        }
    }

    // Read the response body.
    String response;

    if (content_length >= 0) {
        response.reserve(content_length);

        while (response.length() < content_length) {
            if (!client.connected() && !client.available()) {
                break;
            }

            while (client.available() &&
                   response.length() < content_length) {

                response += static_cast<char>(client.read());
            }

            delay(1);
        }
    } else {
        response = client.readString();
    }

    uint32_t request_elapsed_ms = millis() - request_started_ms;

    Serial.printf(
        "[TIMING] Total classification request: %lu ms\n",
        static_cast<unsigned long>(request_elapsed_ms)
    );

    client.stop();

    bool success = false;

    if (status_code == HTTP_CODE_OK) {
        Serial.println("[API] Classifier response:");
        Serial.println(response);

        success = parse_classifier_response(response, result);

        if (success) {
            result.latency_ms =
                static_cast<float>(request_elapsed_ms);
        }
    } else {
        Serial.printf(
            "[API] HTTP request failed. Status: %d\n",
            status_code
        );

        Serial.println(response);
    }

    return success;
}

// ---------------------------------------------------------------------------
// Image upload HTTP request
// ---------------------------------------------------------------------------

static bool upload_image(
    uint8_t* jpeg_data,
    size_t jpeg_size,
    char* image_path,
    size_t image_path_size
) {
    if (WiFi.status() != WL_CONNECTED) {
        Serial.println("[IMAGE] ERROR: WiFi is disconnected.");
        return false;
    }

    WiFiClient client;
    HTTPClient http;

    const char* IMAGE_URL =
        "http://10.67.162.143:8000/api/image";

    http.setConnectTimeout(5000);
    http.setTimeout(15000);

    Serial.println("[IMAGE] Connecting to database server...");

    if (!http.begin(client, IMAGE_URL)) {
        Serial.println("[IMAGE] ERROR: Could not initialize HTTP.");
        return false;
    }

    http.addHeader("Content-Type", "image/jpeg");
    http.addHeader("Connection", "close");

    Serial.printf(
        "[IMAGE] Uploading JPEG: %u bytes\n",
        static_cast<unsigned int>(jpeg_size)
    );

    int status_code = http.POST(jpeg_data, jpeg_size);

    bool success = false;

    if (status_code == HTTP_CODE_CREATED) {
        String response = http.getString();

        Serial.println("[IMAGE] Server response:");
        Serial.println(response);

        int key_position = response.indexOf("\"image_path\"");

        if (key_position >= 0) {
            int colon_position = response.indexOf(':', key_position);
            int start_quote = response.indexOf('"', colon_position + 1);
            int end_quote = response.indexOf('"', start_quote + 1);

            if (start_quote >= 0 && end_quote > start_quote) {
                String path = response.substring(
                    start_quote + 1,
                    end_quote
                );

                if (path.length() > 0 &&
                    path.length() < image_path_size) {

                    strlcpy(
                        image_path,
                        path.c_str(),
                        image_path_size
                    );

                    success = true;

                    Serial.printf(
                        "[IMAGE] Stored image path: %s\n",
                        image_path
                    );
                }
            }
        }

        if (!success) {
            Serial.println("[IMAGE] ERROR: Could not read image_path.");
        }
    } else {
        Serial.printf(
            "[IMAGE] Upload failed. HTTP status: %d\n",
            status_code
        );

        if (status_code < 0) {
            Serial.println(http.errorToString(status_code));
        }
    }

    http.end();

    return success;
}

// ---------------------------------------------------------------------------
// Background image-upload task
// ---------------------------------------------------------------------------

static void image_upload_task(void* parameter) {
    ImageUploadRequest* request =
        static_cast<ImageUploadRequest*>(parameter);

    ImageUploadResult result = {};

    result.generation = request->generation;

    Serial.println("[IMAGE] Background upload task started.");

    result.success = upload_image(
        request->jpeg_data,
        request->jpeg_size,
        result.image_path,
        sizeof(result.image_path)
    );

    if (!result.success) {
        Serial.println(
            "[IMAGE] WARNING: Image upload failed. "
            "Classification is still available."
        );
    }

    if (image_upload_result_queue != nullptr) {
        xQueueOverwrite(image_upload_result_queue, &result);
    }

    // This task owns the JPEG after it is handed off by classifier_task.
    free(request->jpeg_data);
    free(request);

    Serial.println("[IMAGE] Background upload task finished.");

    // Keep the existing scan lock until the upload is complete.
    // This does NOT control the analyzing screen.
    classifier_busy = false;

    vTaskDelete(nullptr);
}

// ---------------------------------------------------------------------------
// Background classifier task
// ---------------------------------------------------------------------------

static void classifier_task(void* parameter) {
    ClassificationRequest* request =
        static_cast<ClassificationRequest*>(parameter);

    ClassificationResult result = {};

    result.generation = request->generation;

    Serial.println("[API] Classification task started.");

    uint32_t classification_started_ms = millis();

    result.success = classify_image(
        request->jpeg_data,
        request->jpeg_size,
        result
    );

    Serial.printf(
        "[TIMING] Classification response received after %lu ms\n",
        static_cast<unsigned long>(
            millis() - classification_started_ms
        )
    );

    // IMPORTANT:
    // Send the classification result immediately.
    // Do not perform the image upload in this task.
    if (classifier_result_queue != nullptr) {
        xQueueOverwrite(classifier_result_queue, &result);

        Serial.printf(
            "[TIMING] Classification result queued at %lu ms\n",
            static_cast<unsigned long>(millis())
        );
    }

    if (result.success) {
        // Transfer JPEG ownership to the separate upload task.
        ImageUploadRequest* upload_request =
            static_cast<ImageUploadRequest*>(
                malloc(sizeof(ImageUploadRequest))
            );

        if (upload_request != nullptr) {
            upload_request->generation = request->generation;
            upload_request->jpeg_data = request->jpeg_data;
            upload_request->jpeg_size = request->jpeg_size;

            // The upload task now owns the JPEG.
            request->jpeg_data = nullptr;

            BaseType_t task_created = xTaskCreate(
                image_upload_task,
                "ImageUploadTask",
                8192,
                upload_request,
                0,
                nullptr
            );

            if (task_created != pdPASS) {
                Serial.println(
                    "[IMAGE] ERROR: Could not create upload task."
                );

                free(upload_request->jpeg_data);
                free(upload_request);

                ImageUploadResult failed_result = {};
                failed_result.generation = request->generation;
                failed_result.success = false;

                if (image_upload_result_queue != nullptr) {
                    xQueueOverwrite(
                        image_upload_result_queue,
                        &failed_result
                    );
                }

                classifier_busy = false;
            } else {
                Serial.println(
                    "[IMAGE] Image upload handed to background task."
                );
            }
        } else {
            Serial.println(
                "[IMAGE] ERROR: Could not allocate upload request."
            );

            free(request->jpeg_data);
            request->jpeg_data = nullptr;

            ImageUploadResult failed_result = {};
            failed_result.generation = request->generation;
            failed_result.success = false;

            if (image_upload_result_queue != nullptr) {
                xQueueOverwrite(
                    image_upload_result_queue,
                    &failed_result
                );
            }

            classifier_busy = false;
        }
    } else {
        // No image upload is needed after a failed classification.
        free(request->jpeg_data);
        request->jpeg_data = nullptr;

        classifier_busy = false;
    }

    if (result.success) {
        Serial.printf(
            "[API] Classification: %s | Material: %s | Confidence: %.4f | Latency: %.1f ms\n",
            result.classification,
            result.material,
            result.confidence,
            result.latency_ms
        );
    }

    // The JPEG is either owned by the upload task or has been freed.
    free(request);

    Serial.println("[API] Classifier task finished.");

    vTaskDelete(nullptr);
}

// ---------------------------------------------------------------------------
// Start background classification
// ---------------------------------------------------------------------------

static void start_classifier(uint8_t* jpeg_data, size_t jpeg_size) {
    if (classifier_busy) {
        Serial.println("[API] ERROR: A classification is already running.");

        free(jpeg_data);
        ui::show_manual_review();
        return;
    }

    if (classifier_cooldown_active()) {
        Serial.println("[API] Request suppressed by the minimum interval.");

        free(jpeg_data);
        flow_active = false;
        ui::show_manual_review();
        return;
    }

    ClassificationRequest* request =
        static_cast<ClassificationRequest*>(
            malloc(sizeof(ClassificationRequest))
        );

    if (request == nullptr) {
        Serial.println("[API] ERROR: Could not allocate request.");

        free(jpeg_data);
        flow_active = false;
        ui::show_manual_review();
        return;
    }

    request->generation = flow_generation;
    request->jpeg_data = jpeg_data;
    request->jpeg_size = jpeg_size;

    classifier_busy = true;
    last_classifier_start_ms = millis();
    classifier_started_once = true;

    BaseType_t task_created = xTaskCreate(
        classifier_task,
        "ClassifierTask",
        12288,
        request,
        1,
        nullptr
    );

    if (task_created != pdPASS) {
        Serial.println("[API] ERROR: Could not create classifier task.");

        classifier_busy = false;

        free(request->jpeg_data);
        free(request);

        flow_active = false;
        ui::show_manual_review();
    }
}

// ---------------------------------------------------------------------------
// Main-loop classification result handling
// ---------------------------------------------------------------------------

static void poll_classifier_result(lv_timer_t*) {
    if (classifier_result_queue == nullptr) {
        return;
    }

    ClassificationResult result = {};

    if (xQueueReceive(
            classifier_result_queue,
            &result,
            0
        ) != pdTRUE) {
        return;
    }

    if (!flow_active || result.generation != flow_generation) {
        Serial.println("[API] Ignoring an outdated classification result.");
        return;
    }

    // The analyzing screen ends here, as soon as the response is processed.
    flow_active = false;

    Serial.printf(
        "[TIMING] UI processing classification result at %lu ms\n",
        static_cast<unsigned long>(millis())
    );

    if (!result.success) {
        Serial.println(
            "[API] Classification failed. Requesting manual review."
        );

        ui::show_manual_review();
        return;
    }

    last_reviewed_result = result;
    has_reviewed_result = true;

    if (strcmp(result.classification, "recycling") == 0) {
        ui::show_result(
            ui::Bin::Recycle,
            result.material,
            result.confidence,
            result.latency_ms
        );
    }
    else if (strcmp(result.classification, "landfill") == 0) {
        ui::show_result(
            ui::Bin::Trash,
            result.material,
            result.confidence,
            result.latency_ms
        );
    }
    else if (strcmp(result.classification, "special_disposal") == 0) {
        ui::show_special_disposal(
            result.confidence,
            result.latency_ms
        );
    }
    else if (strcmp(result.classification, "manual_review") == 0) {
        ui::show_manual_review(
            result.confidence,
            result.latency_ms
        );
    }
    else {
        Serial.println("[API] ERROR: Unknown classification.");
        ui::show_manual_review();
    }
}

// ---------------------------------------------------------------------------
// Scan flow
// ---------------------------------------------------------------------------

static void step_analyze(lv_timer_t* timer) {
    if (pending_flow_timer == timer) {
        pending_flow_timer = nullptr;
    }

    if (!flow_active) {
        return;
    }

    Serial.println("[Camera] Capturing final image...");

    uint8_t* jpeg_data = nullptr;
    size_t jpeg_size = 0;

    if (!camera::capture_jpeg(&jpeg_data, jpeg_size)) {
        Serial.println("[Camera] ERROR: JPEG capture failed.");

        ui::show_manual_review();
        flow_active = false;
        return;
    }

    Serial.printf(
        "[Camera] JPEG ready: %u bytes\n",
        static_cast<unsigned int>(jpeg_size)
    );

    // The analyzing screen is displayed while waiting for classification.
    ui::show_analyzing();

    start_classifier(jpeg_data, jpeg_size);
}

static void countdown_tick(lv_timer_t* timer) {
    if (pending_flow_timer == timer) {
        pending_flow_timer = nullptr;
    }

    if (!flow_active) {
        return;
    }

    if (countdown_remaining > 1) {
        --countdown_remaining;
        ui::show_countdown(countdown_remaining);
        after(1000, countdown_tick);
        return;
    }

    countdown_remaining = 0;
    ui::show_countdown(0);
    step_analyze(nullptr);
}

static void on_idle_tapped();

static void resume_scan_after_cooldown(lv_timer_t* timer) {
    if (pending_flow_timer == timer) {
        pending_flow_timer = nullptr;
    }

    scan_start_pending = false;
    on_idle_tapped();
}

static void on_idle_tapped() {
    if (classifier_busy) {
        Serial.println("[API] Previous classification/upload is still running.");
        return;
    }

    if ((has_reviewed_result ||
         pending_review_save_request != nullptr) &&
        !image_upload_completed) {

        Serial.println("[IMAGE] Previous image upload is still finishing.");
        return;
    }

    if (flow_active) {
        Serial.println("[Flow] Scan already active; ignoring repeated trigger.");
        return;
    }

    if (scan_start_pending) {
        Serial.println("[Flow] Scan start is already queued.");
        return;
    }

    if (classifier_cooldown_active()) {
        const uint32_t elapsed =
            millis() - last_classifier_start_ms;

        const uint32_t wait_ms =
            MIN_CLASSIFY_INTERVAL_MS - elapsed;

        Serial.println("[API] Scan queued until the request cooldown ends.");

        scan_start_pending = true;
        after(wait_ms, resume_scan_after_cooldown);
        return;
    }

    flow_generation++;
    has_reviewed_result = false;

    image_upload_completed = false;
    completed_image_path[0] = '\0';

    flow_active = true;

    Serial.println("[Flow] Starting new scan.");

    ui::show_scan_prompt();

    countdown_remaining = 3;
    ui::show_countdown(countdown_remaining);

    after(1000, countdown_tick);
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

void demo_flow_start_scan() {
    on_idle_tapped();
}

void demo_flow_cancel() {
    flow_generation++;
    flow_active = false;
    countdown_remaining = 0;
    scan_start_pending = false;

    if (pending_flow_timer != nullptr) {
        lv_timer_delete(pending_flow_timer);
        pending_flow_timer = nullptr;
    }

    Serial.println("[Flow] Scan cancelled.");
}

// ---------------------------------------------------------------------------
// Feedback helpers
// ---------------------------------------------------------------------------

static const char* bin_to_category(ui::Bin bin) {
    return bin == ui::Bin::Recycle ? "recycling" : "trash";
}

static const char* reason_to_text(ui::Reason reason) {
    switch (reason) {
        case ui::Reason::WrongMaterial:
            return "Wrong material";

        case ui::Reason::GreasyOrDirty:
            return "Greasy or dirty";

        case ui::Reason::ItemNotShown:
            return "Item not shown";

        case ui::Reason::SomethingElse:
            return "Something else";

        case ui::Reason::None:
        default:
            return nullptr;
    }
}

// ---------------------------------------------------------------------------
// Save transaction task
// ---------------------------------------------------------------------------

static void save_review_task(void* parameter) {
    ReviewSaveRequest* request =
        static_cast<ReviewSaveRequest*>(parameter);

    if (WiFi.status() != WL_CONNECTED) {
        Serial.println("[Database] ERROR: WiFi is disconnected.");

        free(request);
        vTaskDelete(nullptr);
        return;
    }

    cJSON* root = cJSON_CreateObject();

    cJSON_AddStringToObject(
        root, "original_category", request->original_category
    );

    cJSON_AddStringToObject(
        root, "category", request->category
    );

    cJSON_AddStringToObject(
        root, "material", request->material
    );

    if (request->changed_material[0] != '\0') {
        cJSON_AddStringToObject(
            root,
            "changed_material",
            request->changed_material
        );
    } else {
        cJSON_AddNullToObject(root, "changed_material");
    }

    cJSON_AddNumberToObject(
        root, "confidence", request->confidence
    );

    cJSON_AddNumberToObject(
        root, "latency_ms", request->latency_ms
    );

    cJSON_AddBoolToObject(
        root, "feedback_provided", request->feedback_provided
    );

    if (request->has_reason) {
        cJSON_AddStringToObject(
            root, "feedback_reason", request->feedback_reason
        );
    } else {
        cJSON_AddNullToObject(root, "feedback_reason");
    }

    if (request->image_path[0] != '\0') {
        cJSON_AddStringToObject(
            root, "image_path", request->image_path
        );
    } else {
        cJSON_AddNullToObject(root, "image_path");
    }

    char* json = cJSON_PrintUnformatted(root);

    cJSON_Delete(root);

    if (json == nullptr) {
        Serial.println("[Database] ERROR: Could not create JSON.");

        free(request);
        vTaskDelete(nullptr);
        return;
    }

    WiFiClient client;
    HTTPClient http;

    http.setConnectTimeout(5000);
    http.setTimeout(10000);

    const char* url =
        "http://10.67.162.143:8000/api/transactions/finalize";

    if (!http.begin(client, url)) {
        Serial.println("[Database] ERROR: Could not initialize HTTP.");

        free(json);
        free(request);
        vTaskDelete(nullptr);
        return;
    }

    http.addHeader("Content-Type", "application/json");
    http.addHeader("Connection", "close");

    Serial.println("[Database] Saving transaction...");

    int status_code = http.POST(
        reinterpret_cast<uint8_t*>(json),
        strlen(json)
    );

    if (status_code == HTTP_CODE_CREATED) {
        String response = http.getString();

        Serial.println("[Database] Transaction saved:");
        Serial.println(response);
    } else {
        Serial.printf(
            "[Database] ERROR: Request failed. Status: %d\n",
            status_code
        );

        if (status_code < 0) {
            Serial.println(http.errorToString(status_code));
        } else {
            Serial.println(http.getString());
        }
    }

    http.end();

    free(json);
    free(request);

    vTaskDelete(nullptr);
}

static void start_review_save(ReviewSaveRequest* request) {
    BaseType_t task_created = xTaskCreate(
        save_review_task,
        "SaveReviewTask",
        8192,
        request,
        1,
        nullptr
    );

    if (task_created != pdPASS) {
        Serial.println("[Database] ERROR: Could not create save task.");
        free(request);
    }
}

// ---------------------------------------------------------------------------
// Image-upload result handling
// ---------------------------------------------------------------------------

static void poll_image_upload_result(lv_timer_t*) {
    if (image_upload_result_queue == nullptr) {
        return;
    }

    ImageUploadResult image_result = {};

    if (xQueueReceive(
            image_upload_result_queue,
            &image_result,
            0
        ) != pdTRUE) {
        return;
    }

    if (image_result.generation != flow_generation) {
        Serial.println("[IMAGE] Ignoring an outdated upload result.");
        return;
    }

    image_upload_completed = true;

    if (image_result.success) {
        snprintf(
            completed_image_path,
            sizeof(completed_image_path),
            "%s",
            image_result.image_path
        );

        Serial.printf(
            "[IMAGE] Upload completed. Path: %s\n",
            completed_image_path
        );
    } else {
        completed_image_path[0] = '\0';

        Serial.println(
            "[IMAGE] Upload finished without an image path."
        );
    }

    if (pending_review_save_request != nullptr) {
        ReviewSaveRequest* request =
            pending_review_save_request;

        pending_review_save_request = nullptr;

        snprintf(
            request->image_path,
            sizeof(request->image_path),
            "%s",
            completed_image_path
        );

        start_review_save(request);
    }
}

// ---------------------------------------------------------------------------
// User feedback handling
// ---------------------------------------------------------------------------

static void on_feedback(const ui::Feedback& f) {
    printf(
        "[feedback] item=\"%s\" shown=%s correct=%s reason=%d\n",
        f.item,
        f.shown == ui::Bin::Recycle ? "recycle" : "trash",
        f.correct == ui::Bin::Recycle ? "recycle" : "trash",
        static_cast<int>(f.reason)
    );

    if (!has_reviewed_result) {
        Serial.println(
            "[Database] ERROR: No classification result available."
        );

        return;
    }

    ReviewSaveRequest* request =
        static_cast<ReviewSaveRequest*>(
            malloc(sizeof(ReviewSaveRequest))
        );

    if (request == nullptr) {
        Serial.println("[Database] ERROR: Could not allocate request.");
        return;
    }

    memset(request, 0, sizeof(ReviewSaveRequest));

    snprintf(
        request->original_category,
        sizeof(request->original_category),
        "%s",
        bin_to_category(f.shown)
    );

    snprintf(
        request->category,
        sizeof(request->category),
        "%s",
        bin_to_category(f.correct)
    );

    snprintf(
        request->material,
        sizeof(request->material),
        "%s",
        last_reviewed_result.material
    );

    if (f.changed_material != nullptr) {
        snprintf(
            request->changed_material,
            sizeof(request->changed_material),
            "%s",
            f.changed_material
        );
    }

    if (image_upload_completed) {
        snprintf(
            request->image_path,
            sizeof(request->image_path),
            "%s",
            completed_image_path
        );
    }

    const char* reason = reason_to_text(f.reason);

    request->has_reason = reason != nullptr;

    if (request->has_reason) {
        snprintf(
            request->feedback_reason,
            sizeof(request->feedback_reason),
            "%s",
            reason
        );
    }

    request->confidence = last_reviewed_result.confidence;
    request->latency_ms = last_reviewed_result.latency_ms;

    request->feedback_provided =
        f.shown != f.correct || request->has_reason;

    // Prevent this same classification from being saved twice.
    has_reviewed_result = false;

    if (image_upload_completed) {
        start_review_save(request);
    } else {
        pending_review_save_request = request;

        Serial.println(
            "[Database] Waiting for image upload before saving transaction."
        );
    }
}

// ---------------------------------------------------------------------------
// Initialization
// ---------------------------------------------------------------------------

void demo_flow_init(void (*on_next_scan_ready)()) {
    classifier_result_queue = xQueueCreate(
        1,
        sizeof(ClassificationResult)
    );

    image_upload_result_queue = xQueueCreate(
        1,
        sizeof(ImageUploadResult)
    );

    if (classifier_result_queue == nullptr) {
        Serial.println("[API] ERROR: Could not create result queue.");
    }

    if (image_upload_result_queue == nullptr) {
        Serial.println("[IMAGE] ERROR: Could not create upload result queue.");
    }

    // Check for classifier responses frequently.
    result_poll_timer = lv_timer_create(
        poll_classifier_result,
        10,
        nullptr
    );

    image_upload_poll_timer = lv_timer_create(
        poll_image_upload_result,
        100,
        nullptr
    );

    if (image_upload_poll_timer == nullptr) {
        Serial.println("[IMAGE] ERROR: Could not create upload polling timer.");
    }

    ui::Callbacks cb;

    cb.on_idle_tapped = on_idle_tapped;
    cb.on_next_scan_ready = on_next_scan_ready;
    cb.on_feedback = on_feedback;

    ui::init(cb);

    Serial.println("[Flow] Real classifier integration initialized.");
}

// ---------------------------------------------------------------------------
// Flow status
// ---------------------------------------------------------------------------

bool demo_flow_is_busy() {
    return flow_active ||
           classifier_busy ||
           has_reviewed_result ||
           pending_review_save_request != nullptr ||
           scan_start_pending;
}
