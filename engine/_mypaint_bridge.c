#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <mypaint-tiled-surface.h>
#include <mypaint-brush.h>

#define TILE_SZ MYPAINT_TILE_SIZE
#define CHANNELS 4
#define TILE_PIXELS (TILE_SZ * TILE_SZ * CHANNELS)

typedef struct {
    MyPaintTiledSurface parent;
    int width;
    int height;
    int tiles_x;
    int tiles_y;
    uint16_t *tiles;       /* tiles_x * tiles_y * TILE_PIXELS */
    uint16_t *null_tile;   /* scratch tile for out-of-bounds requests */
} MpLayer;

static void on_tile_request_start(MyPaintTiledSurface *surface, MyPaintTileRequest *req) {
    MpLayer *layer = (MpLayer *)surface;
    if (req->tx >= 0 && req->tx < layer->tiles_x && req->ty >= 0 && req->ty < layer->tiles_y) {
        size_t idx = (size_t)(req->ty * layer->tiles_x + req->tx) * TILE_PIXELS;
        req->buffer = layer->tiles + idx;
    } else {
        if (req->readonly) {
            memset(layer->null_tile, 0, TILE_PIXELS * sizeof(uint16_t));
        }
        req->buffer = layer->null_tile;
    }
}

static void on_tile_request_end(MyPaintTiledSurface *surface, MyPaintTileRequest *req) {
    (void)surface;
    (void)req;
}

MpLayer *mp_layer_create(int width, int height) {
    MpLayer *layer = (MpLayer *)calloc(1, sizeof(MpLayer));
    layer->width = width;
    layer->height = height;
    layer->tiles_x = (width + TILE_SZ - 1) / TILE_SZ;
    layer->tiles_y = (height + TILE_SZ - 1) / TILE_SZ;
    layer->tiles = (uint16_t *)calloc((size_t)layer->tiles_x * layer->tiles_y * TILE_PIXELS, sizeof(uint16_t));
    layer->null_tile = (uint16_t *)calloc(TILE_PIXELS, sizeof(uint16_t));
    mypaint_tiled_surface_init(&layer->parent, on_tile_request_start, on_tile_request_end);
    return layer;
}

void mp_layer_destroy(MpLayer *layer) {
    if (!layer) return;
    mypaint_tiled_surface_destroy(&layer->parent);
    free(layer->tiles);
    free(layer->null_tile);
    free(layer);
}

void mp_layer_clear(MpLayer *layer) {
    if (!layer) return;
    memset(layer->tiles, 0, (size_t)layer->tiles_x * layer->tiles_y * TILE_PIXELS * sizeof(uint16_t));
}

void mp_layer_fill_rgba(MpLayer *layer, uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
    if (!layer) return;
    float af = a / 255.0f;
    uint16_t pa = (uint16_t)roundf(af * 32768.0f);
    uint16_t pr = (uint16_t)roundf((r / 255.0f) * af * 32768.0f);
    uint16_t pg = (uint16_t)roundf((g / 255.0f) * af * 32768.0f);
    uint16_t pb = (uint16_t)roundf((b / 255.0f) * af * 32768.0f);
    size_t total = (size_t)layer->tiles_x * layer->tiles_y * TILE_SZ * TILE_SZ;
    for (size_t i = 0; i < total; i++) {
        size_t o = i * 4;
        layer->tiles[o + 0] = pr;
        layer->tiles[o + 1] = pg;
        layer->tiles[o + 2] = pb;
        layer->tiles[o + 3] = pa;
    }
}

void mp_layer_to_rgba8(MpLayer *layer, uint8_t *out) {
    int w = layer->width;
    int h = layer->height;
    for (int y = 0; y < h; y++) {
        int ty = y / TILE_SZ;
        int ly = y % TILE_SZ;
        for (int x = 0; x < w; x++) {
            int tx = x / TILE_SZ;
            int lx = x % TILE_SZ;
            size_t t_idx = ((size_t)(ty * layer->tiles_x + tx) * TILE_SZ * TILE_SZ + (size_t)(ly * TILE_SZ + lx)) * 4;
            uint16_t pr = layer->tiles[t_idx + 0];
            uint16_t pg = layer->tiles[t_idx + 1];
            uint16_t pb = layer->tiles[t_idx + 2];
            uint16_t pa = layer->tiles[t_idx + 3];
            size_t o_idx = ((size_t)y * w + x) * 4;
            if (pa == 0) {
                out[o_idx + 0] = 0;
                out[o_idx + 1] = 0;
                out[o_idx + 2] = 0;
                out[o_idx + 3] = 0;
            } else {
                float a_f = (float)pa / 32768.0f;
                if (a_f > 1.0f) a_f = 1.0f;
                int r = (int)roundf(((float)pr / (float)pa) * 255.0f);
                int g = (int)roundf(((float)pg / (float)pa) * 255.0f);
                int b = (int)roundf(((float)pb / (float)pa) * 255.0f);
                int a = (int)roundf(a_f * 255.0f);
                out[o_idx + 0] = (uint8_t)(r < 0 ? 0 : (r > 255 ? 255 : r));
                out[o_idx + 1] = (uint8_t)(g < 0 ? 0 : (g > 255 ? 255 : g));
                out[o_idx + 2] = (uint8_t)(b < 0 ? 0 : (b > 255 ? 255 : b));
                out[o_idx + 3] = (uint8_t)(a < 0 ? 0 : (a > 255 ? 255 : a));
            }
        }
    }
}

void mp_layer_from_rgba8(MpLayer *layer, const uint8_t *inp) {
    int w = layer->width;
    int h = layer->height;
    for (int y = 0; y < h; y++) {
        int ty = y / TILE_SZ;
        int ly = y % TILE_SZ;
        for (int x = 0; x < w; x++) {
            int tx = x / TILE_SZ;
            int lx = x % TILE_SZ;
            size_t t_idx = ((size_t)(ty * layer->tiles_x + tx) * TILE_SZ * TILE_SZ + (size_t)(ly * TILE_SZ + lx)) * 4;
            size_t i_idx = ((size_t)y * w + x) * 4;
            float af = inp[i_idx + 3] / 255.0f;
            layer->tiles[t_idx + 0] = (uint16_t)roundf((inp[i_idx + 0] / 255.0f) * af * 32768.0f);
            layer->tiles[t_idx + 1] = (uint16_t)roundf((inp[i_idx + 1] / 255.0f) * af * 32768.0f);
            layer->tiles[t_idx + 2] = (uint16_t)roundf((inp[i_idx + 2] / 255.0f) * af * 32768.0f);
            layer->tiles[t_idx + 3] = (uint16_t)roundf(af * 32768.0f);
        }
    }
}

void mp_stroke_points(
    MpLayer *layer,
    MyPaintBrush *brush,
    const float *points, /* N * 6: x_px, y_px, pressure, dtime, xtilt, ytilt */
    int n_points
) {
    if (!layer || !brush || n_points <= 0) return;
    MyPaintSurface *surf = (MyPaintSurface *)&layer->parent;
    mypaint_brush_reset(brush);
    mypaint_brush_new_stroke(brush);
    mypaint_surface_begin_atomic(surf);
    /* Move to start point with zero pressure so no stray line connects from (0,0) or prior stroke */
    mypaint_brush_stroke_to(brush, surf, points[0], points[1], 0.0f, points[4], points[5], 0.5);
    for (int i = 0; i < n_points; i++) {
        float x = points[i * 6 + 0];
        float y = points[i * 6 + 1];
        float p = points[i * 6 + 2];
        double dt = (double)points[i * 6 + 3];
        float xt = points[i * 6 + 4];
        float yt = points[i * 6 + 5];
        mypaint_brush_stroke_to(brush, surf, x, y, p, xt, yt, dt);
    }
    MyPaintRectangle roi;
    mypaint_surface_end_atomic(surf, &roi);
}
