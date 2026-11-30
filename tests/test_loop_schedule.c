/* loop_schedule: Inkling 2 Mini's 48 applications, single pass, the 1..5 passes of the varloop
 * variant, and invalid shapes. */
#include "loop_schedule.h"
#include <stdio.h>
#include <string.h>

static int failures;
#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); failures++; } } while (0)

static void unique_slots(const LoopStep *s, size_t n) {
    unsigned char seen[1024] = {0};
    for (size_t i = 0; i < n; i++) {
        CHECK(s[i].slot < n && !seen[s[i].slot]);
        if (s[i].slot < sizeof seen) seen[s[i].slot] = 1;
    }
}

int main(void) {
    LoopStep s[512];
    /* Inkling 2 Mini: 24 layers, block 6..18 three times */
    size_t n = loop_schedule(24, 6, 18, 3, s, 512);
    CHECK(n == 48);
    unique_slots(s, n);
    CHECK(s[0].layer == 0 && s[0].slot == 0 && !s[0].in_loop);
    CHECK(s[6].layer == 6 && s[6].pass == 0 && s[6].slot == 6 && s[6].in_loop && !s[6].first_of_pass);
    CHECK(s[17].layer == 17 && s[17].pass == 0 && s[17].slot == 17);
    CHECK(s[18].layer == 6 && s[18].pass == 1 && s[18].slot == 24 && s[18].first_of_pass);
    CHECK(s[29].layer == 17 && s[29].pass == 1 && s[29].slot == 35 && !s[29].first_of_pass);
    CHECK(s[30].layer == 6 && s[30].pass == 2 && s[30].slot == 36 && s[30].first_of_pass);
    CHECK(s[41].layer == 17 && s[41].slot == 47);
    CHECK(s[42].layer == 18 && s[42].pass == 0 && s[42].slot == 18 && !s[42].in_loop);
    CHECK(s[47].layer == 23 && s[47].slot == 23);
    /* one pass: the identity */
    n = loop_schedule(24, 6, 18, 1, s, 512);
    CHECK(n == 24);
    for (size_t i = 0; i < n; i++) CHECK(s[i].layer == i && s[i].slot == i && s[i].pass == 0 && !s[i].first_of_pass);
    /* varloop: 1..5 passes */
    for (uint32_t p = 1; p <= 5; p++) {
        n = loop_schedule(24, 6, 18, p, s, 512);
        CHECK(n == 24 + (p - 1) * 12);
        unique_slots(s, n);
    }
    /* the whole stack looped */
    n = loop_schedule(4, 0, 4, 2, s, 512);
    CHECK(n == 8 && s[4].layer == 0 && s[4].slot == 4 && s[4].first_of_pass);
    /* a count only, no table */
    CHECK(loop_schedule(24, 6, 18, 3, NULL, 0) == 48);
    /* too small a buffer: count returned, nothing written past cap */
    memset(s, 0xAB, sizeof s);
    CHECK(loop_schedule(24, 6, 18, 3, s, 10) == 48);
    CHECK(s[10].layer == 0xABAB);
    /* invalid shapes */
    CHECK(loop_schedule(24, 18, 6, 3, s, 512) == 0);
    CHECK(loop_schedule(24, 6, 6, 3, s, 512) == 0);
    CHECK(loop_schedule(24, 6, 25, 3, s, 512) == 0);
    CHECK(loop_schedule(24, 6, 18, 0, s, 512) == 0);
    CHECK(loop_schedule(60000, 0, 60000, 3, s, 512) == 0);
    if (failures) { fprintf(stderr, "%d failure(s)\n", failures); return 1; }
    printf("test_loop_schedule: ok\n");
    return 0;
}
