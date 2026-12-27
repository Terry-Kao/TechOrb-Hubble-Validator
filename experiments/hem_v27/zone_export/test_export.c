#include "zone_export.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "check failed at %d\n", __LINE__); exit(1); } } while (0)
static double a[] = {4,.7,8, 3,.6,8, 2,.5,8};
static double b[] = {4,1, 3,1, 2,1};
static double c[] = {.2,4, .3,3, .4,2};
static const struct zone_view lo = {RECO1,a,9,3,3,0,1};
static const struct zone_view mid = {RECO2,b,6,3,2,0,1};
static const struct zone_view hi = {RECO3,c,6,3,2,1,0};

static void reject(struct zone_view x, struct zone_view y, struct zone_view z) {
    FILE *f = tmpfile();
    CHECK(f && export_pair(f,x,y,z) == INVALID_TABLE && ftell(f) == 0);
    CHECK(fclose(f)==0);
}
int main(void) {
    double aa[9], bb[6], cc[6];
    memcpy(aa,a,sizeof a); memcpy(bb,b,sizeof b); memcpy(cc,c,sizeof c);
    struct zone_view v = lo;
    reject(hi,mid,lo);
    v.data = NULL; reject(v,mid,hi);
    v = lo; v.stride = 0; reject(v,mid,hi);
    v = lo; v.rows = SIZE_MAX; reject(v,mid,hi);
    v = lo; v.elements--; reject(v,mid,hi);
    v = lo; v.xe_col = 0; reject(v,mid,hi);
    v = lo; v.z_col = 3; reject(v,mid,hi);
    v = lo; v.rows = 2; v.elements = 6; reject(v,mid,hi);
    v = lo; v.data = b; reject(v,mid,hi);
    c[1] = 5; reject(lo,mid,hi); c[1] = 4;
    a[1] = NAN; reject(lo,mid,hi); a[1] = .7;
    c[4] = 0; reject(lo,mid,hi); c[4] = .4;
    a[6] = b[4] = c[5] = 3; reject(lo,mid,hi);
    a[6] = b[4] = c[5] = 5; reject(lo,mid,hi);
    a[6] = b[4] = c[5] = INFINITY; reject(lo,mid,hi);
    a[6] = b[4] = c[5] = 2;
    CHECK(export_pair(NULL,lo,mid,hi) == INVALID_TABLE);
#ifdef __linux__
    FILE *full = fopen("/dev/full", "wb");
    CHECK(full);
    CHECK(export_pair(full,lo,mid,hi) == WRITE_ERROR);
    fclose(full);
#endif
    FILE *f = tmpfile();
    CHECK(f);
    a[0] = b[0] = c[1] = 2; a[6] = b[4] = c[5] = 4;
    CHECK(export_pair(f,lo,mid,hi) == EXPORT_OK && ftell(f)>0);
    CHECK(fclose(f)==0);
    a[0] = b[0] = c[1] = 4; a[6] = b[4] = c[5] = 2;
    CHECK(export_pair(stdout,lo,mid,hi) == EXPORT_OK);
    CHECK(!memcmp(aa,a,sizeof a) && !memcmp(bb,b,sizeof b) && !memcmp(cc,c,sizeof c));
    return 0;
}
