#ifndef ZONE_EXPORT_H
#define ZONE_EXPORT_H
#include <stdio.h>

/* Standalone synthetic experiment. No solver entry point. */
enum zone_id { RECO1 = 1, RECO2 = 2, RECO3 = 3 };
struct zone_view {
    enum zone_id id;
    const double *data;
    size_t elements, rows, stride, z_col, xe_col;
};
enum export_status { EXPORT_OK, INVALID_TABLE, WRITE_ERROR };
/* Caller owns a fresh, non-aliased stream and all input storage.
   Discard the entire stream on any failure, including a later close error. */
enum export_status export_pair(FILE *out, struct zone_view minus,
                               struct zone_view reference, struct zone_view plus);
#endif
