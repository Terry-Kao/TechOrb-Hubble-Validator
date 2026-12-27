/* Finite-value rejection must survive compiler optimization. */
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__ > 0) || defined(_M_FP_FAST)
#error "zone_export requires strict finite-value checks"
#endif

#include "zone_export.h"
#include <float.h>
#include <locale.h>
#include <math.h>
#include <string.h>

static int valid(struct zone_view v, enum zone_id id) {
    return v.id == id && v.data && v.rows >= 2 && v.stride >= 2 &&
           v.z_col < v.stride && v.xe_col < v.stride && v.z_col != v.xe_col &&
           v.elements / v.stride == v.rows && v.elements % v.stride == 0;
}

static double at(struct zone_view v, size_t row, size_t col) {
    return v.data[row * v.stride + col];
}

enum export_status export_pair(FILE *out, struct zone_view minus,
                               struct zone_view reference, struct zone_view plus) {
    if (!out || !valid(minus, RECO1) || !valid(reference, RECO2) ||
        !valid(plus, RECO3) || minus.rows != reference.rows ||
        plus.rows != reference.rows || minus.data == plus.data ||
        minus.data == reference.data || plus.data == reference.data ||
        strcmp(localeconv()->decimal_point, ".") != 0)
        return INVALID_TABLE;

    int direction = 0;
    double previous = 0;
    for (size_t i = 0; i < reference.rows; ++i) {
        double z = at(reference, i, reference.z_col);
        double a = at(minus, i, minus.xe_col);
        double b = at(plus, i, plus.xe_col);
        if (!isfinite(z) || z < 0 || at(minus, i, minus.z_col) != z ||
            at(plus, i, plus.z_col) != z || !isfinite(a) || !isfinite(b) ||
            a <= 0 || b <= 0)
            return INVALID_TABLE;
        if (i) {
            int step = (z > previous) - (z < previous);
            if (!step || (direction && direction != step)) return INVALID_TABLE;
            direction = step;
        }
        previous = z;
    }

    if (fprintf(out, "native_index,source,delta_ratio,z,xe\n") < 0)
        return WRITE_ERROR;
    for (size_t i = 0; i < reference.rows; ++i) {
        if (fprintf(out, "%zu,reco1,1/10,%.*g,%.*g\n", i,
                    DBL_DECIMAL_DIG, at(minus, i, minus.z_col),
                    DBL_DECIMAL_DIG, at(minus, i, minus.xe_col)) < 0 ||
            fprintf(out, "%zu,reco3,8/3,%.*g,%.*g\n", i,
                    DBL_DECIMAL_DIG, at(plus, i, plus.z_col),
                    DBL_DECIMAL_DIG, at(plus, i, plus.xe_col)) < 0)
            return WRITE_ERROR;
    }
    return fflush(out) || ferror(out) ? WRITE_ERROR : EXPORT_OK;
}
