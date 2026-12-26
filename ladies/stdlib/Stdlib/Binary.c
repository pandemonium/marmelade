// Companion implementation of Stdlib.Binary's ranged buffer operations.
#include "gc.h"

// raw_move_range / raw_copy_range : Buffer -> Int -> Int -> Result Int Bytes
FOREIGN_DECL(Value, Root_Stdlib_Binary_raw_move_range, Value, buf, int64_t, off, int64_t, n, {
    return buffer_move_range(buf, (size_t)off, (size_t)n);
})
FOREIGN_DECL(Value, Root_Stdlib_Binary_raw_copy_range, Value, buf, int64_t, off, int64_t, n, {
    return buffer_copy_range(buf, (size_t)off, (size_t)n);
})
