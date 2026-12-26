// Companion implementation of Stdlib.Files.
#include "gc.h"
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ----------------------------------------------------------- Mmap (mapped file)
// raw_mmap_open : Text -> Result Int Raw_Mmap  (Text is an OBJ_SLICE, no NUL -> copy the path)
FOREIGN_DECL(Value, Root_Stdlib_Files_raw_mmap_open, Value, s, {
    char path[4096];
    if (!text_to_cstr(s, path, sizeof path)) return result_fault(VInt(-1));
    return mmap_open(path);
})
FOREIGN_DECL(Value, Root_Stdlib_Files_raw_mmap_close, Value, m, {
    mmap_close(m);
    return VUnit();
})
// raw_mmap_read : Raw_Mmap -> Int -> Int -> Result Int Bytes  (copies out)
FOREIGN_DECL(Value, Root_Stdlib_Files_raw_mmap_read, Value, m, int64_t, off, int64_t, n, {
    return mmap_read(m, (size_t)off, (size_t)n);
})
// raw_mmap_slice : Raw_Mmap -> Int -> Int -> Result Int Bytes  (zero-copy view)
FOREIGN_DECL(Value, Root_Stdlib_Files_raw_mmap_slice, Value, m, int64_t, off, int64_t, n, {
    return mmap_slice(m, (size_t)off, (size_t)n);
})
FOREIGN_DECL(int64_t, Root_Stdlib_Files_raw_mmap_len, Value, m, { return mmap_len(m); })
FOREIGN_DECL(int64_t, Root_Stdlib_Files_raw_mmap_get_u8, Value, m, int64_t, i, {
    return mmap_get_u8(m, i);
})
FOREIGN_DECL(Bool, Root_Stdlib_Files_raw_mmap_closed, Value, m, { return mmap_is_closed(m); })
// raw_write_file : Bytes -> Text -> Int  (0 on success, else errno)
FOREIGN_DECL(int64_t, Root_Stdlib_Files_raw_write_file, Value, s, Value, p, {
    char path[4096];
    if (!text_to_cstr(p, path, sizeof path)) return -1;
    return slice_write_file(s, path);
})

// Native builds can link this companion even when Stdlib.Files is absent.
// When present, the compiler's strong definitions supply the constructor values.
#define FILE_FAULT_SYMBOL(name) Root_Stdlib_Files_##name
#define FILE_FAULT_FALLBACK(name) __attribute__((weak)) Value FILE_FAULT_SYMBOL(name) = {0}
FILE_FAULT_FALLBACK(Invalid_Path);
FILE_FAULT_FALLBACK(Path_Too_Long);
FILE_FAULT_FALLBACK(No_Such_File_Or_Directory);
FILE_FAULT_FALLBACK(Permission_Denied);
FILE_FAULT_FALLBACK(Not_A_Directory);
FILE_FAULT_FALLBACK(Is_A_Directory);
FILE_FAULT_FALLBACK(Invalid_UTF8);
FILE_FAULT_FALLBACK(Open_Failed);
FILE_FAULT_FALLBACK(Read_Failed);
FILE_FAULT_FALLBACK(Close_Failed);
#undef FILE_FAULT_FALLBACK

static Value file_fault(Value fault) {
    if (fault.w == 0) {
        fputs("Stdlib.Files: missing generated Fault constructor\n", stderr);
        abort();
    }
    return result_fault(fault);
}

static Value fault_from_errno(int error, Value fallback) {
    switch (error) {
        case ENOENT:       return FILE_FAULT_SYMBOL(No_Such_File_Or_Directory);
        case EACCES:
        case EPERM:        return FILE_FAULT_SYMBOL(Permission_Denied);
        case ENOTDIR:      return FILE_FAULT_SYMBOL(Not_A_Directory);
        case EISDIR:       return FILE_FAULT_SYMBOL(Is_A_Directory);
        case ENAMETOOLONG: return FILE_FAULT_SYMBOL(Path_Too_Long);
        default:           return fallback;
    }
}

FOREIGN_DECL(Value, Root_Stdlib_Files_raw_read_file_contents_to_text, Value, p, {
    char path[4096];
    if (!text_to_cstr(p, path, sizeof path)) return file_fault(FILE_FAULT_SYMBOL(Path_Too_Long));
    if (memchr(path, '\0', slice_len(p))) return file_fault(FILE_FAULT_SYMBOL(Invalid_Path));

    enter_blocking_call();
    errno = 0;
    FILE *file = fopen(path, "rb");
    int open_error = errno;
    leave_blocking_call();
    if (!file) return file_fault(fault_from_errno(open_error, FILE_FAULT_SYMBOL(Open_Failed)));

    uint8_t chunk[8192];
    Value buffer = mk_buffer(sizeof chunk);
    bool read_failed = false;
    int read_error = 0;
    for (;;) {
        enter_blocking_call();
        errno = 0;
        size_t count = fread(chunk, 1, sizeof chunk, file);
        read_error = errno;
        leave_blocking_call();
        if (ferror(file)) {
            read_failed = true;
            break;
        }
        buffer_put_bytes(buffer, chunk, count);
        if (feof(file)) break;
    }

    enter_blocking_call();
    int close_status = fclose(file);
    leave_blocking_call();
    if (read_failed) return file_fault(fault_from_errno(read_error, FILE_FAULT_SYMBOL(Read_Failed)));
    if (close_status != 0) return file_fault(FILE_FAULT_SYMBOL(Close_Failed));

    // Text and Bytes share a slice representation. Validate before returning it as Text.
    Value contents = buffer_move(buffer);
    if (!utf8_slice_is_valid(contents)) return file_fault(FILE_FAULT_SYMBOL(Invalid_UTF8));
    return result_return(contents);
})
#undef FILE_FAULT_SYMBOL
