// Harness for libtiff. gamozo's target had a function `fuzz_one` with the data and
// its size as the first arguments. It read them through a C++ stream. This one uses
// callbacks in C, because not every cross compiler here comes with C++.
//
//   tiff < file
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <tiffio.h>

#define LONGEST (1 << 16)

struct file { const unsigned char *data; toff_t size, at; };

static tmsize_t read_file(thandle_t handle, void *to, tmsize_t size) {
    struct file *file = handle;
    if (size < 0 || file->at >= file->size) return 0;
    if ((toff_t)size > file->size - file->at) size = file->size - file->at;
    memcpy(to, file->data + file->at, size);
    file->at += size;
    return size;
}

static tmsize_t write_file(thandle_t handle, void *from, tmsize_t size) {
    (void)handle, (void)from, (void)size;
    return -1;
}

static toff_t seek_file(thandle_t handle, toff_t offset, int whence) {
    struct file *file = handle;
    if (whence == SEEK_CUR) offset += file->at;
    if (whence == SEEK_END) offset += file->size;
    return file->at = offset;
}

static int close_file(thandle_t handle) { (void)handle; return 0; }

static toff_t size_file(thandle_t handle) { return ((struct file *)handle)->size; }

// NightCrawler takes its snapshot at the first instruction of this function
__attribute__((noinline)) void fuzz_one(const void *data, size_t size) {
    struct file file = { data, size, 0 };
    TIFF *tiff = TIFFClientOpen("memory", "r", &file, read_file, write_file, seek_file, close_file, size_file, NULL, NULL);
    if (!tiff) return;
    do {
        uint32 width = 0, height = 0;
        TIFFGetField(tiff, TIFFTAG_IMAGEWIDTH, &width);
        TIFFGetField(tiff, TIFFTAG_IMAGELENGTH, &height);
        // Large images only cost time
        if ((uint64)width * height > 1 << 16) continue;
        uint32 *image = _TIFFmalloc((tmsize_t)width * height * 4);
        if (image) {
            TIFFReadRGBAImage(tiff, width, height, image, 0);
            _TIFFfree(image);
        }
    } while (TIFFReadDirectory(tiff));
    TIFFClose(tiff);
}

int main(void) {
    void *data = malloc(LONGEST);
    size_t size = fread(data, 1, LONGEST, stdin);
    TIFFSetErrorHandler(NULL);
    TIFFSetWarningHandler(NULL);
    fuzz_one(data, size);
    return 0;
}
