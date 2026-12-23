// Firmware for the board lm3s6965evb: a parser of commands on the serial port, with
// planted mistakes. docs/snapshots.md captures and fuzzes it.
#include <stdint.h>
#define UART ((volatile uint32_t *)0x4000C000)
#define DATA UART[0]
#define FLAGS UART[6]

static uint8_t table[8];
static volatile uint32_t ticks;
extern uint32_t stack_top[];

static uint8_t get(void) { while (FLAGS & 0x10) {} return DATA; }
static void put(char c) { while (FLAGS & 0x20) {} DATA = c; }
static void print(const char *text) { while (*text) put(*text++); }

__attribute__((noinline)) static void fail(void) { print("error\n"); for (;;) __asm__("wfi"); }

__attribute__((noinline)) static uint32_t command(uint8_t *packet, uint32_t size) {
    uint8_t local[16];
    uint32_t sum = 0;
    __asm__ volatile("cpsid i");
    ticks++;
    __asm__ volatile("cpsie i");
    switch (packet[0]) {
    case 's':
        // The index comes from the packet
        for (uint32_t i = 1; i + 1 < size; i += 2) ((volatile uint8_t *)table)[packet[i] * 0x1000] = packet[i + 1];
        return 1;
    case 'c':
        // The length may exceed the buffer
        for (uint32_t i = 0; i < size; i++) ((volatile uint8_t *)local)[i] = packet[i];
        for (uint32_t i = 0; i < 16; i++) sum += local[i];
        return sum;
    case 'd':
        if (size > 3 && packet[1] == 'i' && packet[2] == 'v') return 1000 / (packet[3] - 7);
        return 0;
    case 'x':
        if (size > 4 && packet[1] == 'y' && packet[2] == 'z' && packet[3] == 'z' && packet[4] == 'y') fail();
        return 0;
    }
    return 0;
}

__attribute__((noinline)) void serve(void) {
    static uint8_t packet[64];
    uint32_t size = get();
    if (size > sizeof packet) { print("too long\n"); return; }
    for (uint32_t i = 0; i < size; i++) packet[i] = get();
    if (size) print(command(packet, size) ? "yes\n" : "no\n");
}

void reset(void) {
    extern uint32_t data_from[], data_start[], data_end[], bss_end[];
    for (uint32_t *to = data_start, *from = data_from; to < data_end;) *to++ = *from++;
    for (uint32_t *to = data_end; to < bss_end;) *to++ = 0;
    print("ready\n");
    for (;;) serve();
}

__attribute__((naked)) void fault(void) { __asm__("b ."); }
__attribute__((section(".vectors"), used)) static void *const vectors[16] = { stack_top, reset, fault, fault, fault, fault, fault };
