// Minimal Arduino stand-in for compiling and simulating the sketch on a PC
#pragma once
#include <cstdint>
#include <deque>
#include <vector>
typedef uint8_t byte;
#define HIGH 1
#define LOW 0
#define INPUT 0
#define INPUT_PULLUP 2
#define A0 14
#define A1 15
#define A2 16
extern unsigned long long now_us;
int digitalRead(int pin);
int port_d();
int port_b();
#define PIND ((byte)port_d())
#define PINB ((byte)port_b())
inline void pinMode(int, int) {}
inline unsigned long millis() { return (unsigned long)(now_us / 1000); }
struct SerialStub {
    std::deque<byte> in;
    std::vector<byte> out;
    void begin(long) {}
    int available() { return (int)in.size(); }
    int read() { byte b = in.front(); in.pop_front(); return b; }
    void write(byte b) { out.push_back(b); now_us += 260; }  // 10 bits at 38400 baud
};
extern SerialStub Serial;
