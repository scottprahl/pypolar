// Compile gaertner-controller.ino on a PC and run it against a simulated L116A.
//
// The simulated instrument turns the analyzer once per second, finishes an A/D
// conversion every 5 degrees, raises the 0-degree marker once per revolution and
// presents inverted 12-bit readings on pins 2-13.  The checks cover good
// revolutions requested at many times, stale bytes from the host, and each error
// status (missing or extra conversions, rotation stopping, no 0-degree marker).
// Run it with `make firmware-test`, which builds both the digitalRead() and the
// direct port-read versions of read_raw_bits().  Setting DUMP_SEQ=n prints the
// frame sent in reply to sequence byte n and the readings it should contain.
#include "Arduino.h"
#include <cstdio>
#include <cstdlib>
#include "../gaertner-controller/gaertner-controller.ino"

unsigned long long now_us = 0;
SerialStub Serial;

// instrument model
const long long T = 1000000;   // one revolution per second
const long long W_DONE = 200;  // A/D-done stays low this long
const long long W_ZERO = 300;  // 0° marker stays high this long
bool rotating = true;          // false: no 0° marker and no conversions
long long stop_after = -1;     // stop everything at this time (if >= 0)
int missing_k = -1, extra_k = -1, fault_rev = -1;

int value(long long n, int k) { return (int)((1000 + 37 * k + 11 * n) % 4096); }
long long sample_time(long long n, int k) { return n * T + (k + 0.5) * T / 72; }
bool alive(long long t) { return rotating && (stop_after < 0 || t < stop_after); }

// returns (revolution, index) of the latest finished conversion at time t
void latest(long long t, long long &n, int &k) {
    n = t / T; k = (int)((double)(t - n * T) * 72.0 / T - 0.5);
    if (t - n * T < T / 144) { n -= 1; k = 71; }
}

int done_level(long long t) {
    if (!alive(t)) return HIGH;
    long long n = t / T;
    for (long long m = n - 1; m <= n; m++) {
        for (int k = 0; k < 72; k++) {
            if (m == fault_rev && k == missing_k) continue;
            long long s = sample_time(m, k);
            if (t >= s && t < s + W_DONE) return LOW;
        }
        if (m == fault_rev && extra_k >= 0) {
            long long s = sample_time(m, extra_k) + T / 288;
            if (t >= s && t < s + W_DONE) return LOW;
        }
    }
    return HIGH;
}

int zero_level(long long t) { return (alive(t) && t % T < W_ZERO) ? HIGH : LOW; }

int raw_bits(long long t) { long long n; int k; latest(t, n, k); return 4095 - value(n, k); }

int pin_level(int pin, long long t) {
    if (pin == A0) return done_level(t);
    if (pin == A2) return zero_level(t);
    if (pin >= 2 && pin <= 13) return (raw_bits(t) >> (11 - (pin - 2))) & 1;
    return LOW;
}

int digitalRead(int pin) { int v = pin_level(pin, (long long)now_us); now_us += 4; return v; }
int port_d() { int v = 0; for (int p = 2; p <= 7; p++) v |= pin_level(p, now_us) << p; now_us += 1; return v; }
int port_b() { int v = 0; for (int p = 8; p <= 13; p++) v |= pin_level(p, now_us) << (p - 8); now_us += 1; return v; }

int failures = 0;
#define CHECK(c, ...) do { if (!(c)) { printf("FAIL: " __VA_ARGS__); printf("\n"); failures++; } } while (0)

// send one request at time t0 and return the frame
std::vector<byte> request(long long t0, byte seq, unsigned long long *elapsed) {
    now_us = t0;
    Serial.out.clear();
    Serial.in.push_back((byte)(seq ^ 0x55));  // a stale byte that must be discarded
    Serial.in.push_back(seq);
    loop();
    *elapsed = now_us - t0;
    return Serial.out;
}

int check_frame(const std::vector<byte> &f, byte seq) {
    CHECK(f.size() == 148, "frame size %zu", f.size());
    if (f.size() != 148) return -1;
    byte sum = 0;
    for (int i = 1; i < 147; i++) sum += f[i];
    CHECK(f[0] == 0xA5, "start byte");
    CHECK(f[1] == seq, "sequence %d != %d", f[1], seq);
    CHECK(f[147] == sum, "checksum");
    return f[2];
}

int main() {
    setup();
    unsigned long long dt;
    if (getenv("DUMP_SEQ")) {
        byte seq = (byte)atoi(getenv("DUMP_SEQ"));
        auto f = request(7 * T + 4321, seq, &dt);
        for (byte b : f) printf("%02x", b);
        printf("\n");
        for (int k = 0; k < 72; k++) printf("%d ", value(8, k));
        printf("\n");
        return 0;
    }
    // good revolutions at many request times
    for (int r = 0; r < 40; r++) {
        long long t0 = 5 * T + r * (T / 37) + 123;
        byte seq = (byte)(r + 1);
        auto f = request(t0, seq, &dt);
        int status = check_frame(f, seq);
        CHECK(status == 0, "status %d at r=%d", status, r);
        long long n = t0 / T + 1;  // first revolution starting after the request
        int bad = 0;
        for (int k = 0; k < 72; k++) bad += ((f[3 + 2 * k] << 8) | f[4 + 2 * k]) != value(n, k);
        CHECK(bad == 0, "%d wrong readings at r=%d", bad, r); 
        CHECK(dt < 2.1 * T, "reply took %llu us", dt);
        CHECK(Serial.in.empty(), "input not drained");
    }
    // faults
    fault_rev = 21; missing_k = 30;
    CHECK(check_frame(request(20 * T + 5000, 7, &dt), 7) == 3, "missing conversion -> too few");
    missing_k = -1; extra_k = 40;
    CHECK(check_frame(request(20 * T + 5000, 8, &dt), 8) == 4, "extra conversion -> too many");
    extra_k = -1; fault_rev = -1;
    stop_after = 31 * T + T / 2;
    CHECK(check_frame(request(30 * T + 5000, 9, &dt), 9) == 2, "stopped mid revolution -> A/D stopped");
    stop_after = -1; rotating = false;
    auto f = request(40 * T, 10, &dt);
    CHECK(check_frame(f, 10) == 1, "not rotating -> no zero marker");
    CHECK(dt >= 2000000 && dt < 2100000, "no-marker timeout %llu us", dt);
    int nonzero = 0;
    for (int i = 3; i < 147; i++) nonzero += f[i] != 0;
    CHECK(nonzero == 0, "error frame carries data");
    printf("%s (USE_DIRECT_PORT_READ=%d): %d failures\n", failures ? "FAILED" : "passed", USE_DIRECT_PORT_READ, failures);
    return failures != 0;
}
