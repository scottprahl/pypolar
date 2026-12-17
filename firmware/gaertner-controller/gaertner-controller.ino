/*
 * Arduino controller for the Gaertner L116A ellipsometer
 *
 * The L116A digitizes the detector signal with an internal 12-bit A/D converter
 * every 5° of analyzer rotation, 72 readings per revolution.  This sketch reads
 * those readings and sends one revolution to the host computer on request.  It
 * is driven by pypolar/gaertner.py.
 *
 * Protocol (version 5; versions 1-4 sent 144 bytes with no frame and are not
 * compatible with pypolar 1.3 or later)
 *
 *   The host sends one byte, a sequence number.  The Arduino discards any other
 *   pending bytes, waits for the analyzer to pass 0°, records the next 72
 *   readings, checks that the analyzer reaches 0° again before a 73rd reading,
 *   and replies with a 148-byte frame:
 *
 *     byte 0        0xA5 start marker
 *     byte 1        the sequence byte received from the host
 *     byte 2        status (see Status below; 0 means the data are good)
 *     bytes 3-146   72 readings for analyzer angles 0°, 5°, ..., 355°,
 *                   each high byte first (all zero unless the status is 0)
 *     byte 147      checksum: sum of bytes 1-146 modulo 256
 *
 *   Because a revolution is only recorded after the request arrives, the data
 *   never predate the request.  A reply takes at most about two revolutions.
 *
 * Wiring (Arduino Uno or Nano)
 *
 *   pins 2-13   the 12 A/D bits, pin 2 is the most significant bit.  The L116A
 *               outputs are inverted, so the reading is 4095 minus the raw value.
 *               On an Uno, pin 13 also drives the on-board LED; check that this
 *               bit reads reliably.
 *   A0          A/D conversion finished (falling edge)
 *   A1          start button on the controller box (not used by this sketch)
 *   A2          analyzer at 0° (rising edge)
 *
 * The first reading is taken at the first A/D conversion that finishes after
 * the 0° marker rises.  Whether that conversion belongs to 0° or to 5° depends
 * on the instrument's timing, so confirm it once with a known sample.
 *
 * Scott Prahl
 * version 5, December 2026
 */

const int N_POSITIONS = 72;                        // readings per analyzer revolution
const int BITS_IN_A2D = 12;                        // L116A has a 12-bit A/D converter
const int MAX_READING = (1 << BITS_IN_A2D) - 1;    // 4095
const int PIN_BIT_ZERO = 2;                        // pins 2-13 hold the A/D bits
const int PIN_A2D_DONE = A0;                       // falls when an A/D conversion finishes
const int PIN_ANALYZER_AT_ZERO = A2;               // rises when the analyzer passes 0°
const int INPUT_MODE = INPUT;                      // INPUT_PULLUP if the outputs are open collector

const long BAUD_RATE = 38400;                      // must match BAUD_RATE in gaertner.py
const unsigned long REVOLUTION_TIMEOUT_MS = 2000;  // longest time one revolution may take

const byte FRAME_START = 0xA5;

// Status codes sent in byte 2 of every frame (mirrored in gaertner.py)
const byte STATUS_OK = 0;
const byte STATUS_NO_ZERO_MARKER = 1;      // analyzer never reached 0°: not rotating?
const byte STATUS_A2D_STOPPED = 2;         // A/D conversions stopped during the revolution
const byte STATUS_TOO_FEW_READINGS = 3;    // 0° marker came back before 72 readings
const byte STATUS_TOO_MANY_READINGS = 4;   // a 73rd reading came before the 0° marker

// Read the 12 bits from both ports at once instead of with 12 digitalRead() calls.
// This is faster and nearly atomic but only works on an ATmega328P (Uno, Nano).
// Leave it off until it has been checked against digitalRead() on the instrument.
#ifndef USE_DIRECT_PORT_READ
#define USE_DIRECT_PORT_READ 0
#endif

enum Event { DONE_FALLING, ZERO_RISING, TIMED_OUT };

int intensity[N_POSITIONS];
int done_previous = HIGH;
int zero_previous = HIGH;

void start_watching(void);
Event next_event(unsigned long start, unsigned long timeout_ms);
byte acquire_revolution(void);
int read_raw_bits(void);
int read_ellipsometer_intensity(void);
byte read_sequence_byte(void);
void send_frame(byte sequence, byte status);

void setup()
{
    Serial.begin(BAUD_RATE);

    for (int i = 0; i < BITS_IN_A2D; i++)
        pinMode(PIN_BIT_ZERO + i, INPUT_MODE);

    pinMode(PIN_A2D_DONE, INPUT_MODE);
    pinMode(PIN_ANALYZER_AT_ZERO, INPUT_MODE);
}

void loop()
{
    if (Serial.available() == 0)
        return;

    byte sequence = read_sequence_byte();
    byte status = acquire_revolution();
    send_frame(sequence, status);
}

// Keep the last of the bytes waiting from the host and discard the rest
byte read_sequence_byte(void)
{
    byte sequence = 0;
    while (Serial.available() > 0)
        sequence = Serial.read();
    return sequence;
}

// Record the current levels of the two timing lines so that edges can be detected
void start_watching(void)
{
    done_previous = digitalRead(PIN_A2D_DONE);
    zero_previous = digitalRead(PIN_ANALYZER_AT_ZERO);
}

// Wait for the A/D-done line to fall or the 0° line to rise, whichever comes first.
// If both change between two polls, the A/D edge is returned first and the 0° edge
// is returned by the next call.
Event next_event(unsigned long start, unsigned long timeout_ms)
{
    while (true) {
        int done_now = digitalRead(PIN_A2D_DONE);
        if (done_previous == HIGH && done_now == LOW) {
            done_previous = done_now;
            return DONE_FALLING;
        }
        done_previous = done_now;

        int zero_now = digitalRead(PIN_ANALYZER_AT_ZERO);
        if (zero_previous == LOW && zero_now == HIGH) {
            zero_previous = zero_now;
            return ZERO_RISING;
        }
        zero_previous = zero_now;

        if (millis() - start >= timeout_ms)
            return TIMED_OUT;
    }
}

// Fill intensity[] with one revolution starting at 0° and return a status code
byte acquire_revolution(void)
{
    Event event;
    unsigned long start = millis();
    start_watching();

    // wait for the analyzer to pass 0°, ignoring conversions until then
    do {
        event = next_event(start, REVOLUTION_TIMEOUT_MS);
    } while (event == DONE_FALLING);
    if (event == TIMED_OUT)
        return STATUS_NO_ZERO_MARKER;

    start = millis();
    for (int i = 0; i < N_POSITIONS; i++) {
        event = next_event(start, REVOLUTION_TIMEOUT_MS);
        if (event == TIMED_OUT)
            return STATUS_A2D_STOPPED;
        if (event == ZERO_RISING)
            return STATUS_TOO_FEW_READINGS;
        intensity[i] = read_ellipsometer_intensity();
    }

    // the analyzer must reach 0° again before another conversion finishes
    event = next_event(start, REVOLUTION_TIMEOUT_MS);
    if (event == DONE_FALLING)
        return STATUS_TOO_MANY_READINGS;
    if (event == TIMED_OUT)
        return STATUS_NO_ZERO_MARKER;
    return STATUS_OK;
}

#if USE_DIRECT_PORT_READ && defined(__AVR_ATmega328P__)
// Pins 2-7 are PD2-PD7 and pins 8-13 are PB0-PB5.  Read both ports, then put
// pin 2 in the most significant bit, exactly as the digitalRead() version does.
int read_raw_bits(void)
{
    byte d = PIND;
    byte b = PINB;
    unsigned int pins = ((unsigned int)(b & 0x3F) << 6) | (d >> 2);  // bit k holds pin 2 + k
    int value = 0;
    for (int k = 0; k < BITS_IN_A2D; k++)
        value = (value << 1) | ((pins >> k) & 1);
    return value;
}
#else
// Read the bits one pin at a time; pin 2 is the most significant bit
int read_raw_bits(void)
{
    int value = 0;
    for (int i = 0; i < BITS_IN_A2D; i++)
        value = (value << 1) | digitalRead(PIN_BIT_ZERO + i);
    return value;
}
#endif

// Return the current A/D reading, 0 to 4095
int read_ellipsometer_intensity(void)
{
    return MAX_READING - read_raw_bits();  // the L116A outputs are inverted
}

// Send one 148-byte frame (see the protocol description at the top)
void send_frame(byte sequence, byte status)
{
    byte checksum = sequence + status;

    Serial.write(FRAME_START);
    Serial.write(sequence);
    Serial.write(status);
    for (int i = 0; i < N_POSITIONS; i++) {
        int value = (status == STATUS_OK) ? intensity[i] : 0;
        byte high = (byte)(value >> 8);
        byte low = (byte)(value & 0xFF);
        Serial.write(high);
        Serial.write(low);
        checksum += high + low;
    }
    Serial.write(checksum);
}
