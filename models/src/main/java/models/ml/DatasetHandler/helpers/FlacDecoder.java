package models.ml.DatasetHandler.helpers;

import models.ml.Preprocessing.Audio.AudioData;

/** Decodes FLAC (8 to 24 bit, any channel count averaged to mono) without external libraries. */
final class FlacDecoder {
    private static final int[] RATES = { 0, 88200, 176400, 192000, 8000, 16000, 22050, 24000, 32000,
            44100, 48000, 96000 };
    private static final int[] SIZES = { 0, 8, 12, 0, 16, 20, 24, 32 };
    private static final int[][] FIXED = { {}, { 1 }, { 2, -1 }, { 3, -3, 1 }, { 4, -6, 4, -1 } };

    private final byte[] data;
    private long bit; // position in bits

    private FlacDecoder(byte[] data) {
        this.data = data;
    }

    static AudioData decode(byte[] data) {
        try {
            return new FlacDecoder(data).read();
        } catch (ArrayIndexOutOfBoundsException truncated) {
            throw new IllegalArgumentException("FLAC data ends unexpectedly or is damaged", truncated);
        }
    }

    private AudioData read() {
        int start = 0;
        if (data[0] == 'I' && data[1] == 'D' && data[2] == '3') { // some taggers prepend ID3
            start = 10 + ((data[6] & 127) << 21 | (data[7] & 127) << 14 | (data[8] & 127) << 7 | data[9] & 127);
        }
        bit = start * 8L;
        if (bits(32) != 0x664C6143L) // "fLaC"
            throw new IllegalArgumentException("Not a FLAC stream");

        int rate = 0, channels = 0, depth = 0;
        long total = 0;
        boolean last = false;
        while (!last) {
            last = bits(1) == 1;
            int type = (int) bits(7);
            int length = (int) bits(24);
            long next = bit + length * 8L;
            if (type == 0) { // STREAMINFO
                bit += 80;
                rate = (int) bits(20);
                channels = (int) bits(3) + 1;
                depth = (int) bits(5) + 1;
                total = bits(36);
            }
            bit = next;
        }
        if (rate <= 0 || depth < 4 || depth > 24)
            throw new IllegalArgumentException("Unsupported or missing FLAC stream information");

        double[] mono = new double[total > 0 && total < Integer.MAX_VALUE ? (int) total : 1 << 16];
        int written = 0;
        double scale = 1.0 / (1L << (depth - 1));
        while (bit / 8 + 2 <= data.length && (data[(int) (bit / 8)] & 0xFF) == 0xFF
                && (data[(int) (bit / 8) + 1] & 0xFC) == 0xF8) {
            long[][] block = frame(channels, depth);
            int size = block[0].length;
            if (written + size > mono.length)
                mono = java.util.Arrays.copyOf(mono, Math.max(mono.length * 2, written + size));
            for (int i = 0; i < size; i++) {
                long sum = 0;
                for (long[] channel : block)
                    sum += channel[i];
                mono[written++] = Math.max(-1, Math.min(1, sum * scale / block.length));
            }
        }
        if (written == 0 || (total > 0 && written != total))
            throw new IllegalArgumentException("FLAC stream is truncated: read " + written + " of " + total);
        return AudioData.of(rate, written == mono.length ? mono : java.util.Arrays.copyOf(mono, written));
    }

    private long[][] frame(int channels, int streamDepth) {
        int first = (int) (bit / 8);
        bit += 16; // sync code and blocking strategy
        int sizeCode = (int) bits(4);
        int rateCode = (int) bits(4);
        int assignment = (int) bits(4);
        int depthCode = (int) bits(3);
        bit += 1;
        // Frame or sample number, coded like UTF-8: skip its bytes
        int lead = (int) bits(8);
        for (int mask = 0x40; (lead & 0x80) != 0 && (lead & mask) != 0; mask >>= 1)
            bit += 8;
        int size = sizeCode == 1 ? 192
                : sizeCode <= 5 ? 576 << (sizeCode - 2)
                        : sizeCode == 6 ? (int) bits(8) + 1
                                : sizeCode == 7 ? (int) bits(16) + 1 : 256 << (sizeCode - 8);
        if (rateCode == 12)
            bit += 8;
        else if (rateCode == 13 || rateCode == 14)
            bit += 16;
        bit += 8; // header CRC; the whole frame is checked below
        int depth = depthCode == 0 ? streamDepth : SIZES[depthCode];
        int count = assignment < 8 ? assignment + 1 : 2;
        if (count != channels || assignment > 10 || depth == 0)
            throw new IllegalArgumentException("Damaged FLAC frame header");

        long[][] out = new long[count][];
        for (int c = 0; c < count; c++) {
            // The difference channel needs one extra bit
            boolean side = assignment == 8 && c == 1 || assignment == 9 && c == 0 || assignment == 10 && c == 1;
            out[c] = subframe(size, side ? depth + 1 : depth);
        }
        for (int i = 0; assignment >= 8 && i < size; i++) {
            long a = out[0][i], b = out[1][i];
            if (assignment == 8) {
                out[1][i] = a - b;
            } else if (assignment == 9) {
                out[0][i] = a + b;
            } else {
                long middle = (a << 1) | (b & 1);
                out[0][i] = (middle + b) >> 1;
                out[1][i] = (middle - b) >> 1;
            }
        }
        bit = (bit + 7) / 8 * 8;
        int expected = (int) bits(16);
        if (crc16(first, (int) (bit / 8) - 2) != expected)
            throw new IllegalArgumentException("FLAC frame checksum mismatch: the file is damaged");
        return out;
    }

    private long[] subframe(int size, int depth) {
        bit += 1;
        int type = (int) bits(6);
        int wasted = 0;
        if (bits(1) == 1) {
            wasted = 1;
            while (bits(1) == 0)
                wasted++;
            depth -= wasted;
        }
        long[] s = new long[size];
        if (type == 0) {
            java.util.Arrays.fill(s, signed(depth));
        } else if (type == 1) {
            for (int i = 0; i < size; i++)
                s[i] = signed(depth);
        } else if (type >= 8 && type <= 12) {
            int order = type - 8;
            for (int i = 0; i < order; i++)
                s[i] = signed(depth);
            residual(s, order);
            predict(s, FIXED[order], 0);
        } else if (type >= 32) {
            int order = type - 31;
            for (int i = 0; i < order; i++)
                s[i] = signed(depth);
            int precision = (int) bits(4) + 1;
            int shift = (int) signed(5);
            int[] coefficients = new int[order];
            for (int i = 0; i < order; i++)
                coefficients[i] = (int) signed(precision);
            residual(s, order);
            predict(s, coefficients, shift);
        } else {
            throw new IllegalArgumentException("Unsupported FLAC subframe type " + type);
        }
        for (int i = 0; wasted > 0 && i < size; i++)
            s[i] <<= wasted;
        return s;
    }

    private static void predict(long[] s, int[] coefficients, int shift) {
        for (int i = coefficients.length; i < s.length; i++) {
            long sum = 0;
            for (int j = 0; j < coefficients.length; j++)
                sum += coefficients[j] * s[i - 1 - j];
            s[i] += sum >> shift;
        }
    }

    /** Rice-coded prediction errors, written into s after the warm-up samples. */
    private void residual(long[] s, int order) {
        int method = (int) bits(2);
        if (method > 1)
            throw new IllegalArgumentException("Unsupported FLAC residual coding");
        int width = method == 0 ? 4 : 5;
        int partitions = 1 << (int) bits(4);
        int at = order;
        for (int p = 0; p < partitions; p++) {
            int count = s.length / partitions - (p == 0 ? order : 0);
            int k = (int) bits(width);
            if (k == (1 << width) - 1) { // escape: samples stored plainly
                int raw = (int) bits(5);
                for (int i = 0; i < count; i++)
                    s[at++] = raw == 0 ? 0 : signed(raw);
                continue;
            }
            for (int i = 0; i < count; i++) {
                long quotient = 0;
                while (bits(1) == 0)
                    quotient++;
                long value = quotient << k | bits(k);
                s[at++] = (value >>> 1) ^ -(value & 1);
            }
        }
    }

    private long bits(int n) {
        long value = 0;
        while (n > 0) {
            int used = (int) (bit & 7);
            int take = Math.min(8 - used, n);
            int current = data[(int) (bit >>> 3)] & 0xFF;
            value = value << take | (current >>> (8 - used - take)) & ((1 << take) - 1);
            bit += take;
            n -= take;
        }
        return value;
    }

    private long signed(int n) {
        return bits(n) << (64 - n) >> (64 - n);
    }

    private int crc16(int from, int to) {
        int crc = 0;
        for (int i = from; i < to; i++) {
            crc ^= (data[i] & 0xFF) << 8;
            for (int b = 0; b < 8; b++)
                crc = (crc & 0x8000) != 0 ? (crc << 1) ^ 0x8005 : crc << 1;
            crc &= 0xFFFF;
        }
        return crc;
    }
}
