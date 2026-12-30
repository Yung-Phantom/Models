package models.ml.DatasetHandler.helpers;

import javazoom.jl.decoder.Bitstream;
import javazoom.jl.decoder.Decoder;
import javazoom.jl.decoder.Header;
import javazoom.jl.decoder.JavaLayerException;
import javazoom.jl.decoder.SampleBuffer;
import models.ml.Preprocessing.Audio.AudioData;

import java.io.ByteArrayInputStream;

/** Decodes MP3 with the pure-Java JLayer decoder; channels are averaged to mono. */
final class Mp3Decoder {
    private Mp3Decoder() {
    }

    static AudioData decode(byte[] data) {
        double[] mono = new double[1 << 16];
        int written = 0;
        int rate = 0;
        Bitstream stream = new Bitstream(new ByteArrayInputStream(data));
        Decoder decoder = new Decoder();
        try {
            for (Header header = stream.readFrame(); header != null; header = stream.readFrame()) {
                SampleBuffer out = (SampleBuffer) decoder.decodeFrame(header, stream);
                int channels = out.getChannelCount();
                int frames = out.getBufferLength() / channels;
                short[] pcm = out.getBuffer();
                rate = out.getSampleFrequency();
                if (written + frames > mono.length)
                    mono = java.util.Arrays.copyOf(mono, Math.max(mono.length * 2, written + frames));
                for (int i = 0; i < frames; i++) {
                    int sum = 0;
                    for (int c = 0; c < channels; c++)
                        sum += pcm[i * channels + c];
                    mono[written++] = sum / (32768.0 * channels);
                }
                stream.closeFrame();
            }
        } catch (JavaLayerException | ArrayIndexOutOfBoundsException damaged) {
            throw new IllegalArgumentException("MP3 data is damaged: " + damaged.getMessage(), damaged);
        }
        if (written == 0)
            throw new IllegalArgumentException("No MP3 audio found");
        return AudioData.of(rate, java.util.Arrays.copyOf(mono, written));
    }
}
