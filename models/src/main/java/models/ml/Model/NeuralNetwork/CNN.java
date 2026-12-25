package models.ml.Model.NeuralNetwork;

import java.util.Random;

/**
 * Convolutional network for images: per entry of {@code filters}, a 3x3 convolution (same padding),
 * ReLU and 2x2 max pooling; then one ReLU layer and a softmax output.
 * A row holds height * width * channels values, pixel by pixel with channels together, which is what
 * {@code PixelFeatureExtractor} produces.
 */
public class CNN extends GradientNetwork {
    private final int height;
    private final int width;
    private final int channels;
    private final int[] filters;
    private final int hidden;

    public CNN(int height, int width, int channels) {
        this(height, width, channels, new int[] { 8, 16 }, 64, 0.003, 40, 32, 42);
    }

    public CNN(int height, int width, int channels, int[] filters, int hidden, double learningRate, int epochs,
            int batchSize, long seed) {
        super(learningRate, epochs, batchSize, seed);
        if (height < 1 || width < 1 || channels < 1 || hidden < 1 || filters == null || filters.length == 0)
            throw new IllegalArgumentException("Sizes must be positive and at least one filter layer is needed");
        if (Math.min(height, width) >> filters.length < 1)
            throw new IllegalArgumentException("Image too small for " + filters.length + " pooling layers");
        for (int f : filters)
            if (f < 1)
                throw new IllegalArgumentException("Each layer needs at least one filter");
        this.height = height;
        this.width = width;
        this.channels = channels;
        this.filters = filters.clone();
        this.hidden = hidden;
    }

    /** Values left after the last pooling layer. */
    private int flat() {
        return (height >> filters.length) * (width >> filters.length) * filters[filters.length - 1];
    }

    // Blocks: (kernel, bias) per convolution, then hidden weights, bias, output weights, bias
    @Override
    protected void initialise(Random random) {
        if (numFeatures != height * width * channels)
            throw new IllegalArgumentException("Rows must have " + height * width * channels + " values");
        int n = filters.length;
        parameters = new double[2 * n + 4][];
        int in = channels;
        for (int l = 0; l < n; l++) {
            parameters[2 * l] = uniform(9 * in * filters[l], 9 * in, 9 * filters[l], random);
            parameters[2 * l + 1] = new double[filters[l]];
            in = filters[l];
        }
        parameters[2 * n] = uniform(flat() * hidden, flat(), hidden, random);
        parameters[2 * n + 1] = new double[hidden];
        parameters[2 * n + 2] = uniform(hidden * outputs, hidden, outputs, random);
        parameters[2 * n + 3] = new double[outputs];
    }

    @Override
    protected double[] forward(double[] row, Object[] cache) {
        int n = filters.length;
        double[][] inputs = new double[n][];
        double[][] convolved = new double[n][];
        int[][] chosen = new int[n][];
        double[] current = row;
        int h = height, w = width, c = channels;
        for (int l = 0; l < n; l++) {
            int f = filters[l];
            double[] kernel = parameters[2 * l];
            double[] out = new double[h * w * f];
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++) {
                    int to = (y * w + x) * f;
                    System.arraycopy(parameters[2 * l + 1], 0, out, to, f);
                    for (int dy = -1; dy <= 1; dy++) {
                        if (y + dy < 0 || y + dy >= h)
                            continue;
                        for (int dx = -1; dx <= 1; dx++) {
                            if (x + dx < 0 || x + dx >= w)
                                continue;
                            int from = ((y + dy) * w + x + dx) * c;
                            int tap = ((dy + 1) * 3 + dx + 1) * c;
                            for (int k = 0; k < c; k++) {
                                double a = current[from + k];
                                if (a == 0)
                                    continue;
                                int at = (tap + k) * f;
                                for (int o = 0; o < f; o++)
                                    out[to + o] += a * kernel[at + o];
                            }
                        }
                    }
                    for (int o = 0; o < f; o++)
                        out[to + o] = Math.max(0, out[to + o]);
                }
            inputs[l] = current;
            convolved[l] = out;

            int ph = h / 2, pw = w / 2;
            double[] pooled = new double[ph * pw * f];
            chosen[l] = new int[pooled.length];
            for (int y = 0; y < ph; y++)
                for (int x = 0; x < pw; x++)
                    for (int o = 0; o < f; o++) {
                        int best = (2 * y * w + 2 * x) * f + o;
                        // Written out: building an array of neighbours here allocated memory per pixel
                        int right = best + f, below = best + w * f, corner = below + f;
                        if (out[right] > out[best])
                            best = right;
                        if (out[below] > out[best])
                            best = below;
                        if (out[corner] > out[best])
                            best = corner;
                        int to = (y * pw + x) * f + o;
                        pooled[to] = out[best];
                        chosen[l][to] = best;
                    }
            current = pooled;
            h = ph;
            w = pw;
            c = f;
        }

        double[] middle = dense(current, parameters[2 * n], parameters[2 * n + 1]);
        for (int i = 0; i < middle.length; i++)
            middle[i] = Math.max(0, middle[i]);
        cache[0] = inputs;
        cache[1] = convolved;
        cache[2] = chosen;
        cache[3] = current;
        cache[4] = middle;
        return dense(middle, parameters[2 * n + 2], parameters[2 * n + 3]);
    }

    private static double[] dense(double[] in, double[] weights, double[] bias) {
        double[] out = bias.clone();
        for (int i = 0; i < in.length; i++) {
            if (in[i] == 0)
                continue;
            int at = i * out.length;
            for (int o = 0; o < out.length; o++)
                out[o] += in[i] * weights[at + o];
        }
        return out;
    }

    /** Adds the gradient of a dense layer and returns the error at its input. */
    private static double[] denseBack(double[] in, double[] weights, double[] error, double[] weightGradient,
            double[] biasGradient) {
        for (int o = 0; o < error.length; o++)
            biasGradient[o] += error[o];
        double[] below = new double[in.length];
        for (int i = 0; i < in.length; i++) {
            int at = i * error.length;
            double sum = 0;
            for (int o = 0; o < error.length; o++) {
                weightGradient[at + o] += in[i] * error[o];
                sum += weights[at + o] * error[o];
            }
            below[i] = sum;
        }
        return below;
    }

    @Override
    protected void backward(double[] row, Object[] cache, double[] error, double[][] gradient) {
        int n = filters.length;
        double[][] inputs = (double[][]) cache[0];
        double[][] convolved = (double[][]) cache[1];
        int[][] chosen = (int[][]) cache[2];
        double[] flat = (double[]) cache[3];
        double[] middle = (double[]) cache[4];

        double[] below = denseBack(middle, parameters[2 * n + 2], error, gradient[2 * n + 2], gradient[2 * n + 3]);
        for (int i = 0; i < below.length; i++)
            if (middle[i] <= 0)
                below[i] = 0;
        double[] slope = denseBack(flat, parameters[2 * n], below, gradient[2 * n], gradient[2 * n + 1]);

        for (int l = n - 1; l >= 0; l--) {
            int f = filters[l];
            int c = l == 0 ? channels : filters[l - 1];
            int h = height >> l, w = width >> l;
            double[] out = new double[h * w * f];
            for (int i = 0; i < slope.length; i++)
                if (convolved[l][chosen[l][i]] > 0)
                    out[chosen[l][i]] += slope[i];
            double[] kernel = parameters[2 * l];
            double[] current = inputs[l];
            double[] next = new double[h * w * c];
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++) {
                    int to = (y * w + x) * f;
                    for (int o = 0; o < f; o++)
                        gradient[2 * l + 1][o] += out[to + o];
                    for (int dy = -1; dy <= 1; dy++) {
                        if (y + dy < 0 || y + dy >= h)
                            continue;
                        for (int dx = -1; dx <= 1; dx++) {
                            if (x + dx < 0 || x + dx >= w)
                                continue;
                            int from = ((y + dy) * w + x + dx) * c;
                            int tap = ((dy + 1) * 3 + dx + 1) * c;
                            for (int k = 0; k < c; k++) {
                                int at = (tap + k) * f;
                                double a = current[from + k];
                                double[] target = gradient[2 * l];
                                if (a != 0)
                                    for (int o = 0; o < f; o++)
                                        target[at + o] += a * out[to + o];
                                if (l > 0) { // nothing sits below the first layer
                                    double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                                    int o = 0;
                                    for (; o + 3 < f; o += 4) {
                                        s0 += kernel[at + o] * out[to + o];
                                        s1 += kernel[at + o + 1] * out[to + o + 1];
                                        s2 += kernel[at + o + 2] * out[to + o + 2];
                                        s3 += kernel[at + o + 3] * out[to + o + 3];
                                    }
                                    for (; o < f; o++)
                                        s0 += kernel[at + o] * out[to + o];
                                    next[from + k] += s0 + s1 + s2 + s3;
                                }
                            }
                        }
                    }
                }
            slope = next;
        }
    }

    @Override
    protected int expectedFeatures(int saved) {
        return height * width * channels;
    }

    @Override
    public String getModelType() {
        return "CNN";
    }
}
