package models.ml.Model.NeuralNetwork;

import models.ml.Model.DenseModel;

import java.io.Serializable;
import java.util.*;
import java.util.concurrent.*;

/**
 * Training shared by {@link CNN} and {@link RNN}: softmax cross-entropy on labels 0, 1, 2, ...,
 * mini-batch Adam with gradient clipping, and a fixed seed for repeatable results.
 */
public abstract class GradientNetwork extends DenseModel {
    private final double learningRate;
    private final int epochs;
    private final int batchSize;
    private final long seed;

    /** Every weight, as flat blocks. */
    protected double[][] parameters;
    protected int outputs;
    private double loss;

    protected GradientNetwork(double learningRate, int epochs, int batchSize, long seed) {
        if (!(learningRate > 0) || epochs < 1 || batchSize < 1)
            throw new IllegalArgumentException("learningRate, epochs and batchSize must be positive");
        this.learningRate = learningRate;
        this.epochs = epochs;
        this.batchSize = batchSize;
        this.seed = seed;
    }

    /** Creates and initialises {@link #parameters} for rows of {@code numFeatures} values. */
    protected abstract void initialise(Random random);

    /** Returns the class scores; {@code cache} keeps what {@link #backward} needs. */
    protected abstract double[] forward(double[] row, Object[] cache);

    /** Adds this sample's gradient; {@code error} is the loss slope with respect to the scores. */
    protected abstract void backward(double[] row, Object[] cache, double[] error, double[][] gradient);

    /** Uniform values within the Glorot limit for a layer with this many inputs and outputs. */
    protected static double[] uniform(int size, int in, int out, Random random) {
        double limit = Math.sqrt(6.0 / (in + out));
        double[] w = new double[size];
        for (int i = 0; i < size; i++)
            w[i] = (2 * random.nextDouble() - 1) * limit;
        return w;
    }

    private static double[] softmax(double[] z) {
        double max = Arrays.stream(z).max().orElse(0);
        double sum = 0;
        double[] p = new double[z.length];
        for (int i = 0; i < z.length; i++) {
            p[i] = Math.exp(z[i] - max);
            sum += p[i];
        }
        for (int i = 0; i < z.length; i++)
            p[i] /= sum;
        return p;
    }

    /** Loss of one sample, adding its gradient to {@code gradient}. */
    double accumulate(double[] row, int label, double[][] gradient) {
        Object[] cache = new Object[8];
        double[] error = softmax(forward(row, cache));
        double sampleLoss = -Math.log(Math.max(error[label], 1e-15));
        error[label] -= 1;
        backward(row, cache, error, gradient);
        return sampleLoss;
    }

    @Override
    protected void train(double[][] x, double[] y) {
        outputs = 1;
        for (double label : y) {
            if (label < 0 || label != Math.floor(label))
                throw new IllegalArgumentException("Class labels must be 0, 1, 2, ... but got " + label);
            outputs = Math.max(outputs, (int) label + 1);
        }
        Random random = new Random(seed);
        initialise(random);
        int blocks = parameters.length;
        double[][] gradient = new double[blocks][], m = new double[blocks][], v = new double[blocks][];
        for (int b = 0; b < blocks; b++) {
            gradient[b] = new double[parameters[b].length];
            m[b] = new double[parameters[b].length];
            v[b] = new double[parameters[b].length];
        }
        int[] order = new int[x.length];
        for (int i = 0; i < order.length; i++)
            order[i] = i;
        double best = Double.POSITIVE_INFINITY;
        int stale = 0;
        long step = 0;

        // Each thread sums its share of a batch into its own buffers, which are then added together.
        // -Dml.threads=N overrides the count; results can differ in the last digits between counts.
        int threads = Math.max(1, Math.min(batchSize,
                Integer.getInteger("ml.threads", Runtime.getRuntime().availableProcessors())));
        double[][][] buffers = new double[threads][blocks][];
        buffers[0] = gradient;
        for (int t = 1; t < threads; t++)
            for (int b = 0; b < blocks; b++)
                buffers[t][b] = new double[parameters[b].length];
        ExecutorService pool = threads > 1 ? Executors.newFixedThreadPool(threads - 1) : null;

        try {
        for (int epoch = 0; epoch < epochs && stale < 10; epoch++) {
            for (int i = order.length - 1; i > 0; i--) {
                int j = random.nextInt(i + 1);
                int swap = order[i];
                order[i] = order[j];
                order[j] = swap;
            }
            double total = 0;
            for (int start = 0; start < x.length; start += batchSize) {
                int end = Math.min(start + batchSize, x.length);
                total += batch(x, y, order, start, end, buffers, pool);

                double norm = 0;
                for (double[] g : gradient)
                    for (int i = 0; i < g.length; i++) {
                        g[i] /= end - start;
                        norm += g[i] * g[i];
                    }
                // Long sequences can produce huge gradients, so cap their overall length
                double clip = Math.min(1.0, 5.0 / (Math.sqrt(norm) + 1e-12));
                step++;
                double rate = learningRate * Math.sqrt(1 - Math.pow(0.999, step)) / (1 - Math.pow(0.9, step));
                for (int b = 0; b < blocks; b++)
                    for (int i = 0; i < parameters[b].length; i++) {
                        double g = gradient[b][i] * clip;
                        m[b][i] = 0.9 * m[b][i] + 0.1 * g;
                        v[b][i] = 0.999 * v[b][i] + 0.001 * g * g;
                        parameters[b][i] -= rate * m[b][i] / (Math.sqrt(v[b][i]) + 1e-8);
                    }
            }
            loss = total / x.length;
            stale = loss > best - 1e-4 ? stale + 1 : 0;
            best = Math.min(best, loss);
        }
        } finally {
            if (pool != null)
                pool.shutdown();
        }
    }

    /** Leaves the summed gradient of rows order[start..end) in buffers[0] and returns their summed loss. */
    private double batch(double[][] x, double[] y, int[] order, int start, int end, double[][][] buffers,
            ExecutorService pool) {
        int threads = Math.min(buffers.length, end - start);
        List<Future<Double>> others = new ArrayList<>();
        for (int t = 1; t < threads; t++) {
            int share = t;
            others.add(pool.submit(() -> share(x, y, order, start, end, share, threads, buffers[share])));
        }
        double total = share(x, y, order, start, end, 0, threads, buffers[0]);
        for (int t = 1; t < threads; t++) {
            try {
                total += others.get(t - 1).get();
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new IllegalStateException("Training interrupted", e);
            } catch (ExecutionException e) {
                throw new IllegalStateException("Training failed: " + e.getCause(), e.getCause());
            }
            for (int b = 0; b < buffers[0].length; b++)
                for (int i = 0; i < buffers[0][b].length; i++)
                    buffers[0][b][i] += buffers[t][b][i];
        }
        return total;
    }

    private double share(double[][] x, double[] y, int[] order, int start, int end, int first, int step,
            double[][] gradient) {
        for (double[] g : gradient)
            Arrays.fill(g, 0);
        double total = 0;
        for (int s = start + first; s < end; s += step)
            total += accumulate(x[order[s]], (int) y[order[s]], gradient);
        return total;
    }

    @Override
    protected double predictRow(double[] row) {
        double[] scores = forward(row, new Object[8]);
        int best = 0;
        for (int c = 1; c < scores.length; c++)
            if (scores[c] > scores[best])
                best = c;
        return best;
    }

    @Override
    protected Map<Integer, Double> probabilitiesRow(double[] row) {
        double[] p = softmax(forward(row, new Object[8]));
        Map<Integer, Double> map = new HashMap<>();
        for (int c = 0; c < p.length; c++)
            map.put(c, p[c]);
        return map;
    }

    /** Mean training loss of the last pass. */
    public double getLoss() {
        return loss;
    }

    @Override
    protected Serializable state() {
        return new Object[] { parameters, outputs, numFeatures };
    }

    @Override
    protected void restore(Object state) {
        Object[] parts = (Object[]) state;
        if ((Integer) parts[2] != expectedFeatures((Integer) parts[2]))
            throw new IllegalArgumentException("Saved network has a different input shape");
        parameters = (double[][]) parts[0];
        outputs = (Integer) parts[1];
    }

    /** The row length this network accepts, given one found in a saved file. */
    protected abstract int expectedFeatures(int saved);
}
