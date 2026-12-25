package models.ml.Model.NeuralNetwork;

import models.ml.Model.DenseModel;

import java.io.Serializable;
import java.util.*;

/**
 * Fully connected network: ReLU hidden layers, softmax output for classification (labels 0, 1, 2, ...)
 * or a linear output for {@link #regressor}, trained with mini-batch Adam. Scale the features first.
 * A fixed seed gives repeatable training.
 */
public class NeuralNetwork extends DenseModel {
    private static final double BETA1 = 0.9;
    private static final double BETA2 = 0.999;

    private final int[] hidden;
    private final double learningRate;
    private final int epochs;
    private final int batchSize;
    private final double lambda;
    private final long seed;
    private final boolean regression;

    /** weights[layer][input][output]; keeping outputs contiguous lets the JVM vectorise the main loops. */
    private double[][][] weights;
    private double[][] biases;
    private int outputs;
    private double loss;

    public NeuralNetwork() {
        this(new int[] { 100 }, 0.001, 200, 200, 0.0001, 42);
    }

    public NeuralNetwork(int[] hidden, double learningRate, int epochs, int batchSize, double lambda, long seed) {
        this(hidden, learningRate, epochs, batchSize, lambda, seed, false);
    }

    private NeuralNetwork(int[] hidden, double learningRate, int epochs, int batchSize, double lambda, long seed,
            boolean regression) {
        if (hidden == null || Arrays.stream(hidden).anyMatch(h -> h < 1))
            throw new IllegalArgumentException("Every hidden layer needs at least one unit");
        if (!(learningRate > 0) || epochs < 1 || batchSize < 1 || !(lambda >= 0))
            throw new IllegalArgumentException("learningRate, epochs and batchSize must be positive, lambda >= 0");
        this.hidden = hidden.clone();
        this.learningRate = learningRate;
        this.epochs = epochs;
        this.batchSize = batchSize;
        this.lambda = lambda;
        this.seed = seed;
        this.regression = regression;
    }

    public static NeuralNetwork regressor(int[] hidden, double learningRate, int epochs, int batchSize,
            double lambda, long seed) {
        return new NeuralNetwork(hidden, learningRate, epochs, batchSize, lambda, seed, true);
    }

    @Override
    protected void train(double[][] x, double[] y) {
        outputs = 1;
        if (!regression) {
            for (double label : y) {
                if (label < 0 || label != Math.floor(label))
                    throw new IllegalArgumentException("Class labels must be 0, 1, 2, ... but got " + label);
                outputs = Math.max(outputs, (int) label + 1);
            }
        }
        int[] sizes = new int[hidden.length + 2];
        sizes[0] = numFeatures;
        System.arraycopy(hidden, 0, sizes, 1, hidden.length);
        sizes[sizes.length - 1] = outputs;
        int layers = sizes.length - 1;

        Random random = new Random(seed);
        weights = new double[layers][][];
        biases = new double[layers][];
        // Adam keeps a running mean (m) and squared mean (v) of every gradient
        double[][][] gradient = new double[layers][][], m = new double[layers][][], v = new double[layers][][];
        double[][] biasGradient = new double[layers][], biasM = new double[layers][], biasV = new double[layers][];
        for (int l = 0; l < layers; l++) {
            int in = sizes[l], out = sizes[l + 1];
            double limit = Math.sqrt(6.0 / (in + out));
            weights[l] = new double[in][out];
            for (double[] row : weights[l])
                for (int o = 0; o < out; o++)
                    row[o] = (2 * random.nextDouble() - 1) * limit;
            biases[l] = new double[out];
            gradient[l] = new double[in][out];
            m[l] = new double[in][out];
            v[l] = new double[in][out];
            biasGradient[l] = new double[out];
            biasM[l] = new double[out];
            biasV[l] = new double[out];
        }

        double[][] activation = new double[layers + 1][];
        double[][] delta = new double[layers][];
        for (int l = 0; l < layers; l++) {
            activation[l + 1] = new double[sizes[l + 1]];
            delta[l] = new double[sizes[l + 1]];
        }

        int[] order = new int[x.length];
        for (int i = 0; i < order.length; i++)
            order[i] = i;
        double best = Double.POSITIVE_INFINITY;
        int stale = 0;
        long step = 0;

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
                for (int l = 0; l < layers; l++) {
                    for (double[] row : gradient[l])
                        Arrays.fill(row, 0);
                    Arrays.fill(biasGradient[l], 0);
                }
                for (int s = start; s < end; s++) {
                    int i = order[s];
                    activation[0] = x[i];
                    forward(activation);
                    double[] out = activation[layers];
                    double[] error = delta[layers - 1];
                    if (regression) {
                        error[0] = out[0] - y[i];
                        total += 0.5 * error[0] * error[0];
                    } else {
                        int label = (int) y[i];
                        total -= Math.log(Math.max(out[label], 1e-15));
                        System.arraycopy(out, 0, error, 0, outputs);
                        error[label] -= 1;
                    }
                    for (int l = layers - 1; l >= 0; l--) {
                        double[] here = delta[l];
                        double[] input = activation[l];
                        for (int o = 0; o < here.length; o++)
                            biasGradient[l][o] += here[o];
                        for (int k = 0; k < input.length; k++) {
                            double a = input[k];
                            if (a != 0)
                                addScaled(gradient[l][k], here, a);
                        }
                        if (l > 0) {
                            double[] below = delta[l - 1];
                            for (int k = 0; k < below.length; k++)
                                below[k] = input[k] > 0 ? dot(weights[l][k], here) : 0; // ReLU slope is 0 or 1
                        }
                    }
                }
                step++;
                int count = end - start;
                double rate = learningRate * Math.sqrt(1 - Math.pow(BETA2, step)) / (1 - Math.pow(BETA1, step));
                for (int l = 0; l < layers; l++) {
                    for (int k = 0; k < weights[l].length; k++)
                        adam(weights[l][k], gradient[l][k], m[l][k], v[l][k], rate, count, lambda);
                    adam(biases[l], biasGradient[l], biasM[l], biasV[l], rate, count, 0);
                }
            }
            loss = total / x.length;
            // Stop once the loss has not improved for ten passes
            stale = loss > best - 1e-4 ? stale + 1 : 0;
            best = Math.min(best, loss);
        }
    }

    private static void adam(double[] w, double[] g, double[] m, double[] v, double rate, int count,
            double penalty) {
        for (int i = 0; i < w.length; i++) {
            double slope = (g[i] + penalty * w[i]) / count;
            m[i] = BETA1 * m[i] + (1 - BETA1) * slope;
            v[i] = BETA2 * v[i] + (1 - BETA2) * slope * slope;
            w[i] -= rate * m[i] / (Math.sqrt(v[i]) + 1e-8);
        }
    }

    /** Fills activation[1..] from activation[0]. */
    private void forward(double[][] activation) {
        int layers = weights.length;
        for (int l = 0; l < layers; l++) {
            double[] input = activation[l];
            double[] out = activation[l + 1];
            System.arraycopy(biases[l], 0, out, 0, out.length);
            for (int k = 0; k < input.length; k++) {
                double a = input[k];
                if (a != 0)
                    addScaled(out, weights[l][k], a);
            }
            if (l < layers - 1) {
                for (int o = 0; o < out.length; o++)
                    out[o] = Math.max(0, out[o]);
            } else if (!regression) {
                softmax(out);
            }
        }
    }

    private static void softmax(double[] z) {
        double max = Double.NEGATIVE_INFINITY;
        for (double value : z)
            max = Math.max(max, value);
        double sum = 0;
        for (int i = 0; i < z.length; i++) {
            z[i] = Math.exp(z[i] - max);
            sum += z[i];
        }
        for (int i = 0; i < z.length; i++)
            z[i] /= sum;
    }

    private static void addScaled(double[] target, double[] source, double factor) {
        for (int i = 0; i < target.length; i++)
            target[i] += factor * source[i];
    }

    private static double dot(double[] a, double[] b) {
        double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        int i = 0;
        for (; i + 3 < a.length; i += 4) {
            s0 += a[i] * b[i];
            s1 += a[i + 1] * b[i + 1];
            s2 += a[i + 2] * b[i + 2];
            s3 += a[i + 3] * b[i + 3];
        }
        for (; i < a.length; i++)
            s0 += a[i] * b[i];
        return s0 + s1 + s2 + s3;
    }

    private double[] output(double[] row) {
        double[][] activation = new double[weights.length + 1][];
        activation[0] = row;
        for (int l = 0; l < weights.length; l++)
            activation[l + 1] = new double[biases[l].length];
        forward(activation);
        return activation[weights.length];
    }

    @Override
    protected double predictRow(double[] row) {
        double[] out = output(row);
        if (regression)
            return out[0];
        int best = 0;
        for (int c = 1; c < out.length; c++)
            if (out[c] > out[best])
                best = c;
        return best;
    }

    @Override
    protected Map<Integer, Double> probabilitiesRow(double[] row) {
        Map<Integer, Double> map = new HashMap<>();
        if (!regression) {
            double[] out = output(row);
            for (int c = 0; c < out.length; c++)
                map.put(c, out[c]);
        }
        return map;
    }

    /** Mean training loss of the last pass. */
    public double getLoss() {
        return loss;
    }

    @Override
    protected Serializable state() {
        return new Object[] { weights, biases, outputs };
    }

    @Override
    protected void restore(Object state) {
        Object[] parts = (Object[]) state;
        weights = (double[][][]) parts[0];
        biases = (double[][]) parts[1];
        outputs = (Integer) parts[2];
    }

    @Override
    public String getModelType() {
        return "NeuralNetwork";
    }
}
