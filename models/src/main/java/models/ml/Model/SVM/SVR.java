package models.ml.Model.SVM;

import models.ml.Model.DenseModel;

import java.io.Serializable;
import java.util.*;

/**
 * Support vector regression (epsilon-SVR): errors smaller than {@code epsilon} cost nothing.
 * Kernel "rbf" (default) or "linear". Scale the features first. Memory grows with rows squared.
 */
public class SVR extends DenseModel {
    private String kernel = "rbf";
    private double C = 1;
    private double epsilon = 0.1;
    private double gamma; // 0: 1 / (columns * variance), scikit-learn's "scale"
    private double tolerance = 1e-3;

    private double[][] support;
    private double[] coefficient;
    private double bias;
    private double usedGamma;

    public SVR setKernel(String kernel) {
        String name = kernel.toLowerCase(Locale.ROOT);
        if (!name.equals("rbf") && !name.equals("linear"))
            throw new IllegalArgumentException("Kernel must be rbf or linear");
        this.kernel = name;
        return this;
    }

    public SVR setC(double C) {
        this.C = positive(C, "C");
        return this;
    }

    public SVR setEpsilon(double epsilon) {
        if (!(epsilon >= 0))
            throw new IllegalArgumentException("epsilon cannot be negative");
        this.epsilon = epsilon;
        return this;
    }

    public SVR setGamma(double gamma) {
        this.gamma = positive(gamma, "gamma");
        return this;
    }

    public SVR setTolerance(double tolerance) {
        this.tolerance = positive(tolerance, "tolerance");
        return this;
    }

    private static double positive(double value, String name) {
        if (!(value > 0))
            throw new IllegalArgumentException(name + " must be positive");
        return value;
    }

    private double similarity(double[] a, double[] b) {
        double sum = 0;
        if (kernel.equals("linear")) {
            for (int j = 0; j < a.length; j++)
                sum += a[j] * b[j];
            return sum;
        }
        for (int j = 0; j < a.length; j++) {
            double d = a[j] - b[j];
            sum += d * d;
        }
        return Math.exp(-usedGamma * sum);
    }

    /**
     * SMO on the dual. Each row has two multipliers, one for being predicted too low and one for too
     * high; each step updates the pair that most violates the optimality conditions.
     */
    @Override
    protected void train(double[][] x, double[] y) {
        int n = x.length;
        double sum = 0, squares = 0;
        for (double[] row : x)
            for (double v : row) {
                sum += v;
                squares += v * v;
            }
        long count = (long) n * numFeatures;
        double variance = squares / count - (sum / count) * (sum / count);
        usedGamma = gamma > 0 ? gamma : variance > 0 ? 1 / (numFeatures * variance) : 1;

        double[][] K = new double[n][n];
        for (int i = 0; i < n; i++)
            for (int j = i; j < n; j++)
                K[i][j] = K[j][i] = similarity(x[i], x[j]);

        int size = 2 * n;
        double[] alpha = new double[size];
        double[] gradient = new double[size];
        double[] sign = new double[size];
        for (int t = 0; t < size; t++) {
            sign[t] = t < n ? 1 : -1;
            gradient[t] = epsilon - sign[t] * y[t % n];
        }
        double up = 0, low = 0;
        for (long iteration = 0; iteration < Math.max(1_000_000L, 100L * n); iteration++) {
            int i = -1;
            up = Double.NEGATIVE_INFINITY;
            low = Double.POSITIVE_INFINITY;
            for (int t = 0; t < size; t++) {
                double v = -sign[t] * gradient[t];
                if ((sign[t] > 0 ? alpha[t] < C : alpha[t] > 0) && v > up) {
                    up = v;
                    i = t;
                }
            }
            if (i < 0)
                break;
            double[] rowI = K[i % n];
            int j = -1;
            double best = 0;
            for (int t = 0; t < size; t++) {
                if (sign[t] > 0 ? alpha[t] > 0 : alpha[t] < C) {
                    double v = -sign[t] * gradient[t];
                    low = Math.min(low, v);
                    double gap = up - v;
                    if (gap > 0) {
                        double gain = gap * gap
                                / Math.max(rowI[i % n] + K[t % n][t % n] - 2 * rowI[t % n], 1e-12);
                        if (gain > best) {
                            best = gain;
                            j = t;
                        }
                    }
                }
            }
            if (j < 0 || up - low < tolerance)
                break;
            double[] rowJ = K[j % n];
            double step = (up + sign[j] * gradient[j])
                    / Math.max(rowI[i % n] + rowJ[j % n] - 2 * rowI[j % n], 1e-12);
            step = Math.min(step, sign[i] > 0 ? C - alpha[i] : alpha[i]);
            step = Math.min(step, sign[j] > 0 ? alpha[j] : C - alpha[j]);
            alpha[i] += sign[i] * step;
            alpha[j] -= sign[j] * step;
            for (int t = 0; t < n; t++) {
                double change = step * (rowI[t] - rowJ[t]);
                gradient[t] += change;
                gradient[t + n] -= change;
            }
        }

        // The bias is the value that free multipliers agree on
        double free = 0;
        int freeCount = 0;
        for (int t = 0; t < size; t++)
            if (alpha[t] > 0 && alpha[t] < C) {
                free += -sign[t] * gradient[t];
                freeCount++;
            }
        bias = freeCount > 0 ? free / freeCount : (up + low) / 2;

        List<double[]> rows = new ArrayList<>();
        List<Double> values = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            double value = alpha[i] - alpha[i + n];
            if (value != 0) {
                rows.add(x[i].clone());
                values.add(value);
            }
        }
        support = rows.toArray(new double[0][]);
        coefficient = values.stream().mapToDouble(Double::doubleValue).toArray();
    }

    @Override
    protected double predictRow(double[] row) {
        double out = bias;
        for (int i = 0; i < support.length; i++)
            out += coefficient[i] * similarity(support[i], row);
        return out;
    }

    @Override
    protected Map<Integer, Double> probabilitiesRow(double[] row) {
        return new HashMap<>();
    }

    @Override
    protected Serializable state() {
        return new Object[] { support, coefficient, bias, usedGamma, kernel };
    }

    @Override
    protected void restore(Object state) {
        Object[] parts = (Object[]) state;
        support = (double[][]) parts[0];
        coefficient = (double[]) parts[1];
        bias = (Double) parts[2];
        usedGamma = (Double) parts[3];
        kernel = (String) parts[4];
    }

    @Override
    public String getModelType() {
        return "SVR";
    }
}
