package models.ml.Model.SVM;

import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.Random;
import java.util.List;
import java.util.Map;

/**
 * Abstract class for Support Vector Machine (SVM).
 * Implements linear SVM using hinge loss and gradient descent.
 * Kernel functions included for extension.
 *
 * @author Justice
 * @version 1.1
 */
public class AbstractSVM {

    /**
     * Maximum number of samples allowed for kernel SVM (SVC method).
     * Kernel matrix allocation is O(n²) in memory; this limit prevents OOM errors.
     * Default: 10,000 samples (≈ 800 MB for double[][] kernel matrix).
     */
    public static final int MAX_SAMPLES = 10_000;

    protected double[][] dataset;
    protected int numSamples;
    protected int numFeatures;

    protected List<Map<Integer, Double>> sparseDataset;

    protected double[] labels;
    protected boolean sparse;

    protected double[] weights;
    protected double bias;
    protected double C;
    protected double learningRate;
    protected int epochs;
    protected String kernel;
    protected String method;

    protected double[] alpha;

    private boolean normalizedLabels = false;
    private boolean originalZeroOne = false;

    protected double gamma;
    protected int degree;
    protected double coef0;

    // Feature normalization for scale-invariant training
    /** One-vs-rest sub-models; non-null only for multi-class (or non 0/1, -1/1) labels. */
    private AbstractSVM[] ovr;
    private double[] classLabels;

    private double[] featureMeans;
    private double[] featureStds;
    private boolean featuresNormalized = false;

    public AbstractSVM(double[][] dataset,
            double[] labels, double C, double learningRate, int epochs,
            String kernel, String method, double gamma, int degree, double coef0) {
        this.sparse = false;
        if (dataset == null || dataset.length == 0)
            throw new IllegalArgumentException("Dataset cannot be null or empty.");

        if (labels == null || labels.length == 0)
            throw new IllegalArgumentException("Labels cannot be null or empty.");

        if (dataset.length != labels.length)
            throw new IllegalArgumentException("Dataset length must match labels length.");

        if (dataset[0] == null || dataset[0].length == 0)
            throw new IllegalArgumentException("Dataset must contain at least one feature.");

        if (C <= 0)
            throw new IllegalArgumentException("C must be positive.");

        if (learningRate <= 0)
            throw new IllegalArgumentException("Learning rate must be positive.");

        if (epochs <= 0)
            throw new IllegalArgumentException("Epochs must be positive.");

        if (kernel == null)
            throw new IllegalArgumentException("Kernel cannot be null.");

        if (method == null)
            throw new IllegalArgumentException("Method cannot be null.");
        if (gamma <= 0)
            throw new IllegalArgumentException("Gamma must be positive.");
        if (degree <= 0)
            throw new IllegalArgumentException("Degree must be positive.");
        if (coef0 < 0)
            throw new IllegalArgumentException("Coef0 must be non-negative.");
        if (needsOneVsRest(labels)) {
            this.numSamples = dataset.length;
            this.numFeatures = dataset[0].length;
            this.method = method.toLowerCase();
            this.kernel = kernel.toLowerCase();
            this.ovr = new AbstractSVM[classLabels.length];
            for (int k = 0; k < ovr.length; k++) {
                ovr[k] = new AbstractSVM(dataset, oneVsRest(labels, classLabels[k]), C, learningRate, epochs,
                        kernel, method, gamma, degree, coef0);
            }
            return;
        }

        // Copy: feature normalization below must never alter the caller's data
        this.dataset = new double[dataset.length][];
        for (int i = 0; i < dataset.length; i++) {
            this.dataset[i] = dataset[i].clone();
        }
        this.labels = normalizeLabels(labels);
        this.numSamples = dataset.length;
        this.numFeatures = dataset[0].length;

        this.C = C;
        this.learningRate = learningRate;
        this.epochs = epochs;
        this.kernel = kernel.toLowerCase();
        this.method = method.toLowerCase();

        this.weights = new double[numFeatures];
        this.bias = 0.0;
        this.alpha = new double[numSamples];

        this.gamma = gamma;
        this.degree = degree;
        this.coef0 = coef0;

        // Normalize features for scale-invariant training (only for dense, linear methods)
        if (!sparse && "linearsvc".equalsIgnoreCase(this.method)) {
            normalizeFeatures();
        }

        switch (this.method) {
            case "svc":
                computeSVC();
                break;
            case "linearsvc":
                computeLinearSVC();
                break;
            default:
                System.out.println("Method not supported: " + method);
        }

        // Convert weights back to original feature space if normalization was applied
        denormalizeWeights();
        // A linear model predicts from weights alone; don't keep a data copy per one-vs-rest model
        if ("linearsvc".equals(this.method)) {
            this.dataset = null;
        }
    }

    /**
     * Normalizes features to zero mean and unit variance for scale-invariant training.
     * Stores normalization parameters for use during prediction.
     */
    private void normalizeFeatures() {
        featureMeans = new double[numFeatures];
        featureStds = new double[numFeatures];

        // Compute means
        for (int i = 0; i < numSamples; i++) {
            double[] row = dataset[i];
            for (int j = 0; j < numFeatures; j++) {
                featureMeans[j] += row[j];
            }
        }
        for (int j = 0; j < numFeatures; j++) {
            featureMeans[j] /= numSamples;
        }

        // Compute stds
        for (int i = 0; i < numSamples; i++) {
            double[] row = dataset[i];
            for (int j = 0; j < numFeatures; j++) {
                double diff = row[j] - featureMeans[j];
                featureStds[j] += diff * diff;
            }
        }
        for (int j = 0; j < numFeatures; j++) {
            featureStds[j] = Math.sqrt(featureStds[j] / numSamples);
            // Avoid division by zero for constant features
            if (featureStds[j] == 0.0) {
                featureStds[j] = 1.0;
            }
        }

        // Normalize dataset in-place
        for (int i = 0; i < numSamples; i++) {
            double[] row = dataset[i];
            for (int j = 0; j < numFeatures; j++) {
                row[j] = (row[j] - featureMeans[j]) / featureStds[j];
            }
        }

        featuresNormalized = true;
    }

    /**
     * Converts weights and bias from normalized feature space back to original feature space.
     * Called after training on normalized features.
     */
    private void denormalizeWeights() {
        if (!featuresNormalized) {
            return;
        }
        // w_orig[j] = w_norm[j] / std[j]
        // bias_orig = bias_norm - sum(w_norm[j] * mean[j] / std[j])
        double biasAdjustment = 0.0;
        for (int j = 0; j < numFeatures; j++) {
            weights[j] = weights[j] / featureStds[j];
            biasAdjustment += weights[j] * featureMeans[j];
        }
        bias = bias - biasAdjustment;
        featuresNormalized = false; // weights are now in original space
    }

    public AbstractSVM(List<Map<Integer, Double>> sparseDataset, double[] labels, double C,
            double learningRate, int epochs, String kernel, String method, double gamma, int degree, double coef0) {
        this.sparse = true;
        if (sparseDataset == null || sparseDataset.size() == 0)
            throw new IllegalArgumentException("Sparse dataset cannot be null or empty.");

        if (labels == null || labels.length == 0)
            throw new IllegalArgumentException("Labels cannot be null or empty.");

        if (sparseDataset.size() != labels.length)
            throw new IllegalArgumentException("Sparse dataset length must match labels length.");

        if (C <= 0)
            throw new IllegalArgumentException("C must be positive.");

        if (learningRate <= 0)
            throw new IllegalArgumentException("Learning rate must be positive.");

        if (epochs <= 0)
            throw new IllegalArgumentException("Epochs must be positive.");

        if (method == null)
            throw new IllegalArgumentException("Method cannot be null.");

        if (needsOneVsRest(labels)) {
            this.numSamples = labels.length;
            this.method = method.toLowerCase();
            this.kernel = kernel.toLowerCase();
            this.ovr = new AbstractSVM[classLabels.length];
            for (int k = 0; k < ovr.length; k++) {
                ovr[k] = new AbstractSVM(sparseDataset, oneVsRest(labels, classLabels[k]), C, learningRate,
                        epochs, kernel, method, gamma, degree, coef0);
            }
            this.numFeatures = ovr[0].numFeatures;
            return;
        }

        this.sparseDataset = sparseDataset;
        this.labels = normalizeLabels(labels);
        this.numSamples = labels.length;
        this.numFeatures = sparseDataset.stream()
                .flatMap(m -> m.keySet().stream())
                .max(Integer::compare)
                .orElseThrow(() -> new IllegalArgumentException("Sparse dataset must contain features"))
                + 1;

        this.C = C;
        this.learningRate = learningRate;
        this.epochs = epochs;
        this.kernel = kernel.toLowerCase();
        this.method = method.toLowerCase();

        this.weights = new double[numFeatures];
        this.bias = 0.0;
        this.alpha = new double[numSamples];

        this.gamma = gamma;
        this.degree = degree;
        this.coef0 = coef0;
        switch (this.method) {
            case "svc":
                throw new IllegalArgumentException("svc is not supported for sparse data; use linearsvc");
            case "linearsvc":
                computeLinearSVC();
                break;
            default:
                throw new IllegalArgumentException("Unsupported method for sparse data: " + method);
        }
    }

    public void computeLinearSVC() {
        double eta = learningRate;

        for (int epoch = 0; epoch < epochs; epoch++) {
            for (int i = 0; i < numSamples; i++) {
                double y = labels[i];

                double fx = bias;

                if (sparse) {
                    Map<Integer, Double> x = sparseDataset.get(i);
                    for (var entry : x.entrySet()) {
                        fx += weights[entry.getKey()] * entry.getValue();
                    }
                    double multiplier = (y * fx < 1) ? C * y : 0;
                    for (var entry : x.entrySet()) {
                        int idx = entry.getKey();
                        double val = entry.getValue();
                        weights[idx] = weights[idx] - eta * (weights[idx] - multiplier * val);
                    }
                } else {
                    double[] x = dataset[i];
                    for (int j = 0; j < numFeatures; j++) {
                        fx += weights[j] * x[j];
                    }
                    double multiplier = (y * fx < 1) ? C * y : 0;
                    for (int j = 0; j < numFeatures; j++) {
                        weights[j] = weights[j] - eta * (weights[j] - multiplier * x[j]);
                    }
                }

                bias += (y * fx < 1) ? eta * C * y : 0;
            }
        }
    }

    public void computeSVC() {
        if (numSamples > MAX_SAMPLES) {
            throw new IllegalArgumentException(
                "Kernel SVM (SVC) requires allocating an n x n kernel matrix. " +
                "Maximum allowed samples: " + MAX_SAMPLES + ", got: " + numSamples + ". " +
                "Use LinearSVC (method='linearsvc') for larger datasets."
            );
        }
        double[][] K = new double[numSamples][numSamples];
        for (int i = 0; i < numSamples; i++) {
            double[] xi = getX(i);
            for (int j = i; j < numSamples; j++) {
                double[] xj = getX(j);
                double val = kernel(xi, xj);
                K[i][j] = val;
                K[j][i] = val;
            }
        }

        // Dual coordinate ascent (SMO-like simplified loop)
        Random random = new Random(42);
        int quietPasses = 0;
        for (int epoch = 0; epoch < epochs && quietPasses < 5 && numSamples > 1; epoch++) {
            int changed = 0;
            for (int i = 0; i < numSamples; i++) {
                double Ei = predictScoreDual(i, K) - labels[i];
                double yi = labels[i];

                if ((yi * Ei < -1e-3 && alpha[i] < C) || (yi * Ei > 1e-3 && alpha[i] > 0)) {
                    int j = random.nextInt(numSamples - 1);
                    if (j >= i)
                        j++;
                    double Ej = predictScoreDual(j, K) - labels[j];

                    double kii = K[i][i];
                    double kjj = K[j][j];
                    double kij = K[i][j];
                    double eta = kii + kjj - 2 * kij;
                    if (eta <= 0)
                        continue;

                    double alphaIOld = alpha[i];
                    double alphaJOld = alpha[j];

                    // Box limits that keep both alphas in [0, C] and sum(alpha * y) unchanged
                    boolean same = labels[i] == labels[j];
                    double low = same ? Math.max(0, alphaIOld + alphaJOld - C) : Math.max(0, alphaJOld - alphaIOld);
                    double high = same ? Math.min(C, alphaIOld + alphaJOld) : Math.min(C, C + alphaJOld - alphaIOld);

                    double next = Math.max(low, Math.min(high, alphaJOld + labels[j] * (Ei - Ej) / eta));
                    if (Math.abs(next - alphaJOld) < 1e-8)
                        continue;
                    alpha[j] = next;
                    alpha[i] += labels[i] * labels[j] * (alphaJOld - alpha[j]);

                    updateBias(i, j, Ei, Ej, labels[i], labels[j], kii, kjj, kij, alphaIOld, alphaJOld);
                    changed++;
                }
            }
            quietPasses = changed == 0 ? quietPasses + 1 : 0;
        }

        if ("linearkernel".equalsIgnoreCase(kernel) || "linear".equalsIgnoreCase(kernel)) {
            for (int i = 0; i < numSamples; i++) {
                double y = labels[i];
                double[] x = getX(i);
                for (int j = 0; j < weights.length; j++) {
                    weights[j] += alpha[i] * y * x[j];
                }
            }
        }
    }

    protected double predictScoreDual(int i, double[][] K) {
        double sum = 0.0;
        for (int j = 0; j < numSamples; j++) {
            if (alpha[j] == 0)
                continue;
            sum += alpha[j] * labels[j] * K[j][i];
        }
        return sum + bias;
    }

    protected double[] getX(int i) {
        double[] x = new double[numFeatures];
        System.arraycopy(dataset[i], 0, x, 0, numFeatures);
        return x;
    }

    protected double decisionDual(int i) {
        double sum = 0.0;
        double[] xi = getX(i);
        for (int j = 0; j < numSamples; j++) {
            if (alpha[j] == 0)
                continue;
            double yj = labels[j];
            sum += alpha[j] * yj * kernel(getX(j), xi);
        }
        return sum + bias;
    }

    protected double linearDecision(double[] w, double[] x, double b) {
        double sum = 0.0;
        for (int i = 0; i < w.length; i++) {
            sum += w[i] * x[i];
        }
        return sum + b;
    }

    protected double linearDecisionSparse(double[] w, Map<Integer, Double> x, double b) {
        double sum = 0.0;
        for (Map.Entry<Integer, Double> entry : x.entrySet()) {
            int idx = entry.getKey();
            if (idx >= 0 && idx < numFeatures) {
                sum += w[idx] * entry.getValue();
            }
            // Ignore keys >= numFeatures (unseen features contribute nothing)
            // Negative keys will be caught by validation in predictSparse
        }
        return sum + b;
    }

    protected double kernel(double[] x, double z[]) {
        switch (kernel) {
            case "polynomial":
                return polynomialKernel(x, z);
            case "rbf":
                return rbfKernel(x, z);
            case "linearkernel":
            default:
                return linearKernel(x, z);
        }
    }

    public double linearKernel(double[] x, double[] z) {
        double sum = 0.0;
        for (int i = 0; i < x.length; i++)
            sum += x[i] * z[i];
        return sum;
    }

    public double polynomialKernel(double[] x, double[] z) {
        return Math.pow(linearKernel(x, z) + coef0, degree);
    }

    public double rbfKernel(double[] x, double[] z) {
        double sum = 0.0;
        for (int i = 0; i < x.length; i++) {
            double diff = x[i] - z[i];
            sum += diff * diff;
        }
        return Math.exp(-gamma * sum);
    }

    public double predictScore(double[] row) {
        if (ovr != null)
            throw new IllegalStateException("Multi-class model has one score per class; use probabilities()");
        if ("svc".equalsIgnoreCase(this.method)) {
            double sum = 0.0;

            for (int i = 0; i < numSamples; i++) {
                if (alpha[i] == 0)
                    continue;
                double[] xi = getX(i);
                sum += alpha[i] * labels[i] * kernel(xi, row);
            }

            return sum + bias;
        }
        return linearDecision(weights, row, bias);
    }

    public int predictSparse(Map<Integer, Double> row) {
        if (row == null)
            throw new IllegalArgumentException("Sparse row cannot be null.");
        // Empty row is valid - predicts from bias alone
        for (Map.Entry<Integer, Double> e : row.entrySet()) {
            int key = e.getKey();
            double val = e.getValue();
            if (key < 0)
                throw new IllegalArgumentException("Sparse vector contains negative feature index: " + key);
            if (Double.isNaN(val) || Double.isInfinite(val))
                throw new IllegalArgumentException("Sparse vector contains NaN or Infinity");
        }
        if (ovr != null)
            return (int) best(probabilities(row));
        int raw = linearDecisionSparse(weights, row, bias) >= 0 ? 1 : -1;
        return restoreLabel(raw);
    }

    public int predict(double[] row) {
        if (row == null)
            throw new IllegalArgumentException("Row cannot be null.");

        if (row.length != numFeatures)
            throw new IllegalArgumentException("Row must have exactly " + numFeatures + " features.");
        if (ovr != null)
            return (int) best(probabilities(row));
        int raw = predictScore(row) >= 0 ? 1 : -1;
        return restoreLabel(raw);
    }

    /** Sigmoid-squashed scores keyed by the original labels (not calibrated probabilities). */
    public Map<Integer, Double> probabilities(double[] row) {
        Map<Integer, Double> out = new HashMap<>();
        if (ovr == null)
            return binaryProbabilities(predictScore(row));
        for (int k = 0; k < ovr.length; k++)
            out.put((int) classLabels[k], sigmoid(ovr[k].predictScore(row)));
        return normalize(out);
    }

    public Map<Integer, Double> probabilities(Map<Integer, Double> row) {
        Map<Integer, Double> out = new HashMap<>();
        if (ovr == null)
            return binaryProbabilities(linearDecisionSparse(weights, row, bias));
        for (int k = 0; k < ovr.length; k++)
            out.put((int) classLabels[k], sigmoid(ovr[k].linearDecisionSparse(ovr[k].weights, row, ovr[k].bias)));
        return normalize(out);
    }

    private Map<Integer, Double> binaryProbabilities(double score) {
        Map<Integer, Double> out = new HashMap<>();
        out.put(restoreLabel(1), sigmoid(score));
        out.put(restoreLabel(-1), 1.0 - sigmoid(score));
        return out;
    }

    private static double sigmoid(double z) {
        return 1.0 / (1.0 + Math.exp(-z));
    }

    private static Map<Integer, Double> normalize(Map<Integer, Double> p) {
        double sum = 0.0;
        for (double v : p.values())
            sum += v;
        if (sum > 0) {
            for (var e : p.entrySet())
                e.setValue(e.getValue() / sum);
        }
        return p;
    }

    private static double best(Map<Integer, Double> p) {
        return Collections.max(p.entrySet(), Map.Entry.comparingByValue()).getKey();
    }

    private boolean needsOneVsRest(double[] y) {
        double[] distinct = Arrays.stream(y).distinct().sorted().toArray();
        boolean standard = Arrays.stream(distinct).allMatch(v -> v == 0 || v == 1)
                || Arrays.stream(distinct).allMatch(v -> v == -1 || v == 1);
        if (standard)
            return false;
        classLabels = distinct;
        return true;
    }

    private static double[] oneVsRest(double[] y, double positive) {
        return Arrays.stream(y).map(v -> v == positive ? 1 : -1).toArray();
    }

    public double[] getWeights() {
        return weights;
    }

    public double getBias() {
        return bias;
    }

    private double[] normalizeLabels(double[] y) {
        double[] out = new double[y.length];

        boolean hasZero = false, hasOne = false, hasNeg = false;

        for (double v : y) {
            if (v == 0)
                hasZero = true;
            if (v == 1)
                hasOne = true;
            if (v == -1)
                hasNeg = true;
        }

        // Detect {0,1}
        if (hasZero && hasOne && !hasNeg) {
            originalZeroOne = true;
            normalizedLabels = true;

            for (int i = 0; i < y.length; i++)
                out[i] = (y[i] == 0) ? -1 : 1;

            return out;
        }

        return y; // already fine
    }

    private int restoreLabel(int pred) {
        if (originalZeroOne)
            return pred == -1 ? 0 : 1;
        return pred;
    }

    private void updateBias(int i, int j, double Ei, double Ej, double yi, double yj,
            double kii, double kjj, double kij,
            double aiOld, double ajOld) {

        double bi = bias - Ei
                - yi * (alpha[i] - aiOld) * kii
                - yj * (alpha[j] - ajOld) * kij;

        double bj = bias - Ej
                - yi * (alpha[i] - aiOld) * kij
                - yj * (alpha[j] - ajOld) * kjj;

        if (alpha[i] > 0 && alpha[i] < C)
            bias = bi;
        else if (alpha[j] > 0 && alpha[j] < C)
            bias = bj;
        else
            bias = (bi + bj) / 2.0;
    }
}
