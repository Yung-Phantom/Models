package models.ml.Model.SVM;

import models.ml.Model.FitOptions;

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
public class AbstractSVM implements java.io.Serializable {
    private static final long serialVersionUID = 1L;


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
    private final FitOptions options = FitOptions.current();
    private double[] cost; // C for each row, after class weights
    private AbstractSVM[] ovr;
    /** Kernel models with 3+ classes: one model per pair of classes, plus the rows each was given. */
    private AbstractSVM[] pairs;
    private int[][] pairRows;
    private double[][] pairData;
    /** Lets the one-vs-rest models share one kernel matrix: it depends on the rows, not the labels. */
    private static final ThreadLocal<double[][][]> SHARED_KERNEL = new ThreadLocal<>();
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
        if (needsOneVsRest(labels) && "svc".equalsIgnoreCase(method) && classLabels.length > 2) {
            this.numSamples = dataset.length;
            this.numFeatures = dataset[0].length;
            this.method = "svc";
            this.kernel = kernel.toLowerCase();
            this.gamma = gamma;
            this.degree = degree;
            this.coef0 = coef0;
            trainPairs(dataset, labels, C, learningRate, epochs);
            return;
        }

        if (needsOneVsRest(labels)) {
            this.numSamples = dataset.length;
            this.numFeatures = dataset[0].length;
            this.method = method.toLowerCase();
            this.kernel = kernel.toLowerCase();
            this.ovr = new AbstractSVM[classLabels.length];
            SHARED_KERNEL.set(new double[1][][]);
            try {
                for (int k = 0; k < ovr.length; k++) {
                    int which = k;
                    ovr[k] = FitOptions.with(restOptions(labels, classLabels[k]), () -> new AbstractSVM(dataset, oneVsRest(labels, classLabels[which]), C, learningRate, epochs,
                            kernel, method, gamma, degree, coef0));
                }
            } finally {
                SHARED_KERNEL.remove();
            }
            return;
        }

        // Copy: feature normalization below must never alter the caller's data
        this.dataset = new double[dataset.length][];
        for (int i = 0; i < dataset.length; i++) {
            this.dataset[i] = dataset[i].clone();
        }
        this.cost = options.rowWeights(labels);
        for (int i = 0; i < cost.length; i++)
            cost[i] *= C;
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
                int which = k;
                ovr[k] = FitOptions.with(restOptions(labels, classLabels[k]), () -> new AbstractSVM(sparseDataset, oneVsRest(labels, classLabels[which]), C, learningRate,
                        epochs, kernel, method, gamma, degree, coef0));
            }
            this.numFeatures = ovr[0].numFeatures;
            return;
        }

        this.sparseDataset = sparseDataset;
        this.cost = options.rowWeights(labels);
        for (int i = 0; i < cost.length; i++)
            cost[i] *= C;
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

    /**
     * Dual coordinate descent for L2-regularised squared hinge loss (the LIBLINEAR method).
     * Needs no learning rate; {@code epochs} is the maximum number of passes.
     */
    public void computeLinearSVC() {
        if (!sparse && numSamples > numFeatures) {
            computeLinearSVCNewton();
            return;
        }
        int[][] index = new int[numSamples][];
        double[][] value = new double[numSamples][];
        double[] diagonal = new double[numSamples];
        double tolerance = options.tolerance(1e-2);

        for (int i = 0; i < numSamples; i++) {
            if (sparse) {
                Map<Integer, Double> row = sparseDataset.get(i);
                index[i] = new int[row.size()];
                value[i] = new double[row.size()];
                int k = 0;
                for (var e : row.entrySet()) {
                    index[i][k] = e.getKey();
                    value[i][k++] = e.getValue();
                }
            } else {
                value[i] = dataset[i];
            }
            double norm = 1.0; // the bias acts as a constant feature
            for (double v : value[i])
                norm += v * v;
            diagonal[i] = norm + 0.5 / cost[i];
        }

        int[] order = new int[numSamples];
        for (int i = 0; i < numSamples; i++)
            order[i] = i;
        Random random = new Random(42);
        double[] dual = new double[numSamples];

        // Samples far outside the margin with a zero multiplier are set aside (shrinking),
        // then all are rechecked before stopping, so the answer is that of the full problem
        int active = numSamples;
        double threshold = Double.POSITIVE_INFINITY;

        for (int epoch = 0; epoch < epochs; epoch++) {
            for (int i = active - 1; i > 0; i--) {
                int j = random.nextInt(i + 1);
                int swap = order[i];
                order[i] = order[j];
                order[j] = swap;
            }
            double worst = 0.0;
            double highest = 0.0;
            for (int s = 0; s < active; s++) {
                int i = order[s];
                double score = bias;
                if (sparse) {
                    for (int k = 0; k < index[i].length; k++)
                        score += weights[index[i][k]] * value[i][k];
                } else {
                    score += dotProduct(value[i], weights);
                }
                double gradient = labels[i] * score - 1 + 0.5 / cost[i] * dual[i];
                if (dual[i] == 0 && gradient > threshold) {
                    order[s] = order[--active];
                    order[active] = i;
                    s--;
                    continue;
                }
                double violation = dual[i] == 0 ? Math.min(gradient, 0) : gradient;
                if (violation == 0) {
                    highest = Math.max(highest, gradient);
                    continue;
                }
                worst = Math.max(worst, Math.abs(violation));
                double next = Math.max(dual[i] - gradient / diagonal[i], 0);
                double step = (next - dual[i]) * labels[i];
                dual[i] = next;
                if (sparse) {
                    for (int k = 0; k < index[i].length; k++)
                        weights[index[i][k]] += step * value[i][k];
                } else {
                    double[] row = value[i];
                    for (int k = 0; k < row.length; k++)
                        weights[k] += step * row[k];
                }
                bias += step;
            }
            if (worst < tolerance) {
                if (active == numSamples)
                    break;
                active = numSamples;
                threshold = Double.POSITIVE_INFINITY;
            } else {
                threshold = highest > 0 ? highest : Double.POSITIVE_INFINITY;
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
        double[][][] shared = SHARED_KERNEL.get();
        double[][] K = shared == null ? null : shared[0];
        if (K == null) {
            K = new double[numSamples][numSamples];
            boolean rbf = "rbf".equalsIgnoreCase(kernel);
            double[][] rows = new double[numSamples][];
            double[] norms = new double[numSamples];
            for (int i = 0; i < numSamples; i++) {
                rows[i] = getX(i);
                norms[i] = dotProduct(rows[i], rows[i]);
            }
            for (int i = 0; i < numSamples; i++) {
                for (int j = i; j < numSamples; j++) {
                    double val = rbf
                            ? Math.exp(-gamma * Math.max(0, norms[i] + norms[j] - 2 * dotProduct(rows[i], rows[j])))
                            : kernel(rows[i], rows[j]);
                    K[i][j] = val;
                    K[j][i] = val;
                }
            }
            if (shared != null)
                shared[0] = K;
        }

        // SMO that always updates the pair violating the optimality conditions the most
        double[] gradient = new double[numSamples];
        Arrays.fill(gradient, -1.0);
        long limit = Math.max(100_000L, (long) epochs * numSamples);
        double up = 0, low = 0;
        double[] diagonal = new double[numSamples];
        for (int t = 0; t < numSamples; t++)
            diagonal[t] = K[t][t];

        for (long iteration = 0; iteration < limit; iteration++) {
            int i = -1, j = -1;
            up = Double.NEGATIVE_INFINITY;
            low = Double.POSITIVE_INFINITY;
            for (int t = 0; t < numSamples; t++) {
                double v = -labels[t] * gradient[t];
                if ((labels[t] > 0 ? alpha[t] < cost[t] : alpha[t] > 0) && v > up) {
                    up = v;
                    i = t;
                }
            }
            if (i < 0)
                break;
            // Partner: the sample whose joint update lowers the objective the most
            double best = 0;
            double[] similarI = K[i];
            for (int t = 0; t < numSamples; t++) {
                if (labels[t] > 0 ? alpha[t] > 0 : alpha[t] < cost[t]) {
                    double v = -labels[t] * gradient[t];
                    low = Math.min(low, v);
                    double gap = up - v;
                    if (gap > 0) {
                        double gain = gap * gap / Math.max(diagonal[i] + diagonal[t] - 2 * similarI[t], 1e-12);
                        if (gain > best) {
                            best = gain;
                            j = t;
                        }
                    }
                }
            }
            if (j < 0 || up - low < options.tolerance(1e-3))
                break;
            double violation = up + labels[j] * gradient[j];

            double curvature = Math.max(K[i][i] + K[j][j] - 2 * K[i][j], 1e-12);
            double step = violation / curvature;
            step = Math.min(step, labels[i] > 0 ? cost[i] - alpha[i] : alpha[i]);
            step = Math.min(step, labels[j] > 0 ? alpha[j] : cost[j] - alpha[j]);
            alpha[i] += labels[i] * step;
            alpha[j] -= labels[j] * step;
            double[] rowI = K[i];
            double[] rowJ = K[j];
            for (int t = 0; t < numSamples; t++) {
                gradient[t] += labels[t] * step * (rowI[t] - rowJ[t]);
            }
        }
        bias = Double.isFinite(up) && Double.isFinite(low) ? (up + low) / 2 : 0;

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

    /**
     * Same objective as the dual solver, minimised over the weights directly by Newton steps.
     * Cheaper when rows outnumber features. The last element of {@code v} is the bias.
     */
    private void computeLinearSVCNewton() {
        int d = numFeatures + 1;
        double[] v = new double[d];
        double[] margin = new double[numSamples]; // y * score
        double objective = java.util.Arrays.stream(cost).sum(); // at v = 0 every sample has loss 1
        double first = -1;

        for (int iteration = 0; iteration < Math.min(epochs, 100); iteration++) {
            double[] gradient = v.clone();
            int[] active = new int[numSamples];
            int count = 0;
            for (int i = 0; i < numSamples; i++) {
                if (margin[i] < 1) {
                    active[count++] = i;
                    addScaled(gradient, dataset[i], -2 * cost[i] * labels[i] * (1 - margin[i]));
                }
            }
            double norm = Math.sqrt(dotProduct(gradient, gradient));
            if (first < 0)
                first = norm;
            if (norm <= options.tolerance(1e-3) * first)
                break;

            // Conjugate gradient solves (I + 2C X'X) p = -gradient without building the matrix
            double[] p = new double[d];
            double[] residual = new double[d];
            for (int j = 0; j < d; j++)
                residual[j] = -gradient[j];
            double[] direction = residual.clone();
            double rr = dotProduct(residual, residual);
            for (int step = 0; step < d && Math.sqrt(rr) > 0.1 * norm; step++) {
                double[] product = direction.clone();
                for (int k = 0; k < count; k++) {
                    double[] x = dataset[active[k]];
                    addScaled(product, x, 2 * cost[active[k]] * score(x, direction));
                }
                double alphaStep = rr / dotProduct(direction, product);
                for (int j = 0; j < d; j++) {
                    p[j] += alphaStep * direction[j];
                    residual[j] -= alphaStep * product[j];
                }
                double next = dotProduct(residual, residual);
                for (int j = 0; j < d; j++)
                    direction[j] = residual[j] + next / rr * direction[j];
                rr = next;
            }

            // Backtrack until the step really lowers the objective
            double[] change = new double[numSamples];
            for (int i = 0; i < numSamples; i++)
                change[i] = labels[i] * score(dataset[i], p);
            double slope = dotProduct(gradient, p);
            double t = 1;
            double value;
            while (true) {
                value = 0;
                for (int j = 0; j < d; j++) {
                    double w = v[j] + t * p[j];
                    value += 0.5 * w * w;
                }
                for (int i = 0; i < numSamples; i++) {
                    double loss = 1 - margin[i] - t * change[i];
                    if (loss > 0)
                        value += cost[i] * loss * loss;
                }
                if (value <= objective + 0.01 * t * slope || t < 1e-8)
                    break;
                t *= 0.5;
            }
            if (value >= objective)
                break;
            objective = value;
            for (int j = 0; j < d; j++)
                v[j] += t * p[j];
            for (int i = 0; i < numSamples; i++)
                margin[i] += t * change[i];
        }
        System.arraycopy(v, 0, weights, 0, numFeatures);
        bias = v[numFeatures];
    }

    /** Score of a row under weights whose last element is the bias. */
    private static double score(double[] row, double[] v) {
        double s0 = v[row.length], s1 = 0, s2 = 0, s3 = 0;
        int i = 0;
        for (; i + 3 < row.length; i += 4) {
            s0 += row[i] * v[i];
            s1 += row[i + 1] * v[i + 1];
            s2 += row[i + 2] * v[i + 2];
            s3 += row[i + 3] * v[i + 3];
        }
        for (; i < row.length; i++)
            s0 += row[i] * v[i];
        return s0 + s1 + s2 + s3;
    }

    /** target += factor * (row, 1) */
    private static void addScaled(double[] target, double[] row, double factor) {
        for (int j = 0; j < row.length; j++)
            target[j] += factor * row[j];
        target[row.length] += factor;
    }

    /** One-vs-rest kernel models share their rows, so each similarity is computed once per query. */
    private double[] sharedKernelScores(double[] row) {
        AbstractSVM first = ovr[0];
        double[] similarity = new double[first.numSamples];
        boolean[] done = new boolean[first.numSamples];
        boolean rbf = "rbf".equals(first.kernel);
        double[] scores = new double[ovr.length];
        for (int k = 0; k < ovr.length; k++) {
            AbstractSVM model = ovr[k];
            double sum = model.bias;
            for (int i = 0; i < model.numSamples; i++) {
                if (model.alpha[i] == 0)
                    continue;
                if (!done[i]) {
                    double[] x = first.dataset[i];
                    if (rbf) {
                        double distance = 0;
                        for (int j = 0; j < x.length; j++) {
                            double diff = x[j] - row[j];
                            distance += diff * diff;
                        }
                        similarity[i] = Math.exp(-first.gamma * distance);
                    } else {
                        similarity[i] = first.kernel(x, row);
                    }
                    done[i] = true;
                }
                sum += model.alpha[i] * model.labels[i] * similarity[i];
            }
            scores[k] = sum;
        }
        return scores;
    }

    private void trainPairs(double[][] data, double[] y, double C, double learningRate, int epochs) {
        int k = classLabels.length;
        pairData = new double[data.length][];
        for (int i = 0; i < data.length; i++)
            pairData[i] = data[i].clone();
        pairs = new AbstractSVM[k * (k - 1) / 2];
        pairRows = new int[pairs.length][];
        int p = 0;
        for (int a = 0; a < k; a++) {
            for (int b = a + 1; b < k; b++, p++) {
                int first = a, second = b;
                pairRows[p] = java.util.stream.IntStream.range(0, y.length)
                        .filter(i -> y[i] == classLabels[first] || y[i] == classLabels[second]).toArray();
                double[][] rows = new double[pairRows[p].length][];
                double[] signs = new double[pairRows[p].length];
                for (int i = 0; i < rows.length; i++) {
                    rows[i] = pairData[pairRows[p][i]];
                    signs[i] = y[pairRows[p][i]] == classLabels[first] ? 1 : -1;
                }
                Map<Integer, Double> weights = options.resolve(y);
                FitOptions pair = options.withClassWeights(Map.of(
                        1, weights.get((int) classLabels[first]), -1, weights.get((int) classLabels[second])));
                int slot = p;
                pairs[slot] = FitOptions.with(pair, () -> new AbstractSVM(rows, signs, C, learningRate, epochs, kernel,
                        "svc", gamma, degree, coef0));
                pairs[p].dataset = null; // pairData holds the rows once for every pair
            }
        }
    }

    /** Each pair votes; the margin only breaks ties. A row's similarity is computed once. */
    private Map<Integer, Double> pairProbabilities(double[] row) {
        int k = classLabels.length;
        double[] similarity = new double[pairData.length];
        boolean[] done = new boolean[pairData.length];
        boolean rbf = "rbf".equals(kernel);
        double[] votes = new double[k];
        double[] margins = new double[k];
        int p = 0;
        for (int a = 0; a < k; a++) {
            for (int b = a + 1; b < k; b++, p++) {
                AbstractSVM model = pairs[p];
                double score = model.bias;
                for (int i = 0; i < model.numSamples; i++) {
                    if (model.alpha[i] == 0)
                        continue;
                    int at = pairRows[p][i];
                    if (!done[at]) {
                        double[] x = pairData[at];
                        if (rbf) {
                            double distance = 0;
                            for (int j = 0; j < x.length; j++) {
                                double diff = x[j] - row[j];
                                distance += diff * diff;
                            }
                            similarity[at] = Math.exp(-gamma * distance);
                        } else {
                            similarity[at] = kernel(x, row);
                        }
                        done[at] = true;
                    }
                    score += model.alpha[i] * model.labels[i] * similarity[at];
                }
                votes[score >= 0 ? a : b]++;
                margins[a] += score;
                margins[b] -= score;
            }
        }
        Map<Integer, Double> out = new HashMap<>();
        for (int c = 0; c < k; c++)
            out.put((int) classLabels[c], votes[c] + 0.5 + margins[c] / (3 * (Math.abs(margins[c]) + 1)));
        return normalize(out);
    }

    public double predictScore(double[] row) {
        if (pairs != null)
            throw new IllegalStateException("Multi-class model has no single score; use probabilities()");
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
        if (ovr != null || pairs != null)
            return (int) best(probabilities(row));
        int raw = predictScore(row) >= 0 ? 1 : -1;
        return restoreLabel(raw);
    }

    /** Sigmoid-squashed scores keyed by the original labels (not calibrated probabilities). */
    public Map<Integer, Double> probabilities(double[] row) {
        if (pairs != null)
            return pairProbabilities(row);
        Map<Integer, Double> out = new HashMap<>();
        if (ovr == null)
            return binaryProbabilities(predictScore(row));
        double[] shared = "svc".equals(method) ? sharedKernelScores(row) : null;
        for (int k = 0; k < ovr.length; k++)
            out.put((int) classLabels[k], sigmoid(shared != null ? shared[k] : ovr[k].predictScore(row)));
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

    private FitOptions restOptions(double[] y, double positive) {
        double weight = options.resolve(y).get((int) positive);
        return options.withClassWeights(Map.of(1, weight, -1, 1.0));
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



    /** Four running sums let the processor work on four multiplications at once. */
    private static double dotProduct(double[] a, double[] b) {
        double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        int n = a.length, i = 0;
        for (; i + 3 < n; i += 4) {
            s0 += a[i] * b[i];
            s1 += a[i + 1] * b[i + 1];
            s2 += a[i + 2] * b[i + 2];
            s3 += a[i + 3] * b[i + 3];
        }
        for (; i < n; i++)
            s0 += a[i] * b[i];
        return s0 + s1 + s2 + s3;
    }
}
