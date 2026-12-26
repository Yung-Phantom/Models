package models.ml.Model.LinearRegression;

import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.ObjectInputStream;
import java.io.ObjectOutputStream;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import models.ml.DatasetHandler.DatasetLoader;
import models.ml.DatasetHandler.helpers.DatasetSplit;
import models.ml.Model.Metrics;
import models.ml.Model.Model;

public class LinearRegression extends Model {
    public enum LRMETHODS {
        NORMAL, GRADIENT_DESCENT
    }

    private static final String DEFAULT_DENSE_METHOD = "normal";
    private static final String DEFAULT_SPARSE_METHOD = "gd";
    private static final double DEFAULT_LEARNING_RATE = 0.01;
    private static final int DEFAULT_EPOCHS = 1000;
    private static final double DEFAULT_LAMBDA = 0.0;

    public String method;
    public int epochs;
    public double learningRate;
    /**
     * L2 regularization parameter (ridge penalty). Must be non-negative and finite.
     * Default is 0.0 (no regularization). The bias/intercept term is never penalized.
     * For normal equation: adds lambda to diagonal of X^T X (excluding bias).
     * For gradient descent: adds lambda * w_j / n to gradient of each non-bias weight.
     */
    public double lambda;
    private AbstractLinearRegression lr;

    public AbstractLinearRegression getAbstractLinearRegression() {
        return lr;
    }

    private double penalty;   // lasso / elastic net strength; 0 when not in use
    private double l1Ratio;

    // Settings take effect at the next fit. Strengths follow scikit-learn's Ridge, Lasso and ElasticNet.

    /** Plain least squares, the default. */
    public LinearRegression setOrdinary() {
        this.lambda = 0;
        this.penalty = 0;
        return this;
    }

    /** L2 penalty: shrinks all weights towards zero. */
    public LinearRegression setRidge(double alpha) {
        requirePositive(alpha);
        this.lambda = alpha;
        this.penalty = 0;
        return this;
    }

    /** L1 penalty: sets the weights of unhelpful columns to exactly zero. */
    public LinearRegression setLasso(double alpha) {
        return setElasticNet(alpha, 1);
    }

    /** A mix: l1Ratio 1 is lasso, near 0 is mostly ridge. */
    public LinearRegression setElasticNet(double alpha, double l1Ratio) {
        requirePositive(alpha);
        if (!(l1Ratio >= 0 && l1Ratio <= 1)) {
            throw new IllegalArgumentException("l1Ratio must be between 0 and 1");
        }
        this.lambda = 0;
        this.penalty = alpha;
        this.l1Ratio = l1Ratio;
        return this;
    }

    private static void requirePositive(double alpha) {
        if (!(alpha > 0)) {
            throw new IllegalArgumentException("alpha must be positive");
        }
    }

    /** The intercept followed by one weight per column. */
    public double[] getCoefficients() {
        if (lr == null) {
            throw new IllegalStateException("Model must be fitted first");
        }
        return lr.weights.clone();
    }

    /** Coordinate descent on centred columns; the intercept is not penalised. */
    private void applyPenalty() {
        if (penalty == 0) {
            return;
        }
        if (sparse) {
            throw new IllegalStateException("Lasso and elastic net need dense data");
        }
        int n = denseTrainingDataset.length;
        int d = denseTrainingDataset[0].length;
        double[][] columns = new double[d][n];
        double[] means = new double[d];
        double[] scale = new double[d];
        double target = 0;
        for (double y : trainingLabels) {
            target += y / n;
        }
        double[] residual = new double[n];
        for (int i = 0; i < n; i++) {
            residual[i] = trainingLabels[i] - target;
        }
        for (int j = 0; j < d; j++) {
            for (int i = 0; i < n; i++) {
                means[j] += denseTrainingDataset[i][j] / n;
            }
            for (int i = 0; i < n; i++) {
                columns[j][i] = denseTrainingDataset[i][j] - means[j];
                scale[j] += columns[j][i] * columns[j][i] / n;
            }
        }
        double[] w = new double[d];
        double l1 = penalty * l1Ratio;
        double l2 = penalty * (1 - l1Ratio);
        for (int iteration = 0; iteration < 10_000; iteration++) {
            double largestChange = 0;
            double largest = 0;
            for (int j = 0; j < d; j++) {
                if (scale[j] == 0) {
                    continue; // a constant column explains nothing
                }
                double[] x = columns[j];
                double rho = 0;
                for (int i = 0; i < n; i++) {
                    rho += x[i] * residual[i];
                }
                rho = rho / n + scale[j] * w[j];
                double next = Math.signum(rho) * Math.max(Math.abs(rho) - l1, 0) / (scale[j] + l2);
                double change = next - w[j];
                if (change != 0) {
                    for (int i = 0; i < n; i++) {
                        residual[i] -= change * x[i];
                    }
                    w[j] = next;
                }
                largestChange = Math.max(largestChange, Math.abs(change));
                largest = Math.max(largest, Math.abs(next));
            }
            if (largestChange <= 1e-6 * largest) {
                break;
            }
        }
        double[] weights = new double[d + 1];
        weights[0] = target;
        for (int j = 0; j < d; j++) {
            weights[j + 1] = w[j];
            weights[0] -= w[j] * means[j];
        }
        lr.weights = weights;
    }

    public LinearRegression() {
    }

    public LinearRegression(double[][] trainingDataset, String method, double learningRate, int epochs) {
        this(trainingDataset, method, learningRate, epochs, DEFAULT_LAMBDA);
    }

    /**
     * Creates a LinearRegression model with dense training data and explicit lambda.
     *
     * @param trainingDataset feature+label matrix (last column = label)
     * @param method          "normal" or "gd"/"gradientdescent"
     * @param learningRate    step size for gradient descent (0, 1]
     * @param epochs          number of training iterations (>0)
     * @param lambda          L2 regularization parameter (>= 0, finite). Bias is not penalized.
     * @throws IllegalArgumentException if dataset is null/empty, lambda invalid, or method unsupported
     */
    public LinearRegression(double[][] trainingDataset, String method, double learningRate, int epochs, double lambda) {
        super(trainingDataset);
        initDenseParams(method, learningRate, epochs, lambda);
        initLR();
    }

    public LinearRegression(double[][] trainingDataset, double[] trainingLabels, String method, double learningRate, int epochs) {
        this(trainingDataset, trainingLabels, method, learningRate, epochs, DEFAULT_LAMBDA);
    }

    public LinearRegression(double[][] trainingDataset, double[] trainingLabels, String method, double learningRate, int epochs, double lambda) {
        super(trainingDataset, trainingLabels);
        initDenseParams(method, learningRate, epochs, lambda);
        initLR();
    }

    public LinearRegression(double[][] trainingDataset, double[][] testDataset, String method, double learningRate, int epochs) {
        this(trainingDataset, testDataset, method, learningRate, epochs, DEFAULT_LAMBDA);
    }

    public LinearRegression(double[][] trainingDataset, double[][] testDataset, String method, double learningRate, int epochs, double lambda) {
        super(trainingDataset, testDataset);
        initDenseParams(method, learningRate, epochs, lambda);
        initLR();
    }

    public LinearRegression(double[][] trainingDataset, double[] trainingLabels, double[][] testDataset, double[] testLabels,
            String method, double learningRate, int epochs) {
        this(trainingDataset, trainingLabels, testDataset, testLabels, method, learningRate, epochs, DEFAULT_LAMBDA);
    }

    public LinearRegression(double[][] trainingDataset, double[] trainingLabels, double[][] testDataset, double[] testLabels,
            String method, double learningRate, int epochs, double lambda) {
        super(trainingDataset, trainingLabels, testDataset, testLabels);
        initDenseParams(method, learningRate, epochs, lambda);
        initLR();
    }

    public LinearRegression(List<Map<Integer, Double>> trainingDataset, String method, double learningRate, int epochs) {
        this(trainingDataset, method, learningRate, epochs, DEFAULT_LAMBDA);
    }

    public LinearRegression(List<Map<Integer, Double>> trainingDataset, String method, double learningRate, int epochs, double lambda) {
        super(trainingDataset);
        initSparseParams(method, learningRate, epochs, lambda);
        initLR();
    }

    public LinearRegression(List<Map<Integer, Double>> trainingDataset, double[] trainingLabels, String method,
            double learningRate, int epochs) {
        this(trainingDataset, trainingLabels, method, learningRate, epochs, DEFAULT_LAMBDA);
    }

    public LinearRegression(List<Map<Integer, Double>> trainingDataset, double[] trainingLabels, String method,
            double learningRate, int epochs, double lambda) {
        super(trainingDataset, trainingLabels);
        initSparseParams(method, learningRate, epochs, lambda);
        initLR();
    }

    public LinearRegression(List<Map<Integer, Double>> trainingDataset, List<Map<Integer, Double>> testDataset,
            String method, double learningRate, int epochs) {
        this(trainingDataset, testDataset, method, learningRate, epochs, DEFAULT_LAMBDA);
    }

    public LinearRegression(List<Map<Integer, Double>> trainingDataset, List<Map<Integer, Double>> testDataset,
            String method, double learningRate, int epochs, double lambda) {
        super(trainingDataset, testDataset);
        initSparseParams(method, learningRate, epochs, lambda);
        initLR();
    }

    public LinearRegression(List<Map<Integer, Double>> trainingDataset, double[] trainingLabels,
            List<Map<Integer, Double>> testDataset, double[] testLabels, String method, double learningRate, int epochs) {
        this(trainingDataset, trainingLabels, testDataset, testLabels, method, learningRate, epochs, DEFAULT_LAMBDA);
    }

    public LinearRegression(List<Map<Integer, Double>> trainingDataset, double[] trainingLabels,
            List<Map<Integer, Double>> testDataset, double[] testLabels, String method, double learningRate, int epochs, double lambda) {
        super(trainingDataset, trainingLabels, testDataset, testLabels);
        initSparseParams(method, learningRate, epochs, lambda);
        initLR();
    }

    public LinearRegression(DatasetLoader loader, int splitPercent, String splitStrategy,
            String method, double learningRate, int epochs) {
        this(loader, splitPercent, splitStrategy, method, learningRate, epochs, DEFAULT_LAMBDA);
    }

    public LinearRegression(DatasetLoader loader, int splitPercent, String splitStrategy,
            String method, double learningRate, int epochs, double lambda) {
        super(loader, splitPercent, splitStrategy);
        initDenseParams(method, learningRate, epochs, lambda);
        initLR();
    }

    public LinearRegression(DatasetLoader loader, double splitDecimal, String splitStrategy,
            String method, double learningRate, int epochs) {
        this(loader, splitDecimal, splitStrategy, method, learningRate, epochs, DEFAULT_LAMBDA);
    }

    public LinearRegression(DatasetLoader loader, double splitDecimal, String splitStrategy,
            String method, double learningRate, int epochs, double lambda) {
        super(loader, splitDecimal, splitStrategy);
        initDenseParams(method, learningRate, epochs, lambda);
        initLR();
    }

    @Override
    public void fit(double[][] trainingDataset) {
        if (trainingDataset == null || trainingDataset.length == 0) {
            throw new IllegalArgumentException("trainingDataset cannot be empty");
        }
        this.denseTrainingDataset = this.scaler.extractFeatures(trainingDataset);
        this.trainingLabels = this.scaler.extractLabelsRegression(trainingDataset);
        initDenseParams();
        initLR();
        this.sparse = false;
    }

    public void fit(double[][] trainingDataset, String method) {
        this.method = method;
        this.fit(trainingDataset);
    }

    public void fit(double[][] trainingDataset, double learningRate, int epochs) {
        this.learningRate = learningRate;
        this.epochs = epochs;
        this.fit(trainingDataset);
    }

    public void fit(double[][] trainingDataset, String method, double learningRate, int epochs) {
        this.method = method;
        this.learningRate = learningRate;
        this.epochs = epochs;
        this.fit(trainingDataset);
    }

    @Override
    public void fit(double[][] trainingDataset, double[] trainingLabels) {
        if (trainingDataset == null || trainingDataset.length == 0) {
            throw new IllegalArgumentException("trainingDataset cannot be empty");
        }
        if (trainingLabels == null || trainingLabels.length == 0) {
            throw new IllegalArgumentException("trainingLabels cannot be empty");
        }
        this.denseTrainingDataset = trainingDataset;
        this.trainingLabels = trainingLabels;
        initDenseParams();
        initLR();
        this.sparse = false;
    }

    public void fit(double[][] trainingDataset, double[] trainingLabels, String method) {
        this.method = method;
        this.fit(trainingDataset, trainingLabels);
    }

    public void fit(double[][] trainingDataset, double[] trainingLabels, double learningRate, int epochs) {
        this.learningRate = learningRate;
        this.epochs = epochs;
        this.fit(trainingDataset, trainingLabels);
    }

    public void fit(double[][] trainingDataset, double[] trainingLabels, String method, double learningRate, int epochs) {
        this.method = method;
        this.learningRate = learningRate;
        this.epochs = epochs;
        this.fit(trainingDataset, trainingLabels);
    }

    @Override
    public void fit(double[][] trainingDataset, double[][] testDataset) {
        if (trainingDataset == null || trainingDataset.length == 0) {
            throw new IllegalArgumentException("trainingDataset cannot be empty");
        }
        if (testDataset == null || testDataset.length == 0) {
            throw new IllegalArgumentException("testDataset cannot be empty");
        }
        this.denseTrainingDataset = this.scaler.extractFeatures(trainingDataset);
        this.denseTestDataset = this.scaler.extractFeatures(testDataset);
        this.trainingLabels = this.scaler.extractLabelsRegression(trainingDataset);
        this.testLabels = this.scaler.extractLabelsRegression(testDataset);
        initDenseParams();
        initLR();
        this.sparse = false;
    }

    public void fit(double[][] trainingDataset, double[][] testDataset, String method) {
        this.method = method;
        this.fit(trainingDataset, testDataset);
    }

    public void fit(double[][] trainingDataset, double[][] testDataset, double learningRate, int epochs) {
        this.learningRate = learningRate;
        this.epochs = epochs;
        this.fit(trainingDataset, testDataset);
    }

    public void fit(double[][] trainingDataset, double[][] testDataset, String method, double learningRate, int epochs) {
        this.method = method;
        this.learningRate = learningRate;
        this.epochs = epochs;
        this.fit(trainingDataset, testDataset);
    }

    @Override
    public void fit(double[][] trainingDataset, double[] trainingLabels, double[][] testDataset, double[] testLabels) {
        if (trainingDataset == null || trainingDataset.length == 0) {
            throw new IllegalArgumentException("trainingDataset cannot be empty");
        }
        if (trainingLabels == null || trainingLabels.length == 0) {
            throw new IllegalArgumentException("trainingLabels cannot be empty");
        }
        if (testDataset == null || testDataset.length == 0) {
            throw new IllegalArgumentException("testDataset cannot be empty");
        }
        if (testLabels == null || testLabels.length == 0) {
            throw new IllegalArgumentException("testLabels cannot be empty");
        }
        this.denseTrainingDataset = trainingDataset;
        this.denseTestDataset = testDataset;
        this.trainingLabels = trainingLabels;
        this.testLabels = testLabels;
        initDenseParams();
        initLR();
        this.sparse = false;
    }

    public void fit(double[][] trainingDataset, double[] trainingLabels, double[][] testDataset, double[] testLabels,
            String method) {
        this.method = method;
        this.fit(trainingDataset, trainingLabels, testDataset, testLabels);
    }

    public void fit(double[][] trainingDataset, double[] trainingLabels, double[][] testDataset, double[] testLabels,
            double learningRate, int epochs) {
        this.learningRate = learningRate;
        this.epochs = epochs;
        this.fit(trainingDataset, trainingLabels, testDataset, testLabels);
    }

    public void fit(double[][] trainingDataset, double[] trainingLabels, double[][] testDataset, double[] testLabels,
            String method, double learningRate, int epochs) {
        this.method = method;
        this.learningRate = learningRate;
        this.epochs = epochs;
        this.fit(trainingDataset, trainingLabels, testDataset, testLabels);
    }

    @Override
    public void fit(List<Map<Integer, Double>> trainingDataset) {
        if (trainingDataset == null || trainingDataset.size() == 0) {
            throw new IllegalArgumentException("trainingDataset cannot be empty");
        }
        if (this.trainingLabels == null || this.trainingLabels.length == 0) {
            throw new IllegalArgumentException("trainingLabels must be set before calling fit() without labels for sparse data. Use fit(trainingDataset, trainingLabels) or setTrainingLabels().");
        }
        this.sparseTrainingDataset = trainingDataset;
        initSparseParams();
        initLR();
        this.sparse = true;
    }

    public void fit(List<Map<Integer, Double>> trainingDataset, String method) {
        this.method = method;
        this.fit(trainingDataset);
    }

    public void fit(List<Map<Integer, Double>> trainingDataset, double learningRate, int epochs) {
        this.learningRate = learningRate;
        this.epochs = epochs;
        this.fit(trainingDataset);
    }

    public void fit(List<Map<Integer, Double>> trainingDataset, String method, double learningRate, int epochs) {
        this.method = method;
        this.learningRate = learningRate;
        this.epochs = epochs;
        this.fit(trainingDataset);
    }

    @Override
    public void fit(List<Map<Integer, Double>> trainingDataset, double[] trainingLabels) {
        if (trainingDataset == null || trainingDataset.size() == 0) {
            throw new IllegalArgumentException("trainingDataset cannot be empty");
        }
        this.sparseTrainingDataset = trainingDataset;
        this.trainingLabels = trainingLabels;
        initSparseParams();
        initLR();
        this.sparse = true;
    }

    public void fit(List<Map<Integer, Double>> trainingDataset, double[] trainingLabels, String method) {
        this.method = method;
        this.fit(trainingDataset, trainingLabels);
    }

    public void fit(List<Map<Integer, Double>> trainingDataset, double[] trainingLabels, double learningRate, int epochs) {
        this.learningRate = learningRate;
        this.epochs = epochs;
        this.fit(trainingDataset, trainingLabels);
    }

    public void fit(List<Map<Integer, Double>> trainingDataset, double[] trainingLabels, String method, double learningRate, int epochs) {
        this.method = method;
        this.learningRate = learningRate;
        this.epochs = epochs;
        this.fit(trainingDataset, trainingLabels);
    }

    @Override
    public void fit(List<Map<Integer, Double>> trainingDataset, List<Map<Integer, Double>> testDataset) {
        if (trainingDataset == null || trainingDataset.size() == 0) {
            throw new IllegalArgumentException("trainingDataset cannot be empty");
        }
        if (this.trainingLabels == null || this.trainingLabels.length == 0) {
            throw new IllegalArgumentException("trainingLabels must be set before calling fit() without labels for sparse data. Use fit(trainingDataset, trainingLabels) or setTrainingLabels().");
        }
        this.sparseTrainingDataset = trainingDataset;
        this.sparseTestDataset = testDataset;
        initSparseParams();
        initLR();
        this.sparse = true;
    }

    public void fit(List<Map<Integer, Double>> trainingDataset, List<Map<Integer, Double>> testDataset, String method) {
        this.method = method;
        this.fit(trainingDataset, testDataset);
    }

    public void fit(List<Map<Integer, Double>> trainingDataset, List<Map<Integer, Double>> testDataset,
            double learningRate, int epochs) {
        this.learningRate = learningRate;
        this.epochs = epochs;
        this.fit(trainingDataset, testDataset);
    }

    public void fit(List<Map<Integer, Double>> trainingDataset,
            List<Map<Integer, Double>> testDataset, String method, double learningRate, int epochs) {
        this.method = method;
        this.learningRate = learningRate;
        this.epochs = epochs;
        this.fit(trainingDataset, testDataset);
    }

    @Override
    public void fit(List<Map<Integer, Double>> trainingDataset, double[] trainingLabels,
            List<Map<Integer, Double>> testDataset, double[] testLabels) {
        if (trainingDataset == null || trainingDataset.size() == 0) {
            throw new IllegalArgumentException("trainingDataset cannot be empty");
        }
        this.sparseTrainingDataset = trainingDataset;
        this.sparseTestDataset = testDataset;
        this.trainingLabels = trainingLabels;
        this.testLabels = testLabels;
        initSparseParams();
        initLR();
        this.sparse = true;
    }

    public void fit(List<Map<Integer, Double>> trainingDataset, double[] trainingLabels,
            List<Map<Integer, Double>> testDataset, double[] testLabels, String method) {
        this.method = method;
        this.fit(trainingDataset, trainingLabels, testDataset, testLabels);
    }

    public void fit(List<Map<Integer, Double>> trainingDataset, double[] trainingLabels,
            List<Map<Integer, Double>> testDataset, double[] testLabels, double learningRate, int epochs) {
        this.learningRate = learningRate;
        this.epochs = epochs;
        this.fit(trainingDataset, trainingLabels, testDataset, testLabels);
    }

    public void fit(List<Map<Integer, Double>> trainingDataset, double[] trainingLabels,
            List<Map<Integer, Double>> testDataset, double[] testLabels, String method, double learningRate, int epochs) {
        this.method = method;
        this.learningRate = learningRate;
        this.epochs = epochs;
        this.fit(trainingDataset, trainingLabels, testDataset, testLabels);
    }

    @Override
    public void fit(DatasetLoader loader, int splitPercent, String splitStrategy) {
        double splitDecimal = splitPercent / 100.0;
        this.fit(loader, splitDecimal, splitStrategy);
    }

    @Override
    public void fit(DatasetLoader loader, double splitDecimal, String splitStrategy) {
        if (loader == null || loader.getDataset() == null) {
            throw new IllegalArgumentException("DatasetLoader or underlying dataset cannot be null");
        }

        DatasetSplit splitData = loader.split(splitDecimal, splitStrategy);

        this.denseTrainingDataset = this.scaler.extractFeatures(splitData.train);
        this.trainingLabels = this.scaler.extractLabelsRegression(splitData.train);

        this.denseTestDataset = this.scaler.extractFeatures(splitData.test);
        this.testLabels = this.scaler.extractLabelsRegression(splitData.test);
        initDenseParams();
        initLR();
        this.sparse = false;
    }

    @Override
    public double[] predictLabels() {
        if (lr == null)
            throw new IllegalStateException("Model must be fitted before prediction.");

        if (!sparse && (denseTestDataset == null || denseTestDataset.length == 0)) {
            throw new IllegalStateException("No test dataset available for prediction. Call fit() with test data or use evaluate() with explicit dataset.");
        }
        if (sparse && (sparseTestDataset == null || sparseTestDataset.isEmpty())) {
            throw new IllegalStateException("No test dataset available for prediction. Call fit() with test data or use evaluate() with explicit dataset.");
        }

        int n = sparse ? sparseTestDataset.size() : denseTestDataset.length;
        double[] predictions = new double[n];

        for (int i = 0; i < n; i++) {
            predictions[i] = sparse ? predict(sparseTestDataset.get(i)) : predict(denseTestDataset[i]);
        }
        return predictions;
    }

    @Override
    public double predict(double[] row) {
        if (lr == null)
            throw new IllegalStateException("Model must be fitted before prediction.");
        requireDense();
        if (row == null)
            throw new IllegalArgumentException("Row cannot be null");
        if (row.length < lr.numFeatures)
            throw new IllegalArgumentException("Row must have at least " + lr.numFeatures + " features");
        return lr.predictRow(row);
    }

    @Override
    public double predict(Map<Integer, Double> row) {
        if (lr == null)
            throw new IllegalStateException("Model must be fitted before prediction.");
        requireSparse();
        if (row == null)
            throw new IllegalArgumentException("Row cannot be null");
        return lr.predictSparseRow(row);
    }

    @Override
    public List<Map<Integer, Double>> predictProbabilities() {
        throw new UnsupportedOperationException("predictProbabilities is not supported for regression");
    }

    @Override
    public double[][] predictMultiLabel(double threshold) {
        throw new UnsupportedOperationException("predictMultiLabel is not supported for regression");
    }

    @Override
    public Map<String, Double> evaluate(double[][] dataset, double[] labels, String[] metrics) {
        if (dataset == null || labels == null || dataset.length != labels.length) {
            throw new IllegalArgumentException("Dataset and labels must match in length.");
        }

        double[][] originalDenseTest = this.denseTestDataset;
        boolean originalSparseFlag = this.sparse;

        this.denseTestDataset = dataset;
        this.sparse = false;

        try {
            return calculateMetrics(predictLabels(), labels, metrics);
        } finally {
            this.denseTestDataset = originalDenseTest;
            this.sparse = originalSparseFlag;
        }
    }

    @Override
    public Map<String, Double> evaluate(String[] metrics) {
        if (sparse) {
            return evaluate(this.sparseTestDataset, this.testLabels, metrics);
        }
        return evaluate(this.denseTestDataset, this.testLabels, metrics);
    }

    @Override
    public Map<String, Double> evaluate(List<Map<Integer, Double>> dataset, double[] labels, String[] metrics) {
        if (dataset == null || labels == null || dataset.size() != labels.length) {
            throw new IllegalArgumentException("Dataset and labels must match in size.");
        }

        // Temporarily swap state
        List<Map<Integer, Double>> originalSparseTest = this.sparseTestDataset;
        boolean originalSparseFlag = this.sparse;

        this.sparseTestDataset = dataset;
        this.sparse = true;

        try {
            return calculateMetrics(predictLabels(), labels, metrics);
        } finally {
            this.sparseTestDataset = originalSparseTest;
            this.sparse = originalSparseFlag;
        }
    }

    @Override
    public void save(String filename) {
        try (ObjectOutputStream oos = new ObjectOutputStream(new FileOutputStream(filename))) {
            // Save core parameters
            oos.writeObject(this.epochs);
            oos.writeObject(this.method);
            oos.writeObject(this.learningRate);
            oos.writeObject(this.lambda);
            oos.writeObject(this.sparse);

            // Save datasets and labels
            if (sparse) {
                oos.writeObject(this.sparseTrainingDataset);
                oos.writeObject(this.sparseTestDataset);
            } else {
                oos.writeObject(this.denseTrainingDataset);
                oos.writeObject(this.denseTestDataset);
            }
            oos.writeObject(this.trainingLabels);
            oos.writeObject(this.testLabels);
            oos.writeObject(this.penalty);
            oos.writeObject(this.l1Ratio);
        } catch (IOException e) {
            throw new RuntimeException("Error saving LinearRegression model: " + e.getMessage(), e);
        }
    }

    @SuppressWarnings("unchecked")
    @Override
    public void load(String filename) {
        try (ObjectInputStream ois = new ObjectInputStream(new FileInputStream(filename))) {
            // Load core parameters
            this.epochs = (int) ois.readObject();
            this.method = (String) ois.readObject();
            this.learningRate = (double) ois.readObject();
            this.lambda = (double) ois.readObject();
            this.sparse = (boolean) ois.readObject();

            // Load datasets and labels
            if (sparse) {
                this.sparseTrainingDataset = (List<Map<Integer, Double>>) ois.readObject();
                this.sparseTestDataset = (List<Map<Integer, Double>>) ois.readObject();
            } else {
                this.denseTrainingDataset = (double[][]) ois.readObject();
                this.denseTestDataset = (double[][]) ois.readObject();
            }
            this.trainingLabels = (double[]) ois.readObject();
            this.testLabels = (double[]) ois.readObject();
            try {
                this.penalty = (double) ois.readObject();
                this.l1Ratio = (double) ois.readObject();
            } catch (java.io.EOFException olderFile) {
                this.penalty = 0;
                this.l1Ratio = 0;
            }

            refresh();
        } catch (IOException | ClassNotFoundException e) {
            throw new RuntimeException("Error loading LinearRegression model: " + e.getMessage(), e);
        }
    }

    @Override
    public String getModelType() {
        return "Linear Regression";
    }

    @Override
    public String getVersion() {
        return "1.0.0";
    }

    @Override
    public void refresh() {
        if (!sparse && denseTrainingDataset != null) {
            this.lr = new AbstractLinearRegression(this.denseTrainingDataset, this.trainingLabels, this.method,
                    this.learningRate,
                    this.epochs,
                    this.lambda);
            applyPenalty();
        } else if (sparse && sparseTrainingDataset != null) {
            // numFeatures is inferred in AbstractLinearRegression sparse constructor
            this.lr = new AbstractLinearRegression(this.sparseTrainingDataset, this.trainingLabels, this.method,
                    this.learningRate,
                    this.epochs,
                    this.lambda);
            applyPenalty();
        } else {
            throw new IllegalArgumentException("Dataset cannot be null.");
        }
    }

    private void initDenseParams(String method, double learningRate, int epochs, double lambda) {
        this.method = (method != null) ? method.toLowerCase() : DEFAULT_DENSE_METHOD;
        this.learningRate = (learningRate > 0 && learningRate <= 1) ? learningRate : DEFAULT_LEARNING_RATE;
        this.epochs = (epochs > 0) ? epochs : DEFAULT_EPOCHS;
        if (lambda < 0 || Double.isNaN(lambda) || Double.isInfinite(lambda)) {
            throw new IllegalArgumentException("Lambda must be a non-negative finite value");
        }
        this.lambda = lambda;
        this.sparse = false;
    }

    private void initSparseParams(String method, double learningRate, int epochs, double lambda) {
        this.method = (method != null) ? method.toLowerCase() : DEFAULT_SPARSE_METHOD;
        this.learningRate = (learningRate > 0 && learningRate <= 1) ? learningRate : DEFAULT_LEARNING_RATE;
        this.epochs = (epochs > 0) ? epochs : DEFAULT_EPOCHS;
        if (lambda < 0 || Double.isNaN(lambda) || Double.isInfinite(lambda)) {
            throw new IllegalArgumentException("Lambda must be a non-negative finite value");
        }
        this.lambda = lambda;
        this.sparse = true;
    }

    private void initDenseParams() {
        this.method = (method != null) ? method.toLowerCase() : DEFAULT_DENSE_METHOD;
        this.learningRate = (learningRate > 0 && learningRate <= 1) ? learningRate : DEFAULT_LEARNING_RATE;
        this.epochs = (epochs > 0) ? epochs : DEFAULT_EPOCHS;
        if (lambda < 0 || Double.isNaN(lambda) || Double.isInfinite(lambda)) {
            throw new IllegalArgumentException("Lambda must be a non-negative finite value");
        }
        this.sparse = false;
    }

    private void initSparseParams() {
        this.method = (method != null) ? method.toLowerCase() : DEFAULT_SPARSE_METHOD;
        this.learningRate = (learningRate > 0 && learningRate <= 1) ? learningRate : DEFAULT_LEARNING_RATE;
        this.epochs = (epochs > 0) ? epochs : DEFAULT_EPOCHS;
        if (lambda < 0 || Double.isNaN(lambda) || Double.isInfinite(lambda)) {
            throw new IllegalArgumentException("Lambda must be a non-negative finite value");
        }
        this.sparse = true;
    }

    private void initLR() {
        if (!sparse && denseTrainingDataset != null) {
            this.lr = new AbstractLinearRegression(this.denseTrainingDataset, this.trainingLabels, this.method,
                    this.learningRate, this.epochs, this.lambda);
            applyPenalty();
        } else if (sparse && sparseTrainingDataset != null) {
            this.lr = new AbstractLinearRegression(this.sparseTrainingDataset, this.trainingLabels, this.method,
                    this.learningRate, this.epochs, this.lambda);
            applyPenalty();
        }
    }

    private Map<String, Double> calculateMetrics(double[] predictions, double[] labels, String[] metrics) {
        Map<String, Double> results = new HashMap<>();

        for (String metric : metrics) {
            switch (metric.toLowerCase()) {
                case "mse":
                    results.put("mse", Metrics.mse(predictions, labels));
                    break;
                case "rmse":
                    results.put("rmse", Metrics.rmse(predictions, labels));
                    break;
                case "mae":
                    results.put("mae", Metrics.mae(predictions, labels));
                    break;
                case "r2":
                    results.put("r2", Metrics.r2(predictions, labels));
                    break;
                case "accuracy":
                case "precision":
                case "recall":
                case "specificity":
                case "f1score":
                case "balancedaccuracy":
                case "mcc":
                    throw new IllegalArgumentException("Classification metric '" + metric + "' not supported for regression. Use: mse, rmse, mae, r2");
                default:
                    throw new IllegalArgumentException("Unknown metric: " + metric + ". Supported regression metrics: mse, rmse, mae, r2");
            }
        }
        return results;
    }
}