package models.ml.Model.SVM;

import java.io.EOFException;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.ObjectInputStream;
import java.io.ObjectOutputStream;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import models.ml.DatasetHandler.DatasetLoader;
import models.ml.DatasetHandler.helpers.DatasetSplit;
import models.ml.Model.Metrics;
import models.ml.Model.FitOptions;
import models.ml.Model.Model;

public class SVM extends Model {
    public enum SVMMETHODS {
        LINEARSVC, SVC
    }

    private static final String DEFAULT_DENSE_METHOD = "linearsvc";
    private static final String DEFAULT_SPARSE_METHOD = "linearsvc";
    private static final String DEFAULT_KERNEL = "linearkernel";
    private static final double DEFAULT_C = 1.0;
    private static final double DEFAULT_LEARNING_RATE = 0.01;
    private static final int DEFAULT_EPOCHS = 1000;
    private static final double DEFAULT_GAMMA = 1.0;
    private static final int DEFAULT_DEGREE = 3;
    private static final double DEFAULT_COEF0 = 0.0;

    public String method;
    public String kernel;
    public double C;
    public double learningRate;
    public int epochs;
    public double gamma;
    public int degree;
    public double coef0;
    private AbstractSVM svm;

    private FitOptions options = FitOptions.DEFAULTS;
    private boolean gammaScale;

    /** Weights the loss by class, for example {0=1.0, 1=5.0} to make class 1 count five times. */
    public SVM setClassWeights(Map<Integer, Double> classWeights) {
        this.options = options.withClassWeights(classWeights);
        return this;
    }

    /** Weights each class by n / (classes * its count), so rare classes are not ignored. */
    public SVM setBalancedClassWeights() {
        this.options = options.withBalancedClasses();
        return this;
    }

    /** How small the remaining error must be before training stops. */
    public SVM setTolerance(double tolerance) {
        this.options = options.withTolerance(tolerance);
        return this;
    }

    public SVM setC(double C) {
        if (!(C > 0)) {
            throw new IllegalArgumentException("C must be positive");
        }
        this.C = C;
        return this;
    }

    /** "linearkernel", "rbf" or "polynomial"; the last two switch to the kernel solver. */
    public SVM setKernel(String kernel) {
        this.kernel = kernel.toLowerCase(java.util.Locale.ROOT);
        this.method = this.kernel.startsWith("linear") ? "linearsvc" : "svc";
        return this;
    }

    public SVM setGamma(double gamma) {
        if (!(gamma > 0)) {
            throw new IllegalArgumentException("gamma must be positive");
        }
        this.gamma = gamma;
        this.gammaScale = false;
        return this;
    }

    /** gamma = 1 / (columns * variance of all values), computed from the training data. */
    public SVM setGammaScale() {
        this.gammaScale = true;
        return this;
    }

    private void applyGammaScale() {
        if (!gammaScale || sparse || denseTrainingDataset == null) {
            return;
        }
        double sum = 0;
        double squares = 0;
        long count = 0;
        for (double[] row : denseTrainingDataset) {
            for (double v : row) {
                sum += v;
                squares += v * v;
                count++;
            }
        }
        double variance = squares / count - (sum / count) * (sum / count);
        this.gamma = variance > 0 ? 1 / (denseTrainingDataset[0].length * variance) : 1;
    }

    public SVM() {
    }

    public SVM(double[][] trainingDataset, String method, String kernel,
            double C, double learningRate, int epochs, double gamma, int degree, double coef0) {
        super(trainingDataset);
        initDenseParams(method, kernel, C, learningRate, epochs, gamma, degree, coef0);
        initSVM();
    }

    public SVM(double[][] trainingDataset) {
        this(trainingDataset, DEFAULT_DENSE_METHOD, DEFAULT_KERNEL,
                DEFAULT_C, DEFAULT_LEARNING_RATE, DEFAULT_EPOCHS, DEFAULT_GAMMA, DEFAULT_DEGREE, DEFAULT_COEF0);
    }

    public SVM(double[][] trainingDataset, double[] trainingLabels,
            String method, String kernel,
            double C, double learningRate, int epochs, double gamma, int degree, double coef0) {
        super(trainingDataset, trainingLabels);
        initDenseParams(method, kernel, C, learningRate, epochs, gamma, degree, coef0);
        initSVM();
    }

    public SVM(double[][] trainingDataset, double[] trainingLabels) {
        this(trainingDataset, trainingLabels, DEFAULT_DENSE_METHOD, DEFAULT_KERNEL,
                DEFAULT_C, DEFAULT_LEARNING_RATE, DEFAULT_EPOCHS, DEFAULT_GAMMA, DEFAULT_DEGREE, DEFAULT_COEF0);
    }

    public SVM(double[][] trainingDataset, double[][] testDataset, String method, String kernel,
            double C, double learningRate, int epochs, double gamma, int degree, double coef0) {
        super(trainingDataset, testDataset);
        initDenseParams(method, kernel, C, learningRate, epochs, gamma, degree, coef0);
        initSVM();
    }

    public SVM(double[][] trainingDataset, double[][] testDataset) {
        this(trainingDataset, testDataset, DEFAULT_DENSE_METHOD, DEFAULT_KERNEL,
                DEFAULT_C, DEFAULT_LEARNING_RATE, DEFAULT_EPOCHS, DEFAULT_GAMMA, DEFAULT_DEGREE, DEFAULT_COEF0);
    }

    public SVM(double[][] trainingDataset, double[] trainingLabels, double[][] testDataset, double[] testLabels,
            String method, String kernel,
            double C, double learningRate, int epochs, double gamma, int degree, double coef0) {
        super(trainingDataset, trainingLabels, testDataset, testLabels);
        initDenseParams(method, kernel, C, learningRate, epochs, gamma, degree, coef0);
        initSVM();
    }

    public SVM(double[][] trainingDataset, double[] trainingLabels,
            double[][] testDataset, double[] testLabels) {
        this(trainingDataset, trainingLabels, testDataset, testLabels,
                DEFAULT_DENSE_METHOD, DEFAULT_KERNEL,
                DEFAULT_C, DEFAULT_LEARNING_RATE, DEFAULT_EPOCHS, DEFAULT_GAMMA, DEFAULT_DEGREE, DEFAULT_COEF0);
    }

    public SVM(List<Map<Integer, Double>> trainingDataset,
            String method, String kernel,
            double C, double learningRate, int epochs, double gamma, int degree, double coef0) {
        super(trainingDataset);
        initSparseParams(method, kernel, C, learningRate, epochs, gamma, degree, coef0);
        initSVM();
    }

    public SVM(List<Map<Integer, Double>> trainingDataset) {
        this(trainingDataset, DEFAULT_SPARSE_METHOD, DEFAULT_KERNEL,
                DEFAULT_C, DEFAULT_LEARNING_RATE, DEFAULT_EPOCHS, DEFAULT_GAMMA, DEFAULT_DEGREE, DEFAULT_COEF0);
    }

    public SVM(List<Map<Integer, Double>> trainingDataset, double[] trainingLabels,
            String method, String kernel,
            double C, double learningRate, int epochs, double gamma, int degree, double coef0) {
        super(trainingDataset, trainingLabels);
        initSparseParams(method, kernel, C, learningRate, epochs, gamma, degree, coef0);
        initSVM();
    }

    public SVM(List<Map<Integer, Double>> trainingDataset, double[] trainingLabels) {
        this(trainingDataset, trainingLabels, DEFAULT_SPARSE_METHOD, DEFAULT_KERNEL,
                DEFAULT_C, DEFAULT_LEARNING_RATE, DEFAULT_EPOCHS, DEFAULT_GAMMA, DEFAULT_DEGREE, DEFAULT_COEF0);
    }

    public SVM(List<Map<Integer, Double>> trainingDataset, List<Map<Integer, Double>> testDataset,
            String method, String kernel,
            double C, double learningRate, int epochs, double gamma, int degree, double coef0) {
        super(trainingDataset, testDataset);
        initSparseParams(method, kernel, C, learningRate, epochs, gamma, degree, coef0);
        initSVM();
    }

    public SVM(List<Map<Integer, Double>> trainingDataset, List<Map<Integer, Double>> testDataset) {
        this(trainingDataset, testDataset, DEFAULT_SPARSE_METHOD, DEFAULT_KERNEL,
                DEFAULT_C, DEFAULT_LEARNING_RATE, DEFAULT_EPOCHS, DEFAULT_GAMMA, DEFAULT_DEGREE, DEFAULT_COEF0);
    }

    public SVM(List<Map<Integer, Double>> trainingDataset, double[] trainingLabels,
            List<Map<Integer, Double>> testDataset, double[] testLabels,
            String method, String kernel,
            double C, double learningRate, int epochs, double gamma, int degree, double coef0) {
        super(trainingDataset, trainingLabels, testDataset, testLabels);
        initSparseParams(method, kernel, C, learningRate, epochs, gamma, degree, coef0);
        initSVM();
    }

    public SVM(List<Map<Integer, Double>> trainingDataset, double[] trainingLabels,
            List<Map<Integer, Double>> testDataset, double[] testLabels) {
        this(trainingDataset, trainingLabels, testDataset, testLabels,
                DEFAULT_SPARSE_METHOD, DEFAULT_KERNEL,
                DEFAULT_C, DEFAULT_LEARNING_RATE, DEFAULT_EPOCHS, DEFAULT_GAMMA, DEFAULT_DEGREE, DEFAULT_COEF0);
    }

    @Override
    public void fit(double[][] trainingDataset) {
        if (trainingDataset == null || trainingDataset.length == 0) {
            throw new IllegalArgumentException("trainingDataset cannot be empty");
        }
        this.denseTrainingDataset = this.scaler.extractFeatures(trainingDataset);
        this.trainingLabels = this.scaler.extractLabels(trainingDataset);
        initDenseParams();
        initSVM();
        this.sparse = false;
    }

    public void fit(double[][] trainingDataset, String method, String kernel, double C, double learningRate,
            int epochs) {
        this.method = method;
        this.kernel = kernel;
        this.C = C;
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
        initSVM();
        this.sparse = false;
    }

    public void fit(double[][] trainingDataset,
            double[] trainingLabels, String method, String kernel, double C, double learningRate,
            int epochs) {
        this.method = method;
        this.kernel = kernel;
        this.C = C;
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
        this.trainingLabels = this.scaler.extractLabels(trainingDataset);
        this.testLabels = this.scaler.extractLabels(testDataset);
        initDenseParams();
        initSVM();
        this.sparse = false;
    }

    public void fit(double[][] trainingDataset,
            double[][] testDataset, String method, String kernel, double C, double learningRate,
            int epochs) {
        this.method = method;
        this.kernel = kernel;
        this.C = C;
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
        initSVM();
        this.sparse = false;
    }

    public void fit(double[][] trainingDataset,
            double[] trainingLabels, double[][] testDataset, double[] testLabels, String method, String kernel,
            double C, double learningRate, int epochs) {
        this.method = method;
        this.kernel = kernel;
        this.C = C;
        this.learningRate = learningRate;
        this.epochs = epochs;
        this.fit(trainingDataset, trainingLabels, testDataset, testLabels);
    }

    @Override
    public void fit(List<Map<Integer, Double>> trainingDataset) {
        if (trainingDataset == null || trainingDataset.size() == 0) {
            throw new IllegalArgumentException("trainingDataset cannot be empty");
        }
        this.sparseTrainingDataset = trainingDataset;
        initSparseParams();
        initSVM();
        this.sparse = true;
    }

    public void fit(List<Map<Integer, Double>> trainingDataset, String method, String kernel,
            double C, double learningRate, int epochs) {
        this.method = method;
        this.kernel = kernel;
        this.C = C;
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
        initSVM();
        this.sparse = true;
    }

    public void fit(List<Map<Integer, Double>> trainingDataset, double[] trainingLabels, String method, String kernel,
            double C, double learningRate, int epochs) {
        this.method = method;
        this.kernel = kernel;
        this.C = C;
        this.learningRate = learningRate;
        this.epochs = epochs;
        this.fit(trainingDataset, trainingLabels);
    }

    @Override
    public void fit(List<Map<Integer, Double>> trainingDataset, List<Map<Integer, Double>> testDataset) {
        if (trainingDataset == null || trainingDataset.size() == 0) {
            throw new IllegalArgumentException("trainingDataset cannot be empty");
        }
        this.sparseTrainingDataset = trainingDataset;
        this.sparseTestDataset = testDataset;
        initSparseParams();
        initSVM();
        this.sparse = true;
    }

    public void fit(List<Map<Integer, Double>> trainingDataset, List<Map<Integer, Double>> testDataset, String method,
            String kernel,
            double C, double learningRate, int epochs) {
        this.method = method;
        this.kernel = kernel;
        this.C = C;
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
        initSVM();
        this.sparse = true;
    }

    public void fit(List<Map<Integer, Double>> trainingDataset, double[] trainingLabels,
            List<Map<Integer, Double>> testDataset, double[] testLabels, String method, String kernel, double C,
            double learningRate, int epochs) {
        this.method = method;
        this.kernel = kernel;
        this.C = C;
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
        this.trainingLabels = this.scaler.extractLabels(splitData.train);

        this.denseTestDataset = this.scaler.extractFeatures(splitData.test);
        this.testLabels = this.scaler.extractLabels(splitData.test);
        initDenseParams();
        initSVM();
        this.sparse = false;
    }

    @Override
    public double[] predictLabels() {
        if (svm == null) {
            throw new IllegalStateException("Model must be fitted before prediction.");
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
        if (svm == null) {
            throw new IllegalStateException("Model must be fitted before prediction.");
        }
        requireDense();
        if (row == null) {
            throw new IllegalArgumentException("Row cannot be null");
        }
        if (row.length != svm.numFeatures) {
            throw new IllegalArgumentException("Row must have exactly " + svm.numFeatures + " features");
        }
        return svm.predict(row);
    }

    @Override
    public double predict(Map<Integer, Double> row) {
        if (svm == null) {
            throw new IllegalStateException("Model must be fitted before prediction.");
        }
        requireSparse();
        if (row == null) {
            throw new IllegalArgumentException("Row cannot be null");
        }
        return svm.predictSparse(row);
    }

    @Override
    public List<Map<Integer, Double>> predictProbabilities() {
        if (svm == null) {
            throw new IllegalStateException("Model must be fitted before prediction.");
        }

        List<Map<Integer, Double>> probabilities = new ArrayList<>();
        int n = sparse ? sparseTestDataset.size() : denseTestDataset.length;

        for (int i = 0; i < n; i++) {
            Map<Integer, Double> probMap = sparse
                    ? svm.probabilities(sparseTestDataset.get(i))
                    : svm.probabilities(denseTestDataset[i]);
            probabilities.add(probMap);
        }
        return probabilities;
    }

    @Override
    public double[][] predictMultiLabel(double threshold) {
        List<Map<Integer, Double>> probs = predictProbabilities();
        double[][] multiLabels = new double[probs.size()][];

        for (int i = 0; i < probs.size(); i++) {
            List<Double> labels = new ArrayList<>();
            for (var e : probs.get(i).entrySet()) {
                if (e.getValue() >= threshold) {
                    labels.add((double) e.getKey());
                }
            }
            multiLabels[i] = labels.stream().mapToDouble(Double::doubleValue).toArray();
        }
        return multiLabels;
    }

    @Override
    public Map<String, Double> evaluate(double[][] dataset, double[] labels, String[] metrics) {
        if (dataset == null || labels == null || dataset.length != labels.length) {
            throw new IllegalArgumentException("Dataset and labels must match in length.");
        }

        // Temporarily swap state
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
    public Map<String, Double> evaluate(String[] metrics) {
        if (sparse) {
            return evaluate(this.sparseTestDataset, this.testLabels, metrics);
        }
        return evaluate(this.denseTestDataset, this.testLabels, metrics);
    }

    @Override
    public void save(String filename) {
        try (ObjectOutputStream oos = new ObjectOutputStream(new FileOutputStream(filename))) {
            // Save core parameters
            oos.writeObject(this.method);
            oos.writeObject(this.kernel);
            oos.writeObject(this.C);
            oos.writeObject(this.learningRate);
            oos.writeObject(this.epochs);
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
            oos.writeObject(this.gamma);
            oos.writeObject(this.degree);
            oos.writeObject(this.coef0);
            oos.writeObject(this.options);
            oos.writeObject(this.gammaScale);
            oos.writeObject(this.svm); // trained weights: load() need not retrain

        } catch (IOException e) {
            throw new RuntimeException("Error saving SVM model: " + e.getMessage(), e);
        }
    }

    @SuppressWarnings("unchecked")
    @Override
    public void load(String filename) {
        try (ObjectInputStream ois = new ObjectInputStream(new FileInputStream(filename))) {
            // Load core parameters
            this.method = (String) ois.readObject();
            this.kernel = (String) ois.readObject();
            this.C = (double) ois.readObject();
            this.learningRate = (double) ois.readObject();
            this.epochs = (int) ois.readObject();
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
                this.gamma = (double) ois.readObject();
                this.degree = (int) ois.readObject();
                this.coef0 = (double) ois.readObject();
                this.options = (FitOptions) ois.readObject();
                this.gammaScale = (boolean) ois.readObject();
            } catch (EOFException olderFile) {
                // Files written before these were saved
                this.gamma = DEFAULT_GAMMA;
                this.degree = DEFAULT_DEGREE;
                this.coef0 = DEFAULT_COEF0;
            }

            // Rebuild the SVM
            Object trained;
            try {
                trained = ois.readObject();
            } catch (java.io.EOFException olderFile) {
                trained = null; // saved before weights were stored
            }
            if (trained != null) {
                this.svm = (AbstractSVM) trained;
            } else {
                refresh();
            }
        } catch (IOException | ClassNotFoundException e) {
            throw new RuntimeException("Error loading SVM model: " + e.getMessage(), e);
        }
    }

    @Override
    public String getModelType() {
        return "Support Vector Machine(SVM)";
    }

    @Override
    public String getVersion() {
        return "1.0.0";
    }

    @Override
    public void refresh() {
        if (!sparse && denseTrainingDataset != null) {
            applyGammaScale();
            this.svm = FitOptions.with(options, () -> new AbstractSVM(denseTrainingDataset, trainingLabels, C, learningRate, epochs, kernel, method,
                    gamma, degree, coef0));
        } else if (sparse && sparseTrainingDataset != null) {
            applyGammaScale();
            this.svm = FitOptions.with(options, () -> new AbstractSVM(sparseTrainingDataset, trainingLabels, C, learningRate, epochs, kernel,
                    method, gamma, degree, coef0));
        } else {
            throw new IllegalArgumentException("Dataset cannot be null.");
        }
    }

    private void initDenseParams(String method, String kernel, double C, double learningRate, int epochs,
            double gamma, int degree, double coef0) {
        this.method = (method != null) ? method.toLowerCase() : DEFAULT_DENSE_METHOD;
        this.kernel = (kernel != null) ? kernel.toLowerCase() : DEFAULT_KERNEL;
        this.C = (C > 0) ? C : DEFAULT_C;
        this.learningRate = (learningRate > 0) ? learningRate : DEFAULT_LEARNING_RATE;
        this.epochs = (epochs > 0) ? epochs : DEFAULT_EPOCHS;
        this.gamma = gamma;
        this.degree = degree;
        this.coef0 = coef0;
        this.sparse = false;
    }

    private void initSparseParams(String method, String kernel, double C, double learningRate, int epochs,
            double gamma, int degree, double coef0) {
        this.method = (method != null) ? method.toLowerCase() : DEFAULT_SPARSE_METHOD;
        this.kernel = (kernel != null) ? kernel.toLowerCase() : DEFAULT_KERNEL;
        this.C = (C > 0) ? C : DEFAULT_C;
        this.learningRate = (learningRate > 0) ? learningRate : DEFAULT_LEARNING_RATE;
        this.epochs = (epochs > 0) ? epochs : DEFAULT_EPOCHS;
        this.gamma = gamma;
        this.degree = degree;
        this.coef0 = coef0;
        this.sparse = true;
    }

    /**
     * Initializes parameters for dense training from fields set by the caller.
     * <p>
     * Semantics for gamma, degree, coef0 (when using no-arg dense fit):
     * <ul>
     *   <li>Positive value (> 0): kept as explicit user setting.</li>
     *   <li>Zero (0.0 for gamma/coef0, 0 for degree): treated as "unset", default is applied
     *       (gamma=1.0, degree=3, coef0=0.0).</li>
     *   <li>Negative value: throws {@code IllegalArgumentException}.</li>
     * </ul>
     * Explicitly set positive values persist through fit. Values of exactly zero take the default.
     * This method is called by all dense {@code fit()} overloads that do not take gamma/degree/coef0
     * as arguments.
     * <p>
     * Note: constructors that take explicit gamma/degree/coef0 pass those values directly to
     * {@link AbstractSVM}, which validates them; a value of exactly 0 passed there will still
     * throw because AbstractSVM requires gamma > 0, degree > 0, coef0 >= 0.
     */
    private void initDenseParams() {
        this.method = (method != null) ? method.toLowerCase() : DEFAULT_DENSE_METHOD;
        this.kernel = (kernel != null) ? kernel.toLowerCase() : DEFAULT_KERNEL;
        this.C = (C > 0) ? C : DEFAULT_C;
        this.learningRate = (learningRate > 0) ? learningRate : DEFAULT_LEARNING_RATE;
        this.epochs = (epochs > 0) ? epochs : DEFAULT_EPOCHS;
        // Apply defaults for unset params; throw for explicitly invalid values
        if (gamma > 0) {
            this.gamma = gamma;
        } else if (gamma == 0.0) {
            this.gamma = DEFAULT_GAMMA;
        } else {
            throw new IllegalArgumentException("Gamma must be positive");
        }
        if (degree > 0) {
            this.degree = degree;
        } else if (degree == 0) {
            this.degree = DEFAULT_DEGREE;
        } else {
            throw new IllegalArgumentException("Degree must be positive");
        }
        if (coef0 >= 0) {
            this.coef0 = coef0;
        } else {
            throw new IllegalArgumentException("Coef0 must be non-negative");
        }
        this.sparse = false;
    }

    private void initSparseParams() {
        this.method = (method != null) ? method.toLowerCase() : DEFAULT_SPARSE_METHOD;
        this.kernel = (kernel != null) ? kernel.toLowerCase() : DEFAULT_KERNEL;
        this.C = (C > 0) ? C : DEFAULT_C;
        this.learningRate = (learningRate > 0) ? learningRate : DEFAULT_LEARNING_RATE;
        this.epochs = (epochs > 0) ? epochs : DEFAULT_EPOCHS;
        this.sparse = true;
    }

    private void initSVM() {
        if (!sparse && denseTrainingDataset != null) {
            applyGammaScale();
            this.svm = FitOptions.with(options, () -> new AbstractSVM(denseTrainingDataset, trainingLabels, C, learningRate, epochs, kernel, method,
                    gamma, degree, coef0));
        } else if (sparse && sparseTrainingDataset != null) {
            applyGammaScale();
            this.svm = FitOptions.with(options, () -> new AbstractSVM(sparseTrainingDataset, trainingLabels, C, learningRate, epochs, kernel,
                    method, gamma, degree, coef0));
        } else {
            throw new IllegalArgumentException("Dataset cannot be null.");
        }
    }

    private Map<String, Double> calculateMetrics(double[] predictions, double[] labels, String[] metrics) {
        return Metrics.classification(predictions, labels, metrics);
    }
}
