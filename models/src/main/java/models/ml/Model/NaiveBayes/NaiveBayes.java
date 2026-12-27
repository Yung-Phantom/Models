package models.ml.Model.NaiveBayes;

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
import models.ml.Model.Model;

public class NaiveBayes extends Model {
    public enum NBMETHODS {
        GAUSSIAN, MULTINOMIAL, BERNOULLI
    }

    private static final String DEFAULT_DENSE_METHOD = "gaussian";
    private static final String DEFAULT_SPARSE_METHOD = "multinomial";
    private static final double DEFAULT_ALPHA = 1.0;
    public String method;
    public double alpha;
    private AbstractNaiveBayes nb;

    private double varSmoothing = 0;
    private java.util.HashMap<Integer, Double> classPriors;

    // Settings take effect at the next fit

    /** Additive smoothing for the multinomial and Bernoulli methods. */
    public NaiveBayes setAlpha(double alpha) {
        if (!(alpha > 0)) {
            throw new IllegalArgumentException("alpha must be positive");
        }
        this.alpha = alpha;
        return this;
    }

    /** Gaussian only: widens every variance by this share of the largest one (scikit-learn uses 1e-9). */
    public NaiveBayes setVarSmoothing(double smoothing) {
        if (!(smoothing >= 0)) {
            throw new IllegalArgumentException("smoothing cannot be negative");
        }
        this.varSmoothing = smoothing;
        return this;
    }

    /** Your own probability for each class, instead of its share of the training data. */
    public NaiveBayes setClassPriors(Map<Integer, Double> priors) {
        double total = priors.values().stream().mapToDouble(Double::doubleValue).sum();
        if (priors.values().stream().anyMatch(p -> !(p > 0)) || Math.abs(total - 1) > 1e-6) {
            throw new IllegalArgumentException("Priors must be positive and add to 1");
        }
        this.classPriors = new java.util.HashMap<>(priors);
        return this;
    }

    public NaiveBayes() {
    }

    public NaiveBayes(double[][] trainingDataset, String method, double alpha) {
        super(trainingDataset);
        initDenseParams(method, alpha);
        initNB();
    }

    public NaiveBayes(double[][] trainingDataset, double[] trainingLabels, String method, double alpha) {
        super(trainingDataset, trainingLabels);
        initDenseParams(method, alpha);
        initNB();
    }

    public NaiveBayes(double[][] trainingDataset, double[][] testDataset, String method, double alpha) {
        super(trainingDataset, testDataset);
        initDenseParams(method, alpha);
        initNB();
    }

    public NaiveBayes(double[][] trainingDataset, double[] trainingLabels, double[][] testDataset, double[] testLabels,
            String method, double alpha) {
        super(trainingDataset, trainingLabels, testDataset, testLabels);
        initDenseParams(method, alpha);
        initNB();
    }

    public NaiveBayes(List<Map<Integer, Double>> trainingDataset, String method, double alpha) {
        super(trainingDataset);
        initSparseParams(method, alpha);
        initNB();
    }

    public NaiveBayes(List<Map<Integer, Double>> trainingDataset, double[] trainingLabels, String method,
            double alpha) {
        super(trainingDataset, trainingLabels);
        initSparseParams(method, alpha);
        initNB();
    }

    public NaiveBayes(List<Map<Integer, Double>> trainingDataset, List<Map<Integer, Double>> testDataset,
            String method, double alpha) {
        super(trainingDataset, testDataset);
        initSparseParams(method, alpha);
        initNB();
    }

    public NaiveBayes(List<Map<Integer, Double>> trainingDataset, double[] trainingLabels,
            List<Map<Integer, Double>> testDataset, double[] testLabels, String method, double alpha) {
        super(trainingDataset, trainingLabels, testDataset, testLabels);
        initSparseParams(method, alpha);
        initNB();
    }

    @Override
    public void fit(double[][] trainingDataset) {
        if (trainingDataset == null || trainingDataset.length == 0) {
            throw new IllegalArgumentException("trainingDataset cannot be empty");
        }
        this.denseTrainingDataset = this.scaler.extractFeatures(trainingDataset);
        this.trainingLabels = this.scaler.extractLabels(trainingDataset);
        initDenseParams();
        initNB();
        this.sparse = false;
    }

    public void fit(double[][] trainingDataset, double alpha) {
        this.alpha = alpha;
        this.fit(trainingDataset);
    }

    public void fit(double[][] trainingDataset, String method) {
        this.method = method;
        this.fit(trainingDataset);
    }

    public void fit(double[][] trainingDataset, double alpha, String method) {
        this.alpha = alpha;
        this.method = method;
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
        initNB();
        this.sparse = false;
    }

    public void fit(double[][] trainingDataset, double[] trainingLabels, double alpha) {
        this.alpha = alpha;
        this.fit(trainingDataset, trainingLabels);
    }

    public void fit(double[][] trainingDataset, double[] trainingLabels, String method) {
        this.method = method;
        this.fit(trainingDataset, trainingLabels);
    }

    public void fit(double[][] trainingDataset, double[] trainingLabels, double alpha, String method) {
        this.alpha = alpha;
        this.method = method;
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
        initNB();
        this.sparse = false;
    }

    public void fit(double[][] trainingDataset, double[][] testDataset, double alpha) {
        this.alpha = alpha;
        this.fit(trainingDataset, testDataset);
    }

    public void fit(double[][] trainingDataset, double[][] testDataset, String method) {
        this.method = method;
        this.fit(trainingDataset, testDataset);
    }

    public void fit(double[][] trainingDataset, double[][] testDataset, double alpha, String method) {
        this.alpha = alpha;
        this.method = method;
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
        initNB();
        this.sparse = false;
    }

    public void fit(double[][] trainingDataset, double[] trainingLabels, double[][] testDataset, double[] testLabels,
            double alpha) {
        this.alpha = alpha;
        this.fit(trainingDataset, trainingLabels, testDataset, testLabels);
    }

    public void fit(double[][] trainingDataset, double[] trainingLabels, double[][] testDataset, double[] testLabels,
            String method) {
        this.method = method;
        this.fit(trainingDataset, trainingLabels, testDataset, testLabels);
    }

    public void fit(double[][] trainingDataset, double[] trainingLabels, double[][] testDataset, double[] testLabels,
            double alpha, String method) {
        this.alpha = alpha;
        this.method = method;
        this.fit(trainingDataset, trainingLabels, testDataset, testLabels);
    }

    @Override
    public void fit(List<Map<Integer, Double>> trainingDataset) {
        if (trainingDataset == null || trainingDataset.size() == 0) {
            throw new IllegalArgumentException("trainingDataset cannot be empty");
        }
        this.sparseTrainingDataset = trainingDataset;
            initSparseParams();
            initNB();
        this.sparse = true;
    }

    public void fit(List<Map<Integer, Double>> trainingDataset, double alpha) {
        this.alpha = alpha;
        this.fit(trainingDataset);
    }

    public void fit(List<Map<Integer, Double>> trainingDataset, String method) {
        this.method = method;
        this.fit(trainingDataset);
    }

    public void fit(List<Map<Integer, Double>> trainingDataset, double alpha, String method) {
        this.alpha = alpha;
        this.method = method;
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
        initNB();
        this.sparse = true;
    }

    public void fit(List<Map<Integer, Double>> trainingDataset, double[] trainingLabels, double alpha) {
        this.alpha = alpha;
        this.fit(trainingDataset, trainingLabels);
    }

    public void fit(List<Map<Integer, Double>> trainingDataset, double[] trainingLabels, String method) {
        this.method = method;
        this.fit(trainingDataset, trainingLabels);
    }

    public void fit(List<Map<Integer, Double>> trainingDataset, double[] trainingLabels, double alpha, String method) {
        this.alpha = alpha;
        this.method = method;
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
        initNB();
        this.sparse = true;
    }

    public void fit(List<Map<Integer, Double>> trainingDataset, List<Map<Integer, Double>> testDataset, double alpha) {
        this.alpha = alpha;
        this.fit(trainingDataset, testDataset);
    }

    public void fit(List<Map<Integer, Double>> trainingDataset, List<Map<Integer, Double>> testDataset, String method) {
        this.method = method;
        this.fit(trainingDataset, testDataset);
    }

    public void fit(List<Map<Integer, Double>> trainingDataset,
            List<Map<Integer, Double>> testDataset, double alpha, String method) {
        this.alpha = alpha;
        this.method = method;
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
        initNB();
        this.sparse = true;
    }

    public void fit(List<Map<Integer, Double>> trainingDataset, double[] trainingLabels,
            List<Map<Integer, Double>> testDataset, double[] testLabels, double alpha) {
        this.alpha = alpha;
        this.fit(trainingDataset, trainingLabels, testDataset, testLabels);
    }

    public void fit(List<Map<Integer, Double>> trainingDataset, double[] trainingLabels,
            List<Map<Integer, Double>> testDataset, double[] testLabels, double alpha, String method) {
        this.alpha = alpha;
        this.method = method;
        this.fit(trainingDataset, trainingLabels, testDataset, testLabels);
    }

    public void fit(List<Map<Integer, Double>> trainingDataset, double[] trainingLabels,
            List<Map<Integer, Double>> testDataset, double[] testLabels, String method) {
        this.method = method;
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
        initNB();
        this.sparse = false;
    }

    @Override
    public double[] predictLabels() {
        if (nb == null)
            throw new IllegalStateException("Model must be fitted before prediction.");

        // Determine which dataset to predict on (Test set)
        int n = sparse ? sparseTestDataset.size() : denseTestDataset.length;
        double[] predictions = new double[n];

        for (int i = 0; i < n; i++) {
            predictions[i] = sparse ? predict(sparseTestDataset.get(i)) : predict(denseTestDataset[i]);
        }
        return predictions;
    }

    @Override
    public double predict(double[] row) {
        if (nb == null)
            throw new IllegalStateException("Model must be fitted before prediction.");
        requireDense();
        if (row == null)
            throw new IllegalArgumentException("Row cannot be null");
        if (row.length != nb.numFeatures)
            throw new IllegalArgumentException("Row must have exactly " + nb.numFeatures + " features");
        return nb.predictClass(row);
    }

    @Override
    public double predict(Map<Integer, Double> row) {
        if (nb == null)
            throw new IllegalStateException("Model must be fitted before prediction.");
        requireSparse();
        if (row == null)
            throw new IllegalArgumentException("Row cannot be null");
        Map<Integer, Double> probs = nb.computeProbabilities(row);
        return getMaxProbabilityClass(probs);
    }

    @Override
    public List<Map<Integer, Double>> predictProbabilities() {
        if (nb == null)
            throw new IllegalStateException("Model must be fitted before prediction.");

        List<Map<Integer, Double>> allProbabilities = new ArrayList<>();
        int n = sparse ? sparseTestDataset.size() : denseTestDataset.length;

        for (int i = 0; i < n; i++) {
            allProbabilities.add(sparse ? nb.computeProbabilities(sparseTestDataset.get(i))
                    : nb.computeProbabilities(denseTestDataset[i]));
        }
        return allProbabilities;
    }

    @Override
    public double[][] predictMultiLabel(double threshold) {
        List<Map<Integer, Double>> probs = predictProbabilities();
        double[][] multiLabels = new double[probs.size()][];

        for (int i = 0; i < probs.size(); i++) {
            multiLabels[i] = probs.get(i).entrySet().stream()
                    .filter(entry -> entry.getValue() >= threshold)
                    .mapToDouble(entry -> (double) entry.getKey())
                    .toArray();
        }
        return multiLabels;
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
            oos.writeObject(this.alpha);
            oos.writeObject(this.method);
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
            oos.writeObject(this.varSmoothing);
            oos.writeObject(this.classPriors);
            oos.writeObject(this.nb); // trained weights: load() need not retrain

        } catch (IOException e) {
            throw new RuntimeException("Error saving Naive Bayes model: " + e.getMessage(), e);
        }
    }

    @SuppressWarnings("unchecked")
    @Override
    public void load(String filename) {
        try (ObjectInputStream ois = new ObjectInputStream(new FileInputStream(filename))) {
            // Load core parameters
            this.alpha = (double) ois.readObject();
            this.method = (String) ois.readObject();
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
                this.varSmoothing = (double) ois.readObject();
                this.classPriors = (java.util.HashMap<Integer, Double>) ois.readObject();
            } catch (java.io.EOFException olderFile) {
                this.varSmoothing = 0;
                this.classPriors = null;
            }

            Object trained;
            try {
                trained = ois.readObject();
            } catch (java.io.EOFException olderFile) {
                trained = null; // saved before weights were stored
            }
            if (trained != null) {
                this.nb = (AbstractNaiveBayes) trained;
            } else {
                refresh();
            }
        } catch (IOException | ClassNotFoundException e) {
            throw new RuntimeException("Error loading Naive Bayes model: " + e.getMessage(), e);
        }
    }

    @Override
    public String getModelType() {
        return "Naive Bayes";
    }

    @Override
    public String getVersion() {
        return "1.0.0";
    }

    @Override
    public void refresh() {
        if (!sparse && denseTrainingDataset != null) {
            this.nb = new AbstractNaiveBayes(this.denseTrainingDataset, this.trainingLabels, this.method, this.alpha);
            this.nb.tune(varSmoothing, classPriors);
        } else if (sparse && sparseTrainingDataset != null) {
            this.nb = new AbstractNaiveBayes(this.sparseTrainingDataset, this.trainingLabels, this.method, this.alpha);
            this.nb.tune(varSmoothing, classPriors);
        } else {
            throw new IllegalArgumentException("Dataset cannot be null.");
        }
    }

    private void initDenseParams(String method, double alpha) {
        this.method = (method != null) ? method.toLowerCase() : DEFAULT_DENSE_METHOD;
        this.alpha = (alpha > 0) ? alpha : DEFAULT_ALPHA;
        this.sparse = false;
    }

    private void initSparseParams(String method, double alpha) {
        this.method = (method != null) ? method.toLowerCase() : DEFAULT_SPARSE_METHOD;
        this.alpha = (alpha > 0) ? alpha : DEFAULT_ALPHA;
        this.sparse = true;
    }
    private void initDenseParams() {
        this.method = (method != null) ? method.toLowerCase() : DEFAULT_DENSE_METHOD;
        this.alpha = (alpha > 0) ? alpha : DEFAULT_ALPHA;
        this.sparse = false;
    }

    private void initSparseParams() {
        this.method = (method != null) ? method.toLowerCase() : DEFAULT_SPARSE_METHOD;
        this.alpha = (alpha > 0) ? alpha : DEFAULT_ALPHA;
        this.sparse = true;
    }

    private void initNB() {
        if (!sparse && denseTrainingDataset != null) {
            this.nb = new AbstractNaiveBayes(this.denseTrainingDataset, this.trainingLabels, this.method, this.alpha);
            this.nb.tune(varSmoothing, classPriors);
        } else if (sparse && sparseTrainingDataset != null) {
            this.nb = new AbstractNaiveBayes(this.sparseTrainingDataset, this.trainingLabels, this.method, this.alpha);
            this.nb.tune(varSmoothing, classPriors);
        }
    }

    private int getMaxProbabilityClass(Map<Integer, Double> probabilities) {
        return probabilities.entrySet().stream()
                .max(Map.Entry.comparingByValue())
                .map(Map.Entry::getKey)
                .orElseThrow(() -> new RuntimeException("Probability map is empty"));
    }

    private Map<String, Double> calculateMetrics(double[] predictions, double[] labels, String[] metrics) {
        return Metrics.classification(predictions, labels, metrics);
    }
}
