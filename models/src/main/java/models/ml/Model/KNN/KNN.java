package models.ml.Model.KNN;

import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.ObjectInputStream;
import java.io.ObjectOutputStream;
import java.util.Comparator;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import models.ml.DatasetHandler.DatasetLoader;
import models.ml.DatasetHandler.helpers.DatasetSplit;
import models.ml.Model.Metrics;
import models.ml.Model.Model;

/**
 * K-Nearest Neighbors classifier.
 * <p>
 * Supports both dense and sparse data with multiple distance metrics.
 * Stores all training instances; predicts by majority vote of k nearest neighbors.
 * <p>
 * <b>Distance methods:</b>
 * <ul>
 *   <li>Dense: {@code euclidean}, {@code manhattan}, {@code minkowski}, {@code cosine}</li>
 *   <li>Sparse: {@code cosine} (only)</li>
 * </ul>
 * <p>
 * <b>Hyperparameters:</b>
 * <ul>
 *   <li>{@code k} — number of neighbors (default 3, must be > 0)</li>
 *   <li>{@code p} — Minkowski power (default 2, must be > 0)</li>
 *   <li>{@code method} — distance method string (default dense: euclidean, sparse: cosine)</li>
 * </ul>
 * <p>
 * See <a href="../../../../../../../docs/models.html">Models Guide</a>.
 *
 * @since 1.0
 */
public class KNN extends Model {
    public enum KNNMETHODS {
        EUCLIDEAN, MANHATTAN, MINKOWSKI, COSINE,
    }

    private static final int DEFAULT_K = 3;
    private static final int DEFAULT_P = 2;
    private static final String DEFAULT_DENSE_METHOD = "euclidean";
    private static final String DEFAULT_SPARSE_METHOD = "cosine";

    public String method;
    /** How much each neighbour's vote counts. */
    public enum Weights {
        UNIFORM, DISTANCE
    }

    /** How k is chosen. */
    public enum KSelection {
        /** The k you set. */
        FIXED,
        /** n^(4 / (d + 4)) with d the number of columns. */
        AMBIENT_DIMENSION,
        /** n^(4 / (d + 4)) with d estimated from how the data is spread. */
        INTRINSIC_DIMENSION,
        /** The k from 1 to 50 with the best leave-one-out accuracy. */
        CROSS_VALIDATION
    }

    private static final int SAMPLE = 1000;

    private int k;
    private Weights weights = Weights.UNIFORM;
    private KSelection selection = KSelection.FIXED;
    private AbstractKNN preparedFor; // the data k was last chosen for

    /** Uses this k. */
    public KNN setK(int k) {
        if (k < 1) {
            throw new IllegalArgumentException("k must be at least 1");
        }
        this.k = k;
        this.selection = KSelection.FIXED;
        return this;
    }

    public KNN setWeights(Weights weights) {
        if (weights == null) {
            throw new IllegalArgumentException("weights cannot be null");
        }
        this.weights = weights;
        this.preparedFor = null;
        return this;
    }

    /** Chooses k from the training data instead of a fixed number. */
    public KNN setKSelection(KSelection selection) {
        if (selection == null) {
            throw new IllegalArgumentException("selection cannot be null");
        }
        this.selection = selection;
        this.preparedFor = null;
        return this;
    }

    /** The k in use, choosing it first if a selection rule is set. */
    public int getK() {
        prepare();
        return k;
    }

    private void prepare() {
        if (knn == null) {
            return;
        }
        knn.distanceWeighted = weights == Weights.DISTANCE;
        if (selection == KSelection.FIXED || preparedFor == knn) {
            return;
        }
        int n = knn.numSamples;
        if (selection == KSelection.CROSS_VALIDATION) {
            k = bestByLeaveOneOut();
        } else {
            double d = selection == KSelection.AMBIENT_DIMENSION ? knn.numFeatures : intrinsicDimension();
            k = (int) Math.max(1, Math.min(n, Math.round(Math.pow(n, 4 / (d + 4)))));
        }
        preparedFor = knn;
    }

    /** Distance between two training rows, as a true metric. */
    private double between(int a, int b) {
        double d = sparse
                ? knn.distance(sparseTrainingDataset.get(a), sparseTrainingDataset.get(b))
                : knn.distance(denseTrainingDataset[a], denseTrainingDataset[b]);
        // 1 - cosine is not a metric; its square root (up to a constant) is
        return "cosine".equals(method) ? Math.sqrt(Math.max(0, d)) : d;
    }

    /** Evenly spread row numbers, at most SAMPLE of them. */
    private int[] sample() {
        int n = knn.numSamples;
        int[] rows = new int[Math.min(n, SAMPLE)];
        for (int i = 0; i < rows.length; i++) {
            rows[i] = (int) ((long) i * n / rows.length);
        }
        return rows;
    }

    /**
     * Estimated dimension of the surface the training rows lie near (the TwoNN method: compares each
     * row's distance to its nearest and second nearest neighbour).
     */
    public double intrinsicDimension() {
        if (knn == null || knn.numSamples < 3) {
            throw new IllegalStateException("Fit on at least 3 rows first");
        }
        double sum = 0;
        int used = 0;
        for (int row : sample()) {
            double first = Double.POSITIVE_INFINITY;
            double second = Double.POSITIVE_INFINITY;
            for (int i = 0; i < knn.numSamples; i++) {
                double d = between(row, i);
                if (i == row || d == 0) {
                    continue; // duplicates say nothing about the shape
                }
                if (d < first) {
                    second = first;
                    first = d;
                } else if (d < second) {
                    second = d;
                }
            }
            if (second < Double.POSITIVE_INFINITY) {
                sum += Math.log(second / first);
                used++;
            }
        }
        return sum > 0 ? used / sum : knn.numFeatures;
    }

    /** Each sampled row is predicted from all the others; one neighbour search scores every k. */
    private int bestByLeaveOneOut() {
        int n = knn.numSamples;
        int largest = Math.min(50, n - 1);
        if (largest < 1) {
            return 1;
        }
        int[] correct = new int[largest + 1];
        for (int row : sample()) {
            double[] distance = new double[n];
            Integer[] order = new Integer[n];
            for (int i = 0; i < n; i++) {
                distance[i] = i == row ? Double.POSITIVE_INFINITY : between(row, i);
                order[i] = i;
            }
            Arrays.sort(order, Comparator.comparingDouble(i -> distance[i]));
            Map<Integer, Double> votes = new HashMap<>();
            int leader = 0;
            double most = 0;
            boolean exact = weights == Weights.DISTANCE && distance[order[0]] == 0;
            for (int size = 1; size <= largest; size++) {
                int i = order[size - 1];
                double weight = 1;
                if (exact) {
                    weight = distance[i] == 0 ? 1 : 0;
                } else if (weights == Weights.DISTANCE) {
                    // between() returns a square root for cosine; vote with the model's own distance
                    weight = 1 / ("cosine".equals(method) ? distance[i] * distance[i] : distance[i]);
                }
                int label = (int) trainingLabels[i];
                double total = votes.merge(label, weight, Double::sum);
                if (total > most) { // on a tie the nearer class keeps the lead
                    most = total;
                    leader = label;
                }
                if (leader == (int) trainingLabels[row]) {
                    correct[size]++;
                }
            }
        }
        int best = 1;
        for (int size = 2; size <= largest; size++) {
            if (correct[size] > correct[best]) {
                best = size;
            }
        }
        return best;
    }
    public int p;
    private AbstractKNN knn;

    public KNN() {
    }

    public KNN(double[][] trainingDataset, int k, int p, String method) {
        super(trainingDataset);
        initDenseParams(k, p, method);
        initDenseKNN();
    }

    public KNN(double[][] trainingDataset, double[] trainingLabels, int k, int p, String method) {
        super(trainingDataset, trainingLabels);
        initDenseParams(k, p, method);
        initDenseKNN();
    }

    public KNN(double[][] trainingDataset, double[][] testDataset, int k, int p, String method) {
        super(trainingDataset, testDataset);
        initDenseParams(k, p, method);
        initDenseKNN();
    }

    public KNN(double[][] trainingDataset, double[] trainingLabels, double[][] testDataset, double[] testLabels, int k,
            int p, String method) {
        super(trainingDataset, trainingLabels, testDataset, testLabels);
        initDenseParams(k, p, method);
        initDenseKNN();
    }

    public KNN(List<Map<Integer, Double>> trainingDataset, int k, int p, String method) {
        super(trainingDataset);
        initSparseParams(k, p, method);
        initSparseKNN();
    }

    public KNN(List<Map<Integer, Double>> trainingDataset, double[] trainingLabels, int k, int p, String method) {
        super(trainingDataset, trainingLabels);
        initSparseParams(k, p, method);
        initSparseKNN();
    }

    public KNN(List<Map<Integer, Double>> trainingDataset, List<Map<Integer, Double>> testDataset, int k, int p,
            String method) {
        super(trainingDataset, testDataset);
        initSparseParams(k, p, method);
        initSparseKNN();
    }

    public KNN(List<Map<Integer, Double>> trainingDataset, double[] trainingLabels,
            List<Map<Integer, Double>> testDataset, double[] testLabels, int k, int p, String method) {
        super(trainingDataset, trainingLabels, testDataset, testLabels);
        initSparseParams(k, p, method);
        initSparseKNN();
    }

    @Override
    public void fit(double[][] trainingDataset) {
        if (trainingDataset == null || trainingDataset.length == 0) {
            throw new IllegalArgumentException("trainingDataset cannot be empty");
        }
        this.denseTrainingDataset = this.scaler.extractFeatures(trainingDataset);
        this.trainingLabels = this.scaler.extractLabels(trainingDataset);
        initDenseParams();
        initDenseKNN();
        this.sparse = false;
    }

    public void fit(double[][] trainingDataset, int k, int p) {
        this.k = k;
        this.selection = KSelection.FIXED; // an explicit k wins
        this.p = p;
        this.fit(trainingDataset);
    }

    public void fit(double[][] trainingDataset, String method) {
        this.method = method;
        this.fit(trainingDataset);
    }

    public void fit(double[][] trainingDataset, int k, int p, String method) {
        this.k = k;
        this.selection = KSelection.FIXED; // an explicit k wins
        this.p = p;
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
        initDenseKNN();
        this.sparse = false;
    }

    public void fit(double[][] trainingDataset, double[] trainingLabels, int k, int p) {
        this.k = k;
        this.selection = KSelection.FIXED; // an explicit k wins
        this.p = p;
        this.fit(trainingDataset, trainingLabels);
    }

    public void fit(double[][] trainingDataset, double[] trainingLabels, String method) {
        this.method = method;
        this.fit(trainingDataset, trainingLabels);
    }

    public void fit(double[][] trainingDataset, double[] trainingLabels, int k, int p, String method) {
        this.k = k;
        this.selection = KSelection.FIXED; // an explicit k wins
        this.p = p;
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
        initDenseKNN();
        this.sparse = false;
    }

    public void fit(double[][] trainingDataset, double[][] testDataset, int k, int p) {
        this.k = k;
        this.selection = KSelection.FIXED; // an explicit k wins
        this.p = p;
        this.fit(trainingDataset, testDataset);
    }

    public void fit(double[][] trainingDataset, double[][] testDataset, String method) {
        this.method = method;
        this.fit(trainingDataset, testDataset);
    }

    public void fit(double[][] trainingDataset, double[][] testDataset, int k, int p, String method) {
        this.k = k;
        this.selection = KSelection.FIXED; // an explicit k wins
        this.p = p;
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
        initDenseKNN();
        this.sparse = false;
    }

    public void fit(double[][] trainingDataset, double[] trainingLabels, double[][] testDataset, double[] testLabels,
            int k, int p) {
        this.k = k;
        this.selection = KSelection.FIXED; // an explicit k wins
        this.p = p;
        this.fit(trainingDataset, trainingLabels, testDataset, testLabels);
    }

    public void fit(double[][] trainingDataset, double[] trainingLabels, double[][] testDataset, double[] testLabels,
            String method) {
        this.method = method;
        this.fit(trainingDataset, trainingLabels, testDataset, testLabels);
    }

    public void fit(double[][] trainingDataset, double[] trainingLabels, double[][] testDataset, double[] testLabels,
            int k, int p, String method) {
        this.k = k;
        this.selection = KSelection.FIXED; // an explicit k wins
        this.p = p;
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
        initSparseKNN();
        this.sparse = true;
    }

    public void fit(List<Map<Integer, Double>> trainingDataset, int k, int p) {
        this.k = k;
        this.selection = KSelection.FIXED; // an explicit k wins
        this.p = p;
        this.fit(trainingDataset);
    }

    public void fit(List<Map<Integer, Double>> trainingDataset, String method) {
        this.method = method;
        this.fit(trainingDataset);
    }

    public void fit(List<Map<Integer, Double>> trainingDataset, int k, int p, String method) {
        this.k = k;
        this.selection = KSelection.FIXED; // an explicit k wins
        this.p = p;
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
        initSparseKNN();
        this.sparse = true;
    }

    public void fit(List<Map<Integer, Double>> trainingDataset, double[] trainingLabels, int k, int p) {
        this.k = k;
        this.selection = KSelection.FIXED; // an explicit k wins
        this.p = p;
        this.fit(trainingDataset, trainingLabels);
    }

    public void fit(List<Map<Integer, Double>> trainingDataset, double[] trainingLabels, String method) {
        this.method = method;
        this.fit(trainingDataset, trainingLabels);
    }

    public void fit(List<Map<Integer, Double>> trainingDataset, double[] trainingLabels, int k, int p, String method) {
        this.k = k;
        this.selection = KSelection.FIXED; // an explicit k wins
        this.p = p;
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
        initSparseKNN();
        this.sparse = true;
    }

    public void fit(List<Map<Integer, Double>> trainingDataset, List<Map<Integer, Double>> testDataset, int k, int p) {
        this.k = k;
        this.selection = KSelection.FIXED; // an explicit k wins
        this.p = p;
        this.fit(trainingDataset, testDataset);
    }

    public void fit(List<Map<Integer, Double>> trainingDataset, List<Map<Integer, Double>> testDataset, String method) {
        this.method = method;
        this.fit(trainingDataset, testDataset);
    }

    public void fit(List<Map<Integer, Double>> trainingDataset,
            List<Map<Integer, Double>> testDataset, int k, int p, String method) {
        this.k = k;
        this.selection = KSelection.FIXED; // an explicit k wins
        this.p = p;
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
        initSparseKNN();
        this.sparse = true;
    }

    public void fit(List<Map<Integer, Double>> trainingDataset, double[] trainingLabels,
            List<Map<Integer, Double>> testDataset, double[] testLabels, int k, int p) {
        this.k = k;
        this.selection = KSelection.FIXED; // an explicit k wins
        this.p = p;
        this.fit(trainingDataset, trainingLabels, testDataset, testLabels);
    }

    public void fit(List<Map<Integer, Double>> trainingDataset, double[] trainingLabels,
            List<Map<Integer, Double>> testDataset, double[] testLabels, String method) {
        this.method = method;
        this.fit(trainingDataset, trainingLabels, testDataset, testLabels);
    }

    public void fit(List<Map<Integer, Double>> trainingDataset, double[] trainingLabels,
            List<Map<Integer, Double>> testDataset, double[] testLabels, int k, int p, String method) {
        this.k = k;
        this.selection = KSelection.FIXED; // an explicit k wins
        this.p = p;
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
        initDenseKNN();
        this.sparse = false;
    }

    @Override
    public double[] predictLabels() {
        if (knn == null) {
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
        if (knn == null) {
            throw new IllegalStateException("Model must be fitted before prediction.");
        }
        requireDense();
        if (row == null) {
            throw new IllegalArgumentException("Row cannot be null");
        }
        if (row.length != knn.numFeatures) {
            throw new IllegalArgumentException("Row must have exactly " + knn.numFeatures + " features");
        }
        prepare();
        return knn.majority(row, k);
    }

    @Override
    public double predict(Map<Integer, Double> row) {
        if (knn == null) {
            throw new IllegalStateException("Model must be fitted before prediction.");
        }
        requireSparse();
        if (row == null) {
            throw new IllegalArgumentException("Row cannot be null");
        }
        prepare();
        return knn.majority(row, k);
    }

    @Override
    public List<Map<Integer, Double>> predictProbabilities() {
        int n = this.sparse ? this.sparseTestDataset.size() : this.denseTestDataset.length;

        List<Map<Integer, Double>> probabilities = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            probabilities.add(probability(i));
        }
        return probabilities;
    }

    @Override
    public double[][] predictMultiLabel(double threshold) {
        int n = sparse ? sparseTestDataset.size() : denseTestDataset.length;
        double[][] predictions = new double[n][];

        for (int i = 0; i < n; i++) {
            Map<Integer, Double> probMap = probability(i);

            List<Double> labels = new ArrayList<>();
            for (var e : probMap.entrySet()) {
                if (e.getValue() >= threshold) {
                    labels.add((double) e.getKey());
                }
            }
            predictions[i] = labels.stream().mapToDouble(Double::doubleValue).toArray();
        }
        return predictions;
    }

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
            prepare();
            oos.writeObject(this.k);
            oos.writeObject(this.p);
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
            oos.writeObject(this.weights);
            oos.writeObject(this.selection);
        } catch (IOException e) {
            throw new RuntimeException("Error saving KNN model: " + e.getMessage(), e);
        }
    }

    @SuppressWarnings("unchecked")
    @Override
    public void load(String filename) {
        try (ObjectInputStream ois = new ObjectInputStream(new FileInputStream(filename))) {
            // Load core parameters
            this.k = (int) ois.readObject();
            this.p = (int) ois.readObject();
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
                this.weights = (Weights) ois.readObject();
                this.selection = (KSelection) ois.readObject();
            } catch (java.io.EOFException olderFile) {
                this.weights = Weights.UNIFORM;
                this.selection = KSelection.FIXED;
            }

            refresh();
            this.preparedFor = this.knn;
        } catch (IOException | ClassNotFoundException e) {
            throw new RuntimeException("Error loading KNN model: " + e.getMessage(), e);
        }
    }

    @Override
    public String getModelType() {
        return "KNN";
    }

    @Override
    public String getVersion() {
        return "1.0.0";
    }

    @Override
    public void refresh() {
        if (!sparse && denseTrainingDataset != null) {
            this.knn = new AbstractKNN(this.denseTrainingDataset, this.method, this.p, this.trainingLabels);
        } else if (sparse && sparseTrainingDataset != null) {
            this.knn = new AbstractKNN(this.sparseTrainingDataset, this.method, this.p, this.trainingLabels);
        } else {
            throw new IllegalArgumentException("Dataset cannot be null.");
        }
    }

    // initialization helpers
    private void initDenseParams(int k, int p, String method) {
        this.k = (k > 0) ? k : DEFAULT_K;
        this.p = (p > 0) ? p : DEFAULT_P;
        this.method = (method != null && !method.isBlank()) ? method.trim().toLowerCase() : DEFAULT_DENSE_METHOD;
    }

    private void initDenseParams() {
        this.k = (k > 0) ? k : DEFAULT_K;
        this.p = (p > 0) ? p : DEFAULT_P;
        this.method = (method != null && !method.isBlank()) ? method.trim().toLowerCase() : DEFAULT_DENSE_METHOD;
    }

    private void initSparseParams(int k, int p, String method) {
        this.k = (k > 0) ? k : DEFAULT_K;
        this.p = (p > 0) ? p : DEFAULT_P;
        this.method = (method != null && !method.isBlank()) ? method.trim().toLowerCase() : DEFAULT_SPARSE_METHOD;
    }

    private void initSparseParams() {
        this.k = (k > 0) ? k : DEFAULT_K;
        this.p = (p > 0) ? p : DEFAULT_P;
        this.method = (method != null && !method.isBlank()) ? method.trim().toLowerCase() : DEFAULT_SPARSE_METHOD;
    }

    private void initDenseKNN() {
        this.knn = new AbstractKNN(this.denseTrainingDataset, this.method, this.p, this.trainingLabels);
    }

    private void initSparseKNN() {
        this.knn = new AbstractKNN(this.sparseTrainingDataset, this.method, this.p, this.trainingLabels);
    }

    public LinkedHashMap<Integer, Double> getNeighboursWithDistance(int queryIndex) {
        int n = sparse ? sparseTrainingDataset.size() : denseTrainingDataset.length;
        int queries = sparse
                ? (sparseTestDataset == null ? 0 : sparseTestDataset.size())
                : (denseTestDataset == null ? 0 : denseTestDataset.length);
        if (queryIndex < 0 || queryIndex >= queries) {
            throw new IndexOutOfBoundsException("Query index out of bounds.");
        }
        prepare();
        Map<Integer, Double> distances = new HashMap<>();

        for (int i = 0; i < n; i++) {
            double d;
            if (sparse) {
                d = knn.distance(sparseTestDataset.get(queryIndex), sparseTrainingDataset.get(i));
            } else {
                d = knn.distance(denseTestDataset[queryIndex], denseTrainingDataset[i]);
            }
            distances.put(i, d);
        }

        return distances.entrySet()
                .stream()
                .sorted(Map.Entry.comparingByValue())
                .limit(k)
                .collect(LinkedHashMap::new,
                        (m, e) -> m.put(e.getKey(), e.getValue()),
                        LinkedHashMap::putAll);
    }

    public int majority(int queryIndex) {
        if (sparse) {
            return (int) predict(sparseTestDataset.get(queryIndex));
        } else {
            return (int) predict(denseTestDataset[queryIndex]);
        }
    }

    public Map<Integer, Double> probability(int queryIndex) {
        Map<Integer, Double> neighbours = getNeighboursWithDistance(queryIndex);
        boolean weighted = weights == Weights.DISTANCE;
        boolean exact = weighted && neighbours.containsValue(0.0);
        Map<Integer, Double> probs = new HashMap<>();
        double total = 0;

        for (var e : neighbours.entrySet()) {
            double weight = 1;
            if (exact) {
                weight = e.getValue() == 0 ? 1 : 0;
            } else if (weighted) {
                weight = 1 / e.getValue();
            }
            probs.merge((int) trainingLabels[e.getKey()], weight, Double::sum);
            total += weight;
        }
        for (var e : probs.entrySet()) {
            e.setValue(e.getValue() / total);
        }
        return probs;
    }

    private Map<String, Double> calculateMetrics(double[] predictions, double[] labels, String[] metrics) {
        return Metrics.classification(predictions, labels, metrics);
    }
}