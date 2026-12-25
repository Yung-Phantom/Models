package models.ml.Model;

import models.ml.DatasetHandler.DatasetLoader;
import models.ml.DatasetHandler.helpers.DatasetSplit;

import java.io.*;
import java.util.*;

/**
 * Shared plumbing for models that work on dense rows: data handling, evaluation and persistence.
 * Sparse rows are accepted and expanded. Saved files hold the learned parameters only, so loading
 * never retrains.
 */
public abstract class DenseModel extends Model {
    protected int numFeatures;

    /** Learns from dense rows. {@code y} is null for unsupervised models. */
    protected abstract void train(double[][] x, double[] y);

    protected abstract double predictRow(double[] row);

    /** Score per class; empty where the model has no notion of probability. */
    protected abstract Map<Integer, Double> probabilitiesRow(double[] row);

    protected abstract Serializable state();

    protected abstract void restore(Object state);

    /** Whether {@code fit(data)} treats the last column as the label. */
    protected boolean supervised() {
        return true;
    }

    private void start(double[][] x, double[] y) {
        if (x == null || x.length == 0 || x[0].length == 0)
            throw new IllegalArgumentException("Training data cannot be null or empty");
        for (double[] row : x) {
            if (row == null || row.length != x[0].length)
                throw new IllegalArgumentException("All rows must have the same number of features");
            for (double v : row)
                if (!Double.isFinite(v))
                    throw new IllegalArgumentException("Training data contains NaN or Infinity");
        }
        if (supervised() && (y == null || y.length != x.length))
            throw new IllegalArgumentException("Need one label per row");
        denseTrainingDataset = x;
        trainingLabels = y;
        numFeatures = x[0].length;
        sparse = false;
        train(x, y);
    }

    private double[][] dense(List<Map<Integer, Double>> rows, int width) {
        double[][] out = new double[rows.size()][width];
        for (int i = 0; i < out.length; i++)
            for (var e : rows.get(i).entrySet())
                if (e.getKey() < width)
                    out[i][e.getKey()] = e.getValue();
        return out;
    }

    private static int width(List<Map<Integer, Double>> rows) {
        return rows.stream().flatMap(r -> r.keySet().stream()).mapToInt(Integer::intValue).max().orElse(-1) + 1;
    }

    private double[][] features(double[][] data) {
        return supervised() ? scaler.extractFeatures(data) : data;
    }

    private double[] labels(double[][] data) {
        return supervised() ? scaler.extractLabelsRegression(data) : null;
    }

    @Override
    public void fit(double[][] train) {
        start(features(train), labels(train));
    }

    @Override
    public void fit(double[][] x, double[] y) {
        start(x, y);
    }

    @Override
    public void fit(double[][] train, double[][] test) {
        fit(train);
        denseTestDataset = features(test);
        testLabels = labels(test);
    }

    @Override
    public void fit(double[][] x, double[] y, double[][] testX, double[] testY) {
        start(x, y);
        denseTestDataset = testX;
        testLabels = testY;
    }

    @Override
    public void fit(List<Map<Integer, Double>> x) {
        start(dense(x, width(x)), null);
    }

    @Override
    public void fit(List<Map<Integer, Double>> x, double[] y) {
        start(dense(x, width(x)), y);
    }

    @Override
    public void fit(List<Map<Integer, Double>> x, List<Map<Integer, Double>> testX) {
        fit(x);
        denseTestDataset = dense(testX, numFeatures);
    }

    @Override
    public void fit(List<Map<Integer, Double>> x, double[] y, List<Map<Integer, Double>> testX, double[] testY) {
        fit(x, y);
        denseTestDataset = dense(testX, numFeatures);
        testLabels = testY;
    }

    @Override
    public void fit(DatasetLoader data, int splitPercent, String strategy) {
        use(data.split(splitPercent, strategy));
    }

    @Override
    public void fit(DatasetLoader data, double splitDecimal, String strategy) {
        use(data.split(splitDecimal, strategy));
    }

    private void use(DatasetSplit parts) {
        fit(parts.train);
        if (parts.test.length > 0) {
            denseTestDataset = features(parts.test);
            testLabels = labels(parts.test);
        }
    }

    private double[] checked(double[] row) {
        if (numFeatures == 0)
            throw new IllegalStateException("Model must be fitted first");
        if (row == null || row.length != numFeatures)
            throw new IllegalArgumentException("Row must have exactly " + numFeatures + " features");
        return row;
    }

    private double[][] testRows() {
        if (denseTestDataset == null)
            throw new IllegalStateException("No test dataset");
        return denseTestDataset;
    }

    @Override
    public double predict(double[] row) {
        return predictRow(checked(row));
    }

    @Override
    public double predict(Map<Integer, Double> row) {
        return predict(dense(List.of(row), numFeatures)[0]);
    }

    @Override
    public double[] predictLabels() {
        return predictAll(testRows());
    }

    private double[] predictAll(double[][] rows) {
        double[] out = new double[rows.length];
        for (int i = 0; i < rows.length; i++)
            out[i] = predict(rows[i]);
        return out;
    }

    @Override
    public List<Map<Integer, Double>> predictProbabilities() {
        List<Map<Integer, Double>> out = new ArrayList<>();
        for (double[] row : testRows())
            out.add(probabilitiesRow(checked(row)));
        return out;
    }

    @Override
    public double[][] predictMultiLabel(double threshold) {
        return predictProbabilities().stream()
                .map(p -> p.entrySet().stream().filter(e -> e.getValue() >= threshold)
                        .mapToDouble(Map.Entry::getKey).sorted().toArray())
                .toArray(double[][]::new);
    }

    @Override
    public Map<String, Double> evaluate(double[][] x, double[] y, String[] metrics) {
        return Metrics.classification(predictAll(x), y, metrics);
    }

    @Override
    public Map<String, Double> evaluate(String[] metrics) {
        if (testLabels == null)
            throw new IllegalStateException("No test labels");
        return Metrics.classification(predictLabels(), testLabels, metrics);
    }

    @Override
    public Map<String, Double> evaluate(List<Map<Integer, Double>> x, double[] y, String[] metrics) {
        return evaluate(dense(x, numFeatures), y, metrics);
    }

    @Override
    public void save(String path) {
        if (numFeatures == 0)
            throw new IllegalStateException("Model must be fitted before save");
        try (ObjectOutputStream out = new ObjectOutputStream(new BufferedOutputStream(new FileOutputStream(path)))) {
            out.writeUTF(getModelType());
            out.writeInt(numFeatures);
            out.writeObject(state());
        } catch (IOException e) {
            throw new RuntimeException("Error saving model: " + e.getMessage(), e);
        }
    }

    /** Java deserialization: never load files from an untrusted source. */
    @Override
    public void load(String path) {
        try (ObjectInputStream in = new ObjectInputStream(new BufferedInputStream(new FileInputStream(path)))) {
            String type = in.readUTF();
            if (!type.equals(getModelType()))
                throw new IllegalArgumentException("File holds a " + type + ", not a " + getModelType());
            int features = in.readInt();
            restore(in.readObject());
            numFeatures = features;
        } catch (IOException | ClassNotFoundException e) {
            throw new RuntimeException("Error loading model: " + e.getMessage(), e);
        }
    }

    @Override
    public void refresh() {
        if (denseTrainingDataset == null)
            throw new IllegalStateException("No training data to refit from");
        start(denseTrainingDataset, trainingLabels);
    }

    @Override
    public String getVersion() {
        return "1.0";
    }
}
