package models.ml.Model.KNN;

import java.util.*;

public class AbstractKNN {
    public double[][] dataset;
    public List<Map<Integer, Double>> sparseDataset;
    private boolean sparse = false;

    public String method;
    public int p;

    public int numSamples;
    public int numFeatures;

    public double[] trainingLabels;

    // public double[] weights;
    public double[][] distances;

    public AbstractKNN(List<Map<Integer, Double>> sparseDataset, String method, int p, double[] trainingLabels) {
        
        this.sparse = true;
        if (method == null)
            throw new IllegalArgumentException("Method cannot be null");

        if (sparseDataset == null || sparseDataset.isEmpty())
            throw new IllegalArgumentException("Empty sparse dataset");

        // Infer numFeatures from max feature index + 1 (like AbstractNaiveBayes)
        this.numFeatures = inferFeatureCount(sparseDataset);

        for (Map<Integer, Double> row : sparseDataset) {
            if (row == null)
                throw new IllegalArgumentException("Sparse dataset contains null row");
            for (double val : row.values()) {
                if (Double.isNaN(val) || Double.isInfinite(val)) {
                    throw new IllegalArgumentException("Dataset contains NaN or Infinity");
                }
            }
            // Check for negative keys
            for (Integer key : row.keySet()) {
                if (key < 0) {
                    throw new IllegalArgumentException("Sparse dataset contains negative feature index: " + key);
                }
            }
        }

        this.sparseDataset = sparseDataset;
        this.numSamples = sparseDataset.size();
        this.trainingLabels = trainingLabels;

        this.method = method.trim().toLowerCase();
        if (!Set.of("euclidean", "manhattan", "minkowski", "cosine").contains(this.method))
            throw new IllegalArgumentException("Unsupported method: " + method);

        this.p = p;
    }

    public AbstractKNN(double[][] dataset, String method, int p, double[] trainingLabels) {
        
        this.sparse = false;
        if (dataset == null || dataset.length == 0)
            throw new IllegalArgumentException("Empty dataset");

        if (method == null)
            throw new IllegalArgumentException("Method cannot be null");

        this.dataset = dataset;

        this.numFeatures = dataset[0].length;
        for (double[] row : dataset) {
            if (row == null)
                throw new IllegalArgumentException("Dense dataset contains null row");
            if (row.length != numFeatures)
                throw new IllegalArgumentException("Inconsistent row length");
            for (double val : row) {
                if (Double.isNaN(val) || Double.isInfinite(val)) {
                    throw new IllegalArgumentException("Dataset contains NaN or Infinity");
                }
            }
        }

        this.numSamples = dataset.length;
        this.trainingLabels = trainingLabels;

        this.method = method.trim().toLowerCase();
        if (!Set.of("euclidean", "manhattan", "minkowski", "cosine").contains(this.method))
            throw new IllegalArgumentException("Unsupported method: " + method);

        this.p = p;
    }

    public double distance(double[] x, double[] y) {
        if (sparse) {
            throw new IllegalStateException("Dense distance called in sparse mode");
        }
        if (x == null || y == null)
            throw new IllegalArgumentException("Vectors cannot be null");
        if (x.length != numFeatures || y.length != numFeatures)
            throw new IllegalArgumentException("Vector dimension mismatch");

        switch (method) {
            case "euclidean":
                return euclidean(x, y);
            case "manhattan":
                return manhattan(x, y);
            case "minkowski":
                return minkowski(x, y, p);
            case "cosine":
                return cosine(x, y);
            default:
                throw new IllegalArgumentException("Unsupported method: " + method);
        }
    }

    public double distance(Map<Integer, ? extends Number> x, Map<Integer, ? extends Number> y) {
        if (!sparse) {
            throw new IllegalStateException("Sparse distance called in dense mode");
        }
        if (x == null || y == null)
            throw new IllegalArgumentException("Vectors cannot be null");
        // Remove size check - sparse rows legitimately have different sizes
        // Check for negative keys
        for (Integer key : x.keySet()) {
            if (key < 0) throw new IllegalArgumentException("Sparse vector contains negative feature index: " + key);
        }
        for (Integer key : y.keySet()) {
            if (key < 0) throw new IllegalArgumentException("Sparse vector contains negative feature index: " + key);
        }

        switch (method) {
            case "euclidean":
                return euclideanSparse(x, y);
            case "manhattan":
                return manhattanSparse(x, y);
            case "minkowski":
                return minkowskiSparse(x, y, p);
            case "cosine":
                return cosineSparse(x, y);
            default:
                throw new IllegalArgumentException("Unsupported method: " + method);
        }
    }

    private double euclidean(double[] x, double[] y) {

        double sum = 0.0;
        for (int i = 0; i < numFeatures; i++) {
            double diff = x[i] - y[i];
            sum += diff * diff;
        }
        return Math.sqrt(sum);
    }

    private double manhattan(double[] x, double[] y) {

        double sum = 0.0;
        for (int i = 0; i < numFeatures; i++) {
            sum += Math.abs(x[i] - y[i]);
        }
        return sum;
    }

    private double minkowski(double[] x, double[] y, int p) {
        if (p <= 0)
            throw new IllegalArgumentException("p must be > 0");

        double sum = 0.0;
        for (int i = 0; i < numFeatures; i++) {
            sum += Math.pow(Math.abs(x[i] - y[i]), p);
        }
        return Math.pow(sum, 1.0 / p);
    }

    private double cosine(double[] x, double[] y) {

        double dot = 0.0, normX = 0.0, normY = 0.0;
        for (int i = 0; i < numFeatures; i++) {
            dot += x[i] * y[i];
            normX += x[i] * x[i];
            normY += y[i] * y[i];
        }

        if (normX == 0.0 && normY == 0.0)
            return 0.0;

        if (normX == 0.0 || normY == 0.0)
            return 1.0;

        double denom = Math.sqrt(normX) * Math.sqrt(normY);
        return 1.0 - (dot / denom);
    }

    private double euclideanSparse(Map<Integer, ? extends Number> x, Map<Integer, ? extends Number> y) {
        double sum = 0.0;

        // iterate smaller map
        Map<Integer, ? extends Number> a = x.size() < y.size() ? x : y;
        Map<Integer, ? extends Number> b = (a == x) ? y : x;

        for (var e : a.entrySet()) {
            double diff = e.getValue().doubleValue();
            Number val = b.get(e.getKey());
            if (val != null) {
                diff -= val.doubleValue();
            }
            sum += diff * diff;
        }

        for (var e : b.entrySet()) {
            if (!a.containsKey(e.getKey())) {
                double v = e.getValue().doubleValue();
                sum += v * v;
            }
        }

        return Math.sqrt(sum);
    }

    private double manhattanSparse(Map<Integer, ? extends Number> x,
            Map<Integer, ? extends Number> y) {
        double sum = 0.0;

        Map<Integer, ? extends Number> a = x.size() < y.size() ? x : y;
        Map<Integer, ? extends Number> b = (a == x) ? y : x;

        for (var e : a.entrySet()) {
            double diff = e.getValue().doubleValue();
            Number val = b.get(e.getKey());
            if (val != null) {
                diff -= val.doubleValue();
            }
            sum += Math.abs(diff);
        }

        for (var e : b.entrySet()) {
            if (!a.containsKey(e.getKey())) {
                sum += Math.abs(e.getValue().doubleValue());
            }
        }

        return sum;
    }

    private double minkowskiSparse(Map<Integer, ? extends Number> x, Map<Integer, ? extends Number> y, int p) {
        if (p <= 0)
            throw new IllegalArgumentException("p must be > 0");

        double sum = 0.0;

        Map<Integer, ? extends Number> a = x.size() < y.size() ? x : y;
        Map<Integer, ? extends Number> b = (a == x) ? y : x;

        for (var e : a.entrySet()) {
            double diff = Math.abs(e.getValue().doubleValue());
            Number val = b.get(e.getKey());
            if (val != null) {
                diff = Math.abs(e.getValue().doubleValue() - val.doubleValue());
            }
            sum += Math.pow(diff, p);
        }

        for (var e : b.entrySet()) {
            if (!a.containsKey(e.getKey())) {
                sum += Math.pow(Math.abs(e.getValue().doubleValue()), p);
            }
        }

        return Math.pow(sum, 1.0 / p);
    }

    private double cosineSparse(Map<Integer, ? extends Number> x,
            Map<Integer, ? extends Number> y) {
        double dot = 0.0, normX = 0.0, normY = 0.0;

        for (var e : x.entrySet()) {
            double xv = e.getValue().doubleValue();
            Number yVal = y.get(e.getKey());
            double yv = yVal != null ? yVal.doubleValue() : 0.0;
            dot += xv * yv;
            normX += xv * xv;
        }
        for (var e : y.entrySet()) {
            double v = e.getValue().doubleValue();
            normY += v * v;
        }

        if (normX == 0.0 && normY == 0.0)
            return 0.0;

        if (normX == 0.0 || normY == 0.0)
            return 1.0;

        double denom = Math.sqrt(normX) * Math.sqrt(normY);

        return 1.0 - (dot / denom);
    }

    public double[][] getDistances(double[][] query) {
        if (query == null) {
            throw new NullPointerException("Query cannot be null");
        }
        if (query.length == 0) {
            throw new IllegalArgumentException("Query cannot be empty");
        }
        for (double[] q : query) {
            for (double val : q) {
                if (Double.isNaN(val) || Double.isInfinite(val)) {
                    throw new IllegalArgumentException("Query contains NaN or Infinity");
                }
            }
        }

        distances = new double[query.length][numSamples];
        for (int np = 0; np < query.length; np++) {
            for (int i = 0; i < numSamples; i++) {
                distances[np][i] = distance(query[np], dataset[i]);
            }
        }
        return distances;
    }

    public double[][] getDistances(List<Map<Integer, Double>> query) {
        if (query == null) {
            throw new NullPointerException("Query cannot be null");
        }
        if (query.isEmpty()) {
            throw new IllegalArgumentException("Query cannot be empty");
        }

        for (Map<Integer, Double> q : query) {
            for (double val : q.values()) {
                if (Double.isNaN(val) || Double.isInfinite(val)) {
                    throw new IllegalArgumentException("Query contains NaN or Infinity");
                }
            }
        }

        double[][] out = new double[query.size()][numSamples];

        for (int i = 0; i < query.size(); i++) {
            Map<Integer, Double> q = query.get(i);
            for (int j = 0; j < numSamples; j++) {
                out[i][j] = distance(q, sparseDataset.get(j));
            }
        }
        return out;
    }

    /** When true, closer neighbours get larger votes (1 / distance). */
    public boolean distanceWeighted;

    public int majority(double[] row, int k) {
        if (sparse) {
            throw new IllegalStateException("Dense prediction called in sparse mode");
        }
        if (row == null) {
            throw new IllegalArgumentException("Row cannot be null");
        }
        if (row.length != numFeatures) {
            throw new IllegalArgumentException("Row must have exactly " + numFeatures + " features");
        }
        for (double val : row) {
            if (Double.isNaN(val) || Double.isInfinite(val)) {
                throw new IllegalArgumentException("Row contains NaN or Infinity");
            }
        }

        double[][] distances = new double[1][numSamples];
        if ("euclidean".equals(method)) {
            squaredDistances(row, distances[0]);
        } else {
            for (int i = 0; i < numSamples; i++) {
                distances[0][i] = distance(row, dataset[i]);
            }
        }
        return majorityFromDistances(distances[0], k, "euclidean".equals(method));
    }

    /** Four training rows per pass, so the processor can overlap the arithmetic. */
    private void squaredDistances(double[] q, double[] out) {
        int i = 0;
        for (; i + 3 < numSamples; i += 4) {
            double[] a = dataset[i], b = dataset[i + 1], c = dataset[i + 2], d = dataset[i + 3];
            double sa = 0, sb = 0, sc = 0, sd = 0;
            for (int j = 0; j < numFeatures; j++) {
                double v = q[j];
                double da = v - a[j], db = v - b[j], dc = v - c[j], dd = v - d[j];
                sa += da * da;
                sb += db * db;
                sc += dc * dc;
                sd += dd * dd;
            }
            out[i] = sa;
            out[i + 1] = sb;
            out[i + 2] = sc;
            out[i + 3] = sd;
        }
        for (; i < numSamples; i++) {
            double sum = 0;
            for (int j = 0; j < numFeatures; j++) {
                double diff = q[j] - dataset[i][j];
                sum += diff * diff;
            }
            out[i] = sum;
        }
    }

    public int majority(Map<Integer, Double> row, int k) {
        if (!sparse) {
            throw new IllegalStateException("Sparse prediction called in dense mode");
        }
        if (row == null) {
            throw new IllegalArgumentException("Row cannot be null");
        }
        // Empty row is valid - predicts from zero vector
        for (Map.Entry<Integer, Double> e : row.entrySet()) {
            int key = e.getKey();
            double val = e.getValue();
            if (key < 0) {
                throw new IllegalArgumentException("Sparse vector contains invalid feature index: " + key);
            }
            if (Double.isNaN(val) || Double.isInfinite(val)) {
                throw new IllegalArgumentException("Sparse vector contains NaN or Infinity");
            }
        }

        double[][] distances = new double[1][numSamples];
        for (int i = 0; i < numSamples; i++) {
            distances[0][i] = distance(row, sparseDataset.get(i));
        }
        return majorityFromDistances(distances[0], k, false);
    }

    private int majorityFromDistances(double[] distances, int k, boolean squared) {
        // Keep only the k closest, in order; equal distances keep the lower index first
        int size = Math.min(k, numSamples);
        int[] indices = new int[Math.max(size, 0)];
        int found = 0;
        for (int i = 0; i < numSamples && size > 0; i++) {
            if (found == size && Double.compare(distances[i], distances[indices[size - 1]]) >= 0)
                continue;
            int at = found < size ? found++ : size - 1;
            while (at > 0 && Double.compare(distances[i], distances[indices[at - 1]]) < 0) {
                indices[at] = indices[at - 1];
                at--;
            }
            indices[at] = i;
        }

        // With distance weighting, exact matches outvote everything else
        boolean exact = distanceWeighted && size > 0 && distances[indices[0]] == 0;
        Map<Integer, Double> votes = new LinkedHashMap<>(); // nearest label first, so it wins ties
        for (int i = 0; i < size; i++) {
            int idx = indices[i];
            double weight = 1;
            if (exact) {
                weight = distances[idx] == 0 ? 1 : 0;
            } else if (distanceWeighted) {
                weight = 1 / (squared ? Math.sqrt(distances[idx]) : distances[idx]);
            }
            votes.merge((int) trainingLabels[idx], weight, Double::sum);
        }

        return votes.entrySet().stream()
                .max(Map.Entry.comparingByValue())
                .get()
                .getKey();
    }

    private int inferFeatureCount(List<Map<Integer, Double>> X) {
        int max = 0;
        for (var m : X)
            for (int k : m.keySet())
                max = Math.max(max, k + 1);
        return max;
    }
}