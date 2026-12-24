package models.ml.Preprocessing.Scaling;

import models.ml.Utils.Json;
import models.ml.Utils.JsonFields;

import java.util.*;
import java.util.List;
import java.util.Map;

public class SimpleImputer implements Transformer {
    public enum Strategy {
        MEAN, MEDIAN, MOST_FREQUENT, CONSTANT
    }

    private Strategy strategy;
    private double constantValue;
    private double[] fillValues;
    private int numFeatures;
    private boolean fitted = false;

    public SimpleImputer(Strategy strategy) {
        this(strategy, 0.0);
    }

    public SimpleImputer(Strategy strategy, double constantValue) {
        if (strategy == null) {
            throw new IllegalArgumentException("Strategy cannot be null");
        }
        this.strategy = strategy;
        this.constantValue = constantValue;
    }

    @Override
    public void fit(double[][] X) {
        if (X == null || X.length == 0) {
            throw new IllegalArgumentException("Input matrix cannot be null or empty");
        }
        numFeatures = X[0].length;
        fillValues = new double[numFeatures];

        // One pass over the rows gathers every column into its own primitive array
        double[][] columns = new double[numFeatures][X.length];
        int[] counts = new int[numFeatures];
        for (double[] row : X) {
            if (row.length != numFeatures) {
                throw new IllegalArgumentException("All rows must have the same number of features");
            }
            for (int j = 0; j < numFeatures; j++) {
                if (!Double.isNaN(row[j])) {
                    columns[j][counts[j]++] = row[j];
                }
            }
        }

        for (int j = 0; j < numFeatures; j++) {
            double[] values = columns[j];
            int n = counts[j];
            if (n == 0) {
                // All NaN column - fallback to 0 or constant
                fillValues[j] = (strategy == Strategy.CONSTANT) ? constantValue : 0.0;
                continue;
            }
            switch (strategy) {
                case MEAN:
                    double sum = 0;
                    for (int i = 0; i < n; i++) sum += values[i];
                    fillValues[j] = sum / n;
                    break;
                case MEDIAN:
                    double upper = select(values, n, n / 2);
                    if (n % 2 == 1) {
                        fillValues[j] = upper;
                    } else {
                        // select() left everything below the middle in front of it
                        double lower = values[0];
                        for (int i = 1; i < n / 2; i++) lower = Math.max(lower, values[i]);
                        fillValues[j] = (lower + upper) / 2.0;
                    }
                    break;
                case MOST_FREQUENT:
                    // Longest run in sorted order; the first (smallest) value wins a tie
                    sort(values, n);
                    int best = 0;
                    int start = 0;
                    for (int i = 1; i <= n; i++) {
                        if (i == n || Double.compare(values[i], values[start]) != 0) {
                            if (i - start > best) {
                                best = i - start;
                                fillValues[j] = values[start];
                            }
                            start = i;
                        }
                    }
                    break;
                case CONSTANT:
                    fillValues[j] = constantValue;
                    break;
            }
        }

        fitted = true;
    }

    /**
     * Sorts the first n values. Large columns use a radix sort over the bit patterns, which gives the
     * same order as {@link Arrays#sort} in a fixed number of passes.
     */
    private static void sort(double[] values, int n) {
        if (n < 5000) {
            Arrays.sort(values, 0, n);
            return;
        }
        long[] keys = new long[n];
        long[] spare = new long[n];
        int[][] counts = new int[8][256];
        for (int i = 0; i < n; i++) {
            long bits = Double.doubleToLongBits(values[i]);
            // Reorder the bits so that unsigned order equals numeric order
            long key = bits ^ (((bits >> 63) >>> 1) | Long.MIN_VALUE);
            keys[i] = key;
            for (int b = 0; b < 8; b++) {
                counts[b][(int) (key >>> (8 * b)) & 255]++;
            }
        }
        for (int b = 0; b < 8; b++) {
            int shift = 8 * b;
            int[] count = counts[b];
            if (count[(int) (keys[0] >>> shift) & 255] == n) {
                continue; // every value shares this byte
            }
            int total = 0;
            for (int d = 0; d < 256; d++) {
                int c = count[d];
                count[d] = total;
                total += c;
            }
            for (int i = 0; i < n; i++) {
                spare[count[(int) (keys[i] >>> shift) & 255]++] = keys[i];
            }
            long[] swap = keys;
            keys = spare;
            spare = swap;
        }
        for (int i = 0; i < n; i++) {
            long key = keys[i];
            values[i] = Double.longBitsToDouble(key < 0 ? key ^ Long.MIN_VALUE : ~key);
        }
    }

    /** Quickselect: the k-th smallest of the first n values, without sorting them all. */
    private static double select(double[] a, int n, int k) {
        java.util.concurrent.ThreadLocalRandom random = java.util.concurrent.ThreadLocalRandom.current();
        int low = 0;
        int high = n - 1;
        while (low < high) {
            double pivot = a[low + random.nextInt(high - low + 1)];
            int less = low, i = low, more = high;
            while (i <= more) {
                double v = a[i];
                if (v < pivot) {
                    a[i++] = a[less];
                    a[less++] = v;
                } else if (v > pivot) {
                    a[i] = a[more];
                    a[more--] = v;
                } else {
                    i++;
                }
            }
            if (k < less) {
                high = less - 1;
            } else if (k > more) {
                low = more + 1;
            } else {
                return pivot;
            }
        }
        return a[k];
    }

    @Override
    public double[][] transform(double[][] X) {
        if (!fitted) {
            throw new IllegalStateException("Imputer must be fitted before transform");
        }
        if (X == null) {
            return new double[0][];
        }
        double[][] result = new double[X.length][];
        for (int i = 0; i < X.length; i++) {
            result[i] = transform(X[i]);
        }
        return result;
    }

    @Override
    public double[] transform(double[] row) {
        if (!fitted) {
            throw new IllegalStateException("Imputer must be fitted before transform");
        }
        if (row == null || row.length != numFeatures) {
            throw new IllegalArgumentException("Row must have exactly " + numFeatures + " features");
        }
        double[] result = new double[numFeatures];
        for (int j = 0; j < numFeatures; j++) {
            double val = row[j];
            if (Double.isNaN(val)) {
                result[j] = fillValues[j];
            } else {
                result[j] = val;
            }
        }
        return result;
    }

    @Override
    public double[][] fitTransform(double[][] X) {
        fit(X);
        return transform(X);
    }

    @Override
    public String toJson() {
        if (!fitted) {
            throw new IllegalStateException("Imputer must be fitted before toJson");
        }
        StringBuilder sb = new StringBuilder();
        sb.append("{\"strategy\":\"").append(strategy.name()).append("\"");
        sb.append(",\"constantValue\":").append(constantValue);
        sb.append(",\"fillValues\":[");
        for (int j = 0; j < fillValues.length; j++) {
            sb.append(fillValues[j]);
            if (j < fillValues.length - 1) sb.append(",");
        }
        sb.append("],\"numFeatures\":").append(numFeatures).append("}");
        return sb.toString();
    }

    public static SimpleImputer fromJson(String json) {
        if (json == null || json.isEmpty()) {
            throw new IllegalArgumentException("JSON string cannot be null or empty");
        }

        Object parsed;
        try {
            parsed = Json.parse(json);
        } catch (IllegalArgumentException e) {
            String msg = e.getMessage();
            if (msg != null) {
                if (msg.contains("Expected digit") || msg.contains("Invalid number")) {
                    if (json.contains("\"fillValues\"")) {
                        throw new IllegalArgumentException("Invalid number in 'fillValues': " + msg);
                    }
                    if (json.contains("\"constantValue\"")) {
                        throw new IllegalArgumentException("Invalid 'constantValue': " + msg);
                    }
                    if (json.contains("\"numFeatures\"")) {
                        throw new IllegalArgumentException("Invalid 'numFeatures': " + msg);
                    }
                }
            }
            throw new IllegalArgumentException("Invalid JSON: " + msg);
        }
        if (!(parsed instanceof Map)) {
            throw new IllegalArgumentException("JSON root must be an object");
        }
        @SuppressWarnings("unchecked")
        Map<String, Object> map = (Map<String, Object>) parsed;

        // Parse strategy - required field
        if (!map.containsKey("strategy")) {
            throw new IllegalArgumentException("Missing required field: strategy");
        }
        String strategyStr = JsonFields.requireString(map, "strategy");
        Strategy strategy;
        try {
            strategy = Strategy.valueOf(strategyStr);
        } catch (IllegalArgumentException e) {
            throw new IllegalArgumentException("Invalid strategy: " + strategyStr);
        }

        // Parse constantValue - required field
        if (!map.containsKey("constantValue")) {
            throw new IllegalArgumentException("Missing required field: constantValue");
        }
        Object constantValueObj = map.get("constantValue");
        if (!(constantValueObj instanceof Number)) {
            throw new IllegalArgumentException("'constantValue' must be a number");
        }
        double constantValue = ((Number) constantValueObj).doubleValue();

        SimpleImputer imputer = new SimpleImputer(strategy, constantValue);

        // Parse fillValues - required field
        if (!map.containsKey("fillValues")) {
            throw new IllegalArgumentException("Missing required field: fillValues");
        }
        Object fillValuesObj = map.get("fillValues");
        if (!(fillValuesObj instanceof List)) {
            throw new IllegalArgumentException("'fillValues' must be an array");
        }
        @SuppressWarnings("unchecked")
        List<Object> fillValuesList = (List<Object>) fillValuesObj;
        if (fillValuesList.isEmpty()) {
            throw new IllegalArgumentException("'fillValues' array cannot be empty");
        }
        imputer.fillValues = new double[fillValuesList.size()];
        for (int i = 0; i < fillValuesList.size(); i++) {
            Object v = fillValuesList.get(i);
            if (!(v instanceof Number)) {
                throw new IllegalArgumentException("Invalid number in 'fillValues' at index " + i);
            }
            imputer.fillValues[i] = ((Number) v).doubleValue();
        }

        // Parse numFeatures - required field
        if (!map.containsKey("numFeatures")) {
            throw new IllegalArgumentException("Missing required field: numFeatures");
        }
        Object numFeaturesObj = map.get("numFeatures");
        if (!(numFeaturesObj instanceof Number)) {
            throw new IllegalArgumentException("'numFeatures' must be a number");
        }
        double numFeaturesDouble = ((Number) numFeaturesObj).doubleValue();
        if (numFeaturesDouble != Math.floor(numFeaturesDouble)) {
            throw new IllegalArgumentException("'numFeatures' must be a whole number, got " + numFeaturesDouble);
        }
        imputer.numFeatures = ((Number) numFeaturesObj).intValue();

        if (imputer.fillValues.length != imputer.numFeatures) {
            throw new IllegalArgumentException("'fillValues' length does not match 'numFeatures'");
        }

        imputer.fitted = true;
        return imputer;
    }
}