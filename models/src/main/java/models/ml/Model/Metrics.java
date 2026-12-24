package models.ml.Model;

import java.util.Arrays;
import java.util.HashMap;
import java.util.Locale;
import java.util.Map;
import java.util.function.IntToDoubleFunction;

public class Metrics {
    
    // --- Classification Metrics ---
    public static double accuracy(int[] predictions, int[] labels) {
        int correct = 0;
        for (int i = 0; i < predictions.length; i++) {
            if (predictions[i] == labels[i]) correct++;
        }
        return (double) correct / predictions.length;
    }

    public static double precision(int[] predictions, int[] labels, int positiveClass) {
        int tp = 0, fp = 0;
        for (int i = 0; i < predictions.length; i++) {
            if (predictions[i] == positiveClass) {
                if (labels[i] == positiveClass) tp++;
                else fp++;
            }
        }
        return tp + fp == 0 ? 0.0 : (double) tp / (tp + fp);
    }

    public static double recall(int[] predictions, int[] labels, int positiveClass) {
        int tp = 0, fn = 0;
        for (int i = 0; i < predictions.length; i++) {
            if (labels[i] == positiveClass) {
                if (predictions[i] == positiveClass) tp++;
                else fn++;
            }
        }
        return tp + fn == 0 ? 0.0 : (double) tp / (tp + fn);
    }

    public static double specificity(int[] predictions, int[] labels, int positiveClass) {
        int tn = 0, fp = 0;
        for (int i = 0; i < predictions.length; i++) {
            if (labels[i] != positiveClass) {
                if (predictions[i] != positiveClass) tn++;
                else fp++;
            }
        }
        return tn + fp == 0 ? 0.0 : (double) tn / (tn + fp);
    }

    public static double f1Score(int[] predictions, int[] labels, int positiveClass) {
        double prec = precision(predictions, labels, positiveClass);
        double rec = recall(predictions, labels, positiveClass);
        return (prec + rec == 0) ? 0.0 : 2 * (prec * rec) / (prec + rec);
    }

    public static double balancedAccuracy(int[] predictions, int[] labels, int positiveClass) {
        return (recall(predictions, labels, positiveClass) + specificity(predictions, labels, positiveClass)) / 2.0;
    }

    public static double mcc(int[] predictions, int[] labels, int positiveClass) {
        int tp = 0, tn = 0, fp = 0, fn = 0;
        for (int i = 0; i < predictions.length; i++) {
            if (predictions[i] == positiveClass && labels[i] == positiveClass) tp++;
            else if (predictions[i] != positiveClass && labels[i] != positiveClass) tn++;
            else if (predictions[i] == positiveClass && labels[i] != positiveClass) fp++;
            else if (predictions[i] != positiveClass && labels[i] == positiveClass) fn++;
        }
        double numerator = (double) tp * tn - (double) fp * fn;
        double denominator = Math.sqrt((double) (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn));
        return denominator == 0 ? 0.0 : numerator / denominator;
    }

    /**
     * Computes the named metrics for a classifier. With 0/1 or -1/1 labels the positive class is 1;
     * otherwise precision, recall etc. are macro-averaged over the classes present in {@code labels}.
     */
    public static Map<String, Double> classification(double[] predictions, double[] labels, String[] metrics) {
        if (predictions.length != labels.length || labels.length == 0) {
            throw new IllegalArgumentException("Predictions and labels must have same non-zero length");
        }
        int[] actual = Arrays.stream(labels).mapToInt(d -> (int) d).toArray();
        int[] predicted = Arrays.stream(predictions).mapToInt(d -> (int) d).toArray();
        int[] classes = Arrays.stream(actual).distinct().sorted().toArray();
        boolean binary = Arrays.stream(classes).allMatch(v -> v == 0 || v == 1)
                || Arrays.stream(classes).allMatch(v -> v == -1 || v == 1);
        int[] scored = binary ? new int[] { 1 } : classes;

        Map<String, Double> results = new HashMap<>();
        for (String metric : metrics) {
            String name = metric.toLowerCase(Locale.ROOT);
            double value = switch (name) {
                case "accuracy" -> accuracy(predicted, actual);
                case "precision" -> average(scored, k -> precision(predicted, actual, k));
                case "recall" -> average(scored, k -> recall(predicted, actual, k));
                case "specificity" -> average(scored, k -> specificity(predicted, actual, k));
                case "f1score" -> average(scored, k -> f1Score(predicted, actual, k));
                case "balancedaccuracy" -> average(scored, k -> balancedAccuracy(predicted, actual, k));
                case "mcc" -> average(scored, k -> mcc(predicted, actual, k));
                case "mse" -> mse(predictions, labels);
                case "rmse" -> rmse(predictions, labels);
                case "mae" -> mae(predictions, labels);
                case "r2" -> r2(predictions, labels);
                default -> throw new IllegalArgumentException("Unknown metric: " + metric);
            };
            results.put(metric, value); // keyed exactly as requested, so callers can look it up
            results.put(name, value);
        }
        return results;
    }

    private static double average(int[] classes, IntToDoubleFunction score) {
        return Arrays.stream(classes).mapToDouble(score::applyAsDouble).average().orElse(0.0);
    }

    // --- Regression Metrics ---
    public static double mse(double[] predictions, double[] labels) {
        double sum = 0.0;
        for (int i = 0; i < predictions.length; i++) {
            double diff = predictions[i] - labels[i];
            sum += diff * diff;
        }
        return sum / predictions.length;
    }

    public static double rmse(double[] predictions, double[] labels) {
        return Math.sqrt(mse(predictions, labels));
    }

    public static double mae(double[] predictions, double[] labels) {
        double sum = 0.0;
        for (int i = 0; i < predictions.length; i++) {
            sum += Math.abs(predictions[i] - labels[i]);
        }
        return sum / predictions.length;
    }

    public static double r2(double[] predictions, double[] labels) {
        if (predictions.length != labels.length || predictions.length == 0) {
            throw new IllegalArgumentException("Predictions and labels must have same non-zero length");
        }
        double mean = 0.0;
        for (double y : labels) mean += y;
        mean /= labels.length;

        double ssTot = 0.0, ssRes = 0.0;
        for (int i = 0; i < predictions.length; i++) {
            double y = labels[i];
            double yHat = predictions[i];
            ssTot += (y - mean) * (y - mean);
            ssRes += (y - yHat) * (y - yHat);
        }
        return ssTot == 0.0 ? 0.0 : 1.0 - (ssRes / ssTot);
    }
}
