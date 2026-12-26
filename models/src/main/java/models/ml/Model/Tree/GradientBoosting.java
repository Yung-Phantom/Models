package models.ml.Model.Tree;

import models.ml.Model.DenseModel;

import java.io.Serializable;
import java.util.*;

/**
 * Gradient boosted trees: each round fits a shallow tree to what the model still gets wrong.
 * Log loss for classification (labels 0, 1, 2, ...), squared error for {@link #regressor}.
 */
public class GradientBoosting extends DenseModel {
    private final int rounds;
    private final double learningRate;
    private final int maxDepth;
    private final int minLeaf;
    private final boolean regression;
    private Tree[][] trees;
    private double[] start;
    private int classes;

    public GradientBoosting() {
        this(100, 0.1, 3, 1);
    }

    public GradientBoosting(int rounds, double learningRate, int maxDepth, int minLeaf) {
        this(rounds, learningRate, maxDepth, minLeaf, false);
    }

    private GradientBoosting(int rounds, double learningRate, int maxDepth, int minLeaf, boolean regression) {
        if (rounds < 1 || !(learningRate > 0) || maxDepth < 1 || minLeaf < 1)
            throw new IllegalArgumentException("rounds, learningRate, maxDepth and minLeaf must be positive");
        this.rounds = rounds;
        this.learningRate = learningRate;
        this.maxDepth = maxDepth;
        this.minLeaf = minLeaf;
        this.regression = regression;
    }

    public static GradientBoosting regressor(int rounds, double learningRate, int maxDepth, int minLeaf) {
        return new GradientBoosting(rounds, learningRate, maxDepth, minLeaf, true);
    }

    @Override
    protected void train(double[][] x, double[] y) {
        int n = x.length;
        classes = 0;
        if (!regression) {
            for (double label : y) {
                if (label < 0 || label != Math.floor(label))
                    throw new IllegalArgumentException("Class labels must be 0, 1, 2, ... but got " + label);
                classes = Math.max(classes, (int) label + 1);
            }
            classes = Math.max(classes, 2);
        }
        // Two classes need one score; more classes need one score each
        int scores = classes > 2 ? classes : 1;
        start = new double[scores];
        if (regression) {
            start[0] = Arrays.stream(y).average().orElse(0);
        } else {
            double[] count = new double[classes];
            for (double label : y)
                count[(int) label]++;
            for (int c = 0; c < classes; c++)
                count[c] = Math.max(count[c], 1e-9) / n;
            if (scores == 1)
                start[0] = Math.log(count[1] / count[0]);
            else
                for (int c = 0; c < scores; c++)
                    start[c] = Math.log(count[c]);
        }

        double[][] f = new double[n][];
        for (int i = 0; i < n; i++)
            f[i] = start.clone();
        int[][] orders = Tree.sortOrders(x);
        int[] weight = new int[n];
        Arrays.fill(weight, 1);
        Random random = new Random(42);
        trees = new Tree[rounds][scores];
        double[][] p = new double[n][];
        double[] residual = new double[n];
        int[] leaf = new int[n];

        for (int round = 0; round < rounds; round++) {
            for (int i = 0; i < n && !regression; i++)
                p[i] = probabilities(f[i]);
            for (int k = 0; k < scores; k++) {
                int target = scores == 1 ? 1 : k;
                for (int i = 0; i < n; i++)
                    residual[i] = regression ? y[i] - f[i][0]
                            : ((int) y[i] == target ? 1 : 0) - p[i][target];
                Tree tree = Tree.grow(x, residual, 0, weight, orders, maxDepth, minLeaf, numFeatures, random);
                for (int i = 0; i < n; i++)
                    leaf[i] = tree.leafIndex(x[i]);
                if (!regression) {
                    // Replace each leaf's mean with one Newton step for log loss
                    double[] top = new double[tree.nodes()];
                    double[] bottom = new double[tree.nodes()];
                    for (int i = 0; i < n; i++) {
                        top[leaf[i]] += residual[i];
                        bottom[leaf[i]] += p[i][target] * (1 - p[i][target]);
                    }
                    double factor = scores == 1 ? 1 : (classes - 1.0) / classes;
                    for (int i = 0; i < n; i++)
                        tree.setLeafValue(leaf[i],
                                bottom[leaf[i]] < 1e-150 ? 0 : factor * top[leaf[i]] / bottom[leaf[i]]);
                }
                for (int i = 0; i < n; i++)
                    f[i][k] += learningRate * tree.leafValue(leaf[i]);
                trees[round][k] = tree;
            }
        }
    }

    /** Each feature's share of the model's splitting power; the values add to 1. */
    public double[] featureImportances() {
        if (trees == null)
            throw new IllegalStateException("Model must be fitted first");
        return Tree.importances(Arrays.stream(trees).flatMap(Arrays::stream).toList(), numFeatures, false);
    }

    private double[] probabilities(double[] f) {
        if (f.length == 1) {
            double one = 1 / (1 + Math.exp(-f[0]));
            return new double[] { 1 - one, one };
        }
        double max = Arrays.stream(f).max().orElse(0);
        double sum = 0;
        double[] p = new double[f.length];
        for (int c = 0; c < f.length; c++) {
            p[c] = Math.exp(f[c] - max);
            sum += p[c];
        }
        for (int c = 0; c < f.length; c++)
            p[c] /= sum;
        return p;
    }

    private double[] raw(double[] row) {
        double[] f = start.clone();
        for (Tree[] round : trees)
            for (int k = 0; k < f.length; k++)
                f[k] += learningRate * round[k].leafValue(round[k].leafIndex(row));
        return f;
    }

    @Override
    protected double predictRow(double[] row) {
        double[] f = raw(row);
        if (regression)
            return f[0];
        double[] p = probabilities(f);
        int best = 0;
        for (int c = 1; c < p.length; c++)
            if (p[c] > p[best])
                best = c;
        return best;
    }

    @Override
    protected Map<Integer, Double> probabilitiesRow(double[] row) {
        Map<Integer, Double> map = new HashMap<>();
        if (!regression) {
            double[] p = probabilities(raw(row));
            for (int c = 0; c < p.length; c++)
                map.put(c, p[c]);
        }
        return map;
    }

    @Override
    protected Serializable state() {
        return new Object[] { trees, start, classes };
    }

    @Override
    protected void restore(Object state) {
        Object[] parts = (Object[]) state;
        trees = (Tree[][]) parts[0];
        start = (double[]) parts[1];
        classes = (Integer) parts[2];
    }

    @Override
    public String getModelType() {
        return "GradientBoosting";
    }
}
