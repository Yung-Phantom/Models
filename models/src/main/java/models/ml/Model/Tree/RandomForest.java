package models.ml.Model.Tree;

import models.ml.Model.DenseModel;

import java.io.Serializable;
import java.util.*;

/**
 * Bagged CART trees with a random subset of features at each split. Classification by default
 * (labels 0, 1, 2, ...); {@link #regressor} for numeric targets. A fixed seed gives a repeatable forest.
 */
public class RandomForest extends DenseModel {
    /** How class splits are scored. Regression always uses squared error. */
    public enum Criterion {
        GINI, ENTROPY
    }

    /** How many features each split may look at. */
    public enum MaxFeatures {
        SQRT, LOG2, ALL
    }

    private final int trees;
    private int maxDepth;
    private int minLeaf;
    private int minSplit = 2;
    private Criterion criterion = Criterion.GINI;
    private MaxFeatures maxFeatures; // null: the usual default for the task
    private int featureCount; // used instead of maxFeatures when positive
    private final long seed;
    private final boolean regression;
    private Tree[] forest;
    private int classes;

    public RandomForest() {
        this(100, Integer.MAX_VALUE, 1, 42);
    }

    public RandomForest(int trees, int maxDepth, int minLeaf, long seed) {
        this(trees, maxDepth, minLeaf, seed, false);
    }

    protected RandomForest(int trees, int maxDepth, int minLeaf, long seed, boolean regression) {
        if (trees < 1 || maxDepth < 1 || minLeaf < 1)
            throw new IllegalArgumentException("trees, maxDepth and minLeaf must be at least 1");
        this.trees = trees;
        this.maxDepth = maxDepth;
        this.minLeaf = minLeaf;
        this.seed = seed;
        this.regression = regression;
    }

    public static RandomForest regressor(int trees, int maxDepth, int minLeaf, long seed) {
        return new RandomForest(trees, maxDepth, minLeaf, seed, true);
    }

    // Settings take effect at the next fit

    public RandomForest setMaxDepth(int depth) {
        this.maxDepth = atLeast(1, depth, "maxDepth");
        return this;
    }

    public RandomForest setMinSamplesLeaf(int rows) {
        this.minLeaf = atLeast(1, rows, "minSamplesLeaf");
        return this;
    }

    public RandomForest setMinSamplesSplit(int rows) {
        this.minSplit = atLeast(2, rows, "minSamplesSplit");
        return this;
    }

    public RandomForest setCriterion(Criterion criterion) {
        this.criterion = Objects.requireNonNull(criterion, "criterion");
        return this;
    }

    public RandomForest setMaxFeatures(MaxFeatures rule) {
        this.maxFeatures = Objects.requireNonNull(rule, "rule");
        this.featureCount = 0;
        return this;
    }

    public RandomForest setMaxFeatures(int count) {
        this.featureCount = atLeast(1, count, "maxFeatures");
        return this;
    }

    private static int atLeast(int lowest, int value, String name) {
        if (value < lowest)
            throw new IllegalArgumentException(name + " must be at least " + lowest);
        return value;
    }

    /** Each feature's share of the model's splitting power; the values add to 1. */
    public double[] featureImportances() {
        if (forest == null)
            throw new IllegalStateException("Model must be fitted first");
        return Tree.importances(Arrays.asList(forest), numFeatures, true);
    }

    private int featuresPerSplit() {
        if (featureCount > 0)
            return Math.min(featureCount, numFeatures);
        MaxFeatures rule = maxFeatures != null ? maxFeatures
                : bagging() && !regression ? MaxFeatures.SQRT : MaxFeatures.ALL;
        return switch (rule) {
            case SQRT -> Math.max(1, (int) Math.sqrt(numFeatures));
            case LOG2 -> Math.max(1, (int) (Math.log(numFeatures) / Math.log(2)));
            case ALL -> numFeatures;
        };
    }

    /** A single tree uses every row and every feature. */
    protected boolean bagging() {
        return true;
    }

    @Override
    protected void train(double[][] x, double[] y) {
        classes = 0;
        if (!regression) {
            for (double label : y) {
                if (label < 0 || label != Math.floor(label))
                    throw new IllegalArgumentException("Class labels must be 0, 1, 2, ... but got " + label);
                classes = Math.max(classes, (int) label + 1);
            }
        }
        int tries = featuresPerSplit();
        int[][] orders = Tree.sortOrders(x);
        Random random = new Random(seed);
        forest = new Tree[trees];
        for (int t = 0; t < trees; t++) {
            int[] weight = new int[x.length];
            if (bagging()) {
                for (int i = 0; i < x.length; i++)
                    weight[random.nextInt(x.length)]++;
            } else {
                Arrays.fill(weight, 1);
            }
            forest[t] = Tree.grow(x, y, classes, weight, orders, maxDepth, minLeaf, minSplit,
                    criterion == Criterion.ENTROPY, tries, random);
        }
    }

    private double[] average(double[] row) {
        double[] sum = new double[Math.max(classes, 1)];
        for (Tree tree : forest) {
            double[] leaf = tree.leaf(row);
            for (int c = 0; c < sum.length; c++)
                sum[c] += leaf[c];
        }
        for (int c = 0; c < sum.length; c++)
            sum[c] /= forest.length;
        return sum;
    }

    @Override
    protected double predictRow(double[] row) {
        double[] out = average(row);
        if (classes == 0)
            return out[0];
        int best = 0;
        for (int c = 1; c < out.length; c++)
            if (out[c] > out[best])
                best = c;
        return best;
    }

    @Override
    protected Map<Integer, Double> probabilitiesRow(double[] row) {
        Map<Integer, Double> out = new HashMap<>();
        if (classes > 0) {
            double[] p = average(row);
            for (int c = 0; c < p.length; c++)
                out.put(c, p[c]);
        }
        return out;
    }

    @Override
    protected Serializable state() {
        return new Object[] { forest, classes };
    }

    @Override
    protected void restore(Object state) {
        Object[] parts = (Object[]) state;
        forest = (Tree[]) parts[0];
        classes = (Integer) parts[1];
    }

    @Override
    public String getModelType() {
        return "RandomForest";
    }
}
