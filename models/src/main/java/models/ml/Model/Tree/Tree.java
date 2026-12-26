package models.ml.Model.Tree;

import java.io.Serializable;
import java.util.Arrays;
import java.util.Random;

/**
 * One CART tree. Each feature's rows are sorted once; splitting a node keeps those orders, so no
 * node ever sorts again. Classification uses Gini impurity, regression squared error.
 */
final class Tree implements Serializable {
    private static final long serialVersionUID = 1L;

    private int[] feature = new int[64];
    private double[] threshold = new double[64];
    private int[] left = new int[64];
    private int[] right = new int[64];
    private double[][] value = new double[64][];
    private int size;
    private double[] importance; // impurity removed by each feature's splits
    private transient int minSplit;
    private transient boolean entropy;

    /** Row indices ordered by each feature's value. */
    static int[][] sortOrders(double[][] x) {
        int[][] orders = new int[x[0].length][];
        for (int f = 0; f < orders.length; f++) {
            int column = f;
            orders[f] = java.util.stream.IntStream.range(0, x.length).boxed()
                    .sorted((a, b) -> Double.compare(x[a][column], x[b][column]))
                    .mapToInt(Integer::intValue).toArray();
        }
        return orders;
    }

    /**
     * @param classes  number of classes, or 0 for regression
     * @param weight   times each row was drawn (0 leaves it out)
     * @param tries    features examined at each split
     */
    static Tree grow(double[][] x, double[] y, int classes, int[] weight, int[][] sorted,
            int maxDepth, int minLeaf, int tries, Random random) {
        return grow(x, y, classes, weight, sorted, maxDepth, minLeaf, 2, false, tries, random);
    }

    static Tree grow(double[][] x, double[] y, int classes, int[] weight, int[][] sorted,
            int maxDepth, int minLeaf, int minSplit, boolean entropy, int tries, Random random) {
        int count = 0;
        for (int w : weight)
            if (w > 0)
                count++;
        int[][] orders = new int[sorted.length][count];
        for (int f = 0; f < sorted.length; f++) {
            int n = 0;
            for (int row : sorted[f])
                if (weight[row] > 0)
                    orders[f][n++] = row;
        }
        Tree tree = new Tree();
        tree.importance = new double[sorted.length];
        tree.minSplit = minSplit;
        tree.entropy = entropy && classes > 0;
        tree.node(x, y, classes, weight, orders, 0, count, 0, maxDepth, minLeaf, tries, random,
                new boolean[x.length], new int[count]);
        return tree;
    }

    private int node(double[][] x, double[] y, int classes, int[] weight, int[][] orders, int from, int to,
            int depth, int maxDepth, int minLeaf, int tries, Random random, boolean[] goesLeft, int[] spare) {
        int id = add();
        int width = classes > 0 ? classes : 1;
        double[] total = new double[width];
        double n = 0, squares = 0;
        for (int i = from; i < to; i++) {
            int row = orders[0][i];
            int w = weight[row];
            n += w;
            if (classes > 0) {
                total[(int) y[row]] += w;
            } else {
                total[0] += w * y[row];
                squares += w * y[row] * y[row];
            }
        }
        double[] leaf = total.clone();
        for (int c = 0; c < width; c++)
            leaf[c] /= n;
        value[id] = leaf;
        feature[id] = -1;

        double parent = 0;
        for (double t : total)
            parent += t * t;
        parent /= n;
        boolean pure = classes > 0 ? n - parent < 1e-12 : squares - parent < 1e-12;
        if (pure || depth >= maxDepth || n < 2 * minLeaf || n < minSplit)
            return id;

        // Minimising child impurity is the same as maximising sum(total^2) / count over both children
        int[] candidates = new int[orders.length];
        for (int f = 0; f < candidates.length; f++)
            candidates[f] = f;
        double best = Double.NEGATIVE_INFINITY;
        int bestFeature = -1;
        double bestThreshold = 0;
        double[] low = new double[width];
        int examined = 0;
        for (int c = 0; c < candidates.length && examined < tries; c++) {
            int pick = c + random.nextInt(candidates.length - c);
            int f = candidates[pick];
            candidates[pick] = candidates[c];
            int[] order = orders[f];
            if (x[order[from]][f] == x[order[to - 1]][f])
                continue; // constant here: doesn't count as a try
            examined++;
            Arrays.fill(low, 0);
            double lowCount = 0;
            for (int i = from; i < to - 1; i++) {
                int row = order[i];
                int w = weight[row];
                lowCount += w;
                if (classes > 0)
                    low[(int) y[row]] += w;
                else
                    low[0] += w * y[row];
                double here = x[row][f], next = x[order[i + 1]][f];
                if (here == next || lowCount < minLeaf || n - lowCount < minLeaf)
                    continue;
                double a = 0, b = 0;
                for (int k = 0; k < width; k++) {
                    double rest = total[k] - low[k];
                    a += low[k] * low[k];
                    b += rest * rest;
                }
                double score = a / lowCount + b / (n - lowCount);
                if (entropy)
                    score = -(weightedEntropy(low, null, lowCount) + weightedEntropy(total, low, n - lowCount));
                if (score > best) {
                    best = score;
                    bestFeature = f;
                    double middle = here + (next - here) / 2;
                    bestThreshold = middle == next ? here : middle;
                }
            }
        }
        if (bestFeature < 0)
            return id;
        importance[bestFeature] += entropy ? weightedEntropy(total, null, n) + best : best - parent;

        int lowRows = 0;
        for (int i = from; i < to; i++) {
            int row = orders[0][i];
            goesLeft[row] = x[row][bestFeature] <= bestThreshold;
            if (goesLeft[row])
                lowRows++;
        }
        for (int[] order : orders) {
            int l = from, r = 0;
            for (int i = from; i < to; i++) {
                if (goesLeft[order[i]])
                    order[l++] = order[i];
                else
                    spare[r++] = order[i];
            }
            System.arraycopy(spare, 0, order, l, r);
        }
        feature[id] = bestFeature;
        threshold[id] = bestThreshold;
        int lowChild = node(x, y, classes, weight, orders, from, from + lowRows, depth + 1, maxDepth, minLeaf,
                tries, random, goesLeft, spare);
        int highChild = node(x, y, classes, weight, orders, from + lowRows, to, depth + 1, maxDepth, minLeaf,
                tries, random, goesLeft, spare);
        left[id] = lowChild;
        right[id] = highChild;
        return id;
    }

    /** rows * entropy for the class counts {@code all - removed}. */
    private static double weightedEntropy(double[] all, double[] removed, double rows) {
        double sum = rows * Math.log(rows);
        for (int k = 0; k < all.length; k++) {
            double c = removed == null ? all[k] : all[k] - removed[k];
            if (c > 0)
                sum -= c * Math.log(c);
        }
        return sum;
    }

    /**
     * Each feature's share of the impurity removed. A forest gives every tree an equal say; boosting
     * does not, so trees that still had much to explain count for more.
     */
    static double[] importances(Iterable<Tree> trees, int features, boolean equalTrees) {
        double[] out = new double[features];
        double grand = 0;
        for (Tree tree : trees) {
            if (tree.importance == null)
                throw new IllegalStateException("This saved model predates feature importances; retrain it");
            double sum = equalTrees ? Arrays.stream(tree.importance).sum() : 1;
            for (int f = 0; sum > 0 && f < features; f++) {
                out[f] += tree.importance[f] / sum;
                grand += tree.importance[f] / sum;
            }
        }
        for (int f = 0; grand > 0 && f < features; f++)
            out[f] /= grand;
        return out;
    }

    private int add() {
        if (size == feature.length) {
            int bigger = size * 2;
            feature = Arrays.copyOf(feature, bigger);
            threshold = Arrays.copyOf(threshold, bigger);
            left = Arrays.copyOf(left, bigger);
            right = Arrays.copyOf(right, bigger);
            value = Arrays.copyOf(value, bigger);
        }
        return size++;
    }

    /** Class proportions, or the mean target, of the leaf this row reaches. */
    double[] leaf(double[] row) {
        return value[leafIndex(row)];
    }

    int leafIndex(double[] row) {
        int node = 0;
        while (feature[node] >= 0)
            node = row[feature[node]] <= threshold[node] ? left[node] : right[node];
        return node;
    }

    int nodes() {
        return size;
    }

    double leafValue(int node) {
        return value[node][0];
    }

    void setLeafValue(int node, double v) {
        value[node] = new double[] { v };
    }
}
