package models.ml.Model.Tree;

/** A single CART tree: every row, every feature. */
public class DecisionTree extends RandomForest {

    public DecisionTree() {
        this(Integer.MAX_VALUE, 1);
    }

    public DecisionTree(int maxDepth, int minLeaf) {
        super(1, maxDepth, minLeaf, 42, false);
    }

    private DecisionTree(int maxDepth, int minLeaf, boolean regression) {
        super(1, maxDepth, minLeaf, 42, regression);
    }

    public static DecisionTree regressor(int maxDepth, int minLeaf) {
        return new DecisionTree(maxDepth, minLeaf, true);
    }

    @Override
    protected boolean bagging() {
        return false;
    }

    @Override
    public String getModelType() {
        return "DecisionTree";
    }
}
