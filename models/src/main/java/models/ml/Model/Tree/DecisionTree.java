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
    public DecisionTree setMaxDepth(int depth) {
        super.setMaxDepth(depth);
        return this;
    }

    @Override
    public DecisionTree setMinSamplesLeaf(int rows) {
        super.setMinSamplesLeaf(rows);
        return this;
    }

    @Override
    public DecisionTree setMinSamplesSplit(int rows) {
        super.setMinSamplesSplit(rows);
        return this;
    }

    @Override
    public DecisionTree setCriterion(Criterion criterion) {
        super.setCriterion(criterion);
        return this;
    }

    @Override
    public DecisionTree setMaxFeatures(MaxFeatures rule) {
        super.setMaxFeatures(rule);
        return this;
    }

    @Override
    public DecisionTree setMaxFeatures(int count) {
        super.setMaxFeatures(count);
        return this;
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
