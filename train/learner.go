package train

import (
	"fmt"
	"math"
	"sync"

	"github.com/linkerlin/leaves/v2/booster"
	"github.com/linkerlin/leaves/v2/data"
	"github.com/linkerlin/leaves/v2/metrics"
	"github.com/linkerlin/leaves/v2/model"
	"github.com/linkerlin/leaves/v2/objective"
	"github.com/linkerlin/leaves/v2/tree"
	"github.com/linkerlin/leaves/v2/treebuilder"
	"github.com/linkerlin/leaves/v2/util"
)

// Config 训练配置（T1/T2/T3）。
type Config struct {
	Booster             string
	Objective           string
	NumClass            int
	NumRound            int
	MaxDepth            int
	MaxLeaves           int // lossguide：0=仅 MaxDepth 限制
	LearningRate        float64
	Lambda              float64
	MinHessian          float64
	Gamma               float64
	MaxBin              int
	TreeMethod          string
	EvalMetric          string
	Subsample           float64
	ColsampleByTree     float64
	Seed                int64
	NumThreads          int // 0 = 全部 CPU；T4 多线程 hist
	NumParallelTree     int
	AccelMode           string // auto|webgpu|born_cpu|cpu；空则 LEAVES_TRAIN_ACCEL
	HistBinPolicy       string // global|per_node；hist 路径默认 global
	MonotoneConstraints []int  // 每特征 -1/0/1，对标 XGBoost monotone_constraints
	EvalSet             data.Matrix
	EarlyStop           *EarlyStopping
	CheckpointEvery     int
	CheckpointPath      string
	DART                *booster.DARTConfig
	LRScheduler         LearningRateScheduler
	Callbacks           []TrainingCallback
	// 多目标回归（LIB-21，one_output_per_tree：每轮每目标一棵标量树）
	// NumTarget>1 时 numGroups=NumTarget；数据须为 data.MultiTarget。
	// 与 multi:softmax 互斥。
	NumTarget int
	// MultiOutputTree 向量叶训练（XGBoost multi_output_tree）：每轮一棵树，
	// 叶子为 numGroups 维向量；分裂增益跨输出组求和。适用于 multi:* 与 NumTarget>1。
	// 默认 false（one_output_per_tree）。
	MultiOutputTree bool
	// 排序学习（T5，对标 XGBoost LambdaMART）
	NDCGK                      int     // eval / lambda ndcg@k；0=全量
	LambdaRankNorm             bool    // lambdarank_norm，rank:ndcg 默认 true
	MaxPosition                int     // max_position；0=不截断
	LambdaRankPairMethod       string  // full|topk|mean；默认 topk（对标 XGBoost）
	LambdaRankNumPairPerSample int     // lambdarank_num_pair_per_sample；0=默认 32（topk）
	LambdaRankNormalization    bool    // lambdarank_normalization；topk/mean 默认 true（对标 XGBoost）
	LambdaRankScoreNorm        bool    // lambdarank_score_normalization
	TweedieVariancePower       float64 // reg:tweedie，默认 1.5，范围 (1,2)
	ScalePosWeight             float64 // binary:logistic 正样本（y>0.5）梯度/Hessian 权重乘子（默认 1.0，WP-41）
}

// Learner 训练编排器。
type Learner struct {
	cfg                Config
	obj                objective.Func
	booster            booster.Booster
	numGroups          int
	metric             metrics.Metric
	metricHistory      []float64
	baseLearningRate   float64
	resolvedTreeMethod string
	useGPUHist         bool
	effectiveAccelMode string
	accelLogged        bool
	marginMu           sync.Mutex
	marginEngine       *tree.BornEngine
	marginGPULogged    bool
	marginPredictGPU   int
	marginPredictCPU   int
	resumeFromRound    int // LoadCheckpoint 后续训起始轮（0-based，已完成的轮数）
	featureNames       []string
	categoryMaps       map[string]map[string]float64
}

// Validate 校验训练配置，对显式传入的非法值、非有限数与未知枚举立即报错（Fail-Fast）。
func (cfg Config) Validate() error {
	checkFiniteNonNeg := func(name string, v float64) error {
		if math.IsNaN(v) || math.IsInf(v, 0) || v < 0 {
			return fmt.Errorf("train: invalid %s=%v (must be finite and >= 0)", name, v)
		}
		return nil
	}
	if cfg.NumRound < 0 {
		return fmt.Errorf("train: invalid NumRound=%d", cfg.NumRound)
	}
	if cfg.MaxDepth < 0 {
		return fmt.Errorf("train: invalid MaxDepth=%d", cfg.MaxDepth)
	}
	if cfg.MaxLeaves < 0 {
		return fmt.Errorf("train: invalid MaxLeaves=%d", cfg.MaxLeaves)
	}
	if cfg.MaxBin < 0 {
		return fmt.Errorf("train: invalid MaxBin=%d", cfg.MaxBin)
	}
	if cfg.NumThreads < 0 {
		return fmt.Errorf("train: invalid NumThreads=%d", cfg.NumThreads)
	}
	if cfg.NumParallelTree < 0 {
		return fmt.Errorf("train: invalid NumParallelTree=%d", cfg.NumParallelTree)
	}
	if err := checkFiniteNonNeg("LearningRate", cfg.LearningRate); err != nil {
		return err
	}
	if err := checkFiniteNonNeg("Lambda", cfg.Lambda); err != nil {
		return err
	}
	if err := checkFiniteNonNeg("MinHessian", cfg.MinHessian); err != nil {
		return err
	}
	if err := checkFiniteNonNeg("Gamma", cfg.Gamma); err != nil {
		return err
	}
	if err := checkFiniteNonNeg("ScalePosWeight", cfg.ScalePosWeight); err != nil {
		return err
	}
	if err := checkFiniteNonNeg("Subsample", cfg.Subsample); err != nil {
		return err
	}
	if cfg.Subsample > 1 {
		return fmt.Errorf("train: invalid Subsample=%v (must be <= 1)", cfg.Subsample)
	}
	if err := checkFiniteNonNeg("ColsampleByTree", cfg.ColsampleByTree); err != nil {
		return err
	}
	if cfg.ColsampleByTree > 1 {
		return fmt.Errorf("train: invalid ColsampleByTree=%v (must be <= 1)", cfg.ColsampleByTree)
	}
	if cfg.TweedieVariancePower != 0 {
		if math.IsNaN(cfg.TweedieVariancePower) || math.IsInf(cfg.TweedieVariancePower, 0) ||
			cfg.TweedieVariancePower <= 1 || cfg.TweedieVariancePower >= 2 {
			return fmt.Errorf("train: invalid TweedieVariancePower=%v (must be in (1, 2))", cfg.TweedieVariancePower)
		}
	}
	switch cfg.Booster {
	case "", BoosterGBTree, BoosterGBLinear:
	default:
		return fmt.Errorf("train: unknown Booster %q", cfg.Booster)
	}
	switch cfg.TreeMethod {
	case "", treebuilder.MethodAuto, treebuilder.MethodExact, treebuilder.MethodHist, treebuilder.MethodGPUHist:
	default:
		return fmt.Errorf("train: unknown TreeMethod %q", cfg.TreeMethod)
	}
	switch cfg.HistBinPolicy {
	case "", treebuilder.HistBinGlobal, treebuilder.HistBinPerNode:
	default:
		return fmt.Errorf("train: unknown HistBinPolicy %q", cfg.HistBinPolicy)
	}
	switch cfg.LambdaRankPairMethod {
	case "", LambdaRankPairFull, LambdaRankPairTopK, "top_k", LambdaRankPairMean:
	default:
		return fmt.Errorf("train: unknown LambdaRankPairMethod %q", cfg.LambdaRankPairMethod)
	}
	if cfg.DART != nil {
		if math.IsNaN(cfg.DART.RateDrop) || math.IsInf(cfg.DART.RateDrop, 0) || cfg.DART.RateDrop < 0 || cfg.DART.RateDrop > 1 {
			return fmt.Errorf("train: invalid DART.RateDrop=%v", cfg.DART.RateDrop)
		}
		if cfg.DART.SkipDrop < 0 {
			return fmt.Errorf("train: invalid DART.SkipDrop=%d", cfg.DART.SkipDrop)
		}
		if math.IsNaN(cfg.DART.SkipDropProb) || math.IsInf(cfg.DART.SkipDropProb, 0) || cfg.DART.SkipDropProb < 0 || cfg.DART.SkipDropProb > 1 {
			return fmt.Errorf("train: invalid DART.SkipDropProb=%v", cfg.DART.SkipDropProb)
		}
		switch cfg.DART.NormalizeType {
		case "", "tree", "forest":
		default:
			return fmt.Errorf("train: unknown DART.NormalizeType %q", cfg.DART.NormalizeType)
		}
	}
	if cfg.MultiOutputTree && len(cfg.MonotoneConstraints) > 0 {
		for _, c := range cfg.MonotoneConstraints {
			if c != 0 {
				return fmt.Errorf("train: MonotoneConstraints cannot combine with MultiOutputTree")
			}
		}
	}
	return nil
}

// NewLearner 创建 Learner。
func NewLearner(cfg Config) (*Learner, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	obj, err := objective.ByNameWithClass(cfg.Objective, cfg.NumClass)
	if err != nil {
		return nil, err
	}
	if _, ok := objective.IsRanking(obj); ok {
		applyRankPairDefaults(&cfg)
		cfg.Subsample = 1.0 // 排序训练需 query 完整（对标 XGBoost group）
	}
	rankCfg := objective.RankTrainConfig{
		NDCGK:               cfg.NDCGK,
		LambdaNorm:          lambdaRankNormDefault(cfg),
		MaxPosition:         cfg.MaxPosition,
		PairMethod:          objective.ParseRankPairMethod(cfg.LambdaRankPairMethod),
		NumPairPerSample:    cfg.LambdaRankNumPairPerSample,
		PairSeed:            cfg.Seed,
		LambdaNormalization: cfg.LambdaRankNormalization,
		ScoreNormalization:  cfg.LambdaRankScoreNorm,
	}
	if _, ok := objective.IsRanking(obj); ok {
		obj = objective.ConfigureRanking(obj, rankCfg)
	}
	if tw, ok := obj.(objective.Tweedie); ok && cfg.TweedieVariancePower > 0 {
		obj = objective.ConfigureTweedie(tw, cfg.TweedieVariancePower)
	}
	if cfg.NumRound == 0 {
		cfg.NumRound = 10
	}
	if cfg.LearningRate == 0 {
		cfg.LearningRate = 0.3
	}
	baseLR := cfg.LearningRate
	if cfg.Booster == "" {
		cfg.Booster = BoosterGBTree
	}
	if cfg.TreeMethod == "" {
		cfg.TreeMethod = treebuilder.MethodAuto
	}
	if cfg.Subsample == 0 {
		cfg.Subsample = 1.0
	}
	if cfg.ColsampleByTree == 0 {
		cfg.ColsampleByTree = 1.0
	}
	numGroups := 1
	if mc, ok := objective.IsMulticlass(obj); ok {
		numGroups = mc.Classes()
	}
	if cfg.NumTarget > 1 {
		if _, ok := objective.IsMulticlass(obj); ok {
			return nil, fmt.Errorf("train: NumTarget>1 cannot combine with multiclass objective")
		}
		if _, ok := objective.IsRanking(obj); ok {
			return nil, fmt.Errorf("train: NumTarget>1 cannot combine with ranking objective")
		}
		numGroups = cfg.NumTarget
	}
	if cfg.MultiOutputTree && numGroups <= 1 {
		return nil, fmt.Errorf("train: MultiOutputTree requires multi-output (multi:* objective or NumTarget>1)")
	}
	metric, err := evalMetricFor(cfg, numGroups)
	if err != nil {
		return nil, err
	}
	if cfg.EarlyStop != nil {
		cfg.EarlyStop = cloneEarlyStopping(cfg.EarlyStop, metricMaximize(metric))
	}
	return &Learner{cfg: cfg, obj: obj, numGroups: numGroups, metric: metric, baseLearningRate: baseLR}, nil
}

// Close 释放 Learner 持有的可选加速引擎资源。
func (l *Learner) Close() error {
	if l == nil {
		return nil
	}
	l.closeMarginEngine()
	return nil
}

// Fit 在 Matrix 上训练；支持 ExternalMemoryMatrix 多批次 hist 路径。
func (l *Learner) Fit(dm data.Matrix) error {
	if dm == nil {
		return fmt.Errorf("train: nil matrix")
	}
	dm, err := l.resolveTrainMatrix(dm)
	if err != nil {
		return err
	}
	if fnm, ok := dm.(data.FeatureNamedMatrix); ok && len(fnm.FeatureNames()) > 0 {
		l.featureNames = append([]string(nil), fnm.FeatureNames()...)
	}
	if d, ok := dm.(*data.Dense); ok && len(d.CategoryMaps) > 0 {
		l.categoryMaps = d.CategoryMaps
	} else if dwg, ok := dm.(*data.DenseWithGroups); ok && dwg.Dense != nil && len(dwg.CategoryMaps) > 0 {
		l.categoryMaps = dwg.CategoryMaps
	}
	l.beginTrainAccel(dm)
	defer func() {
		l.endTrainAccel()
		l.closeMarginEngine()
	}()
	if rankObj, ok := objective.IsRanking(l.obj); ok {
		if _, err := data.GroupsFromRanking(dm); err != nil {
			return fmt.Errorf("train: ranking requires GroupedMatrix: %w", err)
		}
		return l.fitRanking(dm, rankObj)
	}
	if survObj, ok := objective.IsSurvival(l.obj); ok {
		return l.fitSurvival(dm, survObj)
	}
	labels := dm.Labels()
	n := dm.NumRow()
	g := l.numGroups
	mt, isMT := data.AsMultiTarget(dm)
	if isMT {
		if mt.NumTarget() != g {
			return fmt.Errorf("train: multi-target data NumTarget=%d != config groups %d (set Config.NumTarget)", mt.NumTarget(), g)
		}
	} else if g > 1 {
		// 多分类用标量 label；多目标必须 MultiTarget
		if _, ok := objective.IsMulticlass(l.obj); !ok {
			return fmt.Errorf("train: NumTarget/groups=%d requires data.MultiTarget matrix", g)
		}
	}

	if err := l.initBooster(dm, labels); err != nil {
		return err
	}
	if l.resumeFromRound == 0 {
		l.metricHistory = nil
	}

	predSize := n * g
	preds := make([]float64, predSize)
	grad := make([]float64, predSize)
	hess := make([]float64, predSize)
	evalPreds := make([]float64, predSize)
	predRow := make([]float64, g)
	gradRow := make([]float64, g)
	hessRow := make([]float64, g)

	mc, isMC := objective.IsMulticlass(l.obj)
	var targets []float64
	if isMT {
		targets = mt.Targets()
	}

	for round := l.resumeFromRound; round < l.cfg.NumRound; round++ {
		l.onRoundStart(round)
		l.predictTrainRoundMargins(dm, preds)
		if isMC {
			for i := 0; i < n; i++ {
				copy(predRow, preds[i*g:(i+1)*g])
				w := data.WeightAt(dm, i)
				mc.GradHessVec(predRow, labels[i], w, gradRow, hessRow)
				copy(grad[i*g:(i+1)*g], gradRow)
				copy(hess[i*g:(i+1)*g], hessRow)
			}
		} else if isMT {
			// one_output_per_tree：各目标独立 squared/grad，每轮 g 棵树
			for i := 0; i < n; i++ {
				w := data.WeightAt(dm, i)
				base := i * g
				for t := 0; t < g; t++ {
					grad[base+t], hess[base+t] = l.obj.GradHess(preds[base+t], targets[base+t], w)
				}
			}
		} else {
			for i := 0; i < n; i++ {
				w := l.effectiveWeightAt(dm, labels, i)
				p := preds[i*g]
				grad[i], hess[i] = l.obj.GradHess(p, labels[i], w)
			}
		}
		l.booster.Boost(dm, grad, hess)
		metricLabels := labels
		if isMT {
			metricLabels = targets
		}
		stop, err := l.finishRound(dm, metricLabels, round, evalPreds, g)
		if err != nil {
			return err
		}
		if stop {
			break
		}
	}
	return nil
}

// predictTrainRoundMargins 在算梯度前先执行 DART 轮次抽样并做残差屏蔽预测。
func (l *Learner) predictTrainRoundMargins(dm data.Matrix, preds []float64) {
	if gt, ok := l.booster.(*booster.GBTree); ok {
		gt.PrepareRound()
		gt.PredictTrainMargins(dm, preds)
		return
	}
	l.predictMarginsInternal(dm, preds, false)
}

// finishRound 统一计算训练/验证指标、触发回调、处理早停与原子保存检查点。
func (l *Learner) finishRound(dm data.Matrix, metricLabels []float64, round int, evalPreds []float64, numGroups int) (stop bool, err error) {
	var trainMetric float64
	var metricOK bool
	if l.metric != nil {
		l.predictMarginsInternal(dm, evalPreds, false)
		ml, mp := metricInputs(l.cfg, metricLabels, evalPreds, numGroups)
		if v, err := evaluateTrainMetric(l, ml, mp, dm); err == nil {
			l.metricHistory = append(l.metricHistory, v)
			trainMetric = v
			metricOK = true
		}
	}
	var evalMetric float64
	var evalMetricOK bool
	if l.cfg.EvalSet != nil {
		score, err := evalMetricOnSet(l, l.cfg.EvalSet)
		if err != nil {
			return false, fmt.Errorf("train: eval set metric failed at round %d: %w", round+1, err)
		}
		evalMetric = score
		evalMetricOK = true
	}
	if err := l.onRoundEnd(round, trainMetric, metricOK, evalMetric, evalMetricOK); err != nil {
		return false, err
	}
	if l.cfg.EvalSet != nil && l.cfg.EarlyStop != nil && evalMetricOK {
		if l.cfg.EarlyStop.update(evalMetric, round+1) {
			stop = true
		}
	}
	if l.cfg.CheckpointEvery > 0 && l.cfg.CheckpointPath != "" && (round+1)%l.cfg.CheckpointEvery == 0 {
		if err := SaveCheckpointFile(l.cfg.CheckpointPath, round+1, l); err != nil {
			return false, err
		}
	}
	return stop, nil
}

func (l *Learner) initBooster(dm data.Matrix, labels []float64) error {
	if l.booster != nil {
		if gt, ok := l.booster.(*booster.GBTree); ok {
			if gt.Forest() != nil && dm.NumCol() != gt.Forest().NumFeatures {
				return fmt.Errorf("train: matrix feature count %d != checkpoint model features %d", dm.NumCol(), gt.Forest().NumFeatures)
			}
			gt.UpdateBuildConfig(l.treebuilderCfg(dm), l.resolvedTreeMethod)
		}
		return nil
	}
	tbCfg := l.treebuilderCfg(dm)
	trainParams := booster.TrainParams{
		Subsample:       l.cfg.Subsample,
		ColsampleByTree: l.cfg.ColsampleByTree,
		Seed:            l.cfg.Seed,
		NumParallelTree: l.cfg.NumParallelTree,
		DART:            l.cfg.DART,
		MultiOutputTree: l.cfg.MultiOutputTree,
	}
	method := l.resolvedTreeMethod
	if method == "" {
		method = l.cfg.TreeMethod
	}

	effWeights := l.effectiveWeights(dm, labels)
	switch l.cfg.Booster {
	case BoosterGBLinear:
		base := l.obj.InitialPred(labels, effWeights)
		l.booster = booster.NewGBLinear(dm.NumCol(), l.numGroups, base, booster.GBLinearConfig{
			LearningRate: l.cfg.LearningRate,
			Lambda:       l.cfg.Lambda,
		})
		return nil
	default:
		base := l.obj.InitialPred(labels, effWeights)
		if mc, ok := objective.IsMulticlass(l.obj); ok {
			vec := mc.InitialPredVec(labels, effWeights)
			if len(vec) > 0 {
				base = vec[0]
			}
			l.booster = booster.NewGBTree(dm.NumCol(), base, l.numGroups, tbCfg, method, trainParams)
			if gt, ok := l.booster.(*booster.GBTree); ok {
				gt.Forest().BaseScores = vec
			}
			return nil
		}
		// 多目标：每目标独立 mean 作 base；NumOutputGroups=NumTarget
		if l.numGroups > 1 {
			l.booster = booster.NewGBTree(dm.NumCol(), base, l.numGroups, tbCfg, method, trainParams)
			if gt, ok := l.booster.(*booster.GBTree); ok {
				if mt, ok := data.AsMultiTarget(dm); ok {
					vec := multiTargetInitial(mt, effWeights)
					if len(vec) == l.numGroups {
						gt.Forest().BaseScores = vec
						if len(vec) > 0 {
							gt.Forest().BaseScore = vec[0]
						}
					}
				}
			}
			return nil
		}
		l.booster = booster.NewGBTree(dm.NumCol(), base, 1, tbCfg, method, trainParams)
		return nil
	}
}

func (l *Learner) isBinaryObjective() bool {
	if _, ok := l.obj.(objective.BinaryLogistic); ok {
		return true
	}
	return l.cfg.Objective == ObjectiveBinaryLogistic
}

func (l *Learner) effectiveWeightAt(dm data.Matrix, labels []float64, i int) float64 {
	w := data.WeightAt(dm, i)
	if l.isBinaryObjective() && l.cfg.ScalePosWeight > 0 && l.cfg.ScalePosWeight != 1.0 && i < len(labels) && labels[i] > 0.5 {
		w *= l.cfg.ScalePosWeight
	}
	return w
}

func (l *Learner) effectiveWeights(dm data.Matrix, labels []float64) []float64 {
	rawW := dm.Weights()
	if !l.isBinaryObjective() || l.cfg.ScalePosWeight <= 0 || l.cfg.ScalePosWeight == 1.0 {
		return rawW
	}
	n := len(labels)
	out := make([]float64, n)
	for i := 0; i < n; i++ {
		out[i] = l.effectiveWeightAt(dm, labels, i)
	}
	return out
}

// multiTargetInitial 各目标加权均值。
func multiTargetInitial(mt data.MultiTarget, weights []float64) []float64 {
	k := mt.NumTarget()
	n := mt.NumRow()
	tg := mt.Targets()
	out := make([]float64, k)
	for t := 0; t < k; t++ {
		var sw, sy float64
		for i := 0; i < n; i++ {
			w := 1.0
			if weights != nil && i < len(weights) {
				w = weights[i]
			}
			sw += w
			sy += w * tg[i*k+t]
		}
		if sw > 0 {
			out[t] = sy / sw
		}
	}
	return out
}

func metricInputs(cfg Config, labels, margins []float64, numGroups int) ([]float64, []float64) {
	switch cfg.Objective {
	case ObjectiveBinaryLogistic:
		probs := make([]float64, len(labels))
		for i, m := range margins {
			probs[i] = util.Sigmoid(m)
		}
		return labels, probs
	case ObjectiveMultiSoftmax, ObjectiveMultiSoftprob:
		n := len(labels)
		probs := make([]float64, n*numGroups)
		for i := 0; i < n; i++ {
			row := margins[i*numGroups : (i+1)*numGroups]
			util.SoftmaxFloat64Slice(row, probs, i*numGroups)
		}
		return labels, probs
	case ObjectivePoisson, ObjectiveGamma, ObjectiveTweedie:
		vals := make([]float64, len(margins))
		for i, m := range margins {
			vals[i] = math.Exp(m)
		}
		return labels, vals
	default:
		// 多目标回归：labels 与 margins 均为 n*g 扁平；RMSE/MAE 直接对齐元素
		if cfg.NumTarget > 1 && len(labels) == len(margins) {
			return labels, margins
		}
		return labels, margins
	}
}

// MetricHistory 返回每轮 eval metric。
func (l *Learner) MetricHistory() []float64 {
	if l.metricHistory == nil {
		return nil
	}
	out := make([]float64, len(l.metricHistory))
	copy(out, l.metricHistory)
	return out
}

// Model 返回训练完成的 ModelIR。
func (l *Learner) Model() *model.ModelIR {
	if l.booster == nil {
		return nil
	}
	switch b := l.booster.(type) {
	case *booster.GBLinear:
		lin := b.Linear()
		return &model.ModelIR{
			Kind:             model.KindGBLinear,
			NumFeatures:      lin.NumFeatures,
			NRawOutputGroups: lin.NumOutputGroups,
			NOutputGroups:    lin.NumOutputGroups,
			Name:             lin.Name,
			FeatureNames:     l.featureNames,
			CategoryMaps:     l.categoryMaps,
			Linear:           lin,
		}
	case *booster.GBTree:
		f := b.Forest()
		kind := model.KindGBTree
		name := f.Name
		if name == "leaves.dart" {
			kind = model.KindDART
		}
		return &model.ModelIR{
			Kind:             kind,
			NumFeatures:      f.NumFeatures,
			NRawOutputGroups: l.numGroups,
			NOutputGroups:    l.numGroups,
			Name:             name,
			FeatureNames:     l.featureNames,
			CategoryMaps:     l.categoryMaps,
			Forest:           f,
		}
	default:
		return nil
	}
}

// PredictMargins 用当前模型预测 raw margin。
func (l *Learner) PredictMargins(dm data.Matrix, out []float64) error {
	if l.booster == nil {
		return fmt.Errorf("train: not fitted")
	}
	need := dm.NumRow() * l.numGroups
	if len(out) < need {
		return fmt.Errorf("train: output too short (need %d)", need)
	}
	l.predictMarginsInternal(dm, out, true)
	return nil
}
