package main

import (
	"fmt"
	"os"

	"github.com/linkerlin/leaves/v2/data"
	"github.com/linkerlin/leaves/v2/internal/dataset"
)

func loadMatrixFull(
	path, naPolicy string,
	numTarget int,
	labelCol, dropCols, idCol, weightCol string,
	autoEncode bool,
	catMaps map[string]map[string]float64,
	expectedFeatures []string,
) (data.Matrix, error) {
	res, err := dataset.LoadMatrix(dataset.LoadOptions{
		Path:             path,
		NAPolicy:         naPolicy,
		NumTarget:        numTarget,
		LabelCol:         labelCol,
		DropCols:         dropCols,
		IDCol:            idCol,
		WeightCol:        weightCol,
		AutoEncode:       autoEncode,
		CategoryMaps:     catMaps,
		ExpectedFeatures: expectedFeatures,
	})
	if err != nil {
		return nil, wrapLoadError(err)
	}
	if res.Reordered {
		fmt.Fprintf(os.Stderr, "leaves: 已按模型特征 Schema 自动投影/重排 %d 列特征\n", len(expectedFeatures))
	}
	if res.SkippedRows > 0 {
		fmt.Fprintf(os.Stderr, "leaves: na-policy=skip-row 跳过 %d 行（缺失单元格）\n", res.SkippedRows)
	}
	return res.Matrix, nil
}
