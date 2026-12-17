package leaves

import (
	"fmt"

	"github.com/linkerlin/leaves/v2/io"
	"github.com/linkerlin/leaves/v2/model"
)

func init() {
	io.RegisterLegacyLoader(legacyLoadFromFile, legacyBuildModelEnsemble)
	model.RegisterReloadLoader(func(path string, opts any) (*model.Ensemble, error) {
		lo, _ := opts.(*io.LoadOptions)
		return io.LoadFromFile(path, lo)
	})
}

func legacyLoadFromFile(filename string, opts *io.LoadOptions) (interface{}, error) {
	format, err := io.DetectFormat(filename)
	if err != nil {
		if result, tryErr := io.ParseXGBoostBinaryFile(filename); tryErr == nil {
			return result, nil
		}
		return nil, err
	}
	_ = opts
	return nil, io.ErrFormatNotImplemented(fmt.Sprintf("no legacy fallback for format %d", format))
}

func legacyBuildModelEnsemble(legacy interface{}, opts *io.LoadOptions) (*model.Ensemble, error) {
	e, ok := legacy.(*Ensemble)
	if !ok {
		return nil, io.ErrFormatNotImplemented("unexpected legacy model type")
	}
	engineOpts := DefaultEngineOptions()
	if opts != nil {
		engineOpts.Backend = opts.Backend
		engineOpts.Workload = opts.Workload
	}
	return NewModelEnsemble(e, engineOpts)
}
