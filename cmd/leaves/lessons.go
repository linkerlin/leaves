package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"strings"

	"github.com/linkerlin/leaves/v2/internal/lessons"
)

type (
	lessonRecord = lessons.Record
	lessonHit    = lessons.Hit
)

func cmdLessons(args []string) error {
	if len(args) < 1 {
		return errUsage("用法: leaves lessons <add|search|list> [flags]")
	}
	switch args[0] {
	case "add":
		return lessonsAdd(args[1:])
	case "search":
		return lessonsSearch(args[1:])
	case "list":
		return lessonsList(args[1:])
	default:
		return errUsage(fmt.Sprintf("未知 lessons 子命令: %s（合法: add|search|list）", args[0]))
	}
}

type lessonsAddFlags struct {
	task, lesson, evidence, tags, metricsOut *string
}

func newLessonsAddFlags() (*flag.FlagSet, *lessonsAddFlags) {
	fs := flag.NewFlagSet("lessons add", flag.ContinueOnError)
	fs.Usage = func() {
		fmt.Fprintln(fs.Output(), "用法: leaves lessons add --task X --lesson \"...\" [--evidence \"...\"] [--tag a,b] [--metrics PATH]")
	}
	f := &lessonsAddFlags{
		task:       fs.String("task", "", "任务签名（必需）"),
		lesson:     fs.String("lesson", "", "教训一句话（必需）"),
		evidence:   fs.String("evidence", "", "证据（账本 tag / 数字 / 错误码）"),
		tags:       fs.String("tag", "", "逗号分隔标签"),
		metricsOut: fs.String("metrics", "", "可选输出结构化 JSON 路径（空=stdout 单行 JSONL，WP-48）"),
	}
	return fs, f
}

func lessonsAdd(args []string) error {
	fs, f := newLessonsAddFlags()
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if *f.task == "" || *f.lesson == "" {
		return errUsage("--task 与 --lesson 必需")
	}
	rec := lessons.Record{
		Task:     *f.task,
		Lesson:   *f.lesson,
		Evidence: *f.evidence,
	}
	if t := strings.TrimSpace(*f.tags); t != "" {
		for _, x := range strings.Split(t, ",") {
			if x = strings.TrimSpace(x); x != "" {
				rec.Tags = append(rec.Tags, x)
			}
		}
	}
	saved, err := lessons.Add(lessons.DefaultPath(), rec)
	if err != nil {
		return errAgentWrap("data_load", err.Error(), "检查文件权限（LEAVES_LESSONS_PATH 可改路径）", false, err)
	}
	if strings.TrimSpace(*f.metricsOut) != "" {
		return writeJSON(*f.metricsOut, map[string]any{
			"schema_version": metricsSchemaVersion,
			"action":         "add",
			"count":          1,
			"lesson":         saved,
			"lessons":        []lessons.Record{saved},
		})
	}
	return writeStdoutLine(saved)
}

type lessonsSearchFlags struct {
	query      *string
	limit      *int
	metricsOut *string
}

func newLessonsSearchFlags() (*flag.FlagSet, *lessonsSearchFlags) {
	fs := flag.NewFlagSet("lessons search", flag.ContinueOnError)
	fs.Usage = func() {
		fmt.Fprintln(fs.Output(), "用法: leaves lessons search --query \"词...\" [--limit N] [--metrics PATH]")
	}
	f := &lessonsSearchFlags{
		query:      fs.String("query", "", "检索词（空格分词，大小写不敏感）"),
		limit:      fs.Int("limit", 10, "最多输出条数（0=不限）"),
		metricsOut: fs.String("metrics", "", "可选输出结构化 JSON 路径（空=stdout 逐行 JSONL，WP-48）"),
	}
	return fs, f
}

func lessonsSearch(args []string) error {
	fs, f := newLessonsSearchFlags()
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if strings.TrimSpace(*f.query) == "" {
		return errUsage("--query 必需")
	}
	hits, err := lessons.Search(lessons.DefaultPath(), *f.query, *f.limit)
	if err != nil {
		return errAgentWrap("data_load", err.Error(), "检查记忆库文件", false, err)
	}
	if strings.TrimSpace(*f.metricsOut) != "" {
		if hits == nil {
			hits = []lessons.Hit{}
		}
		return writeJSON(*f.metricsOut, map[string]any{
			"schema_version": metricsSchemaVersion,
			"action":         "search",
			"query":          *f.query,
			"count":          len(hits),
			"lessons":        hits,
		})
	}
	for _, h := range hits {
		if err := writeStdoutLine(h); err != nil {
			return err
		}
	}
	return nil
}

type lessonsListFlags struct {
	task       *string
	metricsOut *string
}

func newLessonsListFlags() (*flag.FlagSet, *lessonsListFlags) {
	fs := flag.NewFlagSet("lessons list", flag.ContinueOnError)
	fs.Usage = func() { fmt.Fprintln(fs.Output(), "用法: leaves lessons list [--task X] [--metrics PATH]") }
	f := &lessonsListFlags{
		task:       fs.String("task", "", "按任务签名过滤（子串，大小写不敏感）"),
		metricsOut: fs.String("metrics", "", "可选输出结构化 JSON 路径（空=stdout 逐行 JSONL，WP-48）"),
	}
	return fs, f
}

func lessonsList(args []string) error {
	fs, f := newLessonsListFlags()
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	filtered, err := lessons.List(lessons.DefaultPath(), *f.task)
	if err != nil {
		return errAgentWrap("data_load", err.Error(), "检查记忆库文件", false, err)
	}
	if strings.TrimSpace(*f.metricsOut) != "" {
		if filtered == nil {
			filtered = []lessons.Record{}
		}
		return writeJSON(*f.metricsOut, map[string]any{
			"schema_version": metricsSchemaVersion,
			"action":         "list",
			"task_filter":    *f.task,
			"count":          len(filtered),
			"lessons":        filtered,
		})
	}
	for _, r := range filtered {
		if err := writeStdoutLine(r); err != nil {
			return err
		}
	}
	return nil
}

func readLessons() ([]lessonRecord, error) {
	recs, err := lessons.Read(lessons.DefaultPath())
	if err != nil {
		return nil, errAgentWrap("data_load", err.Error(), "检查记忆库 JSONL 格式与权限", false, err)
	}
	return recs, nil
}

func writeStdoutLine(v any) error {
	b, err := json.Marshal(v)
	if err != nil {
		return err
	}
	b = append(b, '\n')
	_, err = os.Stdout.Write(b)
	return err
}
