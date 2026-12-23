package main

import (
	"crypto/sha256"
	"fmt"
	"os"
	"strconv"
	"time"

	rd "github.com/RapidAI/RapidDoc/bindings/go"
)

func main() {
	off := false
	models := os.Getenv("RAPID_MODELS_DIR")
	engine, err := rd.New(rd.Config{
		LibraryPath: os.Getenv("RAPIDDOC_NATIVE_LIBRARY"), ProgressLogging: &off,
		Resources: rd.Resources{AllowDownload: &off, ModelDirectory: models},
		Options: rd.Options{"device": "cpu", "formula_enable": false, "table_enable": false,
			"layout_config": rd.Options{"docvortex_mode": "off"}},
	})
	if err != nil {
		panic(err)
	}
	defer engine.Close()
	n, err := strconv.Atoi(os.Args[2])
	if err != nil {
		panic(err)
	}
	for i := 0; i < n; i++ {
		start := time.Now()
		doc, err := engine.Parse(os.Args[1], nil, nil)
		if err != nil {
			panic(err)
		}
		fmt.Printf("PDF %d %x\n", time.Since(start).Nanoseconds(), sha256.Sum256([]byte(doc.Markdown)))
	}
}
